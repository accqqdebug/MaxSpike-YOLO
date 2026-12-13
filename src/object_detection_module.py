from typing import Dict, List

import math
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
import torchvision
import torchvision.models.detection._utils as det_utils
import torchvision.ops.boxes as box_ops
from torchvision.ops import complete_box_iou_loss
import pytorch_lightning as pl

from spikingjelly.activation_based import neuron
import spikingjelly
from spikingjelly.activation_based.monitor import OutputMonitor

from models.detection_backbone import DetectionBackbone
from models.detection_neck import DetectionNeck
from models.detection_head import SSDHead
from models.view_attention import ViewAttention,views,focus_views,remap,relation_loss
from models.SSD_utils import GridSizeDefaultBoxGenerator, filter_boxes, bbox_iou, soft_nms

from prophesee_utils.metrics.coco_utils import coco_eval


def cal_firing_rate(s_seq: torch.Tensor):
    # s_seq.shape = [T, N, *]
    return s_seq.sum() / torch.numel(s_seq)


class DetectionLitModule(pl.LightningModule):
    def __init__(self, args):
        super().__init__()
        self.save_hyperparameters('args')
        self.args = args
        self.lr = args.lr
        self.batch_size = args.b
        self.fusion = args.fusion

        self.backbone = DetectionBackbone(args)  # backbone

        out_channels = self.backbone.out_channels

        if self.fusion:
            self.neck = DetectionNeck(self.backbone.out_channels, channels=args.channels,
                                      attention=args.attention, args=args)  # neck

            out_channels = self.neck.out_channels

        self.anchor_generator = GridSizeDefaultBoxGenerator(
            args.aspect_ratios, args.min_ratio, args.max_ratio)  # anchor_generator

        print(out_channels)
        assert len(out_channels) == len(self.anchor_generator.aspect_ratios)

        num_anchors = self.anchor_generator.num_anchors_per_location()
        self.head = SSDHead(out_channels, num_anchors, args.num_classes, bn=args.bn, args=args)  # SSD Head

        self.head.view_relation = ViewAttention()
        from models.task_features import head_settings
        from models.postfusion_head import ProposalHead
        proposal_trial=head_settings().get("postfusion_trial")
        if proposal_trial != 124:
            raise ValueError("This release uses the full model with proposal head 0124.")
        from models.rank_geometry import RankGeometryHead
        self.proposal_head = RankGeometryHead(proposal_trial)
        self.box_coder = det_utils.BoxCoder(weights=args.box_coder_weights)
        self.proposal_matcher = det_utils.SSDMatcher(args.iou_threshold)

        # Sparsity initialization
        for parent in list(self.backbone.modules()):
            for name, cell in list(parent.named_children()):
                if isinstance(cell, neuron.LIFNode):
                    setattr(parent, name, neuron.ParametricLIFNode(
                        init_tau=4., decay_input=cell.decay_input, v_threshold=cell.v_threshold,
                        v_reset=cell.v_reset, surrogate_function=cell.surrogate_function,
                        detach_reset=cell.detach_reset, step_mode=cell.step_mode, backend=cell.backend))
        from models.event_plif import EventPLIF
        from pathlib import Path
        self.dynamic_mode=__import__('os').environ.get('PLIF_PROBE_MODE') or Path(__file__).with_name('dynamic_mode.txt').read_text().strip()
        if self.dynamic_mode.startswith('trained_'):
            self.dynamic_mode=self.dynamic_mode[len('trained_'):]
        self.rank_plif=self.dynamic_mode.endswith('_rank')
        if self.rank_plif:self.dynamic_mode=self.dynamic_mode[:-5]
        import json
        cfg=json.loads(Path(__file__).with_name('dynamic_config.json').read_text())
        if self.dynamic_mode=='conditioned_backbone':
            for stage in (self.backbone.model.conv3_x,self.backbone.model.conv4_x):
                block=stage[-1].residual_function
                block[0]=EventPLIF(block[1].in_channels,self.dynamic_mode,cfg['gain'])
        if self.dynamic_mode=="charge_bank":
            self.backbone.input_charge=EventPLIF(2*args.tbin,"input_charge")
        self.class_weights=cfg.get('class_weights',[1.,1.])
        for level in cfg['levels']:
            block=self.neck.out_module[level]
            block[0]=EventPLIF(args.channels,'time_bank' if self.dynamic_mode=='charge_bank' else self.dynamic_mode,cfg['gain'])
        self.backbone.add_hooks(neuron.BaseNode)
        if self.fusion:
            self.neck.add_hooks(neuron.BaseNode)
        from screened_axis import ScreenedAxis
        self.screened_axis=ScreenedAxis()
        self.all_nnz, self.all_nnumel = 0, 0

        # Use the training membrane dynamics when reconstructing checkpoints.
        for cell in self.modules():
            if isinstance(cell, neuron.LIFNode):
                cell.tau = 4.0

    def predict_heads(self, features):
        if self.dynamic_mode in ("class_bank","scale_bank"):
            # Evaluate both GEN1 classes from independent learned temporal readouts.
            adjusted=[list(features) for _ in range(2)]
            for i,block in enumerate(self.neck.out_module):
                cell=block[0]
                if hasattr(cell,"class_delta"):
                    for c,delta in enumerate(cell.class_delta):
                        adjusted[c][i]=features[i]+delta.to(features[i].dtype)
                    del cell.class_delta
            logits=torch.stack([self.head.classification_head(values,category=c)[...,c]
                                for c,values in enumerate(adjusted)],dim=-1)
            boxes,quality=self.head.regression_head(features,class_logits=logits,with_quality=True)
            out={"bbox_regression":boxes,"cls_logits":logits}
            if quality is not None:out["head_iou"]=quality
            return out
        if self.dynamic_mode not in ("membrane_box","phase_split"):
            return self.head(features)
        loc=list(features)
        for i,block in enumerate(self.neck.out_module):
            cell=block[0]
            if hasattr(cell,"box_delta"):
                loc[i]=features[i]+cell.box_delta.to(features[i].dtype)
                del cell.box_delta
        return {"bbox_regression":self.head.regression_head(loc),
                "cls_logits":self.head.classification_head(features)}

    def forward(self, events):
        events = events.permute(1, 0, 2, 3, 4)  # x.shape = [T, N, C, H, W]

        assert events.shape[0] == self.args.T

        features = self.backbone(events)
        if self.fusion:
            features = self.neck(features)
            assert len(features[-1].shape) == 4

        head_outputs = self.predict_heads(features)
        cls_blocks=self.head.classification_head.task_features
        if cls_blocks[0].quality_classes:
            head_outputs["class_quality_shift"]=torch.cat(
                [block.class_quality(feat) for block,feat in zip(cls_blocks,features)],dim=1)
        if cls_blocks[0].car_calibration:
            offsets=[]
            for feature,block in zip(features,cls_blocks):
                fixed=feature.detach()
                edges=fixed-torch.nn.functional.avg_pool2d(fixed,3,1,1,count_include_pad=False)
                shift=block.car_calibration*block.car_rank_map(edges).tanh()
                offsets.append(shift.permute(0,2,3,1).reshape(shift.shape[0],-1))
            head_outputs["car_iou_rank"]=torch.cat(offsets,dim=1)
        reg = self.head.regression_head
        if reg.task_features[0].border_gain:
            anchors = self.anchor_generator(features,self.args.image_shape)[0]
            coarse = head_outputs["bbox_regression"]
            cursor = 0
            corrections = []
            for feat,block,predictor in zip(features,reg.task_features,reg.module_list):
                count = (predictor[-1].out_channels//4)*feat.shape[-2]*feat.shape[-1]
                end = cursor+count
                border_features=feat.detach() if block.ped_border else feat
                corrections.append(block.border_correction(border_features,coarse[:,cursor:end],anchors[cursor:end],
                                                           self.box_coder,self.args.image_shape))
                cursor = end
            assert cursor == coarse.shape[1]
            delta=torch.cat(corrections,dim=1)
            if reg.task_features[0].ped_border:
                head_outputs["ped_bbox_regression"]=coarse.detach()+delta
            else:
                head_outputs["bbox_regression"]=coarse+delta

        return features, head_outputs  # N HWA K

    def separate_detections(self,raw,anchors):
        # Preserve the SSD suppression rule, but isolate cars from pedestrians.
        grouped=[]
        for cat in range(self.args.num_classes):
            masked=raw["cls_logits"].clone()
            for other in range(self.args.num_classes):
                if other!=cat:masked[:,:,other]=-100.
            grouped.append(self.postprocess_detections(
                dict(raw,cls_logits=masked),anchors)[0])
        return {k:torch.cat([g[k] for g in grouped]) for k in ('boxes','scores','labels')}

    def finish_views(self, fused, event, short, neck_maps=None):
        det=self.head.view_relation.post(fused)
        if self.proposal_head is None:return det
        from models.postfusion_head import describe
        det=filter_boxes(det)
        # Frozen proposal matching scatters learned values into FP32 score buffers.
        with torch.autocast(device_type=event.device.type,enabled=False):
            out=self.proposal_head(det,self.readout_evidence(event,short,det,fused,neck_maps),self.args.image_shape)
            return self.screened_axis(out,fused["proposal_views"],event,short)

    def readout_evidence(self,event,short,det,fused,neck_maps=None):
        from models.postfusion_head import describe
        evidence=describe(event,short,det)
        if getattr(self.proposal_head,"uses_views",False):
            from models.view_support import view_support
            evidence=(*evidence,*view_support(det,fused["proposal_views"]))
        if hasattr(self.proposal_head,"extra_evidence"):
            added=self.proposal_head.extra_evidence(event,short,det,evidence,self.args.image_shape)
            evidence=(*evidence,added)
        if getattr(self.proposal_head,"uses_neck",False):
            from models.roi_semantics import neck_readout
            evidence=(*evidence,neck_readout(neck_maps,det["boxes"],self.args.image_shape))
        if getattr(self.proposal_head,"uses_recovery",False):
            evidence=(*evidence,tuple(p[:3] for p in fused['proposal_views'][:2]))
        if getattr(self.proposal_head, "uses_raw_events", False):
            evidence = (*evidence, (event, short))
        return evidence

    def view_result(self, event, short, initial, anchor):
        shape = self.args.image_shape
        modes = [(mod, mod.training) for mod in self.modules()]
        proposals = []
        try:
            self.eval()
            with torch.no_grad():
                crops = views(event,short)
                first = self.postprocess_detections(
                    {k:v.detach().float().cpu() for k,v in initial.items()}, [anchor.detach().float().cpu()])[0]
                alternative=self.head.view_relation.config.get("separate",False)
                first_for_fusion=self.separate_detections({k:v.detach().float().cpu() for k,v in initial.items()},
                    [anchor.detach().float().cpu()]) if alternative else first
                proposals.append(remap(first_for_fusion,crops[0][1],shape))
                crops.extend(focus_views(short,first,shape))
                for start in range(1,len(crops),2):
                    spikingjelly.activation_based.functional.reset_net(self.backbone)
                    spikingjelly.activation_based.functional.reset_net(self.neck)
                    part=crops[start:start+2]
                    f,raw=self(torch.stack([entry[0] for entry in part]))
                    an=self.anchor_generator(f,shape)
                    detections=self.postprocess_detections({k:v.float().cpu() for k,v in raw.items()},
                                                          [v.float().cpu() for v in an])
                    if alternative and start==1:
                        detections[0]=self.separate_detections({k:v[:1].float().cpu() for k,v in raw.items()},[an[0].float().cpu()])
                    proposals.extend(remap(d,window,shape) for d,(_,window) in zip(detections,part))
        finally:
            spikingjelly.activation_based.functional.reset_net(self.backbone)
            spikingjelly.activation_based.functional.reset_net(self.neck)
            for mod,training in modes:mod.training=training
        with torch.autocast(device_type=event.device.type,enabled=False):
            if self.head.view_relation.config.get('event_quality',False):
                from models.event_evidence import proposal_evidence
                ev=proposal_evidence(event,short,proposals)
                proposals=[(*p,e) for p,e in zip(proposals,ev)]
            inputs=[tuple(z.to(event.device) for z in p) for p in proposals]
            result=self.head.view_relation(inputs)
            if getattr(self,"capture_view_support",False) or getattr(self.proposal_head,"uses_views",False):
                result["proposal_views"]=inputs
            return result

    def on_train_epoch_start(self):
        self.train_detections, self.train_targets = [], []

    def on_validation_epoch_start(self):
        bn = self.backbone.model.conv1[1].bn
        if not (bn.running_mean.isfinite().all() and bn.running_var.isfinite().all()):
            raise FloatingPointError("GEN1 stem BN statistics became nonfinite before validation")
        self.test_detections, self.test_targets = [], []

    def on_test_epoch_start(self):
        self.test_detections, self.test_targets = [], []

    def step(self, batch, batch_idx, mode):
        events, targets, short = batch  # event: N T C W H  targets(list): N {'boxes': torch_boxes, 'labels': torch_labels}

        if mode == "train":
            from full25_spectrum import TRIALS, band_loss, ranking_term
            trial = TRIALS['ranking']["rank_coherent"]
            features, head_outputs, band = band_loss(self, events, None, targets, trial)
            spectral = band + 2 * ranking_term(self, features, head_outputs, targets, trial.quality)
        else:
            features, head_outputs = self(events)

        anchors = self.anchor_generator(features, self.args.image_shape)  # N_batch(list) (N_anchors 4) (real size)

        if mode != "test":
            # match targets with anchors
            matched_idxs = []
            for anchors_per_image, targets_per_image in zip(anchors, targets):
                if targets_per_image["boxes"].numel() == 0:
                    matched_idxs.append(
                        torch.full((anchors_per_image.size(0),), -1, dtype=torch.int64, device=anchors_per_image.device)
                    )
                    continue

                match_quality_matrix = box_ops.distance_box_iou(targets_per_image["boxes"],
                                                                anchors_per_image)  # N_target M_anchors
                matched_idxs.append(self.proposal_matcher(match_quality_matrix))  # N_anchors

        # Loss computation
        loss = None
        if mode != "test":
            losses = self.compute_loss(targets, head_outputs, anchors, matched_idxs)

            bbox_loss = losses['bbox_regression']
            cls_loss = losses['classification']

            self.log(f'{mode}_loss_bbox', bbox_loss.detach(), on_step=True, on_epoch=True, prog_bar=True,
                     sync_dist=True, batch_size=self.batch_size)
            self.log(f'{mode}_loss_classif', cls_loss.detach(), on_step=True, on_epoch=True, prog_bar=True,
                     sync_dist=True, batch_size=self.batch_size)

            loss = bbox_loss + cls_loss
            if short:
                sample = list(short)[batch_idx % len(short)]
                selected = {k:v[sample:sample+1] for k,v in head_outputs.items()}
                related = self.view_result(events[sample],short[sample],selected,anchors[sample])
                loss = loss + .05*relation_loss(related,targets[sample])
                if self.proposal_head is not None:
                    from models.postfusion_head import describe
                    with torch.autocast(device_type=events.device.type,enabled=False):
                        with torch.no_grad():
                            proposals=filter_boxes(self.head.view_relation.post(related))
                            evidence=self.readout_evidence(events[sample],short[sample],proposals,related,[f[sample:sample+1] for f in features])
                        loss=loss+.1*self.proposal_head.loss(
                            [(proposals,filter_boxes(targets[sample]),evidence)],self.args.image_shape)
                        if mode == "train":
                            from copy import deepcopy
                            from pathlib import Path
                            from motion_noise_loss import kcl_loss
                            teacher = self.__dict__.get("_kcl_teacher")
                            if teacher is None:
                                teacher = deepcopy(self.proposal_head)
                                state = torch.load(Path(__file__).resolve().parents[1] / "weights.pt", map_location="cpu")[-1]
                                teacher.load_state_dict(state, strict=True)
                                teacher.requires_grad_(False).eval()
                                self.__dict__["_kcl_teacher"] = teacher
                            with torch.no_grad():
                                base = self.proposal_head.base
                                boxes = filter_boxes(base.read(base.encode(proposals, evidence[:-1], self.args.image_shape)))
                            kcl = kcl_loss(self.proposal_head, teacher, short[sample], boxes, filter_boxes(targets[sample]))
                            loss = loss + .1 * .5 * kcl
                            self.log("train_motion_kcl", kcl.detach(), on_step=True, on_epoch=True, batch_size=self.batch_size)

            if mode == "train":
                loss = loss + .012 * min(1., (self.global_step + 1)/6.) * spectral
                self.log("train_fcbr", spectral.detach(), on_step=True, on_epoch=True, batch_size=self.batch_size)
            self.log(f'{mode}_loss', loss.detach(), on_step=True, on_epoch=True,
                     prog_bar=True, sync_dist=True, batch_size=self.batch_size)

        # Postprocessing for mAP computation
        if mode == "test":
            detections = [self.finish_views(self.view_result(
                event,short[i],{k:v[i:i+1] for k,v in head_outputs.items()},anchors[i]),event,short[i],[f[i:i+1] for f in features])
                for i,event in enumerate(events)]
            detections = list(map(filter_boxes, detections))
            targets = list(
                map(filter_boxes, targets))  # targets(list): N {'boxes': torch_boxes, 'labels': torch_labels}

            getattr(self, f"{mode}_detections").extend(
                [{k: v.cpu().detach() for k, v in d.items()} for d in detections])
            getattr(self, f"{mode}_targets").extend([{k: v.cpu().detach() for k, v in t.items()} for t in targets])

        if mode != "train":
            # Sparsity measurement
            self.process_nz(self.backbone.get_nz_numel())
            self.backbone.reset_nz_numel()
            if self.fusion:
                self.process_nz(self.neck.get_nz_numel())
                self.neck.reset_nz_numel()

        spikingjelly.activation_based.functional.reset_net(self.backbone)
        if self.fusion:
            spikingjelly.activation_based.functional.reset_net(self.neck)

        return loss

    def training_step(self, batch, batch_idx):
        return self.step(batch, batch_idx, mode="train")

    def validation_step(self, batch, batch_idx):
        return self.step(batch, batch_idx, mode="val")

    def test_step(self, batch, batch_idx):
        return self.step(batch, batch_idx, mode="test")

    def on_mode_epoch_end(self, mode):
        print()

        if mode == "test":
            print(f"[{self.current_epoch}] {mode} results:")

            targets = getattr(self, f"{mode}_targets")  # N {'boxes': torch_boxes, 'labels': torch_labels}
            detections = getattr(self, f"{mode}_detections")  # N {boxes scores labels}

            if detections == []:
                print("No detections")
                return

            h, w = self.args.image_shape
            stats = coco_eval(
                targets,
                detections,
                height=h, width=w,
                labelmap=("car", "pedestrian"))

            keys = [
                'val_AP_IoU=.5:.05:.95', 'val_AP_IoU=.5', 'val_AP_IoU=.75',
                'val_AP_small', 'val_AP_medium', 'val_AP_large',
                'val_AR_det=1', 'val_AR_det=10', 'val_AR_det=100',
                'val_AR_small', 'val_AR_medium', 'val_AR_large',
            ]
            stats_dict = {k: v for k, v in zip(keys, stats)}
            self.log_dict(stats_dict, sync_dist=True)

        if mode != "train":
            # Output sparsity
            print(
                f"{mode}: Total sparsity: {self.all_nnz} / {self.all_nnumel} ({100 * self.all_nnz / (self.all_nnumel + 1e-3):.2f}%)")
            self.all_nnz, self.all_nnumel = 0, 0

    def on_train_epoch_end(self):
        self.on_mode_epoch_end(mode="train")

    def on_validation_epoch_end(self):
        self.on_mode_epoch_end(mode="val")

    def on_test_epoch_end(self):
        self.on_mode_epoch_end(mode="test")

    @staticmethod
    def pan_quality_loss(logits, matched, category, decoded, target_boxes, ap50_mix=None):
        # Train class scores to reflect the IoU of the decoded SSD boxes.
        # Balance the two GEN1 classes and mine confusing background anchors.
        with torch.no_grad():
            lo = torch.maximum(decoded[:, :2], target_boxes[:, :2])
            hi = torch.minimum(decoded[:, 2:], target_boxes[:, 2:])
            intersection = (hi-lo).clamp_min(0).prod(1)
            area = lambda b: (b[:, 2:]-b[:, :2]).clamp_min(0).prod(1)
            quality = intersection/(area(decoded)+area(target_boxes)-intersection).clamp_min(1e-6)
        losses = []
        for cls in range(logits.shape[1]):
            positive = category == cls
            foreground = logits[matched, cls][positive].float()
            background = logits[~matched, cls].float()
            if background.numel():
                background = background.topk(min(background.numel(), max(8, 3*foreground.numel()))).values
            if foreground.numel():
                q = quality[positive].float()
                if ap50_mix is None:
                    losses.append(torch.nn.functional.binary_cross_entropy_with_logits(foreground, q))
                else:
                    # Retain continuous IoU while emphasizing matches around the AP50 boundary.
                    soft_hit = ((q - .4)/.2).clamp(0., 1.)
                    score_target = torch.lerp(q, soft_hit, ap50_mix)
                    error = torch.nn.functional.binary_cross_entropy_with_logits(
                        foreground, score_target, reduction="none")
                    losses.append(((score_target - foreground.sigmoid()).square()*error).mean())
            if background.numel():
                losses.append((background.sigmoid().detach().square()*torch.nn.functional.softplus(background)).mean())
        return torch.stack(losses).mean() if losses else logits.sum()*0.

    def within_target_rank_loss(self, logits, offsets, anchors, target, matches, categories=None):
        """Order competing anchors for each GT using detached, decoded box quality."""
        by_category = []
        for category in (range(logits.shape[-1]) if categories is None else categories):
            target_ids = torch.where(target["labels"] == category)[0]
            if target_ids.numel() == 0:
                continue
            with torch.no_grad():
                positive = torch.where(matches >= 0)[0]
                positive = positive[target["labels"][matches[positive]] == category]
                top = logits[:, category].detach().topk(min(len(anchors), 64)).indices
                ids = torch.cat((positive, top)).unique()
                boxes = self.box_coder.decode_single(offsets[ids].detach().float(), anchors[ids].float())
                boxes = box_ops.clip_boxes_to_image(boxes, self.args.image_shape)
                iou, owner = box_ops.box_iou(boxes, target["boxes"].float()).max(1)
                score = logits[ids, category].detach().float()
            by_target = []
            for target_id in target_ids:
                group = torch.where((owner == target_id) & (iou >= .10))[0]
                if group.numel() < 2:
                    continue
                with torch.no_grad():
                    best = group[iou[group].argmax()]
                    losers = group[iou[group] <= iou[best] - .15]
                    if iou[best] < .50 or losers.numel() == 0:
                        continue
                    rival = losers[score[losers].argmax()]
                    margin = (iou[best] - iou[rival]).clamp(max=.50)
                diff = logits[ids[best], category].float() - logits[ids[rival], category].float()
                by_target.append(torch.relu(margin - diff))
            if by_target:
                by_category.append(torch.stack(by_target).mean())
        return torch.stack(by_category).mean() if by_category else logits.reshape(-1)[:0].float().sum()

    def compute_loss(self, targets: List[Dict[str, Tensor]],
                     head_outputs: Dict[str, Tensor], anchors: List[Tensor],
                     matched_idxs: List[Tensor]) -> Dict[str, Tensor]:
        bbox_regression = head_outputs["bbox_regression"]
        cls_logits = head_outputs["cls_logits"]  # Size=(N, A, K)

        rank_logits=cls_logits
        rank_categories=None
        if "car_iou_rank" in head_outputs:
            rank_logits=torch.stack((cls_logits[...,0].detach()+head_outputs["car_iou_rank"],
                                     cls_logits[...,1].detach()),dim=-1)
            rank_categories=(0,)

        num_foreground_reg = 0
        num_foreground_cls = 0
        bbox_loss, cls_loss = [], []

        # Match original targets with default boxes
        for (targets_per_image,  # {'boxes': torch_boxes, 'labels': torch_labels}
             bbox_regression_per_image,  # A 4
             cls_logits_per_image,  # A Classes
             rank_logits_per_image,
             # iou_logits_per_image,  # A 1
             anchors_per_image,  # A, 4(xyxy)(real size)
             matched_idxs_per_image  # N_anchors
             ) in zip(targets, bbox_regression, cls_logits, rank_logits, anchors, matched_idxs):
            # produce the matching between boxes and targets
            foreground_idxs_per_image = torch.where(matched_idxs_per_image >= 0)[
                0]  # N_matched(idx_anchor)
            foreground_matched_idxs_per_image = matched_idxs_per_image[
                foreground_idxs_per_image]  # N_matched idx
            num_foreground_reg += foreground_idxs_per_image.numel()
            rank_weight = self.head.classification_head.task_features[0].within_target_rank
            if rank_weight and foreground_idxs_per_image.numel():
                rank_loss = self.within_target_rank_loss(
                    rank_logits_per_image, bbox_regression_per_image, anchors_per_image,
                    targets_per_image, matched_idxs_per_image, rank_categories)
                cls_loss.append(rank_weight * rank_loss * foreground_idxs_per_image.numel())

            # Compute regression loss
            matched_gt_boxes_per_image = targets_per_image["boxes"][
                foreground_matched_idxs_per_image]  # N_matched (target)
            bbox_regression_per_image = bbox_regression_per_image[foreground_idxs_per_image, :]  # N_matched (model)
            anchors_per_image = anchors_per_image[foreground_idxs_per_image, :]  # N_matched
            decoded_bbox_per_image = self.box_coder.decode_single(bbox_regression_per_image,
                                                                  anchors_per_image)  # N_matched 4(xyxy) (anchor)
            decoded_bbox_per_image = box_ops.clip_boxes_to_image(decoded_bbox_per_image, self.args.image_shape)
            iou = bbox_iou(decoded_bbox_per_image, matched_gt_boxes_per_image, x1y1x2y2=True,
                           CIoU=True)  # iou(prediction and target) N_matched

            bbox_loss.append(
                (1.0 - iou).sum()  # IOU loss
            )

            # Compute classification loss (focal loss)
            foreground_idxs_per_image = matched_idxs_per_image >= 0  # N_matched
            num_foreground_cls += foreground_idxs_per_image.sum()
            gt_classes_target = torch.zeros_like(cls_logits_per_image)  # A, K

            gt_classes_target[
                foreground_idxs_per_image,
                targets_per_image["labels"][foreground_matched_idxs_per_image],
            ] = 1.0

            if self.fusion:
                quality_weight = self.neck.pan_bottom[0].settings.get("quality_weight", 0.)
                if quality_weight:
                    labels = targets_per_image["labels"][foreground_matched_idxs_per_image]
                    quality = self.pan_quality_loss(cls_logits_per_image, foreground_idxs_per_image, labels,
                                                    decoded_bbox_per_image.detach().float(), matched_gt_boxes_per_image.float(),
                                                    self.neck.pan_bottom[0].settings.get("ap50_mix"))
                    cls_loss.append(quality_weight*quality*foreground_idxs_per_image.sum().clamp_min(1))

            cls_loss.append(
                0.05 * torchvision.ops.focal_loss.sigmoid_focal_loss(
                    cls_logits_per_image,
                    gt_classes_target,
                    reduction="none",
                ).mul(cls_logits_per_image.new_tensor(self.class_weights)).sum()
            )

        if "ped_bbox_regression" in head_outputs:
            ped_terms=[]
            for offsets,anchor,gt,match in zip(head_outputs["ped_bbox_regression"],anchors,targets,matched_idxs):
                ids=torch.where(match>=0)[0]
                ids=ids[gt["labels"][match[ids]]==1]
                if len(ids):
                    boxes=self.box_coder.decode_single(offsets[ids].float(),anchor[ids].float())
                    boxes=box_ops.clip_boxes_to_image(boxes,self.args.image_shape)
                    target=gt["boxes"][match[ids]].float()
                    ped_terms.append((1-bbox_iou(boxes,target,x1y1x2y2=True,CIoU=True)).mean())
            if ped_terms:bbox_loss.append(.15*torch.stack(ped_terms).mean()*max(1,num_foreground_reg))
        if "class_quality_shift" in head_outputs:
            from models.class_refinement import quality_loss
            block=self.head.classification_head.task_features[0]
            calibration=quality_loss(head_outputs,anchors,targets,matched_idxs,block.quality_classes,
                                     block.quality_objective,self.box_coder,self.args.image_shape)
            cls_loss.append(.1*calibration*max(1,num_foreground_cls))

        if "head_iou" in head_outputs:
            quality_losses=[]
            for n,(anchor,gt) in enumerate(zip(anchors,targets)):
                # Sample plausible detections from both classes and SSD matches.
                with torch.no_grad():
                    logits=cls_logits[n].detach()
                    hard=logits.topk(min(32,len(anchor)),dim=0).indices.flatten()
                    matched=torch.where(matched_idxs[n]>=0)[0]
                    ids=torch.cat((hard,matched)).unique()
                    decoded=self.box_coder.decode_single(bbox_regression[n,ids].detach().float(),anchor[ids].float())
                    decoded=box_ops.clip_boxes_to_image(decoded,self.args.image_shape)
                    truth=gt["boxes"].float()
                    target=(box_ops.box_iou(decoded,truth).amax(1) if len(truth)
                            else decoded.new_zeros(len(ids)))
                error=torch.nn.functional.binary_cross_entropy_with_logits(
                    head_outputs["head_iou"][n,ids].float(),target,reduction="none")
                groups=[error[group].mean() for group in (target>=.5,target<.5) if group.any()]
                quality_losses.append(torch.stack(groups).mean())
            cls_loss.append(.1*torch.stack(quality_losses).mean()*max(1,num_foreground_cls))
        bbox_loss = torch.stack(bbox_loss)
        cls_loss = torch.stack(cls_loss)

        return {
            "bbox_regression": bbox_loss.sum() / max(1, num_foreground_reg),
            "classification": cls_loss.sum() / max(1, num_foreground_cls),
        }

    def postprocess_detections(
            self, head_outputs: Dict[str, Tensor], image_anchors: List[Tensor]
    ) -> List[Dict[str, Tensor]]:
        bbox_regression = head_outputs["bbox_regression"]
        pred_logits = head_outputs["cls_logits"]
        if "class_quality_shift" in head_outputs:
            pred_logits=pred_logits+head_outputs["class_quality_shift"]
        if "car_iou_rank" in head_outputs:
            pred_logits=torch.stack((pred_logits[...,0]+head_outputs["car_iou_rank"],pred_logits[...,1]),dim=-1)
        if "head_iou" in head_outputs:
            gain=self.head.regression_head.task_features[0].quality_gain
            pred_logits=pred_logits+gain*head_outputs["head_iou"].tanh().unsqueeze(-1)

        detections = []

        for n,(boxes,logits,anchors) in enumerate(zip(bbox_regression,pred_logits,image_anchors)):
            boxes = self.box_coder.decode_single(boxes, anchors)  # N_anchors 4(xyxy)
            boxes = box_ops.clip_boxes_to_image(boxes, self.args.image_shape)

            ped_boxes=boxes
            if "ped_bbox_regression" in head_outputs:
                ped_boxes=self.box_coder.decode_single(head_outputs["ped_bbox_regression"][n],anchors)
                ped_boxes=box_ops.clip_boxes_to_image(ped_boxes,self.args.image_shape)
            image_boxes, image_scores, image_labels = [], [], []
            for label in range(self.args.num_classes):
                logits_per_class = logits[:, label]
                score = torch.sigmoid(logits_per_class).flatten()

                # remove low scoring boxes
                keep_idxs = score > self.args.score_thresh
                score = score[keep_idxs]
                box = (ped_boxes if label==1 else boxes)[keep_idxs]

                # keep only topk scoring predictions
                num_topk = min(self.args.topk_candidates, score.size(0))
                score, idxs = score.topk(num_topk)
                box = box[idxs]

                image_boxes.append(box)
                image_scores.append(score)
                image_labels.append(torch.full_like(score, fill_value=label, dtype=torch.int64))

            image_boxes = torch.cat(image_boxes, dim=0)  # N_anchors(match) 4
            image_scores = torch.cat(image_scores, dim=0)  # N_anchors(match),
            image_labels = torch.cat(image_labels, dim=0)  # # N_anchors(match),

            # non-maximum suppression
            # keep = box_ops.batched_nms(image_boxes, image_scores, image_labels, self.args.nms_thresh)
            keep = soft_nms(image_boxes, image_scores, iou_thresh=self.args.nms_thresh,
                            score_threshold=self.args.score_thresh)
            keep = keep[:self.args.detections_per_img]

            detections.append(
                {
                    "boxes": image_boxes[keep],  # N_keep 4
                    "scores": image_scores[keep],  # N_keep
                    "labels": image_labels[keep],  # N_keep
                }
            )
        return detections

    def process_nz(self, nz_numel):
        nz, numel = nz_numel
        total_nnz, total_nnumel = 0, 0

        for module, nnz in nz.items():
            nnumel = numel[module]
            if nnumel != 0:
                total_nnz += nnz
                total_nnumel += nnumel
        if total_nnumel != 0:
            self.all_nnz += total_nnz
            self.all_nnumel += total_nnumel

    def configure_optimizers(self):
        n_parameters = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print('Number of parameters:', n_parameters)

        g0, g1, g2 = [], [], []  # optimizer parameter groups
        for v in self.backbone.modules():
            if hasattr(v, 'bias') and isinstance(v.bias, nn.Parameter):  # bias
                g2.append(v.bias)
            if isinstance(v, nn.BatchNorm3d):  # weight (no decay)
                g0.append(v.weight)
            elif hasattr(v, 'weight') and isinstance(v.weight, nn.Parameter):  # weight (with decay)
                g1.append(v.weight)
        if self.proposal_head is not None:
            for layer in self.proposal_head.modules():
                if isinstance(layer,nn.Linear):
                    g1.append(layer.weight)
                    g2.append(layer.bias)
        for v in self.head.modules():
            if hasattr(v, 'bias') and isinstance(v.bias, nn.Parameter):  # bias
                g2.append(v.bias)
            if isinstance(v, nn.BatchNorm3d):  # weight (no decay)
                g0.append(v.weight)
            elif hasattr(v, 'weight') and isinstance(v.weight, nn.Parameter):  # weight (with decay)
                g1.append(v.weight)
        if self.fusion:
            for v in self.neck.modules():
                if hasattr(v, 'bias') and isinstance(v.bias, nn.Parameter):  # bias
                    g2.append(v.bias)
                if isinstance(v, nn.BatchNorm3d):  # weight (no decay)
                    g0.append(v.weight)
                elif hasattr(v, 'weight') and isinstance(v.weight, nn.Parameter):  # weight (with decay)
                    g1.append(v.weight)

        tau_weights = [cell.w for cell in self.modules() if isinstance(cell, neuron.ParametricLIFNode)]
        optimizer = torch.optim.AdamW(
            g0,
            lr=self.lr,
            betas=(0.937, 0.999),
        )

        optimizer.add_param_group({'params': g1, 'weight_decay': 0.0005})  # add g1 with weight_decay
        optimizer.add_param_group({'params': g2})  # add g2 (biases)

        optimizer.add_param_group({'params': tau_weights, 'lr': 2 * self.lr, 'weight_decay': 0.})
        del g0, g1, g2

        scheduler = combined_lr_scheduler(optimizer, self.args.epochs, self.args.warmup_epochs, self.args.linear_lr,
                                          self.args.warmup_lrf, self.args.lrf)
        return [optimizer], [scheduler]


def combined_lr_scheduler(optimizer, epochs, warmup_epochs, linear_lr, warmup_lrf, lrf):
    def lr_lambda(current_epoch):
        current_epoch = min(current_epoch, epochs)
        if current_epoch <= warmup_epochs:
            return np.interp(current_epoch, [0, warmup_epochs], [warmup_lrf, 1])
        else:
            if linear_lr:
                return (1 - (current_epoch - warmup_epochs) / (epochs - 1 - warmup_epochs)) * (1.0 - lrf) + lrf
            else:
                return (0.2 if current_epoch >= 24 else 1.) * (((1 - math.cos((current_epoch - warmup_epochs) * math.pi / (epochs - warmup_epochs))) / 2) * (
                        lrf - 1) + 1)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return scheduler
