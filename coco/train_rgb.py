from pathlib import Path
from types import SimpleNamespace
import json,os,cv2,numpy as np,torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision.ops import distance_box_iou,batched_nms,clip_boxes_to_image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from spikingjelly.activation_based.functional import reset_net
from object_detection_module import DetectionLitModule
from native_branch_fcbr import native_branch_fcbr

root=Path(os.environ.get('COCO_ROOT', 'data/coco2017'))

def geometry(w,h):
    ratio=min(512/w,384/h)
    nw,nh=max(1,round(w*ratio)),max(1,round(h*ratio))
    return nw,nh,(512-nw)//2,(384-nh)//2

class RGB(Dataset):
    def __init__(self,split):
        self.split=split
        self.gt=COCO(str(root/'annotations'/('instances_'+split+'.json')))
        self.ids=sorted(self.gt.imgs)
        self.cats=sorted(self.gt.cats)
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        ident=self.ids[i]
        im=self.gt.imgs[ident]
        a=cv2.imread(str(root/self.split/im['file_name']))
        h,w=a.shape[:2]
        nw,nh,left,top=geometry(w,h)
        rgb=np.full((384,512,3),114,dtype=np.uint8)
        rgb[top:top+nh,left:left+nw]=cv2.resize(a,(nw,nh))[:,:,::-1]
        boxes=[]; labels=[]
        for ann in self.gt.imgToAnns[ident]:
            if ann['iscrowd']:continue
            x,y,b,hb=ann['bbox']
            x1,y1=max(x,0),max(y,0)
            x2,y2=min(x+b,w),min(y+hb,h)
            if x2>x1 and y2>y1:
                boxes.append([x1*nw/w+left,y1*nh/h+top,x2*nw/w+left,y2*nh/h+top])
                labels.append(self.cats.index(ann['category_id']))
        if self.split=='train2017' and torch.rand(()).item()<.5:
            rgb=rgb[:,::-1].copy()
            boxes=[[512-x2,y1,512-x1,y2] for x1,y1,x2,y2 in boxes]
        return torch.from_numpy(rgb).permute(2,0,1),dict(boxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),labels=torch.tensor(labels,dtype=torch.long)),ident
def collate(batch):
    x,y,i=zip(*batch)
    return torch.stack(x),y,i

def encode(rgb):
    x=rgb.cuda().float()/255
    y=x[:,0:1]*.299+x[:,1:2]*.587+x[:,2:3]*.114
    x=torch.cat((x,y),1)
    return torch.stack((F.avg_pool2d(x,5,1,2,count_include_pad=False),F.avg_pool2d(x,3,1,1,count_include_pad=False),x),1)

class TaskResidual(nn.Sequential):
    def forward(self,x):
        return x + super().forward(x)

def build(full):
    args=SimpleNamespace(model='mdsresnet-34',fusion=True,decode='spiking',bn=True,channels=128,extras=[512,256],T=3,attention=False,pretrained_backbone=None,num_classes=80,b=8,lr=.0003,image_shape=(384,512),aspect_ratios=[[2],[2,3],[2,3],[2,3],[2]],min_ratio=.05,max_ratio=.8,box_coder_weights=(10.,10.,5.,5.),iou_threshold=.5,full=full)
    m=DetectionLitModule(args)
    # Preserve the COCO warm-start anchor order; specialize only three square templates.
    pairs=m.anchor_generator._wh_pairs
    pairs[0][0].fill_(.028)
    pairs[0][1].fill_(.074)
    pairs[1][0].fill_(.15)
    for seq in m.head.classification_head.module_list:
        conv=seq[-1]
        conv.bias=nn.Parameter(torch.full((conv.out_channels,),float(np.log(.01/.99))))
    if full:
        for branch in [m.head.classification_head,m.head.regression_head]:
            for seq in branch.module_list:
                block=TaskResidual(nn.Conv2d(128,128,3,padding=1,groups=128,bias=False),nn.BatchNorm2d(128),nn.SiLU())
                nn.init.constant_(block[1].weight,.05)
                seq.insert(0,block)
    return m.cuda()

def set_refinements(model,flags):
    for decode in model.neck.out_module[:2]:
        decode[1].fine_readout='fine_readout' in flags
    model.neck.detail.balanced_edges='balanced_edges' in flags
    model.neck.detail.object_context='object_context' in flags

def foreground(targets,seq):
    height,width=seq.shape[-2:]
    y=torch.arange(height,device=seq.device)[:,None]+.5
    x=torch.arange(width,device=seq.device)[None,:]+.5
    masks=[]
    for target in targets:
        mask=torch.zeros((height,width),device=seq.device,dtype=torch.bool)
        for x1,y1,x2,y2 in target['boxes']:
            mask |= (x>=x1)&(x<x2)&(y>=y1)&(y<y2)
        masks.append(mask)
    return torch.stack(masks)[:,None].float()

def batch_loss(m,seq,targets):
    if m.args.full:
        luma=seq[:,-1,3:4]
        edge=(luma-F.avg_pool2d(luma,5,1,2,count_include_pad=False)).abs()
        m.neck.detail.image_edge=edge
        context=getattr(m.neck.detail,'object_context',False)
        if context:
            roi=foreground(targets,seq)
            m.neck.detail.foreground=F.adaptive_avg_pool2d(roi,(20,25))
    features,outputs=m(seq)
    anchors=m.anchor_generator(features,m.args.image_shape)
    match=[m.proposal_matcher(distance_box_iou(y['boxes'],a)) if len(y['boxes']) else torch.full((len(a),),-1,device=a.device,dtype=torch.long) for y,a in zip(targets,anchors)]
    loss=sum(m.compute_loss(targets,outputs,anchors,match).values())
    if m.args.full:
        # Use the actual task-specific activations before the padded output projections.
        spectra=m.task_features
        if context:
            weights=[1+F.adaptive_avg_pool2d(roi,f.shape[-2:]) for f in features]
            features=[f*w for f,w in zip(features,weights)]
            spectra={key:val*weights[int(key.split('_')[-1])] for key,val in spectra.items()}
        fcbr,_=native_branch_fcbr(SimpleNamespace(reference=features,features=spectra))
        loss=loss+min(1.,(m.step_number+1)/1000)*(.005*fcbr+.02*m.neck.detail.kcl)
        m.step_number+=1
        m.task_features.clear()
        m.neck.detail.kcl=None
    return loss

@torch.no_grad()
def validate(m,loader):
    m.eval(); records=[]; ds=loader.dataset
    for rgb,_,ids in loader:
        fm,p=m(encode(rgb))
        anchors=m.anchor_generator(fm,m.args.image_shape)
        for j,ident in enumerate(ids):
            scores,idx=p['cls_logits'][j].sigmoid().flatten().topk(2000)
            idx=idx[scores>.01]; scores=scores[scores>.01]
            if not len(idx):continue
            ai=idx//80; labels=idx%80
            boxes=clip_boxes_to_image(m.box_coder.decode_single(p['bbox_regression'][j][ai],anchors[j][ai]),(384,512))
            keep=batched_nms(boxes,scores,labels,.5)[:100]
            im=ds.gt.imgs[ident]
            for box,score,label in zip(boxes[keep].tolist(),scores[keep].tolist(),labels[keep].tolist()):
                nw,nh,left,top=geometry(im['width'],im['height'])
                x,y,x2,y2=box
                x,x2=np.clip([(x-left)/nw,(x2-left)/nw],0,1)*im['width']
                y,y2=np.clip([(y-top)/nh,(y2-top)/nh],0,1)*im['height']
                if x2<=x or y2<=y:continue
                records.append(dict(image_id=ident,category_id=ds.cats[label],bbox=[x,y,x2-x,y2-y],score=score))
        reset_net(m)
    if not records:return [0.,0.,0.]
    ev=COCOeval(ds.gt,ds.gt.loadRes(records),'bbox');ev.evaluate();ev.accumulate();ev.summarize()
    return ev.stats[:3].tolist()

def capture(store,key):
    def hook(module,inputs,output):
        if module.training:store[key]=output
    return hook

