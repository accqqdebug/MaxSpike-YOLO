import io,json,os,zipfile
from pathlib import Path
import torch
from torchvision.ops import batched_nms,clip_boxes_to_image
from model import rgb

TEST_ARCHIVE=os.environ.get('COCO_TEST_ZIP', str(rgb.root/'test2017.zip'))
class TestImages(torch.utils.data.Dataset):
    def __init__(self):
        with zipfile.ZipFile(TEST_ARCHIVE) as z:self.names=sorted(n for n in z.namelist() if n.endswith('.jpg'))
        assert len(self.names)==40670
        self.archive=None
    def __len__(self):return len(self.names)
    def __getitem__(self,i):
        if self.archive is None:self.archive=zipfile.ZipFile(TEST_ARCHIVE)
        name=self.names[i];data=rgb.np.frombuffer(self.archive.read(name),dtype=rgb.np.uint8)
        im=rgb.cv2.imdecode(data,rgb.cv2.IMREAD_COLOR);h,w=im.shape[:2]
        nw,nh,left,top=rgb.geometry(w,h)
        x=rgb.np.full((384,512,3),114,dtype=rgb.np.uint8)
        x[top:top+nh,left:left+nw]=rgb.cv2.resize(im,(nw,nh))[:,:,::-1]
        return torch.from_numpy(x).permute(2,0,1),(w,h),int(Path(name).stem)

def decode(pred,anchors,coder,ids,sizes,cats):
    for j,(ident,(w,h)) in enumerate(zip(ids,sizes)):
        s,idx=pred['cls_logits'][j].sigmoid().flatten().topk(2000)
        pick=s>.01;s,idx=s[pick],idx[pick]
        cat=idx%80;ai=idx//80
        boxes=clip_boxes_to_image(coder.decode_single(pred['bbox_regression'][j][ai],anchors[j][ai]),(384,512))
        nw,nh,left,top=rgb.geometry(w,h)
        # Remove boxes entirely in the letterbox padding before the 100-detection cap.
        boxes[:,0::2]=((boxes[:,0::2]-left)*w/nw).clamp(0,w)
        boxes[:,1::2]=((boxes[:,1::2]-top)*h/nh).clamp(0,h)
        valid=(boxes[:,2:]>boxes[:,:2]).all(1)
        boxes,s,cat=boxes[valid],s[valid],cat[valid]
        keep=batched_nms(boxes,s,cat,.5)[:100]
        for b,sc,c in zip(boxes[keep].tolist(),s[keep].tolist(),cat[keep].tolist()):
            yield dict(image_id=ident,category_id=cats[c],bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]],score=sc)

@torch.no_grad()
def run(model,loader,cats,archive=None):
    from contextlib import ExitStack
    model.eval();seen=set();records=[];first=True
    with ExitStack() as stack:
        if archive:
            z=stack.enter_context(zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3))
            f=stack.enter_context(z.open('detections_test2017_results.json','w',force_zip64=True));f.write(b'[')
        for x,meta,ids in loader:
            assert not seen.intersection(ids);seen.update(ids)
            sizes=meta if archive else [(loader.dataset.gt.imgs[i]['width'],loader.dataset.gt.imgs[i]['height']) for i in ids]
            try:
                fm,p=model(x);anchors=model.core.anchor_generator(fm,model.core.args.image_shape)
                batch=list(decode(p,anchors,model.core.box_coder,ids,sizes,cats))
            finally:rgb.reset_net(model)
            if archive:
                if batch:
                    if not first:f.write(b',')
                    f.write(json.dumps(batch,allow_nan=False,separators=(',',':'))[1:-1].encode());first=False
            else:records.extend(batch)
        if archive:f.write(b']')
    assert len(seen)==len(loader.dataset)
    if archive:return dict(images=len(seen))
    if not records:return dict(AP=0.,AP50=0.,AP75=0.,images=len(seen))
    ev=rgb.COCOeval(loader.dataset.gt,loader.dataset.gt.loadRes(records),'bbox')
    ev.evaluate();ev.accumulate();ev.summarize()
    return dict(AP=float(ev.stats[0]),AP50=float(ev.stats[1]),AP75=float(ev.stats[2]),images=len(seen))

if __name__ == '__main__':
    import argparse
    from model import Full
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint')
    parser.add_argument('--split', choices=['val2017', 'test2017'], default='val2017')
    args = parser.parse_args()
    model = Full().cuda()
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu')['model'], strict=True)
    val = rgb.RGB('val2017')
    export = args.split == 'test2017'
    dataset = TestImages() if export else val
    loader = rgb.DataLoader(dataset, batch_size=2, num_workers=4, collate_fn=rgb.collate)
    print(run(model, loader, val.cats, 'test2017_predictions.zip' if export else None))
