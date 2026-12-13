import json,math,os,time,random
from pathlib import Path
import torch
from model import Full,rgb
from evaluate import run,TestImages

def save(obj,p):
    p=Path(p);tmp=p.with_suffix('.partial');torch.save(obj,tmp);os.replace(tmp,p)
def loader(ds,batch,training=False):
    return rgb.DataLoader(ds,batch_size=batch,shuffle=training,drop_last=False,num_workers=4,persistent_workers=True,pin_memory=True,collate_fn=rgb.collate,prefetch_factor=2)
def plateau(history):
    if len(history)<13:return False
    recent=history[-13:]
    return max(recent)-min(recent)<=.0005 and max(recent)-min(history)<=.0005

def main():
    torch.manual_seed(1208);random.seed(1208);rgb.np.random.seed(1208)
    torch.set_num_threads(2);rgb.cv2.setNumThreads(0)
    train=loader(rgb.RGB('train2017'),2,True)
    assert len(train.dataset)==118287
    m=Full().cuda()
    if not Path('last.pt').exists() and os.environ.get('COCO_PARENT_CHECKPOINT'):
        previous=torch.load(os.environ['COCO_PARENT_CHECKPOINT'],map_location='cpu')
        missing=m.load_state_dict(previous['model'],strict=False)
        assert set(missing.missing_keys)=={'semantic_class.weight','semantic_class.bias'} and not missing.unexpected_keys
        print("starting from previous best",previous['epoch'],flush=True)
    old=[];new=[]
    for name,p in m.named_parameters():
        if p.requires_grad:(old if name.startswith('core.') else new).append(p)
    opt=torch.optim.AdamW([dict(params=old,base=1e-4),dict(params=new,base=3e-4)],weight_decay=.0005)
    epochs=40;start=0;history=[];count=0
    if Path('last.pt').exists():
        ck=torch.load('last.pt',map_location='cpu')
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        start,history,count=ck['epoch'],ck['train_history'],ck['count'];torch.set_rng_state(ck['rng']);del ck
    epoch=start
    print('train-only until loss plateau',len(train.dataset),'starting epoch',epoch+1,flush=True)
    while not plateau(history):
        m.train();opt.zero_grad(set_to_none=True);seen=0;total=0.;tic=time.monotonic()
        for i,(x,t,_) in enumerate(train):
            target=[{k:v.cuda(non_blocking=True) for k,v in y.items()} for y in t];n=len(x);seen+=n
            # Accumulate as one sample-weighted batch, including the short final group.
            group_start=i//4*8;group_n=min(8,len(train.dataset)-group_start)
            for g in opt.param_groups:g['lr']=g['base']*min(1.,(count+1)/500)*(.1+.9*(1+math.cos(math.pi*min(1.,(epoch+i/len(train))/epochs)))/2)
            loss,parts=m(x,target,min(1.,(count+1)/500))
            if not torch.isfinite(loss):raise FloatingPointError((epoch,i,float(loss)))
            total+=loss.detach().double()*n
            (loss*(n/group_n)).backward();rgb.reset_net(m)
            if i%4==3 or i+1==len(train):
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);count+=1
            if (i+1)%50==0 or i==0:print('epoch',epoch+1,'images',seen,'loss',loss.item(),'images/s',round(seen/(time.monotonic()-tic),2),flush=True)
        assert seen==118287
        mean=float(total/seen);history.append(mean);epoch+=1
        if mean==min(history):
            save(dict(model=m.state_dict(),epoch=epoch,train_loss=mean),'best.pt')
        save(dict(model=m.state_dict(),optimizer=opt.state_dict(),epoch=epoch,train_history=history,count=count,rng=torch.get_rng_state()),'last.pt')
        print('completed epoch',epoch,'mean_train_loss',mean,'converged',plateau(history),flush=True)
    ck=torch.load('best.pt',map_location='cpu');m.load_state_dict(ck['model']);best_epoch=ck['epoch'];del ck
    val=loader(rgb.RGB('val2017'),2)
    assert len(val.dataset)==5000 and train.dataset.cats==val.dataset.cats
    final=run(m,val,train.dataset.cats)
    test=loader(TestImages(),2)
    res=run(m,test,train.dataset.cats,'test2017_predictions.partial.zip')
    os.replace('test2017_predictions.partial.zip','test2017_predictions.zip')
    Path('final.json').write_text(json.dumps(dict(best_epoch=best_epoch,val2017=final,test2017=res),indent=2))
if __name__=='__main__':main()
