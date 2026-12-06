from pathlib import Path
import os,sys,json,hashlib,random,time,copy,collections,importlib.util
E=Path(r'D:\model_train\review199_client\appearance217\neural222');E.mkdir(exist_ok=True);F=E.parent/'neural218/bank';os.environ.update(PYTHONDONTWRITEBYTECODE='1',YOLO_CONFIG_DIR=str(E/'config'),MPLCONFIGDIR=str(E/'mpl'),YOLO_AUTOINSTALL='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2',DNNL_PRIMITIVE_CACHE_CAPACITY='8');sys.path[:0]=[str(F/'vendor'),str(F)]
import torch,numpy as np,cv2
from PIL import Image
import train_full as core
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.ops import non_max_suppression
torch.set_num_threads(4);torch.manual_seed(222);cv2.setNumThreads(1);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();manifest=json.loads((F/'manifest.json').read_text('utf8'));excluded=set(manifest['original_heldout_sns'])|{'GPPD-RO-26B2-027','GPPD-RO-26B3-043'};rows=manifest['rows'];train=[i for i,q in enumerate(rows) if q['board'].rsplit('-',1)[0] not in excluded];validation=[i for i,q in enumerate(rows) if q['board'].rsplit('-',1)[0] in excluded];assert train and validation
protocol=dict(seed=218,review_revision=321,initial_checkpoint_sha256=sha(F/'initial_weights.pt'),bank_manifest_sha256=sha(F/'manifest.json'),epochs=3,batch=4,learning_rate=.00005,optimizer='SGD momentum.9 wd.0005',train_rows=train,validation_rows=validation,all_373_effective_positive_scopes_in_bank=True,original_physical_heldouts_preserved=True,trainable='full detector parameters; BN statistics frozen; warm start completed neural220; randomized spatial translation and2xzoom for native small-defect localization; padded/unknown pixels ignored',unknown_background_ignored=True,normal_saturated_pixels_ignored_for_loss=True,source_photos_and_human_review_unchanged=True,confidence=.25,nms_iou=.5,validation_scope='fixed original-photo windows; not wholeboard metrics; historical source may share development data');protocol['warm_start_checkpoint_sha256']=sha(E.parent/'neural220/full_model.pt');(E/'training_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),'utf8');psha=sha(E/'training_protocol.json')
model=core.init_model({'seed':218});initial=torch.load(F/'initial_weights.pt',map_location='cpu',weights_only=True)['model'];model.load_state_dict(initial,strict=True);model.load_state_dict(torch.load(E.parent/'neural220/full_model.pt',map_location='cpu',weights_only=True)['state_dict'],strict=True);initial={k:v.clone() for k,v in model.state_dict().items()};headprefix='model.'+str(len(model.model)-1)+'.';keys=list(model.state_dict());params=list(model.parameters())
for v in params:v.requires_grad_(True)
opt=torch.optim.SGD(params,lr=protocol['learning_rate'],momentum=.9,weight_decay=.0005);history=[];checkpoint=E/'head_checkpoint.pt';start_epoch=0;cursor=0
if checkpoint.exists():
 ck=torch.load(checkpoint,map_location='cpu',weights_only=True);assert ck['protocol_sha256']==psha;model.load_state_dict(ck['state_dict'],strict=False);opt.load_state_dict(ck['optimizer']);history=ck['history'];start_epoch=ck['epoch'];cursor=ck['cursor'];print('RESUME_FULL_FEATURE_FT',start_epoch,cursor,flush=True)
def batch(ids):
 part=[]
 for i in ids:
  q=dict(rows[i]);rgb=np.asarray(Image.open(F/q['file']).convert('RGB'));boxes=q['labels'];zoom=bool(torch.rand(())<.65)
  anchor=boxes[int(torch.randint(len(boxes),(1,)))] if boxes else None
  if anchor and max(anchor[2:])>232:zoom=False
  if zoom:
   def origin(c,w):
    lo=max(0,int(np.ceil(c+w/2+4-256)));hi=min(256,int(np.floor(c-w/2-4)))
    return int(torch.randint(lo,hi+1,(1,))) if hi>=lo else max(0,min(256,int(c-128)))
   u=origin(anchor[0],anchor[2]) if anchor else int(torch.randint(257,(1,)));v=origin(anchor[1],anchor[3]) if anchor else int(torch.randint(257,(1,)))
   q['rgb']=np.asarray(Image.fromarray(rgb).crop((u,v,u+256,v+256)).resize((512,512),Image.Resampling.BILINEAR));scale=2.;dx=-u*2.;dy=-v*2.;valid=[0,0,512,512]
  else:
   dx=int(torch.randint(-128,129,(1,)));dy=int(torch.randint(-128,129,(1,)));scale=1.;q['rgb']=np.full_like(rgb,114)
   x0=max(0,dx);y0=max(0,dy);x1=min(512,512+dx);y1=min(512,512+dy);q['rgb'][y0:y1,x0:x1]=rgb[y0-dy:y1-dy,x0-dx:x1-dx];valid=[x0,y0,x1,y1]
  pairs=[]
  for uid,(cx,cy,w,h) in zip(q['positive_ids'],boxes):
   cx,cy,w,h=cx*scale+dx,cy*scale+dy,w*scale,h*scale
   if valid[0]<=cx-w/2 and valid[1]<=cy-h/2 and cx+w/2<=valid[2] and cy+h/2<=valid[3]:pairs.append((uid,[cx,cy,w,h]))
  q['positive_ids']=[u for u,b in pairs];q['labels']=[b for u,b in pairs];nb=[]
  for x,y,r,b in q['normal_boxes']:
   z=[max(valid[0],x*scale+dx),max(valid[1],y*scale+dy),min(valid[2],r*scale+dx),min(valid[3],b*scale+dy)]
   if z[2]>z[0] and z[3]>z[1]:nb.append(z)
  q['normal_boxes']=nb;q['valid_rect']=valid;part.append(q)
 return part,core.batch_for(part)

def save(epoch,cursor):
 st=model.state_dict();value=dict(protocol_sha256=psha,epoch=epoch,cursor=cursor,state_dict={k:st[k] for k in keys},optimizer=opt.state_dict(),history=history);tmp=checkpoint.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(checkpoint)
start=time.time();model.train()
for module in model.modules():
 if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()
for epoch in range(start_epoch,protocol['epochs']):
 order=list(train);random.Random(218+epoch).shuffle(order)
 for j in range(cursor,len(order),protocol['batch']):
  part,b= batch(order[j:j+protocol['batch']]);opt.zero_grad();pred=model(b['img']);crit=v8DetectionLoss(model);anchors,strides=make_anchors(pred,model.stride,.5);xy=anchors*strides;allowed=torch.zeros(len(part),len(xy),1,dtype=torch.bool);pix=xy.long().clamp(0,511).numpy()
  for i,q in enumerate(part):
   normal=torch.zeros(len(xy),dtype=torch.bool)
   for x,y,r,z in q['normal_boxes']:normal|=(xy[:,0]>=x)&(xy[:,0]<r)&(xy[:,1]>=y)&(xy[:,1]<z)
   if q['normal']:normal[:]=True
   values=q['rgb'][pix[:,1],pix[:,0]].max(1);normal&=torch.from_numpy((values<250)&(values>8));allowed[i,:,0]=normal
   for cx,cy,w,h in q['labels']:allowed[i,:,0]|=(xy[:,0]>=cx-w/2)&(xy[:,0]<cx+w/2)&(xy[:,1]>=cy-h/2)&(xy[:,1]<cy+h/2)
  
  for i,q in enumerate(part):
   x0,y0,x1,y1=q['valid_rect'];allowed[i,:,0]&=(xy[:,0]>=x0)&(xy[:,0]<x1)&(xy[:,1]>=y0)&(xy[:,1]<y1)
  class Masked(torch.nn.Module):
   def forward(self,predicted,target):return torch.nn.functional.binary_cross_entropy_with_logits(predicted,target,reduction='none')*allowed
  crit.bce=Masked();loss,components=crit(pred,b);assert torch.isfinite(loss);loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(params,10));opt.step();history.append(dict(epoch=epoch,offset=j,loss=float(loss.detach()),components=components.tolist(),gradient_norm_before_clip=grad))
  if (j//protocol['batch'])%16==0 or j+protocol['batch']>=len(order):
   save(epoch,j+protocol['batch']);progress=dict(phase='full_feature_finetune',epoch=epoch+1,epochs=protocol['epochs'],offset=j,train_rows=len(train),updates=len(history),last_loss=history[-1]['loss'],elapsed_seconds=time.time()-start);(E/'progress.json').write_text(json.dumps(progress),'utf8');print('FULL_FEATURE_FT_TRAIN',json.dumps(progress),flush=True)
 cursor=0;save(epoch+1,0)
st=model.state_dict();assert all(torch.equal(v,initial[k]) for k,v in st.items() if 'running_' in k or 'num_batches_tracked' in k),'BN statistics changed';artifact=dict(state_dict={k:st[k] for k in keys},protocol_sha256=psha,initial_weight_sha256=sha(F/'initial_weights.pt'));torch.save(artifact,E/'full_model.pt');summary=dict(updates=len(history),model_sha256=sha(E/'full_model.pt'),trainable_parameters=sum(v.numel() for v in params),BN_buffers_frozen_verified=True,updated_backbone_tensors=sum(not torch.equal(v,initial[k]) for k,v in st.items() if not k.startswith(headprefix)),protocol_sha256=psha,train_physical_boards=sorted({rows[i]['board'].rsplit('-',1)[0] for i in train}),validation_physical_boards=sorted({rows[i]['board'].rsplit('-',1)[0] for i in validation}),training_positive_ids=sorted({a for i in train for a in rows[i]['positive_ids']}),validation_positive_ids=sorted({a for i in validation for a in rows[i]['positive_ids']}),history=history,elapsed_seconds=time.time()-start);assert not set(summary['train_physical_boards'])&set(summary['validation_physical_boards']);(E/'training_result.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),'utf8');(E/'progress.json').write_text(json.dumps(dict(phase='full_feature_finetune_training_complete',updates=len(history),elapsed_seconds=time.time()-start)),'utf8');print('FULL_FEATURE_FT_TRAINING_COMPLETE',len(history),sha(E/'full_model.pt'),time.time()-start,flush=True)
