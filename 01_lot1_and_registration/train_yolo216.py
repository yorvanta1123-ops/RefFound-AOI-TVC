from pathlib import Path
import sys,os,json,gzip,hashlib,random,time,copy,collections,math
R=Path(r'C:\Users\Administrator\traditional_pcba');F=R/'yolo_nwd_wholeboard_20261026';E=R/'yolo216';sys.path[:0]=[str(R/'yolo_runtime'),str(R),str(F),str(R/'confirmed_seed_supervision_20261029/research_fusion_deployment_20261101')];os.environ.update(PYTHONDONTWRITEBYTECODE='1',YOLO_CONFIG_DIR=str(F/'config'),MPLCONFIGDIR=str(F/'mpl_config'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');import torch,numpy as np,cv2
torch.backends.mkldnn.enabled=False
import train_full as core
from PIL import Image
import gc
from review181_reuse_contract_20261102 import MODIFIED_FILE as gate
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors
rd=lambda p:json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_text('utf8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();before=rd(E/'before.json');assert sha(Path(before['labels']))==before['labels_sha256'];labels=rd(E/'labels.gz');snapshot=rd(E/'effective_training_truth.json');truth=snapshot['defect_locations']+snapshot['normal_ROIs'];assert len(snapshot['defect_locations'])==373 and len(snapshot['normal_ROIs'])==663;p=core.read(F/'wholeboard_protocol.json');faces={r['board']:r for r in p['faces']};normal_faces={r['board'] for r in labels.get('face_reviews',[]) if r['status']=='normal'};controls={'GPPD-RO-26B2-027','GPPD-RO-26B3-043'};by=collections.defaultdict(list)
for q in truth:by[q['board']].append(q)
torch.set_num_threads(2);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(216);rows=[];metadata=[];start=time.time()
for board,tt in sorted(by.items()):
 if board.rsplit('-',1)[0] in controls or board not in faces or faces[board].get('quality_hold'):continue
 face=faces[board];windows={}
 for q in tt:
  x,y,r,b=q['box'];scale=1 if max(r-x,b-y)<=480 else 2 if max(r-x,b-y)<=960 else 4 if max(r-x,b-y)<=1920 else 8;side=512*scale;u=max(0,min(round((x+r)/2-side/2),face['width']-side));v=max(0,min(round((y+b)/2-side/2),face['height']-side));windows[(u,v,scale)]=True
 for u,v,scale in windows:
  side=512*scale;assert side<=min(face['width'],face['height']);positives=[];normals=[];ids=[]
  for q in tt:
   x,y,r,b=q['box']
   if q['truth']=='defect' and u<=x<r<=u+side and v<=y<b<=v+side:
    positives.append([(x+r)/2/scale-u/scale,(y+b)/2/scale-v/scale,(r-x)/scale,(b-y)/scale]);ids.append(q['id'])
   if q['truth']=='normal' and min(r,u+side)>max(x,u) and min(b,v+side)>max(y,v):normals.append([(max(x,u)-u)/scale,(max(y,v)-v)/scale,(min(r,u+side)-u)/scale,(min(b,v+side)-v)/scale])
  if not positives and not normals and board not in normal_faces:continue
  row={'board':board,'window':[u,v,u+side,v+side],'scale':scale,'labels':positives,'normal_boxes':normals,'normal':board in normal_faces,'positive_ids':ids};rows.append(row);metadata.append({k:v for k,v in row.items() if k!='rgb'})
 print('PREPARED',board,'total_rows',len(rows),flush=True)
assert len(rows)>500
protocol={'review_revision':labels['revision'],'labels_sha256':before['labels_sha256'],'initial_failed_weight_sha256':before['failed_weights_sha256'],'epochs':2,'batch':4,'learning_rate':.001,'seed':216,'only_classifier_head_trainable':True,'BN_buffers_frozen':True,'same_rows_and_order_both_arms':True,'image_loading':'stream one board face at a time; no all-crop raster cache','normal_control_boards_excluded_from_training':sorted(controls),'unknown_background_ignored':True,'normal_regions_saturation_mask_retained':True,'native_photos_not_modified':True,'development_not_independent_test':True,'rows':metadata,'positive_ids_used':sorted({i for q in rows for i in q['positive_ids']}),'normal_roi_count':sum(r['truth']=='normal' for r in truth),'canonical_truth_sha256':sha(E/'effective_training_truth.json'),'explicitly_rejected_extent_fallbacks_not_used':True};(E/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),'utf8');print('DATASET',len(rows),'positive_ids',len(protocol['positive_ids_used']), 'sec',time.time()-start,flush=True)
failed=torch.load(Path(before['failed_weights']),map_location='cpu',weights_only=True)['model'];models={};opts={};adapters={};hist={};rootstats={}
for tag in ['BASELINE','MODIFIED']:
 m=core.init_model(p);m.load_state_dict(failed,strict=True);m.train()
 for par in m.parameters():par.requires_grad_(False)
 for mod in m.model[-1].cv3:
  for par in mod.parameters():par.requires_grad_(True)
 for mod in m.modules():
  if isinstance(mod,torch.nn.modules.batchnorm._BatchNorm):mod.eval()
 models[tag]=m;opts[tag]=torch.optim.SGD([v for v in m.parameters() if v.requires_grad],lr=protocol['learning_rate'],momentum=.9,weight_decay=.0005);adapters[tag]=core.module(E/(tag+'.py' if tag=='BASELINE' else 'MODIFIED_FILE.py'));hist[tag]=[];rootstats[tag]=collections.Counter()
checkpoint=E/'paired_checkpoint.pt';resume_epoch=0;resume_batch=0
saved_candidates=[]
for cp in [checkpoint,checkpoint.with_suffix('.tmp')]:
 if cp.exists():
  try:
   candidate=torch.load(cp,map_location='cpu',weights_only=True)
   if candidate['protocol_sha256']==sha(E/'protocol.json'):saved_candidates.append(candidate)
  except (EOFError,RuntimeError):pass
if saved_candidates:
 saved=max(saved_candidates,key=lambda c:(c['epoch'],c['next_batch']));assert saved['protocol_sha256']==sha(E/'protocol.json')
 for tag in models:
  models[tag].load_state_dict(saved['classifiers'][tag],strict=False);opts[tag].load_state_dict(saved['optimizers'][tag]);hist[tag]=saved['history'][tag];rootstats[tag]=collections.Counter(saved['diagnostics'][tag])
 resume_epoch=saved['epoch'];resume_batch=saved['next_batch'];print('RESUMED',resume_epoch,resume_batch,flush=True)
def checkpoint_pair(epoch,next_batch):
 saved={'protocol_sha256':sha(E/'protocol.json'),'epoch':epoch,'next_batch':next_batch,'classifiers':{tag:{k:v for k,v in m.state_dict().items() if k.startswith('model.23.cv3.')} for tag,m in models.items()},'optimizers':{tag:opt.state_dict() for tag,opt in opts.items()},'history':hist,'diagnostics':{tag:dict(v) for tag,v in rootstats.items()}}
 temp=checkpoint.with_suffix('.tmp');torch.save(saved,temp)
 for attempt in range(6):
  try:temp.replace(checkpoint);break
  except PermissionError as error:
   if getattr(error,'winerror',None)!=5 or attempt==5:raise
   time.sleep(.25*(attempt+1))
shared_features=[]
def capture_features(module,args):shared_features[:]=list(args[0])
models['BASELINE'].model[-1].register_forward_pre_hook(capture_features)
shared_verified=False
for ep in range(resume_epoch,protocol['epochs']):
 order=list(range(len(rows)));random.Random(216+ep).shuffle(order)
 groups=collections.defaultdict(list)
 for i in order:groups[rows[i]['board']].append(i)
 ordered=[]
 for board,ids in groups.items():
  for pos in range(0,len(ids),protocol['batch']):ordered.append((board,ids[pos:pos+protocol['batch']]))
 current_board=None;image=None
 for batch_number,(board,ids) in enumerate(ordered):
  if ep==resume_epoch and batch_number<resume_batch:continue
  j=batch_number*protocol['batch']
  if board!=current_board:
   if image is not None:image.close();del image;gc.collect()
   face=faces[board];assert sha(Path(face['path']))==face['sha256'];image=Image.open(face['path']);assert image.mode=='RGB' and image.size==(face['width'],face['height']);image.load();current_board=board
  part=[]
  for i in ids:
   q=dict(rows[i]);u,v,r,b=q['window'];crop=np.array(image.crop((u,v,r,b)));q['rgb']=cv2.resize(crop,(512,512),interpolation=cv2.INTER_AREA) if q['scale']>1 else crop;part.append(q)
  batch=core.batch_for(part)
  baseline_predictions=models['BASELINE'](batch['img'])
  for tag in ['BASELINE','MODIFIED']:
   m=models[tag];opt=opts[tag];opt.zero_grad()
   if tag=='BASELINE':predictions=baseline_predictions
   else:
    predictions=[torch.cat([base[:,:64].detach(),m.model[-1].cv3[i](feature.detach())],1) for i,(base,feature) in enumerate(zip(baseline_predictions,shared_features))]
    if not shared_verified:
     with torch.no_grad():reference=m(batch['img'])
     assert all(torch.allclose(a,b,rtol=1e-5,atol=1e-5) for a,b in zip(predictions,reference));shared_verified=True;print('SHARED_FROZEN_BACKBONE_TRAINING_FORWARD_EXACT',flush=True);del reference
   crit=v8DetectionLoss(m);crit.bbox_loss=adapters[tag].BoxLossAdapter(crit.bbox_loss);anchors,strides=make_anchors(predictions,m.stride,.5);crit.bbox_loss.native_strides=strides;xy=anchors*strides;allowed=torch.zeros(len(part),len(xy),1,dtype=torch.bool);pixelcoords=xy.long().clamp(0,511).numpy()
   for i,q in enumerate(part):
    norm=torch.zeros(len(xy),dtype=torch.bool)
    for x,y,r,b in q['normal_boxes']:norm|=(xy[:,0]>=x)&(xy[:,0]<r)&(xy[:,1]>=y)&(xy[:,1]<b)
    if q['normal']:norm[:]=True
    value=q['rgb'][pixelcoords[:,1],pixelcoords[:,0]].max(1);norm&=torch.from_numpy((value<250)&(value>8));allowed[i,:,0]=norm
    for cx,cy,w,h in q['labels']:allowed[i,:,0]|=(xy[:,0]>=cx-w/2)&(xy[:,0]<cx+w/2)&(xy[:,1]>=cy-h/2)&(xy[:,1]<cy+h/2)
   class Masked(torch.nn.Module):
    def forward(self,pred,target):
     active=(target>0)&allowed;stats=rootstats[tag];stats['active_foreground_anchors']+=int(active.sum());stats['soft_target_below_current_confidence']+=int((active&(target<pred.detach().sigmoid())).sum());stats['soft_target_below_fixed_admission']+=int((active&(target<.25)).sum())
     if hasattr(adapters[tag],'quality_decoupled_targets'):target=adapters[tag].quality_decoupled_targets(target)
     return torch.nn.functional.binary_cross_entropy_with_logits(pred,target,reduction='none')*allowed
   crit.bce=Masked();loss,components=crit(predictions,batch);assert torch.isfinite(loss);loss.backward();grad=float(torch.nn.utils.clip_grad_norm_([v for v in m.parameters() if v.requires_grad],10));opt.step();hist[tag].append({'epoch':ep,'offset':j,'loss':float(loss.detach()),'components':components.tolist(),'gradient_norm_before_clip':grad})
  del predictions,baseline_predictions,loss,components,crit,batch,part;shared_features.clear();gc.collect()
  if batch_number%16==0 or batch_number==len(ordered)-1:checkpoint_pair(ep,batch_number+1)
  if j%64==0:
   progress={'phase':'training','epoch':ep+1,'epochs':protocol['epochs'],'offset':j,'rows':len(rows),'steps_per_arm':len(hist['MODIFIED']),'elapsed_seconds':time.time()-start};(E/'progress.json').write_text(json.dumps(progress),'utf8');progress['total_batches_this_epoch']=len(ordered);print('TRAIN',json.dumps(progress),flush=True)
 checkpoint_pair(ep+1,0)
for tag,m in models.items():
 st=m.state_dict();keys=[k for k in st if k.startswith('model.23.cv3.')];assert all(torch.equal(v,failed[k]) for k,v in st.items() if k not in keys),'Unexpected change to backbone/regression/BN';artifact={'classifier':{k:st[k].cpu() for k in keys},'failed_weight_sha256':before['failed_weights_sha256'],'source_sha256':sha(E/('BASELINE.py' if tag=='BASELINE' else 'MODIFIED_FILE.py')),'protocol_sha256':sha(E/'protocol.json')};torch.save(artifact,E/(tag+'_classifier.pt'));result={'steps':len(hist[tag]),'classifier_sha256':sha(E/(tag+'_classifier.pt')),'classifier_bytes':(E/(tag+'_classifier.pt')).stat().st_size,'all_nonclassifier_parameters_and_buffers_unchanged':True,'history':hist[tag],'classification_target_diagnostics':dict(rootstats[tag])};(E/(tag+'_training.json')).write_text(json.dumps(result,indent=2),'utf8');print('TRAINED',tag,{k:v for k,v in result.items() if k!='history'},flush=True)
assert sha(Path(before['labels']))==before['labels_sha256'];(E/'progress.json').write_text(json.dumps({'phase':'paired_classifier_training_complete','rows':len(rows),'epochs':protocol['epochs'],'elapsed_seconds':time.time()-start}),'utf8')
