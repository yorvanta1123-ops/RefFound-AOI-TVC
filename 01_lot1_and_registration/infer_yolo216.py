from pathlib import Path
import sys,os,json,gzip,hashlib,time,copy,collections,math
R=Path(r'C:\Users\Administrator\traditional_pcba');F=R/'yolo_nwd_wholeboard_20261026';E=R/'yolo216';sys.path[:0]=[str(R/'yolo_runtime'),str(R),str(F)];os.environ.update(DNNL_PRIMITIVE_CACHE_CAPACITY='4',PYTHONDONTWRITEBYTECODE='1',YOLO_CONFIG_DIR=str(F/'config'),MPLCONFIGDIR=str(F/'mpl_config'));import torch,numpy as np,cv2,torchvision
from PIL import Image
from ultralytics.utils.ops import non_max_suppression
import train_full as core
rd=lambda p:json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_text('utf8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();torch.set_num_threads(2);cv2.setNumThreads(1);before=rd(E/'before.json');p=rd(F/'wholeboard_protocol.json');assert sha(Path(before['labels']))==before['labels_sha256'];trainprotocol=rd(E/'protocol.json');initial=torch.load(Path(before['failed_weights']),map_location='cpu',weights_only=True)['model'];m=core.init_model(p);m.load_state_dict(initial,strict=True);artifacts={tag:torch.load(E/(tag+'_classifier.pt'),map_location='cpu',weights_only=True) for tag in ['BASELINE','MODIFIED']}
for tag,a in artifacts.items():assert a['failed_weight_sha256']==before['failed_weights_sha256'] and a['protocol_sha256']==sha(E/'protocol.json')
m.load_state_dict(artifacts['BASELINE']['classifier'],strict=False);m.eval();classifier=copy.deepcopy(m.model[-1].cv3);classifier.load_state_dict({k.removeprefix('model.23.cv3.'):v for k,v in artifacts['MODIFIED']['classifier'].items()},strict=True);classifier.eval();features=[]
def grab(module,args):features[:]=list(args[0])
hook=m.model[-1].register_forward_pre_hook(grab)
def forward(arrays):
 x=torch.from_numpy(np.stack(arrays).transpose(0,3,1,2).copy()).float()/255
 with torch.inference_mode():
  out=m(x);raw=out[0] if isinstance(out,tuple) else out;cls=torch.cat([classifier[i](q).view(len(arrays),1,-1) for i,q in enumerate(features)],2).sigmoid();new=raw.clone();new[:,4:5,:]=cls
 return raw,new
# Confirm shared frozen-backbone optimization against a second full model once.
q=rd(R/'confirmed_seed_supervision_20261029/research_fusion_deployment_20261101/nwd_collapse_recovery_20261101/probe_inputs.json')['inputs'][0];im=Image.open(R.parent/'photo'/(q['board']+'.png'));assert im.mode=='RGB';u,v,r,b=q['window'];sample=np.array(im.crop((u,v,r,b)));im.close();del im;ra,rb=forward([sample]);check=core.init_model(p);check.load_state_dict(initial,strict=True);check.load_state_dict(artifacts['MODIFIED']['classifier'],strict=False);check.eval()
with torch.inference_mode():ref=check(torch.from_numpy(sample.transpose(2,0,1).copy()[None]).float()/255)[0]
assert torch.allclose(rb,ref,rtol=1e-5,atol=1e-5)
m.fuse(verbose=False);check.fuse(verbose=False);classifier=copy.deepcopy(check.model[-1].cv3);classifier.eval();fa,fb=forward([sample]);assert torch.allclose(fa,ra,rtol=1e-4,atol=.001) and torch.allclose(fb,ref,rtol=1e-4,atol=.001)
del check,ref,ra,rb,fa,fb;print('SHARED_BACKBONE_AND_CONV_BN_FUSION_FORWARD_VERIFIED',flush=True)
signature={'input_protocol_sha256':sha(F/'wholeboard_protocol.json'),'new_training_protocol_sha256':sha(E/'protocol.json'),'classifier_sha256':{t:sha(E/(t+'_classifier.pt')) for t in artifacts},'confidence':.25,'nms_iou':.5,'native_scales':[1,2],'batch':8,'conv_BN_fused_both_arms_verified':True,'inference_dtype':'float32','raw_RGB_no_reference_registration_required':True,'RGB_recovery_requires_unchanged_photo_sha_and_native_dimensions':True,'ground_truth_never_selects_fullboard_inference_windows':True};(E/'inference_protocol.json').write_text(json.dumps(signature,indent=2),'utf8')
if '--screen' in sys.argv:
 N=R/'confirmed_seed_supervision_20261029/research_fusion_deployment_20261101/nwd_collapse_recovery_20261101';probes=rd(N/'probe_inputs.json');out={t:{'predictions':[],'rows':[]} for t in artifacts}
 for q in probes['inputs']:
  image=Image.open(R.parent/'photo'/(q['board']+'.png'));assert image.mode=='RGB';u,v,r,b=q['window'];crop=np.array(image.crop((u,v,r,b)));assert hashlib.sha256(crop.tobytes()).hexdigest()==q['input_sha256'];image.close();del image;a,b_=forward([crop])
  for tag,raw in [('BASELINE',a),('MODIFIED',b_)]:
   det=non_max_suppression(raw.clone(),.25,.5,max_det=100,nc=1)[0];out[tag]['rows'].append({'board':q['board'],'maximum_class_confidence':float(raw[:,4].max()),'boxes':len(det),'normal':q.get('normal',False)})
   for box in det.tolist():out[tag]['predictions'].append({'id':tag+'_'+str(len(out[tag]['predictions'])),'board':q['board'],'image_sha256':probes['source_image_sha256'][q['board']],'box':[box[0]+u,box[1]+v,box[2]+u,box[3]+v],'confidence':box[4],'frame':'native_photo','refdes':None,'stage':'alarm'})
 sys.path.insert(0,str(R/'confirmed_seed_supervision_20261029/research_fusion_deployment_20261101'));from review181_reuse_contract_20261102 import MODIFIED_FILE as gate
 from localized_defect_contract import valid
 for tag,d in out.items():
  assert all(valid(r) and r.get('stage')=='alarm' for r in d['predictions']), 'Malformed native NMS export must fail, not silently score as0'
  d['evaluation']=gate.evaluate(rd(N/'probe_truth.json'),d['predictions']);d['normal_crop_boxes']=sum(r['boxes'] for r in d['rows'] if r['normal']);print('SCREEN',tag,'hits',d['evaluation']['localized_hits'],'normal_boxes',d['normal_crop_boxes'],'max',max(r['maximum_class_confidence'] for r in d['rows']),flush=True)
 (E/'screen.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),'utf8');print('SCREEN_COMPLETE_NOT_FULLBOARD_METRICS',flush=True);sys.exit()
folder=E/'fullboard';folder.mkdir(exist_ok=True);pending=E/'pending.json.gz';starts=lambda n,side:sorted(set(list(range(0,max(1,n-side+1),round(side*.75)))+[max(0,n-side)]));start=time.time()
for face_index,face in enumerate(p['faces']):
 path=folder/(face['board']+'.json.gz')
 if path.exists():assert rd(path)['signature']==signature;continue
 # This model consumes original RGB only, not the unavailable reference pair behind the historical010 hold.
 assert sha(Path(face['path']))==face['sha256'];image=Image.open(face['path']);assert image.mode=='RGB' and image.size==(face['width'],face['height']);grid=[(x,y,scale) for scale in [1,2] for y in starts(face['height'],512*scale) for x in starts(face['width'],512*scale)];state=rd(pending) if pending.exists() else {'signature':signature,'board':face['board'],'cursor':0,'boxes':{tag:[] for tag in artifacts},'capacity_limited_tiles':{tag:0 for tag in artifacts}};assert state['signature']==signature and state['board']==face['board'];face_start=time.time()
 for i in range(state['cursor'],len(grid),8):
  part=grid[i:i+8];arrays=[]
  for x,y,scale in part:
   crop=np.array(image.crop((x,y,x+512*scale,y+512*scale)));arrays.append(crop if scale==1 else cv2.resize(crop,(512,512),interpolation=cv2.INTER_AREA))
  a,b_=forward(arrays)
  for tag,raw in [('BASELINE',a),('MODIFIED',b_)]:
   selected=non_max_suppression(raw.clone(),.25,.5,max_det=100,nc=1)
   for (x,y,scale),boxes in zip(part,selected):
    if len(boxes)==100:state['capacity_limited_tiles'][tag]+=1
    for box in boxes.tolist():
     aa,bb,rr,dd,score,cls=box;aa=max(0,min(face['width'],x+aa*scale));rr=max(0,min(face['width'],x+rr*scale));bb=max(0,min(face['height'],y+bb*scale));dd=max(0,min(face['height'],y+dd*scale))
     if rr>aa and dd>bb:state['boxes'][tag].append([aa,bb,rr,dd,score])
  state['cursor']=i+len(part)
  if state['cursor']%32==0:pending.write_bytes(gzip.compress(json.dumps(state).encode()))
 result={'signature':signature,'board':face['board'],'image_sha256':face['sha256'],'quality_hold':False,'historical_reference_only_hold_not_applied_to_verified_RGB':bool(face.get('quality_hold')),'tiles_processed':len(grid),'capacity_limited_tiles':state['capacity_limited_tiles'],'predictions':{}}
 for tag,values in state['boxes'].items():
  boxes=torch.tensor(values,dtype=torch.float32).reshape(-1,5);keep=torchvision.ops.nms(boxes[:,:4],boxes[:,4],.5).tolist() if len(boxes) else [];result['predictions'][tag]=[values[i] for i in keep]
 path.write_bytes(gzip.compress(json.dumps(result,separators=(',',':')).encode()));assert rd(path)['tiles_processed']==len(grid)
 if pending.exists():pending.unlink()
 progress={'phase':'paired_fullboard_inference','processed_faces':face_index+1,'total_faces':len(p['faces']),'last_face':face['board'],'last_counts':{t:len(v) for t,v in result['predictions'].items()},'face_seconds':time.time()-face_start,'elapsed_seconds':time.time()-start};(E/'progress.json').write_text(json.dumps(progress),'utf8');print('FULLFACE',json.dumps(progress),flush=True);image.close();del image
assert sha(Path(before['labels']))==before['labels_sha256'];(E/'fullscan_complete.json').write_text(json.dumps({'faces':len(list(folder.glob('*.json.gz'))),'tiles_per_face':len(grid),'classifier_branches':2,'signature':signature}),'utf8');print('PAIRED_FULL280_COMPLETE',flush=True)


