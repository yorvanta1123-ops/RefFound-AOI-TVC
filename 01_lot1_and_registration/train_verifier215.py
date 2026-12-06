from pathlib import Path
import json,gzip,hashlib,sys,collections,math
import numpy as np,cv2
R=Path(r'C:\Users\Administrator\traditional_pcba');D=R/'confirmed_seed_supervision_20261029/research_fusion_deployment_20261101';F=D/'general_consensus_20261103/cross_family_original197/context_agreement198';E=F/'review199_extension/review214';T=E/'verifier215';T.mkdir(exist_ok=True);rd=lambda p:json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_text('utf8'));labels=rd(E/'labels.gz');sys.path[:0]=[str(R),str(D)];from review181_reuse_contract_20261102 import MODIFIED_FILE as gate
truth,_=gate.review_truth(labels);by=collections.defaultdict(list)
for r in truth:by[r['board']].append(r)
normalfaces={r['board'] for r in labels.get('face_reviews',[]) if r['status']=='normal'}|{'GPPD-RO-26B2-027-BACK','GPPD-RO-26B3-043-BACK'};feature_path=T/'features.json.gz';cv2.setNumThreads(2)
if feature_path.exists():records=rd(feature_path)
else:
 records=[]
 for path in sorted((E/'pixel_cache').glob('*.json.gz')):
  data=rd(path);board=data['board']
  if data.get('quality_hold'):continue
  raw=cv2.imread(str(R.parent/'photo'/(board+'.png')));rgb=cv2.cvtColor(cv2.resize(raw,(2736,1824),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB);del raw
  for p in data['predictions']:
   x,y,z,t=p['box'];a,b,c,d=max(0,int(x*.5)),max(0,int(y*.5)),min(2736,int(z*.5)),min(1824,int(t*.5));patch=rgb[b:d,a:c];ring=rgb[max(0,b-8):min(1824,d+8),max(0,a-8):min(2736,c+8)];assert patch.size and ring.size
   gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY);ringgray=cv2.cvtColor(ring,cv2.COLOR_RGB2GRAY);ww,hh=z-x,t-y;v=p['pixel214'];mean=patch.mean((0,1));sd=patch.std((0,1));rm=ring.mean((0,1));green=(patch[:,:,1]>1.15*patch[:,:,0])&(patch[:,:,1]>1.10*patch[:,:,2])&(patch[:,:,1]>40)
   feature=[math.log1p(v['native_area']),math.log1p(ww),math.log1p(hh),ww/max(1,hh),v['native_area']/max(1,ww*hh),v['score']/255,float(v['type']=='surplus'),v['gain'],*(mean/255),*(sd/128),float(gray.std()/128),float((gray<60).mean()),float((patch.max(2)>=250).mean()),float(green.mean()),*(rm/255),float(ringgray.std()/128),float((gray.mean()-ringgray.mean())/255)]
   pos=[r['id'] for r in by[board] if r['truth']=='defect' and gate.match_score(r,p)>0];neg=[r['id'] for r in by[board] if r['truth']=='normal' and gate.match_score(r,p)>0];negative=board in normalfaces or bool(neg);label=1 if pos and not negative else 0 if negative and not pos else -1;sn=board.rsplit('-',1)[0];fold=int(hashlib.sha256(sn.encode()).hexdigest()[:8],16)%5
   records.append({'prediction':p,'feature':feature,'label':label,'matched_positive_ids':pos,'matched_normal_ids':neg,'fold':fold,'context':v['type']+('_green' if float(green.mean())>=.3 else '_non_green')})
  print('FEATURE_FACE',board,'rows',len(data['predictions']),flush=True)
 feature_path.write_bytes(gzip.compress(json.dumps(records,ensure_ascii=False).encode()))
features=np.array([r['feature'] for r in records],np.float32);targets=np.array([r['label'] for r in records],np.int32);folds=np.array([r['fold'] for r in records]);scores=np.zeros(len(records),np.float32);fold_results=[]
# The installed OpenCV build has no cv2.ml. Use a small deterministic NumPy forest, not a new package.
def grow(x,y,rng,depth=0):
 if depth>=5 or len(y)<8 or y.min()==y.max():return {'p':float((y.sum()+1)/(len(y)+2))}
 best=None
 for f in rng.choice(x.shape[1],size=min(5,x.shape[1]),replace=False):
  for cut in np.unique(np.quantile(x[:,f],[.1,.3,.5,.7,.9])):
   left=x[:,f]<=cut;nl=int(left.sum());nr=len(y)-nl
   if min(nl,nr)<3:continue
   pl=float(y[left].sum());pr=float(y[~left].sum());score=(pl*pl+(nl-pl)**2)/nl+(pr*pr+(nr-pr)**2)/nr
   if best is None or score>best[0]:best=(score,int(f),float(cut),left)
 if best is None:return {'p':float((y.sum()+1)/(len(y)+2))}
 _,f,cut,left=best;return {'f':f,'cut':cut,'left':grow(x[left],y[left],rng,depth+1),'right':grow(x[~left],y[~left],rng,depth+1)}
def predict(tree,x):
 if 'p' in tree:return np.full(len(x),tree['p'],np.float32)
 left=x[:,tree['f']]<=tree['cut'];out=np.empty(len(x),np.float32);out[left]=predict(tree['left'],x[left]);out[~left]=predict(tree['right'],x[~left]);return out
for fold in range(5):
 train=(targets>=0)&(folds!=fold);test=folds==fold;positive=int((targets[train]==1).sum());negative=int((targets[train]==0).sum());assert positive>=3 and negative>=20,(fold,positive,negative);rng=np.random.default_rng(321+fold);pos=np.flatnonzero(train&(targets==1));neg=np.flatnonzero(train&(targets==0));trees=[]
 for k in range(80):
  ids=np.concatenate([rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(pos),replace=True)]);trees.append(grow(features[ids],targets[ids],rng))
 scores[test]=np.mean([predict(tree,features[test]) for tree in trees],axis=0);compressed=T/('fold'+str(fold)+'.json.gz');compressed.write_bytes(gzip.compress(json.dumps({'trees':trees,'feature_count':features.shape[1]}).encode()));fold_results.append({'fold':fold,'training_positive_components':positive,'training_normal_components':negative,'test_components':int(test.sum()),'model_path':str(compressed),'model_sha256':hashlib.sha256(compressed.read_bytes()).hexdigest(),'test_physical_boards_excluded_from_training':True});print('FOREST_FOLD',fold,positive,negative,flush=True)
contexts={r['context'] for r in records};thresholds={context:max([.60]+[float(scores[i])+1e-6 for i,r in enumerate(records) if r['context']==context and r['label']==0]) for context in contexts};catalog=[];normal_pass=0;positive_pass=0;unknown_pass=0
for i,r in enumerate(records):
 threshold=thresholds[r['context']]
 if float(scores[i])<=threshold:continue
 q=r['prediction'];q['id']='LEARN215_'+q['id'].removeprefix('PIX214_');q['confidence']=float(scores[i]);q['verifier215']={'score':float(scores[i]),'threshold':threshold,'fold':r['fold'],'model_sha256':fold_results[r['fold']]['model_sha256'],'absolute_coordinates_not_features':True,'test_board_excluded_from_training':True,'human_boxes_not_proposals':True};catalog.append(q);normal_pass+=r['label']==0;positive_pass+=r['label']==1;unknown_pass+=r['label']==-1
(T/'catalog.json').write_text(json.dumps(catalog,ensure_ascii=False),'utf8');summary={'review_revision':321,'method':'NumPy random-forest appearance verification on image-only residual components;5 physical-board grouped out-of-fold models','feature_count':features.shape[1],'training_labels':dict(collections.Counter(int(t) for t in targets)),'folds':fold_results,'thresholds':thresholds,'catalog_size':len(catalog),'passed_reviewed_positive_components':positive_pass,'passed_reviewed_normal_components':normal_pass,'passed_unjudged_components':unknown_pass,'operating_threshold_calibrated_on_OOF_normals_not_independent_test':True,'all_new_annotations_loaded':True,'human_positive_locations_used_for_training_not_proposals':True,'new_neural_network_training':False,'feature_names':['log_area','log_width','log_height','aspect','compactness','signed_reference_score','surplus','illumination_gain','mean_rgb3','std_rgb3','gray_std','dark_fraction','original_saturated_fraction','green_fraction','context_mean_rgb3','context_gray_std','center_context_luminance_difference']};(T/'training.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),'utf8');print('VERIFIER_TRAINED',json.dumps(summary,ensure_ascii=False),flush=True)
