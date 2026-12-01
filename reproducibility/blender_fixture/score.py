"""Score the procedural Blender fixture on CPU with the original dependencies."""
import argparse,sys,random,json,pathlib,csv,hashlib
import numpy as np
import torch
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('stimuli', type=pathlib.Path)
parser.add_argument('--model-source', type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parents[2],
                    help='Directory containing the HFlow320 snn model package')
parser.add_argument('--checkpoint-dir', required=True, type=pathlib.Path)
parser.add_argument('--simulator-source', required=True, type=pathlib.Path,
                    help='Directory containing the original dvs_voltmeter package')
parser.add_argument('--output', required=True, type=pathlib.Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
sys.path.insert(0,str(args.model_source.resolve()))
sys.path.insert(0,str(args.simulator_source.resolve()))
from dvs_voltmeter.simulator import EventSim
from snn.models.spiking_flownet import EmFlow
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
root=args.stimuli; arms=('front','yaw35','occluded','yaw35_occluded')
crop=np.zeros((320,320),bool);crop[32:288,32:288]=True
models={}
for seed in (1,2,3):
 f=args.checkpoint_dir/f'emflow_seed{seed}_epoch50.pth'
 ck=torch.load(f,map_location='cpu',weights_only=True)
 cfg=ck['config'];assert cfg['num_bins']==5 and not cfg['use_polarity'] and cfg['fixed_window_us']==33333
 m=EmFlow(cfg)
 m.load_state_dict(ck['model_state_dict'],strict=True)
 m.disable_skip=True
 models[seed]=m.eval()
def raw(d,seed):
 a=np.load(d/'stimulus.npz')
 assert a['luminance'].shape==(14,320,320)
 np.random.seed(seed);torch.manual_seed(seed);random.seed(seed)
 model=EventSim()
 es=[]
 for i,frame in enumerate(a['luminance']):
  result=model.generate_events(frame.astype(np.float64)*255,i/300)
  if result is not None:es.append(result)
 ev=np.concatenate(es,axis=0)
 ev=ev[(ev[:,0]>=3/300)&(ev[:,0]<13/300)]
 ev=ev[np.argsort(ev[:,0],kind="stable")]
 assert np.isfinite(ev).all() and len(ev)>0 and np.all(np.diff(ev[:,0])>=0)
 x=ev[:,2].astype(int);y=ev[:,1].astype(int)
 assert min(x.min(),y.min())>=0 and max(x.max(),y.max())<320
 ts=(ev[:,0]*1e6).astype(np.float32)
 tb=((ts-ts.min())/(ts.max()-ts.min())*(5-1e-6)).astype(np.int32)
 assert tb.max()<5 and ts.max()>ts.min()
 vox=np.zeros((5,1,320,320),np.float32);np.add.at(vox,(tb,0,y,x),1)
 assert vox.sum()==len(ev)
 act=np.zeros((320,320),bool);act[y,x]=True
 gt=a['flow'];valid=a['valid']
 support=act&valid&crop
 pred={}
 with torch.inference_mode():
  for k,m in models.items():
   p=m(torch.from_numpy(vox).unsqueeze(0))['flow'][0].permute(1,2,0).detach().numpy()
   assert p.shape==gt.shape and np.isfinite(p).all()
   pred[k]=p
 return dict(events=len(ev),pred=pred,gt=gt,support=support,valid=valid,visible=int(a['source_visible_actor'].sum()))
def cell(rows,kind,motion,window,arm,d,mask):
 n=int(mask.sum());assert n>0,(motion,window,arm)
 zero=float(np.linalg.norm(d['gt'][mask],axis=1).mean());assert zero>0
 for k,p in d['pred'].items():
  epe=float(np.linalg.norm((p-d['gt'])[mask],axis=1).mean())
  rows.append(dict(kind=kind,motion=motion,window=window,arm=arm,checkpoint_seed=k,events=d['events'],
      actor_visible=d['visible'],n=n,mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
      epe_px=epe,zero_px=zero,skill=1-epe/zero))
rows=[]
for motion in range(3):
 for window in range(4):
  d={arm:raw(root/f'm{motion}_w{window}'/arm,401+100*motion+window) for arm in arms}
  for a in arms:cell(rows,'own_support',motion,window,a,d[a],d[a]['support'])
  for a,b in [('front','occluded'),('yaw35','yaw35_occluded')]:
   m=d[a]['support']&d[b]['support']
   assert np.max(np.abs(d[a]['gt'][m]-d[b]['gt'][m]))<.002
   assert d[b]['visible']<d[a]['visible']
   for k in (a,b):cell(rows,'common_occlusion_support',motion,window,k,d[k],m)
  print('SCORED',motion,window,flush=True)
assert len(rows)==288
with open(args.output/'PER_WINDOW_SCORES.csv','x',newline='') as f:
 c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
def avg(x):return float(np.mean(x))
summary={}
for k in ('own_support','common_occlusion_support'):
 for a in arms:
  c=[r for r in rows if r['arm']==a and r['kind']==k]
  pm=[]
  for m in range(3):
   ar=[r for r in c if r['motion']==m]
   pm.append(dict(motion=m,zero_px=avg([r['zero_px'] for r in ar]),epe_px=avg([r['epe_px'] for r in ar]),skill=avg([r['skill'] for r in ar])))
  summary[k+'/'+a]=dict(n_windows=12,n_checkpoint_seeds=3,profile_means=pm,min_pixels=min(r['n'] for r in c),
     epe_px=avg([p['epe_px'] for p in pm]),zero_px=avg([p['zero_px'] for p in pm]),skill=avg([p['skill'] for p in pm]))
(args.output/'PAIRED_SCORES.json').write_text(json.dumps(summary,indent=2)+'\n')
print('PASS',json.dumps(summary),flush=True)
