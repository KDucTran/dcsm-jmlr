"""Prospective paired timing for the quantised model. No pre-filled timings."""
from pathlib import Path
import numpy as np
import subprocess,csv,json,math,hashlib,time,argparse
from streams import get,freqs
from qa import logp,Stream

def step(logits,bias,controller,y):
 p=logp(logits)
 if controller is None:return float(p[y])
 q=logp(p+bias)
 h=controller.pred(p,q)
 value=float(h[y]);controller.update(q[y]-p[y])
 assert math.isfinite(value)
 return value

def run(args):
 from llama_cpp import Llama,llama_supports_gpu_offload,__version__
 if not llama_supports_gpu_offload():raise RuntimeError('A GPU-enabled llama.cpp build is required for this measurement.')
 device=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],text=True)
 with args.model.open('rb') as u:assert hashlib.file_digest(u,'sha256').hexdigest()=='decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33'
 fits,ids=get(args.folder);f=freqs(fits);bias=.25*np.log(f[0]/f[-1])
 net=Llama(model_path=str(args.model),verbose=True,n_ctx=512,n_batch=512,n_ubatch=512,n_gpu_layers=-1,logits_all=True,n_threads=5,n_threads_batch=7)
 args.out.mkdir(exist_ok=True,parents=True)
 rows=[]
 for group,j in enumerate([0,16,32,48]):
  y=ids[512*j:512*j+512];x=[1]+y[:-1].tolist()
  for repeat in range(3):
   for order in range(2):
    use_guard=(group+repeat+order)%2
    mode='protected' if use_guard else 'reference'
    net.reset();guard=Stream('Guard') if use_guard else None
    net.eval(x[:376])
    for i in range(376):step(net.scores[i],bias,guard,int(y[i]))
    for i in range(376,512):
     t=time.perf_counter_ns()
     net.eval([x[i]])
     # logits_all forces materialisation of the full row on the host before use.
     value=step(net.scores[i],bias,guard,int(y[i]))
     wall=(time.perf_counter_ns()-t)*1.e-6
     if i>=384:rows.append(dict(mode=mode,order=order+1,block=j+1,repeat=repeat+1,position=i+1,ms=wall,logp=value))
 out=dict(device=device,backend=__version__,offload_requested='all layers',timed='Single-stream decode and host distribution adjustment, excluding prefill. Confirm actual device and layer count in backend logs.')
 for mode in ('reference','protected'):
  times=np.array([r['ms'] for r in rows if r['mode']==mode])
  assert len(times)==1536 and min(times)>0
  out[mode]=dict(n=len(times),tokens_per_second=float(1000/times.mean()),median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)))
 (args.out/'gpu_timing.json').write_text(json.dumps(out,indent=2))
 with (args.out/'gpu_timing.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print(out)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--folder',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
 p.add_argument('--out',type=Path,default=Path('gpu_run'))
 run(p.parse_args())
