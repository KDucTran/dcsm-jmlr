"""A single full-vocabulary inference run, with normalised domain bias alternatives."""
import time,os,json,hashlib,argparse
from pathlib import Path
import numpy as np
from streams import get,freqs,digest,V
def run(args):
 from llama_cpp import Llama,llama_supports_gpu_offload
 fits,all_ids=get(args.folder);ids=all_ids[:32768];f=freqs(fits)
 scales=np.array([0.,.125,.25,.5,1.]);b=np.log(f[0])-np.log(f[-1]);shift=scales[:,None]*b
 e=np.exp(shift)
 if args.gpu and not llama_supports_gpu_offload():raise RuntimeError('GPU backend unavailable')
 with args.model.open('rb') as u:assert hashlib.file_digest(u,'sha256').hexdigest()=='decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33'
 net=Llama(model_path=str(args.model),verbose=False,n_ctx=512,n_batch=512,n_ubatch=512,logits_all=True,n_threads=6,n_threads_batch=7,n_gpu_layers=-1 if args.gpu else 0)
 assert net.n_vocab()==V and net.token_bos()==1
 out=args.out;out.mkdir(parents=True,exist_ok=True)
 chunks=[]
 for j in range(64):
  y=ids[512*j:512*(j+1)];path=out/('block%02d.npz'%j)
  if path.exists():
   with np.load(path) as a:
    assert a['sha'].item()==digest(y);chunks.append(a['lp'])
   continue
  net.reset();t=time.perf_counter();net.eval([1]+y[:-1].tolist());wall=time.perf_counter()-t
  z=np.asarray(net.scores[:512],dtype='d');z-=z.max(axis=1,keepdims=True)
  den=np.exp(z)@e.T
  lp=z[np.arange(512),y,None]+shift[:,y].T-np.log(den)
  assert np.min(den)>0 and lp.max()<1.e-10
  for i in [0,256,511]:
   full=z[i,None,:]+shift
   check=full[:,y[i]]-np.logaddexp.reduce(full,axis=1)
   np.testing.assert_allclose(check,lp[i],atol=2.e-10,rtol=0.)
  np.savez(path,lp=lp,sha=digest(y),seconds=wall);chunks.append(lp)
  print(j,round(wall,3),flush=True)
 np.savez_compressed(out/'neural.npz',lp=np.vstack(chunks),sha=digest(ids),scales=scales)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--folder',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
 p.add_argument('--out',type=Path,default=Path('fresh'));p.add_argument('--gpu',action='store_true')
 run(p.parse_args())
