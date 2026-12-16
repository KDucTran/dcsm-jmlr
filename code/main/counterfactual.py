"""Exploratory paired passage reassignment on the same annotated answers."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from qa import select,logp,prompt
def run(args):
 from llama_cpp import Llama,llama_supports_gpu_offload
 inputs=select(args.folder)
 if args.gpu and not llama_supports_gpu_offload():raise RuntimeError('GPU backend unavailable')
 with args.model.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33'
 net=Llama(model_path=str(args.model),verbose=False,n_ctx=384,n_batch=384,logits_all=True,n_threads=3,n_threads_batch=3,n_gpu_layers=-1 if args.gpu else 0)
 def tok(s):return net.tokenize(s.encode(),add_bos=False,special=True)
 assert net.token_eos()==2
 args.out.mkdir(exist_ok=True,parents=True)
 for i,rec in enumerate(inputs):
  src=(i+1)%16 if i<16 else i
  file=args.out/f'q{i:02}.json'
  if file.exists():
   x=json.loads(file.read_text())
   assert x['id']==rec['id'] and x['doc_index']==src
   continue
  a=tok(prompt(rec['q'],inputs[src]['source']))
  targets=tok(rec['answers'][0])+[2]
  net.reset(); net.eval(a)
  root=logp(net.scores[len(a)-1])
  net.eval(targets[:-1]);j=len(a)
  dist=np.vstack([root,logp(net.scores[j:j+len(targets)-1])])
  assert np.max(abs(np.exp(dist).sum(axis=1)-1))<2.e-12
  q=dist[np.arange(len(targets)),targets].tolist()
  out=dict(id=rec['id'],doc_index=src,prompt_length=len(a),logq=q)
  f=file.with_suffix('.tmp');f.write_text(json.dumps(out));f.replace(file)
  print(i,len(a),len(q),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--folder',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
 p.add_argument('--out',type=Path,default=Path('fresh/alternate'));p.add_argument('--gpu',action='store_true')
 run(p.parse_args())
