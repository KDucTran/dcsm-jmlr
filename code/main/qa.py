"""Fixed prompt retrieval intervention with shared prefix evaluation for greedy decoding."""
import os,sys,hashlib,time,argparse,json,re,string,collections,math
from pathlib import Path
import numpy as np
LN2=np.log(2.)
def norm(s):
 return ' '.join(re.sub(r'\b(a|an|the)\b',' ',''.join(c for c in s.lower() if c not in string.punctuation)).split())
def metrics(answer,refs):
 a=norm(answer)
 def f1(g):
  x=a.split();y=norm(g).split()
  k=sum((collections.Counter(x)&collections.Counter(y)).values())
  return 2*k/(len(x)+len(y)) if k else 0
 return int(any(norm(r)==a for r in refs)),max(f1(r) for r in refs)
def select(folder):
 from tokenizers import Tokenizer
 tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
 def length(s):return len(tok.encode(s,add_special_tokens=False).ids)
 raw=(folder/'squad.json').read_bytes()
 assert hashlib.sha256(raw).hexdigest()=='95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9'
 out=[]
 for art in json.loads(raw)['data']:
  for par in art['paragraphs']:
   ctx=par['context'];q=par['qas'][0]
   if 30<=length(ctx)<=120 and length(q['question'])<36:
    out.append(dict(title=art['title'],source=ctx,id=q['id'],q=q['question'],answers=[a['text'] for a in q['answers']]))
    break
  if len(out)==32:break
 assert len(out)==32 and len(set(o['title'] for o in out))==32
 return out
def prompt(q,doc=''):
 s='Give only the shortest correct answer. Do not explain.'
 u=('Passage: '+doc+'\n' if doc else '')+'Question: '+q
 return '<|im_start|>system\n'+s+'<|im_end|>\n<|im_start|>user\n'+u+'<|im_end|>\n<|im_start|>assistant\n'
def logp(y):
 z=np.array(y,dtype=np.float64,copy=True);z-=z.max(axis=-1,keepdims=True)
 return z-np.log(np.exp(z).sum(axis=-1,keepdims=True))
class Stream:
 def __init__(self,k):
  self.k=k;self.u=0.;self.f=-LN2;self.s=-LN2
 def pred(self,p,q):
  if self.k=='P':return p
  if self.k=='Q':return q
  a,b=(0.,self.u) if self.k=='Bayes' else (self.f,self.s)
  return np.logaddexp(p+a,q+b)-np.logaddexp(a,b)
 def update(self,x):
  self.u+=x;self.s+=x
  y=np.logaddexp(self.f,self.s)
  if y-6*LN2>self.f:self.f=y-6*LN2;self.s=y+np.log1p(-1/64)
def run(args):
 from llama_cpp import Llama,llama_supports_gpu_offload
 inputs=select(args.folder)
 if args.gpu and not llama_supports_gpu_offload():raise RuntimeError('GPU backend unavailable')
 with args.model.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33'
 net=[Llama(model_path=str(args.model),verbose=False,n_ctx=384,n_batch=384,logits_all=True,n_threads=5,n_threads_batch=7,n_gpu_layers=-1 if args.gpu else 0) for i in range(2)]
 assert net[0].token_eos()==2
 def tok(s):return net[0].tokenize(s.encode(),add_bos=False,special=True)
 assert tok('<|im_start|>')==[1]
 args.out.mkdir(exist_ok=True,parents=True)
 states={k:Stream(k) for k in ('P','Q','Bayes','Guard')}
 for i,rec in enumerate(inputs):
  index=i if i<16 else 16+(i-16+1)%16
  doc=inputs[index]['source']
  file=args.out/f'q{i:02}.json'
  if file.exists():
   x=json.loads(file.read_text())
   assert x['id']==rec['id'] and x['doc_index']==index
   for k,v in x['output'].items():
    for l in v['ratios']:states[k].update(l)
   continue
  start=time.perf_counter()
  prompts=[tok(prompt(rec['q'],s)) for s in ['',doc]]
  for n,a in zip(net,prompts):
   n.reset();n.eval(a)
  root=[logp(n.scores[len(p)-1]) for n,p in zip(net,prompts)]
  greedy={k:dict(ids=[],ratios=[]) for k in states}
  def branch(active,pair,depth):
   p,q=pair
   chosen={}
   for k in active:
    y=int(np.argmax(states[k].pred(p,q)))
    v=greedy[k];v['ids'].append(y);v['ratios'].append(float(q[y]-p[y]));states[k].update(q[y]-p[y])
    if y not in [0,2] and depth+1<12:chosen.setdefault(y,[]).append(k)
   for y,subset in chosen.items():
    child=[]
    for n,a in zip(net,prompts):
     n.n_tokens=len(a)+depth;n.eval([y]);child.append(logp(n.scores[n.n_tokens-1]))
    branch(subset,child,depth+1)
  branch(states,root,0)
  for k,o in greedy.items():
   o['prediction']=net[0].detokenize(o['ids'],special=False).decode('utf-8','replace')
   o['em'],o['f1']=metrics(o['prediction'],rec['answers'])
  # Gold labels are first read after greedy decoding. Re-evaluate only the gold continuation.
  targets=tok(rec['answers'][0])+[2]
  logs=[]
  for n,a,lp in zip(net,prompts,root):
   n.n_tokens=len(a);n.eval(targets[:-1]);j=len(a)
   dist=np.vstack([lp,logp(n.scores[j:j+len(targets)-1])])
   logs.append(dist[np.arange(len(targets)),targets].tolist())
  out=dict(id=rec['id'],article=rec['title'],doc_index=index,prompt_lengths=list(map(len,prompts)),gold_logs=logs,output=greedy)
  f=file.with_suffix('.tmp');f.write_text(json.dumps(out,ensure_ascii=False));f.replace(file)
  print(i,len(targets),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--folder',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
 p.add_argument('--out',type=Path,default=Path('fresh/qa'));p.add_argument('--gpu',action='store_true')
 run(p.parse_args())
