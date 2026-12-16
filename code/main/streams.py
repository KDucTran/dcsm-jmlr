"""Fit on independent texts, then build four disjoint views of a chronological stream."""
from pathlib import Path
import re,sys,json,hashlib
import numpy as np
from download import modules
V=49152
DOM='CEMF'
def digest(x):return hashlib.sha256(np.array(x,dtype='<i4').tobytes()).hexdigest()
def get(folder):
 from tokenizers import Tokenizer
 tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
 assert tok.get_vocab_size()==V
 def read(k):return (folder/k).read_text(encoding="utf-8")
 def encode(s,size,skip=0):
  a=' '.join(s.split())
  assert '\n' not in a and '\r' not in a
  ids=tok.encode(a,add_special_tokens=False).ids
  if len(ids)<skip+size:raise ValueError((len(ids),size,skip))
  return np.array(ids[skip:skip+size],dtype=np.int32)
 def books(key,size):
  a=re.split(r'\*\*\* START OF.*\n',read(key+'.txt'),1)[1].split('*** END OF')[0]
  return encode(a,size,4096)
 def maths(key,size):
  lines=[json.loads(line) for line in read(key+'.jsonl').splitlines() if line.strip()]
  return encode(' '.join(d['question']+' '+d['answer'] for d in lines[:750]),size)
 def code(keys,size):
  return encode(' '.join(read(k+'.py.txt') for k in keys),size)
 def side(fit):
  n=49152 if fit else 32768
  tag='fit' if fit else 'test'
  return [code(modules[:8] if fit else modules[8:],n),books('eng_'+tag,n),maths('train' if fit else 'test',n),books('fr_'+tag,n)]
 fits=side(True);hold=side(False)
 x=np.hstack([hold[(i+j)%4][8192*i:8192*(i+1)] for i in range(4) for j in range(4)])
 assert len(x)==131072
 return fits,x
def freqs(fits):
 a=np.stack([np.bincount(f,minlength=V) for f in fits]).astype(float);b=np.vstack([a,a.sum(axis=0)])+.01
 return b/b.sum(axis=1,keepdims=True)
if __name__=='__main__':
 fit,stream=get(Path(sys.argv[1]));print([digest(x) for x in fit]);print(digest(stream))
