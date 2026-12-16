"""Fit four positive interpolated trigram laws and a pooled reference."""
from collections import Counter
import numpy as np
from pathlib import Path
import sys
from streams import get,freqs,digest,V
def counts(x):
 a=x.tolist()
 return (Counter(a[:-1]),Counter(zip(a,a[1:])),Counter(zip(a[:-1],a[1:-1])),Counter(zip(a,a[1:],a[2:])))
def score(x,f,tables):
 a=x.tolist();n=len(a);p=f[x];n1,n2,n3,n4=tables
 for i in range(1,n):
  b,c=a[i-1:i+1]
  p[i]=(n2[b,c]+16*p[i])/(n1[b]+16)
  if i>1:
   d=a[i-2]
   p[i]=(n4[d,b,c]+16*p[i])/(n3[d,b]+16)
 assert p.min()>0 and p.max()<=1
 return np.log(p)
def seen(fits,x,m=16):
 seq=set()
 for y in fits:
  v=y.astype('<i4').tobytes()
  seq.update(v[i:i+4*m] for i in range(0,len(v)-4*m+1,4))
 mask=np.zeros(len(x),bool)
 for i in range(0,len(x),32768):
  v=x[i:i+32768].astype('<i4').tobytes()
  mask[i+m:i+32768]=[v[j-4*m:j] in seq for j in range(4*m,len(v),4)]
 return mask
def run(base,out):
 fits,x=get(base);f=freqs(fits);hashes=[digest(a) for a in fits]
 print('streams',len(x),len(fits),digest(x),flush=True)
 assert len(set(hashes))==4
 mask=seen(fits,x)
 print('previous sixteen seen in fitting texts',np.mean(mask),flush=True)
 items=[counts(z) for z in fits]
 pool=tuple(sum(q,Counter()) for q in zip(*items))
 for law,tab in zip(f,items+[pool]):
  assert abs(law.sum()-1)<1.e-12
  for a,b in [(0,1),(2,3)]:
   sums=Counter()
   for k,v in tab[b].items():sums[k[0] if a==0 else k[:2]]+=v
   assert sums==tab[a]
 all_lp=[];splits=[]
 for law,tab in zip(f,items+[pool]):
  lp=score(x,law,tab)
  a=[]
  for i0 in range(0,len(x),32768):
   # Fresh scores differ from continuous ones in at most the initial two positions.
   s=lp[i0:i0+32768].copy()
   s[:2]=score(x[i0:i0+2],law,tab)
   a.append(s)
  all_lp.append(lp);splits.append(np.vstack(a))
 out.mkdir(exist_ok=True,parents=True)
 np.savez_compressed(out/'trigram.npz',test_sha=digest(x),first_sha=digest(x[:32768]),train_sha=hashes,lp=np.column_stack(all_lp),fresh=np.stack(splits,axis=2),mask=mask)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
