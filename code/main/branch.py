"""Exploratory paired continuation test. Both branches share exactly the same code prefix."""
from pathlib import Path
import numpy as np
from streams import DOM,get,freqs,digest,modules
from fit import score,counts,Counter
from evaluate import DATA,write,L,mixture,guard
import sys
def prepare(base,out):
 from tokenizers import Tokenizer
 fits,x=get(base);f=freqs(fits)
 s=' '.join((base/(k+'.py.txt')).read_text(encoding="utf-8") for k in modules[8:])
 tok=Tokenizer.from_file(str(base/'tokenizer.json'))
 code=np.asarray(tok.encode(' '.join(s.split()),add_special_tokens=False).ids,dtype=np.int32)
 assert len(code)>40960 and np.array_equal(code[:8192],x[:8192])
 it=[counts(y) for y in fits];pool=tuple(sum(q,Counter()) for q in zip(*it))
 a=[];sha=[]
 for j in range(4):
  prefix=code[j*8192:(j+1)*8192]
  k=(4*j+(1-j)%4)*8192
  for follow in (code[(j+1)*8192:(j+2)*8192],x[k:k+8192]):
   u=np.r_[prefix,follow]
   sha.append(digest(u))
   a.append(np.column_stack([score(u,f[-1],pool),score(u,f[0],it[0])]))
 out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'branch.npz',lp=np.array(a),sha=np.asarray(sha))
def analysis():
 with np.load(DATA/'branch.npz') as data:a=data['lp']
 assert np.array_equal(a[::2,:8192],a[1::2,:8192])
 with np.load(DATA/'trigram.npz') as data:
  assert np.array_equal(a[1],data['lp'][:16384][:,[4,0]])
 rows=[]
 for lam in [1.,.25,.1,.01]:
  for i,scores in enumerate(a):
   p,q=scores.T
   z=(q-p) if lam==1 else np.logaddexp(np.log1p(-lam),np.log(lam)+q-p)
   for name,g in [('Bayes',mixture(z)),('guard',guard(z))]:
    t=8192;d=g[t:]-g[t]
    r=dict(pair=i//2+1,domain='English' if i%2 else 'code',weight=lam,system=name,prefix_gain=g[t],pre_dd=max(np.maximum.accumulate(g[:t+1])-g[:t+1]),end=g[-1],suffix_gain=d[-1],loss_from_cut=max(0.,-min(d)),within_suffix_dd=max(np.maximum.accumulate(d)-d))
    for k in [6,100,1000]:
     ix=np.flatnonzero(d<-k-1.e-8)
     r['delay_'+str(k)]=int(ix[0]) if len(ix) else ''
    rows.append(r)
 write('branches',rows)
if __name__=='__main__':
 if len(sys.argv)>1:prepare(Path(sys.argv[1]),Path(sys.argv[2]))
 else:analysis()
