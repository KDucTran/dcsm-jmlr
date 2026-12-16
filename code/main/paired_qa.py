"""Reassign passages, preserving the question, target and reference likelihood."""
from evaluate import DATA,write,L,one
import numpy as np
import json
def paired():
 rows=[]
 groups={'aligned':[],'shifted':[],'original':[],'reverse':[]}
 for i in range(32):
  name=f'q{i:02}.json'
  x=json.loads((DATA/'qa'/name).read_text());y=json.loads((DATA/'alternate'/name).read_text())
  p=np.array(x['gold_logs'][0])
  r={x['doc_index']:np.array(x['gold_logs'][1]),y['doc_index']:np.array(y['logq'])}
  shift=16*(i//16)+(i+1)%16
  assert x['id']==y['id'] and set(r)=={i,shift}
  assert all(q.shape==p.shape and max(q)<1e-8 and np.isfinite(q).all() for q in r.values())
  a=r[i]-p;s=r[shift]-p
  for k,z in zip(groups,[a,s,a if i<16 else s,s if i<16 else a]):groups[k].append(z)
  rows.append(dict(position=i+1,id=x['id'],targets=len(p),shifted_position=shift+1,aligned_bits=a.sum()/L,shifted_bits=s.sum()/L,paired_diff=(a-s).sum()/L))
 write('qa_pairs',rows)
 scores=[]
 for k,v in groups.items():
  g=one('QA',k,np.hstack(v))
  scores+=g
  print(k,[(a['rule'],round(a['gain'],4),round(a['maxdd'],4)) for a in g])
 write('qa_assignments',scores)
 d=np.array([r['paired_diff'] for r in rows])
 print('Aligned vs shifted. Total gain, median gain, favourable pairs',d.sum(),np.median(d),(d>0).sum())
if __name__=='__main__':paired()
