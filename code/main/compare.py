"""Cross-check fresh predictions and corpus alignment against the archived evidence."""
from pathlib import Path
import numpy as np
from evaluate import DATA
from qa_check import check
import sys,json
def compare(corpus,out,neural):
 for key in ['trigram','branch']+(['neural'] if neural else []):
  with np.load(DATA/(key+'.npz')) as a,np.load(out/(key+'.npz')) as b:
   assert set(a.files)==set(b.files)
   for field in a.files:
    assert a[field].shape==b[field].shape
    if key=='neural' and field=='lp':
     gap=abs(a[field]-b[field])
     assert np.isfinite(gap).all()
     print('Neural log probability deviation in nats. Mean, max',gap.mean(),gap.max())
    elif a[field].dtype.kind=='f':
     np.testing.assert_allclose(a[field],b[field],rtol=0,atol=2e-12)
    else:np.testing.assert_array_equal(a[field],b[field])
   print(key,'all archive keys, dimensions and source identifiers verified')
 if not neural:return
 check(corpus,out/'qa')
 outdiff=0;worst=0.
 for i in range(32):
  for key in ['qa','alternate']:
   name=Path(key)/f'q{i:02}.json'
   a,b=(json.loads((d/name).read_text()) for d in (DATA,out))
   for field in ['id','doc_index']:assert a[field]==b[field]
   field='gold_logs' if key=='qa' else 'logq'
   x,y=map(np.asarray,(a[field],b[field]))
   assert x.shape==y.shape and np.isfinite(y).all()
   worst=max(worst,abs(x-y).max())
   if key=='qa':
    assert a['prompt_lengths']==b['prompt_lengths']
    for k in ('P','Q','Bayes','Guard'):outdiff+=int(a['output'][k]['ids']!=b['output'][k]['ids'])
   else:assert a['prompt_length']==b['prompt_length']
 print('Largest QA gold log deviation in nats',worst,'generated strings with different token IDs out of 128',outdiff)
if __name__=='__main__':compare(Path(sys.argv[1]),Path(sys.argv[2]),'--neural' in sys.argv)
