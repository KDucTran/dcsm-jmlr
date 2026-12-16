"""Recompute all answer scores and verify prediction strings, source IDs and assignments."""
import json,re,hashlib
from pathlib import Path
from qa import select,metrics,prompt
from tokenizers import Tokenizer
def check(folder,archive):
 rows=select(folder)
 tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
 maxdiff=0.;ngold=0;ngen=0
 for i,r in enumerate(rows):
  d=json.loads((archive/f'q{i:02}.json').read_text())
  assert r['id']==d['id'] and r['title']==d['article']
  assert d['doc_index']==(i if i<16 else 16+(i-15)%16)
  length=len(tok.encode(r['answers'][0],add_special_tokens=False).ids)+1
  assert len(d['gold_logs'][0])==len(d['gold_logs'][1])==length
  ngold+=length
  def promptlen(ctx):
   return len(tok.encode(prompt(r['q'],ctx),add_special_tokens=False).ids)
  assert d['prompt_lengths']==[promptlen(''),promptlen(rows[d['doc_index']]['source'])]
  peer=archive.parent/'alternate'/f'q{i:02}.json'
  if peer.is_file():
   e=json.loads(peer.read_text())
   assert e['id']==d['id'] and e['doc_index']==((i+1)%16 if i<16 else i)
   assert e['prompt_length']==promptlen(rows[e['doc_index']]['source'])
   assert len(e['logq'])==length
  for k,o in d['output'].items():
   assert tok.decode(o['ids'],skip_special_tokens=True)==o['prediction']
   a,b=metrics(o['prediction'],r['answers'])
   assert a==o['em'] and abs(b-o['f1'])<1.e-12
   assert len(o['ids'])<=12 and not set(o['ids'][:-1])&{0,2}
   assert len(o['ids'])==12 or o['ids'][-1] in (0,2)
   ngen+=1
 print('Verified articles, gold tokens, generated answers',len(rows),ngold,ngen)
if __name__=='__main__':
 import sys
 check(Path(sys.argv[1]),Path(sys.argv[2]))
