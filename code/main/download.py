"""Public inputs. The optional source manifest fixes exact bytes for each text."""
import urllib.request as web,hashlib,json,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
src={}
for k,id in [('eng_fit',2701),('eng_test',1260),('fr_fit',800),('fr_test',13846)]:
 src[k+'.txt']=f'https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt'
for k in ['train','test']:
 src[k+'.jsonl']=f'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{k}.jsonl'
modules=['ast','argparse','pathlib','datetime','statistics','textwrap','tarfile','subprocess','pickle','dataclasses','pydoc','inspect','random','shutil','functools','configparser']
for k in modules:
 src[k+'.py.txt']=f'https://raw.githubusercontent.com/python/cpython/v3.12.8/Lib/{k}.py'
src['tokenizer.json']='https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/resolve/main/tokenizer.json'
src['squad.json']='https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json'
def run(base):
 base.mkdir(exist_ok=True,parents=True)
 manifest=Path(__file__).with_name('sources.json')
 known=json.loads(manifest.read_text()) if manifest.is_file() else {}
 def get(k):
  p=base/k
  if p.exists():b=p.read_bytes()
  else:
   with web.urlopen(src[k],timeout=55) as r:b=r.read()
  h=hashlib.sha256(b).hexdigest()
  if k in known and known[k]['sha256']!=h:raise ValueError('Different source '+k)
  if not p.exists():p.write_bytes(b)
  print(k,len(b),flush=True);return (k,dict(url=src[k],sha256=h))
 with ThreadPoolExecutor(5) as pool:out=dict(pool.map(get,src))
 if not manifest.exists():manifest.write_text(json.dumps(out,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))
