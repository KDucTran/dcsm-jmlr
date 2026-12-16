"""Pathwise comparisons from frozen scores. All external columns are in bits."""
import csv,json,sys,math,itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data';OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
L=math.log(2.);ORDERS=['CEMF','EMFC','MFCE','FCEM']
def write(name,items):
 with (OUT/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=items[0].keys());w.writeheader();w.writerows(items)
def lse(a,b):
 if b>a:a,b=b,a
 return a+math.log1p(math.exp(b-a))
def guard(z,B=1,D=6):
 assert 0<B<=D
 lf=-B*L;ls=math.log1p(-math.exp(lf));ld=-D*L;keep=math.log1p(-math.exp(ld))
 g=np.empty(len(z)+1);g[0]=0
 for i,v in enumerate(z,1):
  ls+=float(v)
  g[i]=r=lse(lf,ls)
  if r+ld>lf:lf=r+ld;ls=r+keep
 return g/L
def mixture(z,B=1):
 return np.logaddexp(-B*L,math.log1p(-2.**(-B))+np.r_[0.,z.cumsum()])/L
def share(lp,alpha):
 # Probabilities stay strictly positive thanks to the switching rate.
 prior=np.full(lp.shape[1],1/lp.shape[1]);q=np.empty(len(lp));a=alpha/(len(prior)-1)
 for i,p in enumerate(np.exp(lp)):
  post=prior*p;mass=post.sum()
  q[i]=math.log(mass)
  prior=(1-alpha-a)/mass*post+a
 assert abs(prior.sum()-1.)<2e-12
 return q
def lower(u,t,B=1.,D=6.):
 # u in nats, positive t, returns natural log of the lower bound.
 c,d=2.**(-B),2.**(-D)
 s=math.log(c*(1-d)/(d*(1-c)))
 return np.where(u<=s,np.logaddexp(-B*L,math.log1p(-c)+u),(D-B)*L+t*np.logaddexp(-D*L,math.log1p(-d)+(u-s)/t))
def audit(z,g,b,B,D):
 # The dynamic and static drawdowns, computed without the recursion.
 u=np.r_[0.,np.cumsum(z)];v=np.maximum.accumulate(u)
 c,d=2.**(-B),2.**(-D);s=math.log(c*(1-d)/(d*(1-c)))
 bd=np.maximum.accumulate(b)-b;gd=np.maximum.accumulate(g)-g
 alt=-np.logaddexp(-D*L,math.log1p(-d)+u-v)/L
 err=np.max(abs(gd-np.where(v<=s,bd,alt)))
 assert err<2e-7 and max(gd)<D+1e-8 and min(g)>=-B-1e-8
 assert min(g[1:]*L-lower(u[1:],np.arange(1,len(z)+1),B,D))>=-2e-7
 assert np.max(gd-bd)<2e-7
 assert not np.any((bd>D+1.e-7)&(v<=np.logaddexp(s,u+D*L)))
 assert not np.any((bd<D-1.e-7)&(v>np.logaddexp(s,u+D*L)))
 return err
def report(g,D):
 hi=np.maximum.accumulate(g);dd=hi-g;i=int(np.argmax(dd));j=int(np.argmax(g[:i+1]));hits=np.where(dd>D+1.e-8)[0]
 return dict(n=len(g)-1,gain=g[-1],prefix=max(0.,-min(g)),peak=max(g),maxdd=dd[i],peak_pos=j,trough=i,first=int(hits[0]) if len(hits) else '',enddd=dd[-1])
def one(name,law,z,D=6,B=1,info=None):
 h=guard(z,B,D);b=mixture(z,B)
 err=audit(z,h,b,B,D)
 curves={'proposal':np.r_[0.,np.cumsum(z)]/L,'Bayes':b,'guard':h}
 rows=[dict(stream=name,law=law,B=B,D=D,rule=k,**report(g,D),audit_bits=err) for k,g in curves.items()]
 if info is not None:info.update(curves)
 return rows
def primary():
 with np.load(DATA/'trigram.npz') as f:
  v=f['lp'];fresh=f['fresh'];mask=f['mask']
 assert v.shape==(131072,5) and fresh.shape==(4,32768,5)
 assert np.array_equal(fresh[:,2:],v.reshape(4,32768,5)[:,2:])
 rows=[];sens=[];blocks=[];trajectories={}
 for name,x in list(zip(ORDERS,fresh))+[('long',v)]:
  switch=share(x[:,:4],1/4096)-x[:,4]
  for law,z in [('code',x[:,0]-x[:,4]),('tracker',switch)]:
   info={};rows.extend(one(name,law,z,info=info))
   for k,g in info.items():
    if name in ['long','CEMF']:trajectories[name+'_'+law+'_'+k]=g
    for j in range(len(x)//8192):
     p=8192*j;q=p+8192
     blocks.append(dict(stream=name,law=law,rule=k,block=j+1,source=(''.join(ORDERS) if name=='long' else name)[j],gain=g[q]-g[p],end=g[q],drawdown=g[:q+1].max()-g[q]))
   for D in [1,3,6,12,24]:
    sens.extend(one(name,law,z,D=D))
  if name=='long':
   for rate in [1024,16384]:sens.extend(one(name,'tracker_'+str(rate),share(x[:,:4],1/rate)-x[:,4]))
   # The mask uses only the prior sixteen tokens and the training texts.
   for law,z in [('unseen_code',x[:,0]-x[:,4]),('unseen_tracker',switch)]:
    sens.extend(one(name,law,np.where(mask,0.,z)))
 write('primary',rows);write('sensitivity',sens);write('blocks',blocks)
 print('Number of masked predictions',sum(mask))
 for r in rows:print(r['stream'],r['law'],r['rule'],*(round(r[k],4) for k in ['gain','maxdd','peak','prefix']),r['first'])
 return trajectories
def neural():
 with np.load(DATA/'neural.npz') as d,np.load(DATA/'trigram.npz') as v:
  assert str(d['sha'])==str(v['first_sha'])
  lp=d['lp'];scales=d['scales']
 assert lp.shape==(32768,5) and np.isfinite(lp).all()
 rows=[];curves={}
 for i,s in enumerate(scales[1:],1):
  z=lp[:,i]-lp[:,0];srows=one('CEMF',str(s),z,info=curves if s==.25 else None)
  for a in srows:
   a['ref_nll']=-lp[:,0].sum()/L
   a['ppl']=math.exp((a['ref_nll']-a['gain'])*L/len(lp))
  rows.extend(srows)
 write('neural',rows)
 starts=[]
 for index in range(64):
  # Remove entire initial blocks, holding every later neural score fixed.
  z=lp[index*512:,2]-lp[index*512:,0]
  r=one('CEMF','0.25',z)
  for a in r:starts.append(dict(first_block=index+1,**a))
 write('neural_starts',starts)
 for r in rows:print(r['law'],r['rule'],*(round(r[k],4) for k in ['gain','maxdd','peak','prefix','ppl']),r['first'])
 return curves
def qa():
 rec=[json.loads((DATA/'qa'/f'q{i:02}.json').read_text()) for i in range(32)]
 assert len(set(q['article'] for q in rec))==32
 assert all(q['doc_index']==(i if i<16 else 16+(i-15)%16) for i,q in enumerate(rec))
 p,q=np.hstack([np.array(t['gold_logs']) for t in rec]);z=q-p
 cut=sum(len(t['gold_logs'][0]) for t in rec[:16])
 curves={};rows=one('QA','passage',z,info=curves)
 for a in rows:
  g=curves[a['rule']]
  a.update(pre=g[cut],post=g[-1]-g[cut],cut=cut)
 write('qa_gold',rows)
 items=[]
 ends=np.r_[0,np.cumsum([len(x['gold_logs'][0]) for x in rec])]
 for i,t in enumerate(rec):
  j,k=ends[i:i+2]
  items.append(dict(position=i+1,article=t['article'],id=t['id'],aligned=i<16,targets=k-j,**{key+'_end':g[k] for key,g in curves.items()}))
 write('qa_items',items)
 cyclic=[]
 for j in range(len(rec)):
  y=np.r_[z[ends[j]:],z[:ends[j]]]
  cyclic.extend(dict(first_question=j+1,**r) for r in one('QA','passage',y))
 write('qa_rotations',cyclic)
 gen=[];track=[]
 for k in ['P','Q','Bayes','Guard']:
  y=[t['output'][k] for t in rec];r=np.hstack([t['ratios'] for t in y])
  assert all(len(u['ratios'])==len(u['ids'])<=12 for u in y)
  g={'P':np.zeros(len(r)+1),'Q':np.r_[0.,r.cumsum()]/L,'Bayes':mixture(r),'Guard':guard(r)}[k]
  track.append(dict(system=k,**report(g,6)))
  for name,sub in [('aligned',y[:16]),('rotated',y[16:]),('all',y)]:
   gen.append(dict(system=k,phase=name,n=len(sub),em=sum(t['em'] for t in sub),f1=np.mean([t['f1'] for t in sub]),tokens=sum(len(t['ids']) for t in sub),limit=sum(t['ids'][-1] not in [0,2] for t in sub)))
 write('generation',gen);write('generation_paths',track)
 print('QA',cut,len(z),[round(a['gain'],4) for a in rows])
 return curves,cut
if __name__=='__main__':
 for k in sys.argv[1:] or ['primary','qa','neural']:
  {'primary':primary,'qa':qa,'neural':neural}[k]()
