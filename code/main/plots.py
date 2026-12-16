"""Replot the main text figures using only the archived score arrays."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np,csv,sys
from evaluate import ROOT,DATA,OUT,guard,mixture,share
from pathlib import Path
out=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT.parent/'figures';out.mkdir(exist_ok=True,parents=True)
ink='#183852';blue='#195690';red='#B2491C';teal='#007568';grid='#DAE4E8'
plt.rcParams.update({'font.size':9,'axes.titlesize':10.2,'axes.titleweight':'bold','axes.labelsize':9.2,'xtick.labelsize':8.6,'ytick.labelsize':8.5,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':ink,'text.color':ink,'xtick.color':'#344E62','ytick.color':'#344E62','axes.axisbelow':True,'grid.linewidth':.6,'grid.color':grid,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'legend.frameon':False})
plt.rcParams.update({'xtick.labelsize':10.7,'ytick.labelsize':10.7,'axes.labelsize':10.7,'axes.titlesize':11.5})
def base(x,title,lab,ylab):
 x.grid(axis='y');x.set_xlabel(lab);x.set_ylabel(ylab);x.set_title(title,loc='left',pad=8)
 x.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
 x.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
def save(fig,title):
 fig.savefig(out/(title+'.pdf'),bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None,'ModDate':None})
 plt.close(fig)
def reversal():
 a=np.load(DATA/'branch.npz')['lp'];points=[]
 for s in a[:2]:
  z=s[:,1]-s[:,0];points.append([mixture(z),guard(z)])
 fig,(x,y)=plt.subplots(1,2,figsize=(7.1,2.43),gridspec_kw={'wspace':.47})
 base(x,'A   From code to prose','Token position','Gain (bits)')
 b,h=points[1]
 x.plot(b[:10401],lw=1.35,c=red,label='Bayes')
 x.plot(h[:10401],lw=1.15,c=blue,linestyle='--',label='DCSM')
 x.axvline(8192,ymax=.85,c=ink,lw=.7,ls=':')
 x.set_xlim(0,10400);x.set_xticks([0,4096,8192]);x.set_ylim(-150,4920)
 x.text(8410,4420,'Switch',fontsize=10.6,ha='center')
 x.legend(loc='upper left',fontsize=10.6,handlelength=1.9)
 base(y,'B   After the switch','Tokens since cut','Change in gain (bits)')
 for z,k,co,ls in [(points[0][0],'Bayes, code',teal,'-'),(b,'Bayes, English',red,'-'),(h,'DCSM, English',blue,'--')]:
  y.plot(z[8192:8192+1025]-z[8192],lw=1.35,c=co,label=k,ls=ls)
 y.set_xlim(0,1024);y.set_xticks([0,256,512,768,1024]);y.set_ylim(-5400,1020)
 y.legend(loc='lower left',fontsize=10.6,handlelength=1.2,handletextpad=.45,borderaxespad=.12,labelspacing=.27)
 save(fig,'reversal')
def tracker():
 a=np.load(DATA/'trigram.npz')['lp'];z=share(a[:,:4],1/4096)-a[:,4];b=mixture(z);h=guard(z)
 fig,(x,y)=plt.subplots(1,2,figsize=(7.1,2.44),gridspec_kw={'wspace':.42})
 base(x,'A   Largest drawdown','Token position','Drawdown (bits)')
 for g,c,ls,n in [(b,red,'-','Bayes'),(h,blue,'--','DCSM')]:
  dd=np.maximum.accumulate(g)-g;ii=np.arange(128500,129701)
  x.plot(ii,dd[ii],c=c,lw=1.1,label=n,ls=ls)
 x.set_xlim(128300,ii[-1]);x.set_xticks([128500,129000,129500])
 x.legend(loc='upper left',fontsize=10.6,handlelength=1.,handletextpad=.35,borderaxespad=.12)
 base(y,'B   Cost of protection','Drawdown budget (bits)','Bits per 1,000 tokens')
 a=list(csv.DictReader(open(OUT/'sensitivity.csv')))
 a=[r for r in a if r['stream']=='long' and r['law']=='tracker' and r['rule']=='guard']
 d=[int(r['D']) for r in a];cost=[1000*(b[-1]-float(r['gain']))/(len(b)-1) for r in a]
 y.bar(range(len(d)),cost,width=.57,color=[blue,blue,teal,blue,blue])
 for i,v in enumerate(cost):
  t=f'{v:.2f}' if v>=.01 else '<0.01'
  y.text(i,v+6,t,ha='center',fontsize=10.6)
 y.set_ylim(0,248);y.set_xticks(range(len(d)),d);y.set_yticks([0,50,100,150,200])
 save(fig,'tracker')
if __name__=='__main__':reversal();tracker()
