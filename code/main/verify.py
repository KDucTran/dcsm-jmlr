"""Independent normalisation, finite-horizon, minimax and drawdown checks."""
import math,numpy as np
from evaluate import lower,guard,mixture,audit,L,share,DATA
from itertools import product
from decimal import Decimal as Dec,getcontext
getcontext().prec=100
def logsigns():
 rng=np.random.default_rng(374514)
 prefixes=0;products=0;worst=0.
 for B,D in ((1,6),(1,1),(.2,2),(4,7),(2.4,2.4)):
  c,d=2.**-B,2.**-D
  for n in (1,2,7,32,128):
   for j in range(50):
    x=rng.dirichlet(np.ones(7),size=n);y=rng.dirichlet(np.ones(7),size=n)
    tok=rng.integers(7,size=n)
    z=np.log(y[np.arange(n),tok]/x[np.arange(n),tok])
    G=guard(z,B,D);A=mixture(z,B)
    worst=max(worst,audit(z,G,A,B,D))
    u=np.r_[0.,z.cumsum()];v=np.maximum.accumulate(u)
    crit=math.log(c*(1-d)/(d*(1-c)))
    # Explicit predictive probabilities with no knowledge of the chosen symbol.
    r=peak=Dec(1);f=Dec(c);exact_u=Dec(1)
    pi=Dec(c)*Dec(j+1)/50
    for i in range(n):
     w=pi/(pi+(1-pi)*exact_u)
     share_exact=1-f/r
     post=float(share_exact/(1-w))
     a=float(share_exact);w=float(w)
     h=x[i]*(1-a)+a*y[i]
     assert 0<=post<=1+1e-10
     bank=w*x[i]+(1-w)*y[i]
     actual=(1-post)*x[i]+post*bank
     assert abs(h.sum()-1)<5.e-13 and h.min()>0 and max(abs(actual-h))<5.e-12
     ratio=Dec(float(y[i,tok[i]]))/Dec(float(x[i,tok[i]]))
     exact_u*=ratio
     r*=1-share_exact+share_exact*ratio
     peak=max(peak,r);f=max(f,Dec(d)*r)
     assert abs(math.log2(r)-G[i+1])<2e-7
     if v[i+1]>crit+1e-8:
      m=int(np.argmax(u[:i+2]))
      alpha=c*2.**(-A[m]);beta=2.**(G[m]-A[m])
      cutoff=(beta*d-alpha)/(1-alpha-beta*(1-d))
      ratio=math.exp(u[i+1]-u[m])
      if abs(ratio-cutoff)>1.e-6:assert (ratio<cutoff)==(G[i+1]>A[i+1])
      exact=G[m]-A[m]+(A[m]-A[i+1])-(G[m]-G[i+1])
      assert abs(exact-(G[i+1]-A[i+1]))<1e-9
      products+=1
    prefixes+=n
 print('Simplex and posterior prefixes',prefixes,'crossover cases',products,'largest identity error (bits)',worst)
def extremal():
 # Independent k-expert construction at an exact winning endpoint.
 examples=0;maxgap=0.
 for B,D in [(1,6),(.2,1.3),(1,1),(4,7)]:
  c,d=2.**-B,2.**-D
  s=c*(1-d)/(d*(1-c))
  for n in [1,2,4,16,128]:
   for U in [1.,math.sqrt(s),s,s*1.25,s*2**18]:
    z=np.ones(n)
    if U<=s:z[0]=U
    else:z.fill((U/s)**(1/n));z[0]*=s
    best=float(lower(math.log(U),n,B,D))
    assert abs(L*guard(np.log(z),B,D)[-1]-best)<1e-9
    for k in [2,3,7,12]:
     eps=1.e-9
     p=(1-eps)/(z[0]-eps/k)
     law=np.r_[1-p,[p/k]*k]
     rho=np.full((k,k+1),eps)
     rho[np.arange(k),np.arange(1,k+1)]=k*z[0]
     assert law.min()>0 and np.max(np.abs(rho@law-1))<2.e-13
     u=k*z[0]
     r=c+(1-c)/p
     for a in z[1:]:
      f=max(c,d*r)
      if a>1:r=f+(r-f)*(a-eps)/(1-eps)
      u*=a
     assert abs(math.log(u)-math.log(k*U))<2.e-10
     diff=math.log(r)-best
     assert -1e-10<=diff<2e-7
     maxgap=max(maxgap,diff)
     examples+=1
    # Compare the minimax cost with its predicted largest value.
    grid=np.linspace(-60,math.log(U),301)
    price=np.logaddexp(-L*B,np.log1p(-c)+grid)-lower(grid,n,B,D)
    assert min(np.diff(price))>=-2e-12
 print('Multiexpert upper constructions',examples,'maximum gap at epsilon 1e-9 in nats',maxgap)
def switches():
 rng=np.random.default_rng(1766)
 tests=0
 for K,N in [(2,8),(3,6),(4,5)]:
  a=rng.uniform(-9,-.1,size=(N,K))
  for eta in (.0001,.05,.5):
   x=share(a,eta)
   for n in range(1,N+1):
    exact=0.
    for path in product(range(K),repeat=n):
     s=sum(i!=j for i,j in zip(path[1:],path[:-1]))
     w=(1-eta)**(n-1-s)*(eta/(K-1))**s/K
     exact+=w*math.exp(sum(a[j,k] for j,k in enumerate(path)))
     tests+=1
    assert abs(math.log(exact)-x[:n].sum())<1.e-11
 print('Exact switching paths',tests)
def numerical():
 # A positive surplus smaller than the smallest representable ordinary probability recovers.
 z=np.r_[np.full(5000,-2.),np.full(5000,2.),np.log(4.)]
 g=guard(z)
 assert g[5000]==-1 and abs(g[-2])<1e-12 and abs(g[-1]-math.log2(2.5))<1e-12
 # The example uses a fixed prior instead of its posterior.
 bad=1.45+.95*(.031-1)*18/17
 assert bad<.5
 print('Fixed-prior counterexample',-math.log2(bad))
if __name__=='__main__':numerical();extremal();switches();logsigns()
