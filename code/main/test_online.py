"""Independent, single-pass checks of the online predictor API."""
from online import Protected,FixedShare,LN2
from evaluate import DATA,guard,share
import numpy as np
def check():
    rng=np.random.default_rng(501)
    for k in (2,4,13):
        for eta in (1/4096,.5,.95):
            for B,D in ((1,6),(.01,.1),(6.,2.)):
                f=FixedShare(k,eta)
                controller=Protected(B,D);g=0.
                for step in range(25):
                    laws=np.log(rng.dirichlet(np.ones(9),size=k+1))
                    p=laws[-1];others=laws[:-1]
                    q=f.predict(others)
                    pred=controller.predict(p,q)
                    assert max(abs(np.exp(v).sum()-1.) for v in (p,q,pred))<1e-12
                    y=int(rng.integers(9))
                    assert abs(controller.predict(p[y],q[y])-pred[y])<1e-12
                    assert abs(f.observe(others[:,y])-q[y])<1.e-12
                    g+=(pred[y]-p[y])/LN2
                    assert abs(controller.observe(p[y],q[y])-g)<1e-11
    with np.load(DATA/'trigram.npz') as data:x=data['lp']
    q=share(x[:,:4],1/4096);g=guard(q-x[:,4])
    controller=Protected();switcher=FixedShare(4,1/4096)
    loss=0.;worst=0.
    for i,r in enumerate(x):
        lq=switcher.predict(r[:4])
        loss+=(controller.predict(r[4],lq)-r[4])/LN2
        current=controller.observe(r[4],lq)
        switcher.observe(r[:4])
        worst=max(worst,abs(lq-q[i])/LN2,abs(loss-g[i+1]),abs(current-g[i+1]))
    assert worst<1e-6
    print('Single-pass check, 131072 targets. Maximum difference in bits',worst)
if __name__=='__main__':check()
