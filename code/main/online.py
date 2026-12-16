"""One-pass prediction with positive laws. Log probabilities are in nats.

The observation API takes realised log probabilities so that retaining whole
vocabularies is optional. Score every candidate before calling observe once.
"""
import math
import numpy as np
LN2=math.log(2.)

def logsum(a,b):
    if b>a:
        a,b=b,a
    return a+math.log1p(math.exp(b-a))

class Protected:
    """A two-scalar protected mixture with fixed positive budgets in bits."""
    def __init__(self,B=1.,D=6.):
        if not (math.isfinite(B) and math.isfinite(D) and B>0 and D>0):
            raise ValueError('Budgets must be positive finite numbers of bits')
        self._d=-D*LN2
        self._remaining=math.log(-math.expm1(self._d))
        self._f=-min(B,D)*LN2
        self._s=math.log(-math.expm1(self._f))

    @property
    def gain_bits(self):
        return logsum(self._f,self._s)/LN2

    @property
    def log_share(self):
        return self._s-logsum(self._f,self._s)

    def predict(self,lp,lq):
        """Normalised log probabilities for all tokens or individual entries."""
        f,s=self._f,self._s
        norm=logsum(f,s)
        if np.isscalar(lp) and np.isscalar(lq):
            return logsum(f-norm+float(lp),s-norm+float(lq))
        p,q=np.asarray(lp,dtype=float),np.asarray(lq,dtype=float)
        if p.shape!=q.shape or p.ndim!=1 or not p.size:
            raise ValueError('Expected two vectors of equal positive length')
        return np.logaddexp(f-norm+p,s-norm+q)

    def observe(self,lp_y,lq_y):
        """Advance once using the two log probabilities of the observed token."""
        a,b=float(lp_y),float(lq_y)
        if not (math.isfinite(a) and math.isfinite(b) and max(a,b)<=1e-10):
            raise ValueError('Expected finite log probabilities')
        self._s+=b-a
        g=logsum(self._s,self._f)
        if g+self._d>self._f:
            self._f=g+self._d
            self._s=g+self._remaining
        return g/LN2

class FixedShare:
    """A Markov mixture with uniform initial probabilities and symmetric switches."""
    def __init__(self,k,eta):
        if not (isinstance(k,int) and k>=2 and 0<eta<1):
            raise ValueError('Need at least two experts and a switch probability in (0,1)')
        self.log_weights=np.full(k,-math.log(k))
        self.eta=eta

    def predict(self,lp):
        """Pass K log probabilities or K rows of log distributions."""
        x=np.asarray(lp,dtype=float)
        if x.ndim not in (1,2) or x.shape[0]!=len(self.log_weights):
            raise ValueError('Expected one row per expert')
        if x.ndim==1:return float(np.logaddexp.reduce(x+self.log_weights))
        return np.logaddexp.reduce(x+self.log_weights[:,None],axis=0)

    def observe(self,lp_y):
        """Update with the K realised log probabilities and return log T(y)."""
        x=np.asarray(lp_y,dtype=float)
        if x.shape!=self.log_weights.shape or not np.isfinite(x).all() or x.max()>1e-10:
            raise ValueError('Expected K finite log probabilities')
        logq=self.predict(x)
        logpost=x+self.log_weights-logq
        post=np.exp(logpost)
        # All new weights are strictly positive. Sum the remaining mass
        # explicitly via prefix and suffix sums to avoid cancellation at 1.
        other=np.r_[0.,np.cumsum(post[:-1])]+np.r_[np.cumsum(post[:0:-1])[::-1],0.]
        self.log_weights=np.log((1-self.eta)*post+(self.eta/(len(post)-1))*other)
        self.log_weights-=np.logaddexp.reduce(self.log_weights)
        return logq
