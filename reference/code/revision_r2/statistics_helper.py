"""Publication statistic helpers: finite-resample bootstrap, threshold-grouped AP."""

from fgrestore.paths import location, artifact_path
import numpy as np

def grouped_ap(y,s,weights=None):
    """Non-interpolated AP at distinct score thresholds, returned in percent."""
    y=np.asarray(y);s=np.asarray(s);w=np.ones(len(y)) if weights is None else np.asarray(weights)
    order=np.argsort(-s,kind='mergesort');ss=s[order];yy=y[order];ww=w[order]
    end=np.r_[np.flatnonzero(np.diff(ss)!=0),len(ss)-1]
    tp=np.cumsum(ww*yy)[end];n=np.cumsum(ww)[end]
    if tp[-1]==0:return float('nan')
    precision=np.divide(tp,n,out=np.zeros_like(tp,dtype=float),where=n>0)
    return float(np.sum(np.diff(np.r_[0.,tp])*precision)/tp[-1])*100

def tail_probability(b,alternative):
    """Finite Monte Carlo bootstrap tail proportion with +1 correction.

    This percentile-tail calculation is not an exact finite-sample hypothesis test.
    Its resolution is limited by the fixed number of resamples.
    """
    b=np.asarray(b);lo=(np.count_nonzero(b<=0)+1)/(len(b)+1);hi=(np.count_nonzero(b>=0)+1)/(len(b)+1)
    return float(lo if alternative=='greater' else hi if alternative=='less' else min(1,2*min(lo,hi)))

def holm(rows):
    rows=[dict(r) for r in rows];running=0
    for rank,i in enumerate(sorted(range(len(rows)),key=lambda i:rows[i]['p_raw'])):
        running=max(running,min(1,rows[i]['p_raw']*(len(rows)-rank)))
        rows[i]['p_holm']=running;rows[i]['reject_alpha05']=running<=.05
    return rows
