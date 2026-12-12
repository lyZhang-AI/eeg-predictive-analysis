import numpy as np
from scipy import stats,ndimage
def similarity(epochs,axis=1,block_size=64):
    x=np.asarray(epochs,float)
    x=x-x.mean(axis=axis,keepdims=True)
    norm=np.linalg.norm(x,axis=axis,keepdims=True)
    if np.any(norm<1e-14):raise ValueError('Constant pattern in RSA')
    x=x/norm
    i,j=np.triu_indices(len(x),1)
    if len(i)==0:raise ValueError('RSA requires at least two trials')
    summed=x.sum(axis=0)
    raw=((summed*summed).sum(axis=0 if axis==1 else 1)-len(x))/(len(x)*(len(x)-1))
    patterns=x.transpose(2,0,1) if axis==1 else x.transpose(1,0,2)
    fisher=np.empty(len(patterns))
    for start in range(0,len(patterns),block_size):
        block=np.ascontiguousarray(patterns[start:start+block_size])
        pairs=(block@block.transpose(0,2,1))[:,i,j]
        fisher[start:start+len(block)]=np.arctanh(np.clip(pairs,-1+1e-12,1-1e-12)).mean(axis=1)
    return raw,fisher
def effect(high,low,seed=2026,bootstrap=10000):
    a,b=np.asarray(high,float),np.asarray(low,float)
    d=a-b;n=len(d)
    if n<3 or not np.isfinite(d).all():raise ValueError('Insufficient finite subject contrasts')
    mean=d.mean();sd=d.std(ddof=1);se=sd/np.sqrt(n)
    test=stats.ttest_1samp(d,0)
    ci=stats.t.interval(.95,n-1,loc=mean,scale=se)
    boot=np.random.default_rng(seed).choice(d,(bootstrap,n),replace=True).mean(axis=1)
    bci=np.quantile(boot,[.025,.975])
    return dict(n=n,df=n-1,mean_high=a.mean(),sd_high=a.std(ddof=1),mean_low=b.mean(),sd_low=b.std(ddof=1),
                difference=mean,difference_sd=sd,t=test.statistic,p=test.pvalue,dz=mean/sd,
                ci_low=ci[0],ci_high=ci[1],bootstrap_ci_low=bci[0],bootstrap_ci_high=bci[1],
                high_greater_count=int((d>0).sum()),shapiro_difference_p=stats.shapiro(d).pvalue)
def factorial(high,low):
    a,b=np.asarray(high),np.asarray(low)
    contrasts=[a.mean(1)-b.mean(1),(a[:,1]+b[:,1]-a[:,0]-b[:,0])/2,
               (a[:,1]-b[:,1])-(a[:,0]-b[:,0])]
    rows=[]
    for name,d in zip(['condition','window','condition_x_window'],contrasts):
        r=effect(d,np.zeros(len(d)))
        r.update(test=name,F=r['t']**2,df1=1,df2=r['df'],partial_eta_squared=r['t']**2/(r['t']**2+r['df']))
        rows.append(r)
    return rows
def _clusters(t,threshold,adjacency=None):
    clusters=[]
    for sign in [1,-1]:
        mask=t*sign>threshold
        if adjacency is None:
            labels,n=ndimage.label(mask)
            groups=[np.flatnonzero(labels==k) for k in range(1,n+1)]
        else:
            remaining=set(np.flatnonzero(mask));groups=[]
            while remaining:
                todo=[remaining.pop()];group=[]
                while todo:
                    node=todo.pop();group.append(node)
                    neighbors=set(np.flatnonzero(adjacency[node]))&remaining
                    remaining-=neighbors;todo.extend(neighbors)
                groups.append(np.array(sorted(group)))
        for g in groups:clusters.append((g,float(abs(t[g].sum())),sign))
    return clusters
def cluster_permutation(differences,permutations=10000,seed=2026,adjacency=None):
    d=np.asarray(differences,float);n=len(d)
    if not np.isfinite(d).all():raise ValueError('Nonfinite cluster data')
    threshold=stats.t.ppf(.975,n-1)
    observed=stats.ttest_1samp(d,0,axis=0).statistic
    clusters=_clusters(observed,threshold,adjacency)
    rng=np.random.default_rng(seed);null=[]
    sumsq=(d*d).sum(axis=0)
    for start in range(0,permutations,256):
        k=min(256,permutations-start)
        means=(rng.choice([-1.,1.],(k,n))@d)/n
        var=np.maximum((sumsq[None,:]-n*means**2)/(n-1),1e-30)
        ts=means/np.sqrt(var/n)
        for t in ts:
            c=_clusters(t,threshold,adjacency)
            null.append(max([v[1] for v in c],default=0.))
    null=np.array(null)
    output=[dict(indices=g.tolist(),mass=mass,sign=sign,p=(1+int((null>=mass).sum()))/(permutations+1))
            for g,mass,sign in clusters]
    return dict(n=n,permutations=permutations,seed=seed,cluster_forming_threshold=threshold,
                two_sided=True,correction='maximum absolute cluster mass over both signs',clusters=output),observed,null
def fft_itpc(epochs):
    if epochs.shape[-1]!=600:raise ValueError('FFT input must have exactly 600 samples')
    f=np.fft.rfft(epochs,axis=-1)[...,[1,2]]
    if np.any(np.abs(f)<1e-30):raise ValueError('Zero-amplitude FFT coefficient')
    unit=f/np.abs(f)
    return abs(unit.mean(axis=0)),unit
