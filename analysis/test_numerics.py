import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.anova import AnovaRM
from numerics import similarity,factorial,fft_itpc,cluster_permutation
def test_raw_and_fisher_units_are_separately_computed():
    x=np.random.default_rng(1).normal(size=(6,8,15))
    r,z=similarity(x)
    ref=np.array([np.corrcoef(x[:,:,t])[np.triu_indices(6,1)] for t in range(15)])
    np.testing.assert_allclose(r,ref.mean(1),atol=1e-14)
    np.testing.assert_allclose(z,np.arctanh(ref).mean(1),atol=1e-14)
    assert not np.allclose(np.tanh(z),r)
def test_anova_within_subject_contrasts_match_reference():
    x=np.random.default_rng(4).normal(size=(12,2,2))
    d=pd.DataFrame([dict(subject=s,condition=c,window=w,value=x[s,c,w]) for s in range(12) for c in range(2) for w in range(2)])
    reference=AnovaRM(d,'value','subject',within=['condition','window']).fit().anova_table
    actual=factorial(x[:,0],x[:,1])
    np.testing.assert_allclose([v['F'] for v in actual],reference['F Value'],atol=1e-12)
def test_fft_exact_bins_and_phase_only_amplitude_invariance():
    t=np.arange(600)/500
    rng=np.random.default_rng(1)
    phase=np.arange(20)*2*np.pi/20
    x=np.sin(2*np.pi*(5/6)*t)[None,None,:]*np.arange(1,21)[:,None,None]
    itpc,_=fft_itpc(x)
    np.testing.assert_allclose(itpc[0,0],1,atol=1e-14)
    x=np.sin(2*np.pi*(5/6)*t[None,None,:]+phase[:,None,None])
    assert fft_itpc(x)[0][0,0]<1e-12
def test_cluster_swap_invariance_and_known_signal():
    d=np.random.default_rng(2).normal(size=(16,30));d[:,10:16]+=2
    a,t,null=cluster_permutation(d,permutations=127)
    b,bt,bnull=cluster_permutation(-d,permutations=127)
    np.testing.assert_allclose(null,bnull,atol=1e-10)
    assert any(c['p']<.05 and 12 in c['indices'] for c in a['clusters'])
def test_erp_subtraction_can_force_negative_similarity():
    x=np.eye(5)[:,:,None];x=x-x.mean(0,keepdims=True)
    r,_=similarity(x)
    np.testing.assert_allclose(r,-1/4)
