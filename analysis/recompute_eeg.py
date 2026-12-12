from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy import stats
from scipy.spatial import Delaunay
from statsmodels.stats.multitest import multipletests
from numerics import similarity,effect,factorial,fft_itpc,cluster_permutation
from project_paths import DATA_ROOT as BASE, RESULTS as OUT, ANALYSIS_CHANNELS, CONTINUOUS_DIR, SUBJECT_COUNT
CONDITIONS={'High':['1','2','3','4'],'Low':['7','8','9','10']}
TIMES=np.arange(-100,900)/500
WINDOWS={'prebeat':(1.,1.2),'early':(.7,.9),'early_robustness':(.2,.4)}
def load(path):
    e=loadmat(path,simplify_cells=True);e=e.get('EEG',e)
    if int(e['trials'])!=1 or float(e['srate'])!=500:raise ValueError('Expected continuous 500 Hz EEG')
    if isinstance(e['data'],str):
        p=path.parent/Path(e['data'].replace('\\','/')).name
        shape=(int(e['nbchan']),int(e['pnts']))
        if p.stat().st_size!=np.prod(shape)*4:raise ValueError('FDT byte count mismatch')
        data=np.memmap(p,dtype='<f4',mode='r',shape=shape,order='F')
    else:data=np.asarray(e['data'])
    ev=[dict(v,type=str(v['type']).strip(),latency=float(v['latency'])-1,source_event_index=i+1)
        for i,v in enumerate(e['event'])]
    return e,data,ev
def extract(path):
    e,data,ev=load(path)
    if int(e['nbchan'])!=ANALYSIS_CHANNELS:raise ValueError('Detected channel count changed; inspect inventory')
    boundaries=np.array([v['latency'] for v in ev if v['type']=='boundary'])
    codes={'boundary',*sum(CONDITIONS.values(),[])}
    relevant=[v for v in ev if v['type'] in codes]
    target={v[2]:k for k,v in CONDITIONS.items()}
    batches={c:dict(epochs=[],music_baseline_epochs=[]) for c in CONDITIONS};qc=[]
    for pos,v in enumerate(relevant):
        condition=target.get(v['type'])
        if condition is None:continue
        row=dict(subject=path.name.split()[0],condition=condition,source_event_index=v['source_event_index'],
                 urevent=str(v.get('urevent','')),included=False,reason='',music_baseline_available=False)
        if pos<2 or pos+1>=len(relevant):row['reason']='incomplete_sequence';qc.append(row);continue
        seq=relevant[pos-2:pos+2]
        if [q['type'] for q in seq]!=CONDITIONS[condition]:row['reason']='marker_order';qc.append(row);continue
        gaps=np.diff([q['latency'] for q in seq])/500
        row['bar3_to_4_s']=gaps[-1]
        if np.any(abs(gaps-1.2)>.05):row['reason']='timing_outlier';qc.append(row);continue
        anchor=int(np.floor(v['latency']+.5));ix=anchor+np.arange(-100,900)
        if ix[0]<0 or ix[-1]>=data.shape[1]:row['reason']='recording_edge';qc.append(row);continue
        if np.any((boundaries>ix[0])&(boundaries<=ix[-1])):row['reason']='boundary';qc.append(row);continue
        x=np.asarray(data[:,ix],float);x-=x[:,:100].mean(axis=1,keepdims=True)
        row['peak_baseline_corrected_uv']=abs(x).max()
        if not np.isfinite(x).all():row['reason']='nonfinite';qc.append(row);continue
        if abs(x).max()>70:row['reason']='new_70uv_rejection';qc.append(row);continue
        if np.any(x.std(axis=0)<1e-14):row['reason']='constant_topography';qc.append(row);continue
        first=int(np.floor(seq[0]['latency']+.5));bi=np.arange(first-100,first)
        alt=None
        if bi[0]>=0 and not np.any((boundaries>bi[0])&(boundaries<=bi[-1])):
            alt=np.asarray(data[:,ix],float)-np.asarray(data[:,bi],float).mean(axis=1,keepdims=True)
            row['music_baseline_available']=True
        batches[condition]['epochs'].append(x)
        batches[condition]['music_baseline_epochs'].append(alt)
        row.update(included=True,reason='included');qc.append(row)
    return e,batches,qc
def main():
    (OUT/'subject_timecourses').mkdir(exist_ok=True)
    rows=[];qc=[];timecourses=[];itpc_rows=[];temporal=[];excluded=[]
    paths=sorted(CONTINUOUS_DIR.glob('*.set'))
    if len(paths)!=SUBJECT_COUNT:raise ValueError(f'Expected {SUBJECT_COUNT} continuous SET inputs in {CONTINUOUS_DIR}')
    meta=[];labels=None;chans=None
    for index,path in enumerate(paths):
        e,batches,subject_qc=extract(path);qc.extend(subject_qc)
        sid=path.name.split()[0];counts={c:len(b['epochs']) for c,b in batches.items()}
        print(f'{index+1}/{len(paths)} {sid} {counts}',flush=True)
        meta.append(dict(subject=sid,set_path=str(path),set_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        current=[c['labels'] for c in e['chanlocs']]
        if labels is None:labels=current;chans=e['chanlocs']
        if labels!=current:raise ValueError('Channel order changed')
        if min(counts.values())<2:excluded.append(dict(subject=sid,**counts));continue
        units={};cache={'times_s':TIMES};subject_tc={};subject_temporal={}
        balanced_n=min(counts.values())
        for ci,(condition,batch) in enumerate(batches.items()):
            x=np.stack(batch['epochs']);n=len(x)
            raw_r,raw_z=similarity(x)
            induced=x-x.mean(axis=0,keepdims=True)
            induced_r,induced_z=similarity(induced)
            rng=np.random.default_rng(2026+int(sid[3:]))
            choice=rng.choice(n,balanced_n,replace=False)
            balanced=x[choice];balanced-=balanced.mean(axis=0,keepdims=True)
            balanced_r,balanced_z=similarity(balanced)
            temporal_r,temporal_z=similarity(x[:,:,100:700],axis=2)
            subject_temporal[condition]=dict(r=temporal_r,z=temporal_z)
            itpc,u=fft_itpc(x[:,:,100:700]);units[condition]=u
            scopes={'whole_scalp':np.arange(ANALYSIS_CHANNELS),'Fz_FCz_Cz':np.array([labels.index(c) for c in ['FZ','FCZ','CZ']])}
            for scope,indices in scopes.items():
                for fi,freq in enumerate(['bar','beat']):
                    itpc_rows.append(dict(subject=sid,condition=condition,scope=scope,frequency=freq,
                                          hz=[5/6,5/3][fi],itpc=itpc[indices,fi].mean(),n_trials=n))
            row=dict(subject=sid,condition=condition,n_trials=n,balanced_n=balanced_n,
                     induced_approx_equal_norm_negative_bias=-1/(n-1))
            for variant,r,z in [('original',raw_r,raw_z),('induced',induced_r,induced_z),('induced_balanced',balanced_r,balanced_z)]:
                cache[f'{condition}_{variant}_r']=r;cache[f'{condition}_{variant}_z']=z
                for name,(a,b) in WINDOWS.items():
                    mask=(TIMES>=a)&(TIMES<b)
                    if mask.sum()!=100:raise ValueError('Non-100-sample window')
                    row[f'{variant}_{name}_r']=r[mask].mean();row[f'{variant}_{name}_z']=z[mask].mean()
            alt=batch['music_baseline_epochs']
            common=[i for i,v in enumerate(alt) if v is not None]
            row['music_baseline_n']=len(common)
            if len(common)>=2:
                ar,az=similarity(np.stack([alt[i] for i in common]))
                cr,cz=similarity(x[common])
                mask=(TIMES>=1)&(TIMES<1.2)
                for unit,aval,cval in [('r',ar,cr),('z',az,cz)]:
                    row[f'music_baseline_prebeat_{unit}']=aval[mask].mean()
                    row[f'bar3_baseline_common_prebeat_{unit}']=cval[mask].mean()
            rows.append(row);subject_tc[condition]=cache
        rng=np.random.default_rng(2026+int(sid[3:]))
        for condition,u in units.items():
            m=np.mean([abs(u[rng.choice(len(u),balanced_n,replace=False)].mean(axis=0)) for _ in range(200)],axis=0)
            for r in itpc_rows:
                if r['subject']==sid and r['condition']==condition:
                    ix=scopes[r['scope']];fi=['bar','beat'].index(r['frequency'])
                    r['itpc_trial_matched']=m[ix,fi].mean();r['matched_trials']=balanced_n
        np.savez_compressed(OUT/'subject_timecourses'/f'{sid}.npz',**cache)
        timecourses.append(cache);temporal.append(subject_temporal)
        pd.DataFrame(rows).to_csv(OUT/'eeg_subject_metrics.csv',index=False)
    pd.DataFrame(qc).to_csv(OUT/'new_epoch_trial_qc.csv',index=False)
    pd.DataFrame(itpc_rows).to_csv(OUT/'itpc_subject_metrics.csv',index=False)
    pd.DataFrame(excluded,columns=['subject','High','Low']).to_csv(OUT/'new_epoch_exclusions.csv',index=False)
    pd.DataFrame(chans).to_csv(OUT/'channel_locations.csv',index=False)
    (OUT/'reanalysis_metadata.json').write_text(json.dumps(dict(status='EEG_REANALYSIS',
        roster=str(CONTINUOUS_DIR),source_files=meta,channels=labels,fs=500,
        epoch_s=[-.2,1.8],baseline_s=[-.2,0],threshold_uv=70,time_windows='half open, 100 samples per 200 ms',
        itpc='600 samples from bar3; rectangular FFT; bins 1 and 2; magnitude after trial averaging unit phase then electrode average',
        induced='subtract in-sample per-condition ERP; residual trials dependent; negative bias depends on trial count',
        temporal='0-1200 ms temporal RSA'),indent=2),encoding='utf-8')
    analyze(pd.DataFrame(rows),pd.DataFrame(itpc_rows),timecourses,temporal,labels,chans)
def analyze(table,itpc,timecourses,temporal,labels,chans):
    paired=table.pivot(index='subject',columns='condition')
    get=lambda name,c:paired[name][c].to_numpy()
    effects=[];anovas=[]
    for unit in ['r','z']:
        for variant in ['original','induced','induced_balanced','music_baseline','bar3_baseline_common']:
            name=f'{variant}_prebeat_{unit}'
            if name in paired:
                effects.append(dict(analysis=variant,unit=unit,**effect(get(name,'High'),get(name,'Low'))))
        for early in ['early','early_robustness']:
            a=np.column_stack([get(f'original_{early}_{unit}','High'),get(f'original_prebeat_{unit}','High')])
            b=np.column_stack([get(f'original_{early}_{unit}','Low'),get(f'original_prebeat_{unit}','Low')])
            for row in factorial(a,b):anovas.append(dict(unit=unit,reference=early,**row))
            effects.append(dict(analysis=f'High_prebeat_minus_{early}',unit=unit,**effect(a[:,1],a[:,0])))
    pd.DataFrame(effects).to_csv(OUT/'eeg_effect_sizes.csv',index=False)
    anovas=pd.DataFrame(anovas)
    anovas['p_holm']=multipletests(anovas.p,method='holm')[1]
    anovas.to_csv(OUT/'rsa_window_anova.csv',index=False)
    itests=[];associations=[]
    rsa_diff=get('original_prebeat_r','High')-get('original_prebeat_r','Low')
    for (scope,freq),group in itpc.groupby(['scope','frequency']):
        p=group.pivot(index='subject',columns='condition')
        if list(p.index)!=list(paired.index):raise ValueError('Subject alignment mismatch')
        for metric in ['itpc','itpc_trial_matched']:
            hi=p[metric]['High'].to_numpy();lo=p[metric]['Low'].to_numpy();delta=hi-lo
            itests.append(dict(scope=scope,frequency=freq,metric=metric,**effect(hi,lo)))
            corr=stats.pearsonr(delta,rsa_diff);ci=corr.confidence_interval()
            sr=stats.spearmanr(delta,rsa_diff)
            design=np.column_stack([np.ones(len(delta)),delta]);coef=np.linalg.lstsq(design,rsa_diff,rcond=None)[0]
            residual=rsa_diff-design@coef;df=len(delta)-2
            cov=(residual@residual)/df*np.linalg.inv(design.T@design)
            t=coef/np.sqrt(np.diag(cov))
            associations.append(dict(scope=scope,frequency=freq,metric=metric,n=len(delta),r=corr.statistic,p=corr.pvalue,
                ci_low=ci.low,ci_high=ci.high,spearman_r=sr.statistic,spearman_p=sr.pvalue,
                ols_rsa_difference_intercept=coef[0],ols_intercept_p=2*stats.t.sf(abs(t[0]),df),
                ols_itpc_slope=coef[1],ols_slope_p=2*stats.t.sf(abs(t[1]),df),df=df,
                regression_interpretation='descriptive difference-score regression; not a causal test'))
    itests=pd.DataFrame(itests);associations=pd.DataFrame(associations)
    for df in [itests,associations]:
        df['p_holm']=multipletests(df.p,method='holm')[1]
    itests.to_csv(OUT/'itpc_paired_tests.csv',index=False);associations.to_csv(OUT/'itpc_rsa_associations.csv',index=False)
    tested=(TIMES>=0)&(TIMES<1.8)
    for variant in ['original','induced','induced_balanced']:
        d=np.stack([v[f'High_{variant}_r']-v[f'Low_{variant}_r'] for v in timecourses])[:,tested]
        result,t,null=cluster_permutation(d)
        for cluster in result['clusters']:
            ts=TIMES[tested][cluster['indices']];cluster.update(start_ms=ts[0]*1000,end_ms=ts[-1]*1000)
        result['unit']='raw Pearson r';result['analysis']=variant
        (OUT/f'{variant}_time_cluster_permutation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        np.savez_compressed(OUT/f'{variant}_time_cluster_details.npz',times_s=TIMES[tested],t=t,null_max_mass=null)
        print(f'{variant} time clusters: {len(result["clusters"])}',flush=True)
    theta=np.radians([float(c['theta']) for c in chans]);radius=np.array([float(c['radius']) for c in chans])
    xy=np.column_stack([radius*np.sin(theta),radius*np.cos(theta)])
    adjacency=np.zeros((len(labels),len(labels)),bool)
    for tri in Delaunay(xy).simplices:
        for i in tri:
            for j in tri:
                if i!=j:adjacency[i,j]=True
    a=np.stack([v['High']['r'] for v in temporal]);b=np.stack([v['Low']['r'] for v in temporal])
    cluster,t,null=cluster_permutation(a-b,adjacency=adjacency)
    for c in cluster['clusters']:c['electrodes']=[labels[i] for i in c['indices']]
    cluster.update(status='TEMPORAL_ELECTRODE_CLUSTER',temporal_window_s=[0,1.2],
                   adjacency='Delaunay triangulation of stored EEGLAB polar positions')
    (OUT/'new_temporal_electrode_clusters.json').write_text(json.dumps(cluster,indent=2),encoding='utf-8')
    np.savez_compressed(OUT/'new_temporal_rsa.npz',high_r=a,low_r=b,high_z=np.stack([v['High']['z'] for v in temporal]),
        low_z=np.stack([v['Low']['z'] for v in temporal]),t=t,null_max_mass=null,xy=xy,adjacency=adjacency,labels=labels,subjects=paired.index.to_numpy(dtype=str))
    qc=pd.read_csv(OUT/'new_epoch_trial_qc.csv')
    q=qc.groupby(['subject','condition']).agg(total_candidates=('included','size'),kept=('included','sum'))
    q['new_70uv_rejection_count']=qc.assign(rejected=qc.reason.eq('new_70uv_rejection')).groupby(['subject','condition']).rejected.sum()
    q['new_70uv_rejection_fraction']=q.new_70uv_rejection_count/q.total_candidates
    q.to_csv(OUT/'new_rejection_and_trial_counts.csv')
    print('Completed all computable EEG analyses',flush=True)
if __name__=='__main__':main()
