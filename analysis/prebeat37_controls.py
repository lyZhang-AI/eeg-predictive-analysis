from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from recompute_eeg import load,BASE,CONDITIONS
from numerics import similarity,effect,factorial,fft_itpc,cluster_permutation
from project_paths import RESULTS, ANALYSIS_CHANNELS, CONTINUOUS_DIR, SUBJECT_COUNT
OUT=RESULTS/"prebeat37"
TIMES=np.arange(-100,600)/500
def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(status='PREBEAT_CONTROL_ANALYSIS',
        rationale='Prebeat tests do not select trials on post-critical-beat EEG amplitudes.',
        threshold_uv=70,rejection_interval_ms=[-200,1200],interval_end_exclusive=True,
        baseline_ms=[-200,0],fs=500,channels=ANALYSIS_CHANNELS,roster=str(CONTINUOUS_DIR),
        primary_test='condition-by-window interaction of raw Pearson r, prebeat [1000,1200) versus [700,900)',
        supplementary='Fisher z, [200,400) comparison, ITPC and ERP-subtracted controls')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    if len(list(CONTINUOUS_DIR.glob('*.set')))!=SUBJECT_COUNT:raise ValueError('Incomplete continuous participant roster')
    metrics=[];itpc=[];qc=[];curves=[]
    for index,path in enumerate(sorted(CONTINUOUS_DIR.glob('*.set'))):
        sid=path.name.split()[0];e,data,events=load(path)
        labels=[v['labels'] for v in e['chanlocs']]
        if len(labels)!=ANALYSIS_CHANNELS:raise ValueError('Unexpected channel count')
        boundary=np.array([v['latency'] for v in events if v['type']=='boundary'])
        accepted={c:[] for c in CONDITIONS};codes={'boundary',*sum(CONDITIONS.values(),[])}
        relevant=[v for v in events if v['type'] in codes];anchors={v[2]:c for c,v in CONDITIONS.items()}
        for pos,v in enumerate(relevant):
            condition=anchors.get(v['type'])
            if condition is None:continue
            row=dict(subject=sid,condition=condition,source_event_index=v['source_event_index'],included=False,reason='')
            if pos<2 or pos+1>=len(relevant):row['reason']='sequence_edge';qc.append(row);continue
            seq=relevant[pos-2:pos+2]
            if [q['type'] for q in seq]!=CONDITIONS[condition]:row['reason']='sequence_order';qc.append(row);continue
            gaps=np.diff([q['latency'] for q in seq])/500
            row['bar3_to_4_s']=gaps[-1]
            if np.any(abs(gaps-1.2)>.05):row['reason']='timing_outlier';qc.append(row);continue
            anchor=int(np.floor(v['latency']+.5));ix=anchor+np.arange(-100,600)
            if ix[0]<0 or ix[-1]>=data.shape[1] or np.any((boundary>ix[0])&(boundary<=ix[-1])):
                row['reason']='boundary_or_recording_edge';qc.append(row);continue
            x=np.asarray(data[:,ix],float);x-=x[:,:100].mean(1,keepdims=True)
            row['peak_prebeat_uv']=abs(x).max()
            if not np.isfinite(x).all() or abs(x).max()>70:row['reason']='prebeat_70uv';qc.append(row);continue
            accepted[condition].append(x);row.update(included=True,reason='included');qc.append(row)
        counts={c:len(x) for c,x in accepted.items()}
        if min(counts.values())<2:raise ValueError(f'{sid} still lacks two trials: {counts}; do not force N37')
        matched_n=min(counts.values());units={};subject_curves={}
        for condition,values in accepted.items():
            x=np.stack(values);r,z=similarity(x);res=x-x.mean(0,keepdims=True);ir,iz=similarity(res)
            rng=np.random.default_rng(2026+int(sid[3:]))
            subset=x[rng.choice(len(x),matched_n,replace=False)]
            br,bz=similarity(subset-subset.mean(0,keepdims=True))
            subject_curves[condition]=dict(r=r,z=z,induced_r=ir,induced_z=iz,balanced_induced_r=br,balanced_induced_z=bz)
            row=dict(subject=sid,condition=condition,n_trials=len(x),matched_n=matched_n)
            for name,a,b in [('prebeat',1,1.2),('early',.7,.9),('early200',.2,.4)]:
                mask=(TIMES>=a)&(TIMES<b)
                for unit,v in [('r',r),('z',z)]:row[f'{name}_{unit}']=v[mask].mean()
            mask=(TIMES>=1)&(TIMES<1.2)
            for name,v in [('induced_r',ir),('induced_z',iz),('balanced_induced_r',br),('balanced_induced_z',bz)]:row[name]=v[mask].mean()
            metrics.append(row)
            values,u=fft_itpc(x[:,:,100:700]);units[condition]=u
            for scope,ix in [('whole_scalp',np.arange(ANALYSIS_CHANNELS)),('Fz_FCz_Cz',[labels.index(c) for c in ['FZ','FCZ','CZ']])]:
                for fi,f in enumerate(['bar','beat']):
                    itpc.append(dict(subject=sid,condition=condition,scope=scope,frequency=f,raw=values[ix,fi].mean()))
        rng=np.random.default_rng(2026+int(sid[3:]))
        for condition,u in units.items():
            matched=np.mean([abs(u[rng.choice(len(u),matched_n,replace=False)].mean(0)) for _ in range(200)],axis=0)
            for row in itpc:
                if row['subject']==sid and row['condition']==condition:
                    ix=np.arange(ANALYSIS_CHANNELS) if row['scope']=='whole_scalp' else [labels.index(c) for c in ['FZ','FCZ','CZ']]
                    row['matched']=matched[ix,['bar','beat'].index(row['frequency'])].mean()
        curves.append(subject_curves)
        print(f'{index+1}/37 {sid} {counts}',flush=True)
    table=pd.DataFrame(metrics);phase=pd.DataFrame(itpc)
    table.to_csv(OUT/'subject_metrics.csv',index=False);phase.to_csv(OUT/'itpc_subject_metrics.csv',index=False)
    pd.DataFrame(qc).to_csv(OUT/'trial_qc.csv',index=False)
    p=table.pivot(index='subject',columns='condition')
    if len(p)!=37:raise ValueError('Unexpected sample count')
    get=lambda col,c:p[col][c].to_numpy()
    effects=[];anovas=[]
    for unit in ['r','z']:
        for measure in ['prebeat','induced','balanced_induced']:
            effects.append(dict(analysis=measure,unit=unit,**effect(get(f'{measure}_{unit}','High'),get(f'{measure}_{unit}','Low'))))
        for early in ['early','early200']:
            a=np.column_stack([get(f'{early}_{unit}','High'),get(f'prebeat_{unit}','High')])
            b=np.column_stack([get(f'{early}_{unit}','Low'),get(f'prebeat_{unit}','Low')])
            anovas.extend(dict(unit=unit,reference=early,**v) for v in factorial(a,b))
            effects.append(dict(analysis=f'High_prebeat_minus_{early}',unit=unit,**effect(a[:,1],a[:,0])))
    pd.DataFrame(effects).to_csv(OUT/'effects.csv',index=False)
    anovas=pd.DataFrame(anovas);anovas['p_holm']=multipletests(anovas.p,method='holm')[1]
    anovas.to_csv(OUT/'anova.csv',index=False)
    tests=[];associations=[]
    d=get('prebeat_r','High')-get('prebeat_r','Low')
    for (scope,freq),group in phase.groupby(['scope','frequency']):
        a=group.pivot(index='subject',columns='condition')
        if list(a.index)!=list(p.index):raise ValueError('Subject mismatch')
        for measure in ['raw','matched']:
            hi=a[measure]['High'].to_numpy();lo=a[measure]['Low'].to_numpy()
            tests.append(dict(scope=scope,frequency=freq,metric=measure,**effect(hi,lo)))
            cor=stats.pearsonr(hi-lo,d);ci=cor.confidence_interval()
            associations.append(dict(scope=scope,frequency=freq,metric=measure,n=len(d),r=cor.statistic,p=cor.pvalue,ci_low=ci.low,ci_high=ci.high))
    tests=pd.DataFrame(tests);associations=pd.DataFrame(associations)
    for frame in [tests,associations]:frame['p_holm']=multipletests(frame.p,method='holm')[1]
    tests.to_csv(OUT/'itpc_tests.csv',index=False);associations.to_csv(OUT/'associations.csv',index=False)
    valid=TIMES>=0
    for kind in ['r','induced_r','balanced_induced_r']:
        delta=np.stack([c['High'][kind]-c['Low'][kind] for c in curves])[:,valid]
        cluster,ts,null=cluster_permutation(delta)
        for c in cluster['clusters']:
            c['start_ms']=TIMES[valid][c['indices'][0]]*1000;c['end_ms']=TIMES[valid][c['indices'][-1]]*1000
        (OUT/f'{kind}_clusters.json').write_text(json.dumps(cluster,indent=2),encoding='utf-8')
    result=dict(protocol=protocol,n=37,effects=effects,anova=anovas.to_dict('records'),itpc=tests.to_dict('records'),associations=associations.to_dict('records'))
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Completed N37 prebeat controls')
if __name__=='__main__':main()
