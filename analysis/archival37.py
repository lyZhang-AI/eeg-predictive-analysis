from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from numerics import similarity,effect,factorial
from project_paths import DATA_ROOT as BASE, RESULTS as OUT, ANALYSIS_CHANNELS, CONTINUOUS_DIR
def main():
    rows=[];sources=[]
    for f in sorted(CONTINUOUS_DIR.glob('*.set')):
        for condition,folder in [('High','_PrAN1_4'),('Low','_PrAN2_4')]:
            path=BASE/folder/f.name;e=loadmat(path,simplify_cells=True)
            if (int(e['nbchan']),int(e['pnts']))!=(ANALYSIS_CHANNELS,400):raise ValueError('Unexpected epoch dimensions')
            shape=(ANALYSIS_CHANNELS,400,int(e['trials']))
            if isinstance(e['data'],str):
                p=path.parent/Path(e['data'].replace('\\','/')).name
                if p.stat().st_size!=np.prod(shape)*4:raise ValueError('FDT size mismatch')
                x=np.memmap(p,dtype='<f4',mode='r',shape=shape,order='F')
            else:x=np.asarray(e['data'])
            r,z=similarity(np.moveaxis(x,2,0));times=float(e['xmin'])+np.arange(400)/float(e['srate'])
            row=dict(subject=f.name.split()[0],condition=condition,n_trials=shape[2])
            for name,start,end in [('prebeat',1.,1.2),('early',.7,.9)]:
                mask=(times>=start-1e-10)&(times<end-1e-10)
                if mask.sum()!=100:raise ValueError('Window not 100 samples')
                row[f'{name}_r']=r[mask].mean();row[f'{name}_z']=z[mask].mean()
            rows.append(row);sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    table=pd.DataFrame(rows);table.to_csv(OUT/'archival37_subject_metrics.csv',index=False)
    p=table.pivot(index='subject',columns='condition');effects=[];anovas=[]
    for unit in ['r','z']:
        a=np.column_stack([p[f'{w}_{unit}']['High'] for w in ['early','prebeat']])
        b=np.column_stack([p[f'{w}_{unit}']['Low'] for w in ['early','prebeat']])
        effects.append(dict(analysis='archival37_primary',unit=unit,**effect(a[:,1],b[:,1])))
        effects.append(dict(analysis='archival37_High_prebeat_minus_early',unit=unit,**effect(a[:,1],a[:,0])))
        anovas.extend([dict(unit=unit,**v) for v in factorial(a,b)])
    pd.DataFrame(effects).to_csv(OUT/'archival37_effect_sizes.csv',index=False)
    pd.DataFrame(anovas).to_csv(OUT/'archival37_window_anova.csv',index=False)
    (OUT/'archival37_metadata.json').write_text(json.dumps(dict(status='ARCHIVED_EPOCH_RSA',
        n_subjects=37,channels=ANALYSIS_CHANNELS,stored_time_s=[.4,1.198],new_baseline=False,new_rejection=False,
        source_files=sources),indent=2),encoding='utf-8')
    print('Completed 37-subject archived-epoch sensitivity, both raw r and Fisher z')
if __name__=='__main__':main()
