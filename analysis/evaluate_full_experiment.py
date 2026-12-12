from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from experiment_io import digest, write_json
from train_full_experiment import metrics

def paired_comparison(values, permutations=10000, seed=2026):
    x = np.asarray(values, dtype=float)
    if len(x) < 3 or not np.isfinite(x).all():
        raise ValueError('At least three finite participant contrasts are required')
    rng = np.random.default_rng(seed)
    count = 0
    for start in range(0, permutations, 1000):
        size = min(1000, permutations - start)
        null = (rng.choice([-1.0, 1.0], size=(size, len(x))) * x).mean(axis=1)
        count += int((np.abs(null) >= abs(x.mean())).sum())
    bootstrap = rng.choice(x, size=(10000, len(x)), replace=True).mean(axis=1)
    ci = np.quantile(bootstrap, [0.025, 0.975])
    sd = float(x.std(ddof=1))
    return dict(n=len(x), difference=float(x.mean()), ci_low=float(ci[0]), ci_high=float(ci[1]),
                dz=float(x.mean() / sd) if sd > 0 else None,
                p_signflip=(count + 1) / (permutations + 1), permutations=permutations, seed=seed)

def gather(c):
    root = Path(c['results_dir'])
    mpath = Path(c['dataset_dir']) / 'manifest.csv'
    manifest = pd.read_csv(mpath, dtype={'sample_id': str, 'subject': str, 'template_id': str, 'stimulus_id': str})
    run = json.loads((root / 'run_config.json').read_text(encoding='utf-8'))
    if digest(mpath) != run['manifest_sha256']:
        raise ValueError('Manifest changed after training')
    parts = [pd.read_csv(p, dtype={'sample_id': str, 'subject': str, 'template_id': str, 'stimulus_id': str})
             for p in sorted((root / 'runs').glob('*/seed*/*/predictions.csv'))]
    if not parts:
        raise FileNotFoundError('No predictions found')
    table = pd.concat(parts, ignore_index=True)
    split = json.loads((root / 'splits.json').read_text(encoding='utf-8'))
    reference = manifest.set_index('sample_id')
    for protocol in run['protocols']:
        expected = set(split['coverage'][protocol]['test_sample_ids'])
        fold_lookup = {sid: (fold['fold_id'], fold['outer_fold']) for fold in split['folds']
                       if fold['protocol'] == protocol for sid in fold['sample_ids']['test']}
        for name in run['protocol_models'][protocol]:
            for seed in run['seeds']:
                group = table[(table.protocol == protocol) & (table.model == name) & (table.seed == seed)]
                if group.sample_id.duplicated().any() or set(group.sample_id) != expected:
                    raise ValueError(f'Incomplete or repeated held-out coverage: {protocol}, {name}, seed {seed}')
                if any((row.fold_id, row.outer_fold) != fold_lookup[row.sample_id] for row in group.itertuples()):
                    raise ValueError('Prediction fold assignment differs from the exported split')
                aligned = reference.loc[group.sample_id]
                for column in ['subject', 'template_id', 'stimulus_id', 'label']:
                    if not np.array_equal(group[column].astype(str).to_numpy(), aligned[column].astype(str).to_numpy()):
                        raise ValueError('Prediction identity mismatch')
    if not np.isfinite(table.score).all() or not table.score.between(0, 1).all():
        raise ValueError('Invalid held-out probabilities')
    return table, run

def evaluate(c):
    table, run = gather(c)
    root = Path(c['results_dir'])
    table.to_csv(root / 'heldout_predictions.csv', index=False)
    keys = ['protocol', 'model', 'fold_id', 'outer_fold', 'sample_id', 'subject', 'template_id', 'stimulus_id', 'label']
    ensemble = table.groupby(keys, as_index=False)[['score', 'target_uncertainty', 'predicted_uncertainty']].mean()
    fold_rows = []
    for (protocol, model, fold_id, outer), group in ensemble.groupby(['protocol', 'model', 'fold_id', 'outer_fold']):
        fold_rows.append(dict(protocol=protocol, model=model, fold_id=fold_id, outer_fold=int(outer),
                              **metrics(group.label, group.score)))
    fold_metrics = pd.DataFrame(fold_rows)
    fold_metrics.to_csv(root / 'fold_metrics.csv', index=False)
    rows = []
    for (protocol, model, seed, subject), group in table.groupby(['protocol', 'model', 'seed', 'subject']):
        rows.append(dict(protocol=protocol, model=model, seed=seed, subject=subject, **metrics(group.label, group.score)))
    pd.DataFrame(rows).to_csv(root / 'participant_seed_metrics.csv', index=False)
    rows = []
    correlations = []
    for (protocol, model, subject), group in ensemble.groupby(['protocol', 'model', 'subject']):
        rows.append(dict(protocol=protocol, model=model, subject=subject, **metrics(group.label, group.score)))
        predicted = group.predicted_uncertainty.to_numpy()
        target = group.target_uncertainty.to_numpy()
        if len(group) >= 3 and np.isfinite(predicted).all() and np.std(predicted) > 0 and np.std(target) > 0:
            r = stats.pearsonr(target, predicted)
            correlations.append(dict(protocol=protocol, model=model, subject=subject, r=float(r.statistic), p=float(r.pvalue)))
    participants = pd.DataFrame(rows)
    participants.to_csv(root / 'participant_metrics.csv', index=False)
    pd.DataFrame(correlations).to_csv(root / 'uncertainty_correlations.csv', index=False)
    rows = []
    for (model, template), group in ensemble[ensemble.protocol == 'LOTO'].groupby(['model', 'template_id']):
        rows.append(dict(protocol='LOTO', model=model, template_id=template, **metrics(group.label, group.score)))
    template_metrics = pd.DataFrame(rows)
    template_metrics.to_csv(root / 'loto_template_metrics.csv', index=False)
    summaries = []
    for protocol in run['protocols']:
        source = fold_metrics[fold_metrics.protocol == protocol]
        for model, group in source.groupby('model'):
            if group.fold_id.nunique() != 5 or len(group) != 5:
                raise ValueError('Performance mean and SD require exactly five outer-fold scores')
            for metric in ['balanced_accuracy', 'AUROC', 'macro_F1']:
                values = group[metric].to_numpy()
                rng = np.random.default_rng(c['split_seed'])
                boot = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
                low, high = np.quantile(boot, [0.025, 0.975])
                summaries.append(dict(protocol=protocol, model=model, metric=metric, n_units=len(values),
                                      unit='participant_fold' if protocol == 'participant_wise' else 'held_template_fold',
                                      mean=float(values.mean()), sample_sd=float(values.std(ddof=1)),
                                      ci_low=float(low), ci_high=float(high)))
    pd.DataFrame(summaries).to_csv(root / 'summary.csv', index=False)
    comparisons = []
    for protocol, values in participants.groupby('protocol'):
        for metric in ['balanced_accuracy', 'AUROC', 'macro_F1']:
            pivot = values.pivot(index='subject', columns='model', values=metric)
            if 'Full' not in pivot:
                continue
            for name in pivot.columns:
                if name == 'Full':
                    continue
                result = paired_comparison((pivot.Full - pivot[name]).to_numpy(), c['permutations'], c['split_seed'])
                comparisons.append(dict(protocol=protocol, reference='Full', comparator=name, metric=metric, **result))
    tests = pd.DataFrame(comparisons)
    if len(tests):
        tests['p_holm'] = tests.groupby('protocol').p_signflip.transform(lambda p: multipletests(p, method='holm')[1])
    tests.to_csv(root / 'paired_model_comparisons.csv', index=False)
    split = json.loads((root / 'splits.json').read_text(encoding='utf-8'))
    write_json(root / 'evaluation.json', dict(n_subjects=participants.subject.nunique(), protocol_models=run['protocol_models'],
               seeds=run['seeds'], coverage={p: split['coverage'][p] for p in run['protocols']},
               comparison_unit='participant', performance_summary_unit='outer_cross_validation_fold',
               performance_summary_folds=5, performance_sd_ddof=1,
               seed_aggregation='mean probability per held-out sample before calculating fold metrics',
               correction_family='Full-versus-comparator tests across metrics, separately within each protocol',
               uncertainty_tests='descriptive trial-level correlations within participants'))

def evaluate_occlusion(c):
    root = Path(c['results_dir'])
    path = root / 'occlusion_predictions.csv'
    table = pd.read_csv(path, dtype={'subject': str, 'sample_id': str})
    keys = ['protocol', 'model', 'subject', 'sample_id', 'label', 'window_start_s', 'window_end_s']
    pooled = table.groupby(keys, as_index=False)[['baseline_score', 'occluded_score']].mean()
    rows = []
    for (protocol, model, subject, start, end), group in pooled.groupby(['protocol', 'model', 'subject', 'window_start_s', 'window_end_s']):
        baseline = metrics(group.label, group.baseline_score)
        masked = metrics(group.label, group.occluded_score)
        rows.append(dict(protocol=protocol, model=model, subject=subject, window_start_s=start, window_end_s=end,
                         balanced_accuracy_drop=baseline['balanced_accuracy'] - masked['balanced_accuracy'],
                         AUROC_drop=baseline['AUROC'] - masked['AUROC']))
    participant = pd.DataFrame(rows)
    participant.to_csv(root / 'occlusion_participant_metrics.csv', index=False)
    tests = []
    for (protocol, model, start, end), group in participant.groupby(['protocol', 'model', 'window_start_s', 'window_end_s']):
        for metric in ['balanced_accuracy_drop', 'AUROC_drop']:
            tests.append(dict(protocol=protocol, model=model, window_start_s=start, window_end_s=end, metric=metric,
                              **paired_comparison(group[metric], c['permutations'], c['split_seed'])))
    tests = pd.DataFrame(tests)
    tests['p_holm'] = tests.groupby('protocol').p_signflip.transform(lambda p: multipletests(p, method='holm')[1])
    tests.to_csv(root / 'occlusion_tests.csv', index=False)
