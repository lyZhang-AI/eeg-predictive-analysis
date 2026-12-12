from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from experiment_io import checked_table, digest, write_json

def validate_manifest(m, expected_subjects=37, expected_templates=5, require_templates=True):
    required = ['sample_id', 'subject', 'label']
    if require_templates:
        required += ['template_id', 'stimulus_id']
    checked_table(m, required, 'manifest')
    if m.sample_id.duplicated().any():
        raise ValueError('sample_id must be unique')
    if set(m.label) != {0, 1}:
        raise ValueError('Labels must be 0 and 1')
    if m.subject.nunique() != expected_subjects:
        raise ValueError(f'Expected {expected_subjects} participants; got {m.subject.nunique()}')
    if m.groupby('subject').label.nunique().min() != 2:
        raise ValueError('Every subject must have both classes')
    if not require_templates:
        return
    if m.template_id.nunique() != expected_templates:
        raise ValueError(f'Expected {expected_templates} template families')
    if m.groupby('stimulus_id').template_id.nunique().max() != 1:
        raise ValueError('Each stimulus and all transpositions require a consistent base-template family')
    if m.groupby(['subject', 'template_id']).label.nunique().min() != 2:
        raise ValueError('Every observed subject/template cell requires both classes')
    expected = pd.MultiIndex.from_product([m.subject.unique(), m.template_id.unique()])
    if len(m.groupby(['subject', 'template_id'])) != len(expected):
        raise ValueError('All participants must have all templates')

def audit_fold(m, fold):
    names = ['train', 'validation', 'test']
    indices = [np.asarray(fold[k], dtype=int) for k in names]
    if any(len(a) == 0 or len(np.unique(a)) != len(a) or a.min() < 0 or a.max() >= len(m) for a in indices):
        raise ValueError('Empty, duplicated or invalid partition indices')
    parts = [m.iloc[a] for a in indices]
    for i in range(3):
        if set(parts[i].label) != {0, 1}:
            raise ValueError('Each partition requires both classes')
        for j in range(i + 1, 3):
            if set(indices[i]) & set(indices[j]) or set(parts[i].subject) & set(parts[j].subject):
                raise ValueError('Sample or participant overlap between partitions')
    if fold['protocol'] == 'LOTO':
        held = str(fold['held_template'])
        if set(parts[2].template_id.astype(str)) != {held}:
            raise ValueError('Test template mismatch')
        for part in parts[:2]:
            if held in set(part.template_id.astype(str)) or set(part.stimulus_id) & set(parts[2].stimulus_id):
                raise ValueError('Held-out template/stimulus leakage')
    elif fold['protocol'] != 'participant_wise':
        raise ValueError('Unknown cross-validation protocol')
    excluded = np.asarray(fold['excluded_mixed'], dtype=int)
    all_indices = np.concatenate(indices + [excluded])
    if len(all_indices) != len(m) or set(all_indices) != set(range(len(m))):
        raise ValueError('Every sample must have one explicit partition or exclusion assignment')

def make_splits(m, expected_subjects=37, expected_templates=5, subject_folds=5, seed=2026,
                protocols=None, validation_fraction=0.2):
    protocols = list(protocols or ['participant_wise', 'LOTO'])
    validate_manifest(m, expected_subjects, expected_templates, require_templates='LOTO' in protocols)
    if set(protocols) - {'participant_wise', 'LOTO'} or len(set(protocols)) != len(protocols):
        raise ValueError('Protocols must be unique participant_wise and/or LOTO entries')
    if subject_folds != 5 or expected_templates != 5 or not 0 < validation_fraction < 0.5:
        raise ValueError('Requires five folds per protocol and a valid participant validation fraction')
    subjects = sorted(m.subject.astype(str).unique())
    np.random.default_rng(seed).shuffle(subjects)
    groups = np.array_split(subjects, subject_folds)
    assignment = {str(s): i for i, group in enumerate(groups) for s in group}
    subject_group = m.subject.astype(str).map(assignment).to_numpy()
    templates = sorted(m.template_id.astype(str).unique()) if 'LOTO' in protocols else []
    folds = []
    for protocol in protocols:
        for outer in range(5):
            test_people = subject_group == outer
            eligible_subjects = np.array(sorted(m.loc[~test_people, 'subject'].astype(str).unique()))
            rng = np.random.default_rng(seed + outer + (1000 if protocol == 'LOTO' else 0))
            rng.shuffle(eligible_subjects)
            n_validation = max(1, int(np.ceil(validation_fraction * len(eligible_subjects))))
            validation_subjects = set(eligible_subjects[:n_validation])
            validation_people = m.subject.astype(str).isin(validation_subjects).to_numpy()
            train_people = ~test_people & ~validation_people
            template = templates[outer] if protocol == 'LOTO' else None
            held = m.template_id.astype(str).eq(template).to_numpy() if template is not None else np.zeros(len(m), bool)
            masks = dict(train=train_people & ~held, validation=validation_people & ~held,
                         test=test_people & held if protocol == 'LOTO' else test_people)
            fold = dict(protocol=protocol, fold_id=f'{protocol}_fold{outer + 1}', outer_fold=outer,
                        held_template=template, test_subject_group=outer,
                        validation_subjects=sorted(validation_subjects))
            fold.update({name: np.flatnonzero(mask).tolist() for name, mask in masks.items()})
            used = masks['train'] | masks['validation'] | masks['test']
            fold['excluded_mixed'] = np.flatnonzero(~used).tolist()
            fold['sample_ids'] = {name: m.iloc[fold[name]].sample_id.tolist() for name in masks}
            audit_fold(m, fold)
            folds.append(fold)
    coverage = {}
    for protocol in protocols:
        counts = Counter(i for f in folds if f['protocol'] == protocol for i in f['test'])
        if any(n != 1 for n in counts.values()):
            raise ValueError('A sample is tested more than once within a protocol')
        if protocol == 'participant_wise' and set(counts) != set(range(len(m))):
            raise ValueError('Participant-wise evaluation must cover every sample')
        coverage[protocol] = dict(n_folds=5, n_test_samples=len(counts),
                                  n_test_subjects=m.iloc[sorted(counts)].subject.nunique(),
                                  all_samples_tested=protocol == 'participant_wise',
                                  test_sample_ids=m.iloc[sorted(counts)].sample_id.tolist())
    payload = dict(protocols=protocols, folds_per_protocol=5, training_jobs_per_seed=5 * len(protocols),
                split_seed=seed, n_subjects=len(subjects), n_samples=len(m),
                validation_fraction=validation_fraction, subject_groups=assignment, index_base=0,
                coverage=coverage, folds=folds)
    if 'LOTO' in protocols:
        payload['loto_assignment'] = 'Each held template is paired with one disjoint test-participant group; mixed cases are excluded'
    return payload

def export(c):
    path = Path(c['dataset_dir']) / 'manifest.csv'
    m = pd.read_csv(path, dtype={'subject': str, 'template_id': str, 'stimulus_id': str, 'sample_id': str})
    payload = make_splits(m, c['expected_subjects'], c['expected_templates'], c['subject_folds'],
                          c['split_seed'], c.get('protocols'), c.get('validation_fraction', 0.2))
    payload['manifest_sha256'] = digest(path)
    write_json(Path(c['results_dir']) / 'splits.json', payload)
    return payload
