import contextlib
import io
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from experiment_io import checked_table, digest, write_json

def prepare_targets(c):
    output = Path(c['note_targets'])
    if c['target_provider'] == 'precomputed':
        table = pd.read_csv(output, dtype={'stimulus_id': str})
        checked_table(table, ['stimulus_id', 'onset_s', c['target_column']], 'note targets')
        return table
    if c['target_provider'] != 'idyom':
        raise ValueError('target_provider must be precomputed or idyom')
    source = Path(c['idyom_source'])
    if not (source / 'idyom/idyom.py').exists():
        raise FileNotFoundError('Set idyom_source to the GuiMarion/IDyOM checkout')
    sys.path.insert(0, str(source))
    from idyom.idyom import idyom
    from idyom.longTermModel import longTermModel
    training = json.loads(Path(c['idyom_training_sequences']).read_text(encoding='utf-8'))
    if not training or any(not isinstance(s, list) or len(s) < 2 or any(not isinstance(v, int) or v <= 0 for v in s) for s in training):
        raise ValueError('Independent corpus must be a JSON list of positive-integer IOI sequences')
    table = pd.read_csv(c['stimulus_intervals'], dtype={'stimulus_id': str})
    checked_table(table, ['stimulus_id', 'onset_s', 'ioi_ticks'], 'stimulus intervals')
    if not np.equal(table.ioi_ticks.to_numpy(float), table.ioi_ticks.to_numpy(int)).all() or table.ioi_ticks.min() <= 0:
        raise ValueError('IOIs must use the same positive-integer tick units as the training corpus')
    experiment_sequences = {tuple(g.sort_values('onset_s').ioi_ticks.astype(int)) for _, g in table.groupby('stimulus_id')}
    if experiment_sequences & {tuple(s) for s in training}:
        raise ValueError('An experimental stimulus is present in the independent training corpus')
    order = int(c['idyom_order'])
    model = idyom(maxOrder=order, viewPoints=['length'])
    ltm = longTermModel('length', maxOrder=order)
    with contextlib.redirect_stdout(io.StringIO()):
        ltm.train(training)
    model.LTM = [ltm]
    alphabet = sorted(ltm.modelOrder0.stateAlphabet)
    rows = []
    critical = float(c['critical_beat_s'])
    tolerance = float(c.get('target_time_tolerance_s', 1e-6))
    for stimulus, group in table.groupby('stimulus_id', sort=True):
        group = group.sort_values('onset_s')
        if group.onset_s.duplicated().any():
            raise ValueError('IOI sequences require unique ordered note onsets')
        context = group.loc[group.onset_s < critical - tolerance, 'ioi_ticks'].astype(int).tolist()
        if not context or not set(context) <= set(alphabet):
            raise ValueError('Missing pre-critical context or experimental IOI absent from corpus alphabet')
        probabilities = np.array([model.getLikelihood(ltm, context, int(v), long_term_only=c['idyom_long_term_only']) for v in alphabet], dtype=float)
        if not np.isfinite(probabilities).all() or (probabilities < 0).any() or abs(probabilities.sum() - 1) > 1e-8:
            raise ValueError('Invalid IDyOM probability distribution')
        positive = probabilities > 0
        rows.append(dict(stimulus_id=stimulus, onset_s=critical,
                         entropy=float(-np.sum(probabilities[positive] * np.log2(probabilities[positive])))))
    result = pd.DataFrame(rows)
    checked_table(result, ['stimulus_id', 'onset_s', 'entropy'], 'computed IDyOM targets')
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    write_json(Path(c['dataset_dir']) / 'idyom_metadata.json', dict(order=order, long_term_only=c['idyom_long_term_only'],
               training_corpus_sha256=digest(c['idyom_training_sequences']), intervals_sha256=digest(c['stimulus_intervals']),
               source_sha256={p.name: digest(p) for p in (source / 'idyom').glob('*.py')},
               n_training_sequences=len(training), tick_units='must match stimulus interval tick units'))
    return result
