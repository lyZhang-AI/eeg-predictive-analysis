import json
import math
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly
from experiment_io import checked_table, digest, resolve, write_json

def event_from_sample_id(sample_id):
    match = re.search(r'_event(\d+)$', str(sample_id))
    if match is None:
        raise ValueError('sample_id must end with _eventNNNNN to identify its zero-based recording event')
    return int(match[1])

def read_continuous(path):
    path = Path(path)
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as f:
            return (f['data'], float(f['srate']), f['channels'].astype(str).tolist(),
                    f['event_samples'].astype(int), f['event_codes'].astype(str),
                    f['boundaries'] if 'boundaries' in f else np.array([]))
    e = loadmat(path, simplify_cells=True)
    e = e.get('EEG', e)
    if int(e['trials']) != 1:
        raise ValueError(f'Expected continuous recording: {path}')
    shape = (int(e['nbchan']), int(e['pnts']))
    if isinstance(e['data'], str):
        fdt = path.parent / Path(e['data'].replace('\\', '/')).name
        if fdt.stat().st_size != np.prod(shape) * 4:
            raise ValueError(f'Invalid FDT byte count: {fdt}')
        x = np.memmap(fdt, dtype='<f4', mode='r', shape=shape, order='F')
    else:
        x = np.asarray(e['data'])
    events = list(np.atleast_1d(e['event']))
    samples = np.array([int(np.floor(float(v['latency']) - 1 + 0.5)) for v in events])
    codes = np.array([str(v['type']).strip().removesuffix('.0') for v in events])
    boundaries = samples[codes == 'boundary']
    labels = [str(v['labels']) for v in np.atleast_1d(e['chanlocs'])]
    return x, float(e['srate']), labels, samples, codes, boundaries

def build_targets(c):
    path = Path(c['note_targets'])
    notes = pd.read_csv(path, dtype={'stimulus_id': str})
    column = c['target_column']
    checked_table(notes, ['stimulus_id', 'onset_s', column], 'note target table')
    numeric = notes[['onset_s', column]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError('Nonfinite note targets')
    critical = float(c['critical_beat_s'])
    tolerance = float(c.get('target_time_tolerance_s', 1e-6))
    selected = notes[np.abs(notes.onset_s - critical) <= tolerance].copy()
    if selected.stimulus_id.duplicated().any():
        raise ValueError('Each stimulus must have exactly one predictive-entropy value at the critical beat')
    if set(selected.stimulus_id) != set(notes.stimulus_id):
        raise ValueError('Missing critical-beat predictive entropy; interval averages or nearest-note values are not substituted')
    targets = selected[['stimulus_id', 'onset_s', column]].rename(columns={column: 'uncertainty'})
    if len(targets) == 0:
        raise ValueError('No critical-beat uncertainty targets')
    return targets

def prepare(c):
    manifest_path = Path(c['manifest'])
    m = pd.read_csv(manifest_path, dtype={'sample_id': str, 'subject': str, 'template_id': str, 'stimulus_id': str})
    required = ['sample_id', 'subject', 'template_id', 'stimulus_id', 'label', 'eeg_path']
    checked_table(m, required, 'trial table')
    if m.sample_id.duplicated().any() or set(m.label) != {0, 1}:
        raise ValueError('Duplicate trial identity or invalid binary labels')
    m['_event_index'] = m.sample_id.map(event_from_sample_id)
    m['eeg_path'] = m.eeg_path.map(lambda value: str(resolve(value, manifest_path.parent)))
    if m[['eeg_path', '_event_index']].duplicated().any():
        raise ValueError('A physical EEG event is repeated under multiple sample identifiers')
    if m.groupby('eeg_path').subject.nunique().max() != 1:
        raise ValueError('The same recording cannot be assigned to different participants')
    if m.subject.nunique() != c['expected_subjects']:
        raise ValueError(f"Trial table must contain all {c['expected_subjects']} subjects")
    targets = build_targets(c)
    if 'uncertainty' in m:
        m = m.drop(columns='uncertainty')
    m = m.merge(targets, on='stimulus_id', how='left', validate='many_to_one')
    if m.uncertainty.isna().any():
        raise ValueError('Missing note-based uncertainty targets for one or more stimuli')
    stimuli = pd.read_csv(c['stimuli'], dtype={'stimulus_id': str})
    checked_table(stimuli, ['stimulus_id', 'audio_path'], 'stimulus table')
    if stimuli.stimulus_id.duplicated().any() or not set(m.stimulus_id) <= set(stimuli.stimulus_id):
        raise ValueError('Stimulus identifiers are duplicated or missing')
    out = Path(c['dataset_dir'])
    out.mkdir(parents=True, exist_ok=True)
    kept = []
    rejected = []
    arrays = []
    channels = None
    source_hashes = {}
    for source, group in m.groupby('eeg_path', sort=True):
        path = resolve(source, manifest_path.parent)
        data, fs, labels, event_samples, event_codes, boundaries = read_continuous(path)
        if fs != c['eeg_srate'] or len(labels) != c['channels']:
            raise ValueError(f'Expected {c["channels"]} channels at {c["eeg_srate"]} Hz; '
                             f'received {len(labels)} channels at {fs} Hz: {path}')
        if channels is None:
            channels = labels
        if labels != channels:
            raise ValueError('Channel labels/order differ across participants')
        source_hashes[str(path)] = digest(path)
        if isinstance(data, np.memmap):
            source_hashes[str(Path(data.filename).resolve())] = digest(data.filename)
        lo, hi = [int(round(t * fs)) for t in c['epoch_s']]
        times = np.arange(lo, hi) / fs
        baseline = (times >= c['baseline_s'][0]) & (times < c['baseline_s'][1])
        window = (times >= c['eeg_window_s'][0]) & (times < c['eeg_window_s'][1])
        if not baseline.any() or not window.any() or c['eeg_window_s'][1] > c['epoch_s'][1]:
            raise ValueError('Invalid baseline/model window')
        for row in group.to_dict('records'):
            index = int(row.pop('_event_index'))
            if not 0 <= index < len(event_samples):
                raise ValueError(f'Invalid event index for {row["sample_id"]}')
            expected_code = '3' if int(row['label']) == 1 else '9'
            if event_codes[index] != expected_code:
                raise ValueError(f'Event/label mismatch for {row["sample_id"]}')
            if c.get('require_bar_sequence', True):
                relevant = np.flatnonzero(np.isin(event_codes, ['1', '2', '3', '7', '8', '9', 'boundary']))
                position = np.flatnonzero(relevant == index)
                if len(position) != 1 or position[0] < 2:
                    raise ValueError(f'Incomplete bar sequence for {row["sample_id"]}')
                sequence = relevant[position[0] - 2:position[0] + 1]
                required_codes = ['1', '2', '3'] if int(row['label']) else ['7', '8', '9']
                if event_codes[sequence].tolist() != required_codes:
                    raise ValueError(f'Bar marker sequence mismatch for {row["sample_id"]}')
                intervals = np.diff(event_samples[sequence]) / fs
                if np.any(np.abs(intervals - c['bar_duration_s']) > c['bar_tolerance_s']):
                    raise ValueError(f'Bar timing mismatch for {row["sample_id"]}')
            ix = event_samples[index] + np.arange(lo, hi)
            reason = None
            if ix[0] < 0 or ix[-1] >= data.shape[1]:
                reason = 'recording_edge'
            elif np.any((boundaries >= ix[0]) & (boundaries <= ix[-1])):
                reason = 'discontinuity'
            if reason is None:
                epoch = np.asarray(data[:, ix], dtype=float)
                epoch -= epoch[:, baseline].mean(axis=1, keepdims=True)
                if not np.isfinite(epoch).all():
                    reason = 'nonfinite'
                elif np.max(np.abs(epoch)) > c['threshold_uv']:
                    reason = 'amplitude_threshold'
            if reason:
                rejected.append(dict(sample_id=row['sample_id'], subject=row['subject'], reason=reason))
                continue
            x = epoch[:, window]
            divisor = math.gcd(int(fs), int(c['model_srate']))
            x = resample_poly(x, int(c['model_srate']) // divisor, int(fs) // divisor, axis=-1)
            expected_samples = int(round(np.diff(c['eeg_window_s'])[0] * c['model_srate']))
            if x.shape != (c['channels'], expected_samples):
                raise ValueError('Unexpected resampled model input dimensions')
            arrays.append(x.astype(np.float32))
            row['eeg_path'] = str(path)
            kept.append(row)
    if not kept:
        raise ValueError('No clean trials remain')
    clean = pd.DataFrame(kept)
    order = np.argsort(clean.sample_id.to_numpy())
    clean = clean.iloc[order].reset_index(drop=True)
    from full_splits import validate_manifest
    validate_manifest(clean, c['expected_subjects'], c['expected_templates'])
    np.save(out / 'eeg.npy', np.stack(arrays)[order])
    clean.to_csv(out / 'manifest.csv', index=False)
    pd.DataFrame(rejected, columns=['sample_id', 'subject', 'reason']).to_csv(out / 'rejected_trials.csv', index=False)
    targets.to_csv(out / 'uncertainty_targets.csv', index=False)
    write_json(out / 'dataset.json', dict(channels=channels, eeg_srate=fs, model_srate=c['model_srate'],
               n_subjects=clean.subject.nunique(), n_trials=len(clean), eeg_window_s=c['eeg_window_s'],
               uncertainty_target=dict(kind='critical_beat_predictive_entropy', time_s=c['critical_beat_s']),
               source_manifest_sha256=digest(manifest_path), source_set_sha256=source_hashes,
               note_targets_sha256=digest(c['note_targets']), config=c))
    return clean
