import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from experiment_io import checked_table, digest, resolve, write_json, atomic_npz

def extract(c):
    import soundfile as sf
    import torch
    os.environ.setdefault('USE_TF', '0')
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    from transformers.utils.hub import cached_file
    start_s, end_s = c['mert_window_s']
    if abs((end_s - start_s) - 1.0) > 1e-9 or abs(end_s - c['critical_beat_s']) > 1e-9:
        raise ValueError('MERT must encode the corresponding one-second context ending at the critical beat')
    table = pd.read_csv(c['stimuli'], dtype={'stimulus_id': str})
    checked_table(table, ['stimulus_id', 'audio_path'], 'stimulus table')
    if table.stimulus_id.duplicated().any():
        raise ValueError('Duplicate stimulus identities')
    required = set(pd.read_csv(Path(c['dataset_dir']) / 'manifest.csv', dtype={'stimulus_id': str}).stimulus_id)
    table = table[table.stimulus_id.isin(required)].sort_values('stimulus_id')
    if set(table.stimulus_id) != required:
        raise ValueError('Missing audio files')
    kwargs = dict(trust_remote_code=True)
    if c.get('mert_revision'):
        kwargs['revision'] = c['mert_revision']
    processor = Wav2Vec2FeatureExtractor.from_pretrained(c['mert_model'], **kwargs)
    model, loading = AutoModel.from_pretrained(c['mert_model'], output_loading_info=True, **kwargs)
    missing = loading.get('missing_keys', [])
    unexpected = loading.get('unexpected_keys', [])
    converted = {}
    if missing:
        for key in missing:
            if key.endswith('.parametrizations.weight.original0'):
                converted[key] = key.replace('.parametrizations.weight.original0', '.weight_g')
            elif key.endswith('.parametrizations.weight.original1'):
                converted[key] = key.replace('.parametrizations.weight.original1', '.weight_v')
            else:
                raise ValueError(f'Uninitialized MERT parameter: {key}')
        path = cached_file(c['mert_model'], 'pytorch_model.bin', revision=c.get('mert_revision') or getattr(model.config, '_commit_hash', None))
        original = torch.load(path, map_location='cpu', weights_only=True)
        if not set(converted.values()) <= set(original):
            raise ValueError('MERT checkpoint lacks weight-normalization parameters')
        repair = {new: original[old] for new, old in converted.items()}
        model.load_state_dict(repair, strict=False)
    if set(unexpected) - set(converted.values()) or loading.get('mismatched_keys') or loading.get('error_msgs'):
        raise ValueError(f'MERT checkpoint mismatch: {loading}')
    model = model.to(c['device']).eval()
    for p in model.parameters():
        p.requires_grad = False
    fs_target = int(processor.sampling_rate)
    vectors = []
    hashes = {}
    for row in table.itertuples():
        path = resolve(row.audio_path, Path(c['stimuli']).parent)
        audio, fs = sf.read(path, dtype='float32', always_2d=True)
        audio = audio.mean(axis=1)
        start, end = [int(round(t * fs)) for t in c['mert_window_s']]
        if start < 0 or end > len(audio) or end <= start:
            raise ValueError(f'Audio context window unavailable: {row.stimulus_id}')
        audio = audio[start:end]
        divisor = math.gcd(fs, fs_target)
        audio = resample_poly(audio, fs_target // divisor, fs // divisor)
        inputs = processor(audio, sampling_rate=fs_target, return_tensors='pt')
        inputs = {k: v.to(c['device']) for k, v in inputs.items()}
        with torch.no_grad():
            result = model(**inputs, output_hidden_states=True)
            feature = result.hidden_states[c['mert_layer']].mean(dim=1)[0]
        vectors.append(feature.cpu().numpy().astype(np.float32))
        hashes[row.stimulus_id] = digest(path)
    out = Path(c['dataset_dir'])
    atomic_npz(out / 'mert_features.npz', stimulus_ids=table.stimulus_id.to_numpy(dtype=str), features=np.stack(vectors))
    write_json(out / 'mert_metadata.json', dict(model=c['mert_model'], revision=c.get('mert_revision'),
               resolved_revision=getattr(model.config, '_commit_hash', None), layer=c['mert_layer'],
               restored_weight_normalization_keys=converted,
               window_s=c['mert_window_s'], sample_rate=fs_target, frozen=True,
               embedding_dim=len(vectors[0]), waveform_sha256=hashes))
