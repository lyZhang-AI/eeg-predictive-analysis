import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from experiment_io import digest
from full_models import JointModel, LaBraMEncoder
from train_full_experiment import frozen_features, predict, transform_linear

def run(c):
    import joblib
    root = Path(c['results_dir'])
    data = Path(c['dataset_dir'])
    provenance = json.loads((root / 'run_config.json').read_text())
    if digest(data / 'manifest.csv') != provenance['manifest_sha256']:
        raise ValueError('Manifest changed after model fitting')
    m = pd.read_csv(data / 'manifest.csv', dtype={'sample_id': str, 'subject': str})
    eeg = np.load(data / 'eeg.npy', mmap_mode='r')
    channels = json.loads((data / 'dataset.json').read_text())['channels']
    with np.load(data / 'mert_features.npz') as f:
        audio_dim = f['features'].shape[1]
    rows = []
    for path in sorted((root / 'runs').glob('*/seed*/*/predictions.csv')):
        directory = path.parent
        name = directory.name
        baseline = pd.read_csv(path, dtype={'sample_id': str, 'subject': str})
        with np.load(directory.parent / 'scaling.npz') as scaling:
            indices = scaling['test'].astype(int)
            z = ((np.asarray(eeg[indices]) - scaling['eeg_mean']) / scaling['eeg_sd']).astype(np.float32)
        if m.iloc[indices].sample_id.tolist() != baseline.sample_id.tolist():
            raise ValueError('Occlusion/baseline row mismatch')
        if name in {'Linear-SVM', 'Frozen-LaBraM'}:
            estimator = joblib.load(directory / 'estimator.joblib')
            encoder = LaBraMEncoder(c['labram_checkpoint'], channels, 0) if name == 'Frozen-LaBraM' else None
        else:
            encoder = LaBraMEncoder(c['labram_checkpoint'], channels, c['train_last_blocks'])
            model = JointModel(encoder, audio_dim, c['embedding_dim'], c['dropout'], c.get('projection_hidden_dim')).to(c['device'])
            model.load_state_dict(torch.load(directory / 'best_model.pt', map_location=c['device'], weights_only=True))
        for start, end in c['occlusion_windows_s']:
            lo = int(round((start - c['eeg_window_s'][0]) * c['model_srate']))
            hi = int(round((end - c['eeg_window_s'][0]) * c['model_srate']))
            if not 0 <= lo < hi <= z.shape[-1]:
                raise ValueError('Occlusion window outside model input')
            masked = z.copy()
            masked[:, :, lo:hi] = 0
            if name in {'Linear-SVM', 'Frozen-LaBraM'}:
                features = (masked.reshape(len(masked), -1) if name == 'Linear-SVM'
                            else frozen_features(encoder, masked, c['batch_size'], c['device']))
                score = estimator['estimator'].decision_function(transform_linear(estimator, features))
                scores = 1 / (1 + np.exp(-np.clip(score, -50, 50)))
            else:
                scores, _ = predict(model, masked, np.arange(len(masked)), c['batch_size'], c['device'])
            current = baseline[['sample_id', 'subject', 'label', 'model', 'seed', 'fold_id', 'protocol']].copy()
            current['baseline_score'] = baseline.score
            current['occluded_score'] = scores
            current['window_start_s'] = start
            current['window_end_s'] = end
            rows.append(current)
        if name not in {'Linear-SVM', 'Frozen-LaBraM'}:
            del model
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not rows:
        raise FileNotFoundError('No trained models found for occlusion')
    pd.concat(rows, ignore_index=True).to_csv(root / 'occlusion_predictions.csv', index=False)
