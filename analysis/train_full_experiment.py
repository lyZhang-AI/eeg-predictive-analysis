import copy
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from experiment_io import seed_all, digest, atomic_npz, write_json
from full_splits import audit_fold, validate_manifest
from full_models import LaBraMEncoder, JointModel, weights, objective

def metrics(labels, probabilities):
    labels = np.asarray(labels)
    if len(np.unique(labels)) != 2:
        raise ValueError('Both classes are required for evaluation')
    predicted = np.asarray(probabilities) >= 0.5
    return dict(balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
                AUROC=float(roc_auc_score(labels, probabilities)),
                macro_F1=float(f1_score(labels, predicted, average='macro', zero_division=0)))

def fit_scaling(x, audio, targets, stimulus_ids, train):
    mean = np.asarray(x[train]).mean(axis=(0, 2), keepdims=True)
    sd = np.maximum(np.asarray(x[train]).std(axis=(0, 2), keepdims=True), 1e-6)
    audio_rows = audio[np.unique(stimulus_ids[train])]
    audio_mean = audio_rows.mean(axis=0, keepdims=True)
    audio_sd = np.maximum(audio_rows.std(axis=0, keepdims=True), 1e-6)
    target_mean = float(np.mean(targets[train]))
    target_sd = max(float(np.std(targets[train])), 1e-6)
    return dict(eeg_mean=mean, eeg_sd=sd, audio_mean=audio_mean, audio_sd=audio_sd,
                target_mean=target_mean, target_sd=target_sd)

def predict(model, x, indices, batch_size, device):
    probabilities = []
    uncertainty = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch = torch.as_tensor(np.asarray(x[indices[start:start + batch_size]]), device=device)
            result = model(batch)
            probabilities.append(result['logits'].softmax(dim=-1)[:, 1].cpu().numpy())
            uncertainty.append(result['uncertainty'].cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(uncertainty)

def fit_neural(model, x, labels, audio, audio_ids, targets, train, validation, variant, c, seed):
    if c.get('early_stopping_metric', 'balanced_accuracy') != 'balanced_accuracy':
        raise ValueError('Early stopping must use validation balanced accuracy')
    device = c['device']
    model = model.to(device)
    encoder_parameters = [p for p in model.encoder.parameters() if p.requires_grad]
    encoder_ids = {id(p) for p in encoder_parameters}
    head_parameters = [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids]
    optimizer = torch.optim.AdamW([
        dict(params=encoder_parameters, lr=c['encoder_lr']),
        dict(params=head_parameters, lr=c['head_lr'])], weight_decay=c['weight_decay'])
    align_weight, pred_weight = weights(variant, c)
    best_score = -float('inf')
    best_state = None
    best_epoch = 0
    patience = 0
    logs = []
    rng = np.random.default_rng(seed)
    for epoch in range(c['epochs']):
        order = rng.permutation(train)
        totals = np.zeros(4)
        model.train()
        for start in range(0, len(order), c['batch_size']):
            ix = order[start:start + c['batch_size']]
            eeg = torch.as_tensor(x[ix], device=device)
            ids = torch.as_tensor(audio_ids[ix], dtype=torch.long, device=device)
            feature = torch.as_tensor(audio[audio_ids[ix]], device=device)
            target = torch.as_tensor(targets[ix], dtype=torch.float32, device=device)
            y = torch.as_tensor(labels[ix], dtype=torch.long, device=device)
            result = model(eeg, feature if align_weight else None)
            loss, pieces = objective(result, y, ids, target, align_weight, pred_weight, c['temperature'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            totals += len(ix) * np.array([loss.item(), pieces['classification'].item(), pieces['alignment'].item(), pieces['prediction'].item()])
        val_p, _ = predict(model, x, validation, c['batch_size'], device)
        p = np.clip(val_p, 1e-7, 1 - 1e-7)
        val_loss = float(-np.mean(labels[validation] * np.log(p) + (1 - labels[validation]) * np.log(1 - p)))
        val_score = float(balanced_accuracy_score(labels[validation], val_p >= 0.5))
        logs.append(dict(epoch=epoch + 1, train_loss=totals[0] / len(train), classification_loss=totals[1] / len(train),
                         alignment_loss=totals[2] / len(train), prediction_loss=totals[3] / len(train),
                         validation_cross_entropy=val_loss, validation_balanced_accuracy=val_score))
        if val_score > best_score + 1e-12:
            best_score = val_score
            best_epoch = epoch + 1
            patience = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if patience >= c['patience']:
            break
    if best_state is None:
        raise RuntimeError('No valid checkpoint selected')
    model.load_state_dict(best_state)
    return model, best_epoch, best_score, logs

def frozen_features(encoder, x, batch_size, device):
    encoder = encoder.to(device).eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            outputs.append(encoder(torch.as_tensor(x[start:start + batch_size], device=device)).cpu().numpy())
    return np.concatenate(outputs)

def fit_linear(features, labels, train, validation, test, variant, c, seed):
    scaler = StandardScaler().fit(features[train])
    z = scaler.transform(features)
    pca = None
    if variant == 'Linear-SVM':
        pca = PCA(n_components=c.get('svm_pca_variance', 0.95), svd_solver='full')
        pca.fit(z[train])
        z = pca.transform(z)
    best = None
    for penalty in c['linear_C']:
        estimator = (LinearSVC(C=penalty, dual=True, max_iter=10000, random_state=seed)
                     if variant == 'Linear-SVM' else LogisticRegression(C=penalty, max_iter=10000, random_state=seed))
        estimator.fit(z[train], labels[train])
        validation_score = balanced_accuracy_score(labels[validation], estimator.decision_function(z[validation]) >= 0)
        if best is None or validation_score > best[0]:
            best = (validation_score, penalty, copy.deepcopy(estimator))
    score = best[2].decision_function(z[test])
    probability = 1 / (1 + np.exp(-np.clip(score, -50, 50)))
    details = dict(C=best[1], validation_balanced_accuracy=float(best[0]))
    if pca is not None:
        details.update(pca_components=int(pca.n_components_), training_variance_retained=float(pca.explained_variance_ratio_.sum()))
    return probability, details, dict(scaler=scaler, pca=pca, estimator=best[2])

def transform_linear(estimator, features):
    values = estimator['scaler'].transform(features)
    if estimator.get('pca') is not None:
        values = estimator['pca'].transform(values)
    return values

def run(c, fold_ids=None, model_names=None, seeds=None, protocols=None):
    import joblib
    data = Path(c['dataset_dir'])
    output = Path(c['results_dir'])
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'runs').exists() and any((output / 'runs').iterdir()):
        raise FileExistsError('Training outputs already exist; configure a new results_dir')
    m = pd.read_csv(data / 'manifest.csv', dtype={'subject': str, 'template_id': str, 'stimulus_id': str, 'sample_id': str})
    validate_manifest(m, c['expected_subjects'], c['expected_templates'])
    split_file = output / 'splits.json'
    split = json.loads(split_file.read_text(encoding='utf-8'))
    if split['manifest_sha256'] != digest(data / 'manifest.csv'):
        raise ValueError('Split file belongs to a different sample order')
    x = np.load(data / 'eeg.npy', mmap_mode='r')
    if len(x) != len(m) or x.shape[1] != c['channels']:
        raise ValueError('EEG and manifest dimensions differ')
    if not np.isfinite(x).all():
        raise ValueError('EEG input contains nonfinite samples')
    with np.load(data / 'mert_features.npz', allow_pickle=False) as f:
        audio = f['features'].astype(np.float32)
        lookup = {str(s): i for i, s in enumerate(f['stimulus_ids'])}
    if audio.ndim != 2 or not np.isfinite(audio).all():
        raise ValueError('Invalid MERT features')
    audio_ids = np.array([lookup[s] for s in m.stimulus_id], dtype=int)
    labels = m.label.to_numpy(dtype=int)
    targets = m.uncertainty.to_numpy(dtype=np.float32)
    if not np.isfinite(targets).all():
        raise ValueError('Invalid uncertainty targets')
    dataset_info = json.loads((data / 'dataset.json').read_text(encoding='utf-8'))
    audio_info = json.loads((data / 'mert_metadata.json').read_text(encoding='utf-8'))
    target_info = dataset_info.get('uncertainty_target', {})
    if target_info.get('kind') != 'critical_beat_predictive_entropy' or abs(float(target_info.get('time_s', -1)) - c['critical_beat_s']) > 1e-9:
        raise ValueError('Rebuild the dataset with critical-beat predictive entropy targets')
    if not np.allclose(audio_info.get('window_s', []), c['mert_window_s'], atol=1e-9, rtol=0):
        raise ValueError('Regenerate MERT features for the configured one-second pre-beat window')
    models = model_names or c['models']
    selected_seeds = seeds or c['model_seeds']
    supported = {'Linear-SVM', 'Frozen-LaBraM', 'Cls-only-LaBraM', 'Align-only', 'Pred-only', 'Full'}
    if not set(models) <= supported:
        raise ValueError('Unknown model variant')
    if c['device'].startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    active_protocols = protocols or c.get('protocols', ['participant_wise', 'LOTO'])
    if not set(active_protocols) <= set(split['protocols']):
        raise ValueError('Requested protocol is absent from the split file')
    selected_folds = [f for f in split['folds'] if f['protocol'] in active_protocols and (fold_ids is None or f['fold_id'] in fold_ids)]
    if not selected_folds or (fold_ids and set(fold_ids) != {f['fold_id'] for f in selected_folds}):
        raise ValueError('Unknown or empty fold selection')
    protocol_models = {p: list(models if model_names else c.get('protocol_models', {}).get(p, models)) for p in active_protocols}
    if any(not names or not set(names) <= supported for names in protocol_models.values()):
        raise ValueError('Invalid protocol-specific models')
    checkpoint_hash = digest(c['labram_checkpoint']) if any(set(v) != {'Linear-SVM'} for v in protocol_models.values()) else None
    write_json(output / 'run_config.json', dict(config=c, models=models, seeds=selected_seeds,
               protocols=active_protocols, protocol_models=protocol_models,
               fold_ids=fold_ids, torch=torch.__version__, python=platform.python_version(),
               early_stopping_metric='validation_balanced_accuracy',
               labram_checkpoint_sha256=checkpoint_hash, manifest_sha256=digest(data / 'manifest.csv'),
               mert_features_sha256=digest(data / 'mert_features.npz')))
    for fold_number, fold in enumerate(selected_folds):
        audit_fold(m, fold)
        train, validation, test = [np.array(fold[k], dtype=int) for k in ['train', 'validation', 'test']]
        scales = fit_scaling(x, audio, targets, audio_ids, train)
        z = ((x - scales['eeg_mean']) / scales['eeg_sd']).astype(np.float32)
        audio_z = ((audio - scales['audio_mean']) / scales['audio_sd']).astype(np.float32)
        target_z = ((targets - scales['target_mean']) / scales['target_sd']).astype(np.float32)
        for seed in selected_seeds:
            fold_seed = int(seed) + fold['outer_fold'] * 10000 + fold['test_subject_group'] * 1000
            directory = output / 'runs' / fold['fold_id'] / f'seed{seed}'
            directory.mkdir(parents=True, exist_ok=True)
            atomic_npz(directory / 'scaling.npz', train=train, validation=validation, test=test, **scales)
            for name in protocol_models[fold['protocol']]:
                seed_all(fold_seed)
                model_out = directory / name
                if model_out.exists() and any(model_out.iterdir()):
                    raise FileExistsError(f'Use a new results_dir to avoid overwriting an existing evaluation: {model_out}')
                model_out.mkdir(parents=True, exist_ok=True)
                uncertainty = np.full(len(test), np.nan)
                if name in {'Linear-SVM', 'Frozen-LaBraM'}:
                    if name == 'Linear-SVM':
                        features = z.reshape(len(z), -1)
                    else:
                        encoder = LaBraMEncoder(c['labram_checkpoint'], dataset_info['channels'], 0)
                        features = frozen_features(encoder, z, c['batch_size'], c['device'])
                        del encoder
                    probability, details, estimator = fit_linear(features, labels, train, validation, test, name, c, fold_seed)
                    joblib.dump(estimator, model_out / 'estimator.joblib')
                else:
                    encoder = LaBraMEncoder(c['labram_checkpoint'], dataset_info['channels'], c['train_last_blocks'])
                    model = JointModel(encoder, audio.shape[1], c['embedding_dim'], c['dropout'], c.get('projection_hidden_dim'))
                    model, best_epoch, val_score, logs = fit_neural(model, z, labels, audio_z, audio_ids, target_z,
                                                                  train, validation, name, c, fold_seed)
                    probability, predicted_z = predict(model, z, test, c['batch_size'], c['device'])
                    if weights(name, c)[1]:
                        uncertainty = predicted_z * scales['target_sd'] + scales['target_mean']
                    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, model_out / 'best_model.pt')
                    pd.DataFrame(logs).to_csv(model_out / 'learning_curve.csv', index=False)
                    details = dict(best_epoch=best_epoch, validation_balanced_accuracy=val_score)
                    del model, encoder
                records = m.iloc[test][['sample_id', 'subject', 'template_id', 'stimulus_id', 'label', 'uncertainty']].copy()
                records = records.rename(columns={'uncertainty': 'target_uncertainty'})
                records['score'] = probability
                records['predicted_uncertainty'] = uncertainty
                records['fold_id'] = fold['fold_id']
                records['outer_fold'] = fold['outer_fold']
                records['seed'] = seed
                records['model'] = name
                records['protocol'] = fold['protocol']
                records.to_csv(model_out / 'predictions.csv', index=False)
                write_json(model_out / 'metrics.json', dict(model=name, protocol=fold['protocol'], fold_id=fold['fold_id'], seed=seed,
                           n_train=len(train), n_validation=len(validation), n_test=len(test),
                           **details, **metrics(labels[test], probability)))
                print(f'{fold["fold_id"]} seed={seed} {name}: {metrics(labels[test], probability)}', flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
