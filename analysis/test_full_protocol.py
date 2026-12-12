import copy
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
import torch
from torch import nn
from build_full_dataset import prepare, build_targets
from experiment_io import digest, write_json
from full_splits import make_splits, audit_fold
from full_models import JointModel, alignment_loss, objective
from train_full_experiment import fit_scaling, fit_linear, fit_neural
from align_trial_manifest import align_clocks

@contextmanager
def replace_attribute(module, name, value=None, outputs=None):
    previous = getattr(module, name)
    if outputs is not None:
        sequence = iter(outputs)
        def replacement(*args, **kwargs):
            return next(sequence)
    else:
        replacement = value
    setattr(module, name, replacement)
    try:
        yield
    finally:
        setattr(module, name, previous)

def manifest(n_subjects=37):
    return pd.DataFrame([dict(sample_id=f's{s}_t{t}_c{c}', subject=f's{s:03d}',
                             template_id=str(t), stimulus_id=f't{t}_c{c}', label=c,
                             uncertainty=0.2 * t + c * 0.1)
                         for s in range(n_subjects) for t in range(5) for c in [0, 1]])

class TinyEncoder(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.linear = nn.Linear(3, 8)
        self.output_dim = 8

    def forward(self, x):
        return self.linear(x.mean(dim=-1))

class FullProtocolTests(unittest.TestCase):
    def test_independent_clock_alignment_preserves_trial_identity(self):
        eeg = [dict(urevent=i * 4 + 1, marker=1 if i % 2 else 7, eeg_clock_s=i * 4.8) for i in range(30)]
        logs = [dict(marker=row['marker'], sound=f'stimulus{i}', log_clock_s=1700000000.25 + 1.00001 * row['eeg_clock_s'])
                for i, row in enumerate(eeg)]
        matched = align_clocks(eeg, logs)
        self.assertEqual(len(matched), len(eeg))
        self.assertEqual([r['sound'] for r in matched], [f'stimulus{i}' for i in range(30)])

    def test_two_independent_five_fold_protocols(self):
        m = manifest()
        result = make_splits(m)
        self.assertEqual(result['folds_per_protocol'], 5)
        self.assertEqual(len(result['folds']), 10)
        self.assertEqual(Counter(f['protocol'] for f in result['folds']), {'participant_wise': 5, 'LOTO': 5})
        for protocol in result['protocols']:
            counts = Counter(i for f in result['folds'] if f['protocol'] == protocol for i in f['test'])
            self.assertEqual(set(counts.values()), {1})
            self.assertEqual(len(counts), len(m) if protocol == 'participant_wise' else len(m) // 5)
        for fold in result['folds']:
            audit_fold(m, fold)
            test = set(m.iloc[fold['test']].subject)
            val = set(m.iloc[fold['validation']].subject)
            train = set(m.iloc[fold['train']].subject)
            self.assertFalse(test & val or test & train or train & val)
            self.assertEqual(len(train | val | test), 37)
            self.assertEqual(len(val), int(np.ceil(0.2 * (37 - len(test)))))
        self.assertEqual(result, make_splits(m))

    def test_target_is_critical_beat_entropy_without_averaging(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'notes.csv'
            table = pd.DataFrame([dict(stimulus_id='s', onset_s=2.5, entropy=100.0),
                                  dict(stimulus_id='s', onset_s=3.6, entropy=2.0)])
            table.to_csv(path, index=False)
            c = dict(note_targets=str(path), target_column='entropy', critical_beat_s=3.6)
            result = build_targets(c)
            self.assertEqual(result.uncertainty.tolist(), [2.0])
            table.iloc[:1].to_csv(path, index=False)
            with self.assertRaises(ValueError):
                build_targets(c)
            pd.concat([table, table.iloc[1:]], ignore_index=True).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                build_targets(c)

    def test_svm_pca_is_fitted_on_training_only_and_retains_95_percent(self):
        rng = np.random.default_rng(2)
        latent = rng.normal(size=(60, 2))
        features = latent @ rng.normal(size=(2, 12)) + rng.normal(scale=0.001, size=(60, 12))
        labels = np.arange(60) % 2
        train, val, test = np.arange(40), np.arange(40, 50), np.arange(50, 60)
        c = dict(linear_C=[0.1], svm_pca_variance=0.95)
        _, details, first = fit_linear(features, labels, train, val, test, 'Linear-SVM', c, 0)
        features[40:] += 1000
        _, _, second = fit_linear(features, labels, train, val, test, 'Linear-SVM', c, 0)
        self.assertGreaterEqual(details['training_variance_retained'], 0.95)
        self.assertLess(details['pca_components'], features.shape[1])
        np.testing.assert_array_equal(first['pca'].components_, second['pca'].components_)
        np.testing.assert_array_equal(first['scaler'].mean_, second['scaler'].mean_)

    def test_early_stopping_uses_balanced_accuracy_and_eight_nonimproving_epochs(self):
        import train_full_experiment
        torch.set_num_threads(1)
        x = np.random.default_rng(7).normal(size=(8, 3, 200)).astype(np.float32)
        labels = np.arange(8) % 2
        audio = np.zeros((8, 6), np.float32)
        c = dict(device='cpu', encoder_lr=0.001, head_lr=0.001, weight_decay=0.0,
                 epochs=50, patience=8, batch_size=4, lambda_align=0.3, mu_pred=0.2, temperature=0.07)
        predictions = [(np.array([0.01, 0.49]), np.zeros(2))] + [(np.array([0.49, 0.51]), np.zeros(2))] * 9
        with replace_attribute(train_full_experiment, 'predict', outputs=predictions):
            _, epoch, score, logs = fit_neural(JointModel(TinyEncoder(), 6, 5, 0.0), x, labels, audio,
                                               np.arange(8), np.zeros(8, np.float32), np.arange(4),
                                               np.array([4, 5]), 'Cls-only-LaBraM', c, 0)
        self.assertEqual(epoch, 2)
        self.assertEqual(score, 1.0)
        self.assertEqual(len(logs), 10)
        self.assertGreater(logs[1]['validation_cross_entropy'], logs[0]['validation_cross_entropy'])

    def test_leakage_and_partial_roster_are_rejected(self):
        m = manifest()
        fold = copy.deepcopy(make_splits(m)['folds'][0])
        fold['train'].append(fold['test'][0])
        with self.assertRaises(ValueError):
            audit_fold(m, fold)
        with self.assertRaises(ValueError):
            make_splits(m[m.subject != 's036'])

    def test_unknown_templates_allow_only_participant_splits(self):
        m = manifest()
        m['template_id'] = np.nan
        m['stimulus_id'] = np.nan
        result = make_splits(m, protocols=['participant_wise'])
        self.assertEqual(len(result['folds']), 5)
        self.assertEqual(result['coverage']['participant_wise']['n_test_samples'], len(m))
        with self.assertRaises(ValueError):
            make_splits(m, protocols=['participant_wise', 'LOTO'])

    def test_scaling_is_unaffected_by_heldout_values(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(12, 3, 200)).astype(np.float32)
        audio = rng.normal(size=(6, 5)).astype(np.float32)
        ids = np.repeat(np.arange(6), 2)
        targets = rng.normal(size=12)
        train = np.arange(6)
        a = fit_scaling(x, audio, targets, ids, train)
        x[6:] += 10000
        audio[3:] += 10000
        targets[6:] += 10000
        b = fit_scaling(x, audio, targets, ids, train)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    def test_multimodal_losses_backpropagate_and_inference_is_eeg_only(self):
        torch.manual_seed(2)
        model = JointModel(TinyEncoder(), 6, 5, 0.0)
        x = torch.randn(8, 3, 200)
        audio = torch.randn(8, 6)
        result = model(x, audio)
        loss, pieces = objective(result, torch.arange(8) % 2, torch.arange(8), torch.randn(8), 0.3, 0.2, 0.07)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for layer in [model.encoder.linear, model.eeg_projection[0], model.eeg_projection[3],
                      model.audio_projection[0], model.audio_projection[3], model.uncertainty_head, model.classifier]:
            self.assertGreater(float(layer.weight.grad.abs().sum()), 0)
        model.eval()
        np.testing.assert_allclose(model(x)['logits'].detach(), model(x, torch.randn_like(audio))['logits'].detach())
        identical_ids = torch.zeros(8, dtype=torch.long)
        self.assertAlmostEqual(float(alignment_loss(torch.randn(8, 5), torch.randn(8, 5), identical_ids)), 0.0)

    def test_projection_heads_have_two_linear_transformations(self):
        model = JointModel(TinyEncoder(), 6, embedding_dim=5, dropout=0.0, projection_hidden_dim=11)
        for head, input_dim in [(model.eeg_projection, 8), (model.audio_projection, 6)]:
            layers = [layer for layer in head if isinstance(layer, nn.Linear)]
            self.assertEqual([(layer.in_features, layer.out_features) for layer in layers],
                             [(input_dim, 11), (11, 5)])
            self.assertEqual(tuple(head(torch.randn(4, input_dim)).shape), (4, 5))

    def test_dataset_build_uses_all_configured_subjects(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            rng = np.random.default_rng(4)
            for s in range(5):
                codes = np.array(['3', '9'] * 5)
                samples = 1000 + np.arange(10) * 700
                path = root / f's{s}.npz'
                np.savez(path, data=rng.normal(size=(4, 8500)), srate=500,
                         channels=np.array(['C1', 'C2', 'C3', 'C4']), event_samples=samples, event_codes=codes)
                for t in range(5):
                    for label in [0, 1]:
                        index = 2 * t + (0 if label else 1)
                        rows.append(dict(sample_id=f's{s}_t{t}_{label}_event{index:05d}', subject=f's{s}', template_id=str(t),
                                         stimulus_id=f't{t}_{label}', label=label, eeg_path=str(path)))
            pd.DataFrame(rows).to_csv(root / 'trials.csv', index=False)
            stimuli = sorted({v['stimulus_id'] for v in rows})
            pd.DataFrame([dict(stimulus_id=v, audio_path='not_read_in_dataset_stage.wav') for v in stimuli]).to_csv(root / 'stimuli.csv', index=False)
            pd.DataFrame([dict(stimulus_id=v, onset_s=3.6, entropy=i + 0.5) for i, v in enumerate(stimuli)]).to_csv(root / 'notes.csv', index=False)
            c = dict(manifest=str(root / 'trials.csv'), stimuli=str(root / 'stimuli.csv'), note_targets=str(root / 'notes.csv'),
                     dataset_dir=str(root / 'dataset'), expected_subjects=5, expected_templates=5,
                     critical_beat_s=3.6, target_column='entropy', channels=4, eeg_srate=500,
                     model_srate=200, epoch_s=[-0.2, 1.2], baseline_s=[-0.2, 0], eeg_window_s=[0.2, 1.2], threshold_uv=70,
                     require_bar_sequence=False)
            m = prepare(c)
            self.assertEqual(m.subject.nunique(), 5)
            self.assertEqual(np.load(root / 'dataset/eeg.npy').shape, (50, 4, 200))
            self.assertEqual(m.sample_id.tolist(), sorted(m.sample_id))
            self.assertFalse({'event_index', '_event_index', 'source_first_urevent', 'source_channels', 'mapping_verified'} & set(m.columns))

    def test_end_to_end_full_cohort_training_and_heldout_evaluation(self):
        import train_full_experiment
        from evaluate_full_experiment import evaluate, evaluate_occlusion
        import occlude_full_experiment
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'data'
            out = root / 'results'
            data.mkdir()
            m = manifest()
            m.to_csv(data / 'manifest.csv', index=False)
            rng = np.random.default_rng(5)
            np.save(data / 'eeg.npy', rng.normal(size=(len(m), 3, 200)).astype(np.float32))
            ids = sorted(m.stimulus_id.unique())
            np.savez(data / 'mert_features.npz', stimulus_ids=np.array(ids), features=rng.normal(size=(10, 6)).astype(np.float32))
            write_json(data / 'dataset.json', dict(channels=['C1', 'C2', 'C3'],
                       uncertainty_target=dict(kind='critical_beat_predictive_entropy', time_s=3.6)))
            write_json(data / 'mert_metadata.json', dict(window_s=[2.6, 3.6]))
            split = make_splits(m)
            split['manifest_sha256'] = digest(data / 'manifest.csv')
            write_json(out / 'splits.json', split)
            checkpoint = root / 'checkpoint.pt'
            checkpoint.write_bytes(b'checkpoint-identity')
            c = dict(dataset_dir=str(data), results_dir=str(out), expected_subjects=37, expected_templates=5,
                     channels=3, labram_checkpoint=str(checkpoint), models=['Linear-SVM', 'Frozen-LaBraM', 'Cls-only-LaBraM', 'Align-only', 'Pred-only', 'Full'], model_seeds=[0],
                     device='cpu', train_last_blocks=2, embedding_dim=5, dropout=0.0, batch_size=128,
                     epochs=1, patience=1, encoder_lr=1e-3, head_lr=1e-3, weight_decay=0.01,
                     lambda_align=0.3, mu_pred=0.2, temperature=0.07, split_seed=2026, permutations=63,
                     linear_C=[0.1, 1.0], eeg_window_s=[0.2, 1.2], model_srate=200, occlusion_windows_s=[[0.8, 1.0]])
            c.update(critical_beat_s=3.6, mert_window_s=[2.6, 3.6])
            with replace_attribute(train_full_experiment, 'LaBraMEncoder', TinyEncoder):
                train_full_experiment.run(c)
            evaluate(c)
            predictions = pd.read_csv(out / 'heldout_predictions.csv')
            expected = sum(len(f['test']) for f in split['folds']) * len(c['models'])
            self.assertEqual(len(predictions), expected)
            self.assertEqual(predictions.subject.nunique(), 37)
            self.assertFalse(predictions[['protocol', 'model', 'sample_id']].duplicated().any())
            self.assertEqual(len(list((out / 'runs').glob('*/seed0/Full/best_model.pt'))), 10)
            with replace_attribute(occlude_full_experiment, 'LaBraMEncoder', TinyEncoder):
                occlude_full_experiment.run(c)
            evaluate_occlusion(c)
            self.assertTrue((out / 'occlusion_tests.csv').exists())
            comparisons = pd.read_csv(out / 'paired_model_comparisons.csv')
            self.assertEqual(len(comparisons), 30)
            summaries = pd.read_csv(out / 'summary.csv')
            self.assertEqual(set(summaries.n_units), {5})
            folds = pd.read_csv(out / 'fold_metrics.csv')
            for row in summaries.itertuples():
                values = folds.loc[(folds.protocol == row.protocol) & (folds.model == row.model), row.metric]
                self.assertEqual(len(values), 5)
                self.assertAlmostEqual(row.mean, values.mean())
                self.assertAlmostEqual(row.sample_sd, values.std(ddof=1))
            import evaluate_full_experiment
            path = next((out / 'runs').glob('*/seed0/Full/predictions.csv'))
            altered = pd.read_csv(path)
            altered.loc[0, 'fold_id'] = 'incorrect-fold'
            altered.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'fold assignment'):
                evaluate_full_experiment.gather(c)

if __name__ == '__main__':
    unittest.main()
