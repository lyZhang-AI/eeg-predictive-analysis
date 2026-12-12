import json
import sys
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiment_io import ROOT

class LaBraMEncoder(nn.Module):
    def __init__(self, checkpoint, channels, train_last_blocks=2):
        super().__init__()
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from vendor.labram.modeling_finetune import labram_base_patch200_200
        standard = json.loads((ROOT / 'vendor/labram/standard_1020.json').read_text())
        lookup = {v.upper(): i + 1 for i, v in enumerate(standard)}
        if len(set(v.upper() for v in channels)) != len(channels) or any(v.upper() not in lookup for v in channels):
            raise ValueError('Duplicate or unsupported LaBraM channel labels')
        self.input_channels = [0] + [lookup[v.upper()] for v in channels]
        self.backbone = labram_base_patch200_200(num_classes=0, init_values=0.1)
        safe_types = [argparse.Namespace, np.core.multiarray.scalar, np.dtype, np.ndarray,
                      np.core.multiarray._reconstruct]
        safe_types.extend(type(np.dtype(v)) for v in [np.float32, np.float64, np.int32, np.int64, np.bool_])
        with torch.serialization.safe_globals(safe_types):
            raw = torch.load(checkpoint, map_location='cpu', weights_only=True)
        state = raw.get('model', raw.get('state_dict', raw))
        if any(k.startswith('student.') for k in state):
            state = {k[len('student.'):]: v for k, v in state.items() if k.startswith('student.')}
        state = {k.removeprefix('module.'): v for k, v in state.items() if not k.startswith(('head.', 'lm_head.'))}
        loaded = self.backbone.load_state_dict(state, strict=False)
        allowed_missing = {'fc_norm.weight', 'fc_norm.bias'}
        allowed_unexpected = {'mask_token', 'norm.weight', 'norm.bias'}
        if set(loaded.missing_keys) - allowed_missing or set(loaded.unexpected_keys) - allowed_unexpected:
            raise ValueError(f'Checkpoint mismatch: {loaded}')
        self.checkpoint_report = dict(initialized_keys=loaded.missing_keys, unused_pretraining_keys=loaded.unexpected_keys)
        self.train_last_blocks = train_last_blocks
        if not 0 <= train_last_blocks <= len(self.backbone.blocks):
            raise ValueError('Invalid number of trainable encoder blocks')
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        if train_last_blocks:
            for block in self.backbone.blocks[-train_last_blocks:]:
                for p in block.parameters():
                    p.requires_grad = True
            for p in self.backbone.fc_norm.parameters():
                p.requires_grad = True
        self.output_dim = 200

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if mode and self.train_last_blocks:
            for block in self.backbone.blocks[-self.train_last_blocks:]:
                block.train(True)
            self.backbone.fc_norm.train(True)
        return self

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] % 200:
            raise ValueError('LaBraM input must be batch x channel x multiple-of-200 samples')
        b, channels, time = x.shape
        return self.backbone(x.reshape(b, channels, time // 200, 200), input_chans=self.input_channels)

class JointModel(nn.Module):
    def __init__(self, encoder, audio_dim, embedding_dim=128, dropout=0.2, projection_hidden_dim=None):
        super().__init__()
        self.encoder = encoder
        hidden = projection_hidden_dim or embedding_dim
        self.eeg_projection = nn.Sequential(nn.Linear(encoder.output_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, embedding_dim))
        self.audio_projection = nn.Sequential(nn.Linear(audio_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, embedding_dim))
        self.classifier = nn.Linear(embedding_dim, 2)
        self.uncertainty_head = nn.Linear(embedding_dim, 1)

    def forward(self, eeg, audio=None):
        z = self.eeg_projection(self.encoder(eeg))
        result = dict(logits=self.classifier(z), uncertainty=self.uncertainty_head(z).squeeze(-1), eeg_embedding=z)
        if audio is not None:
            result['audio_embedding'] = self.audio_projection(audio)
        return result

def alignment_loss(eeg, audio, stimulus_ids, temperature=0.07):
    scores = F.normalize(eeg, dim=-1) @ F.normalize(audio, dim=-1).T / temperature
    ids = stimulus_ids.reshape(-1)
    positives = ids[:, None] == ids[None, :]
    numerator = scores.masked_fill(~positives, -torch.inf)
    forward = torch.logsumexp(scores, dim=1) - torch.logsumexp(numerator, dim=1)
    backward = torch.logsumexp(scores, dim=0) - torch.logsumexp(numerator, dim=0)
    return (forward.mean() + backward.mean()) / 2

def weights(variant, c):
    settings = {'Cls-only-LaBraM': (0.0, 0.0), 'Align-only': (c['lambda_align'], 0.0),
                'Pred-only': (0.0, c['mu_pred']), 'Full': (c['lambda_align'], c['mu_pred'])}
    if variant not in settings:
        raise ValueError(f'Unknown neural variant: {variant}')
    return settings[variant]

def objective(result, labels, audio_ids, uncertainty, align_weight, pred_weight, temperature):
    classification = F.cross_entropy(result['logits'], labels)
    align = alignment_loss(result['eeg_embedding'], result['audio_embedding'], audio_ids, temperature) if align_weight else classification.new_zeros(())
    prediction = F.mse_loss(result['uncertainty'], uncertainty) if pred_weight else classification.new_zeros(())
    total = classification + align_weight * align + pred_weight * prediction
    return total, dict(classification=classification.detach(), alignment=align.detach(), prediction=prediction.detach())
