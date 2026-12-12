import hashlib
import json
import os
import random
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def resolve(value, base=ROOT):
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (base / p).resolve()

def config(path):
    p = resolve(path)
    c = json.loads(p.read_text(encoding='utf-8-sig'))
    for key in ['manifest', 'stimuli', 'note_targets', 'dataset_dir', 'results_dir', 'labram_checkpoint', 'continuous_dir', 'behavior_dir', 'idyom_source', 'idyom_training_sequences', 'stimulus_intervals']:
        c[key] = str(resolve(c[key]))
    return c

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)

def seed_all(seed):
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

def checked_table(table, required, name):
    if not set(required).issubset(table.columns):
        raise ValueError(f'{name} requires columns: {required}')
    if len(table) == 0 or table[required].isna().any().any():
        raise ValueError(f'{name} is empty or has missing required fields')

def atomic_npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **values)
    temp.replace(path)
