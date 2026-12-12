import argparse
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from experiment_io import digest, write_json
from full_splits import make_splits

def export(source_dir, mapping_file, out_dir, expected_subjects=37, seed=2026):
    source_dir = Path(source_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    lookup = {}
    if mapping_file:
        mapping = pd.read_csv(mapping_file, dtype={'subject': str})
        for r in mapping.to_dict('records'):
            key = (r['subject'], int(r['urevent']))
            value = (str(int(r['template_id'])), Path(r['sound']).stem)
            if key in lookup and lookup[key] != value:
                raise ValueError('Conflicting source mappings')
            lookup[key] = value
    rows = []
    files = sorted(source_dir.glob('*.set'))
    if len(files) != expected_subjects:
        raise ValueError(f'Expected {expected_subjects} source recordings')
    for path in files:
        subject = re.search(r'sub\d+', path.stem, re.I)[0].lower()
        e = loadmat(path, simplify_cells=True)
        e = e.get('EEG', e)
        if int(e['trials']) != 1 or float(e['srate']) != 500:
            raise ValueError('Expected stored continuous 500-Hz recordings')
        for index, event in enumerate(np.atleast_1d(e['event'])):
            code = str(event['type']).strip().removesuffix('.0')
            if code not in ['3', '9']:
                continue
            u = event.get('urevent')
            first = int(u) - 2 if np.isscalar(u) and u is not None else None
            identity = lookup.get((subject, first))
            if identity is not None:
                label_prefix = 'P' if code == '3' else 'UN'
                if not identity[1].startswith(label_prefix):
                    raise ValueError('Source mapping conflicts with recorded condition marker')
            rows.append(dict(sample_id=f'{subject}_event{index:05d}', subject=subject,
                             template_id=identity[0] if identity else None,
                             stimulus_id=identity[1] if identity else None,
                             label=int(code == '3'), eeg_path=Path(os.path.relpath(path, out_dir)).as_posix()))
    m = pd.DataFrame(rows).sort_values('sample_id').reset_index(drop=True)
    if m.sample_id.duplicated().any():
        raise ValueError('Duplicated physical event')
    manifest_path = out_dir / 'trials.csv'
    m.to_csv(manifest_path, index=False, lineterminator='\n')
    verified = m[['template_id', 'stimulus_id']].notna().all(axis=1)
    protocols = ['participant_wise', 'LOTO'] if verified.all() else ['participant_wise']
    payload = make_splits(m, expected_subjects, 5, 5, seed, protocols, 0.2)
    payload.update(manifest='trials.csv', manifest_sha256=digest(manifest_path),
                   verified_stimulus_trials=int(verified.sum()))
    write_json(out_dir / 'splits.json', payload)
    return m, payload

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--mapping', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--expected-subjects', type=int, default=37)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    m, payload = export(args.source_dir, args.mapping, args.out, args.expected_subjects, args.seed)
    print(f'{len(m)} recorded trials, {m.subject.nunique()} participants, {payload["verified_stimulus_trials"]} verified stimulus identities')

if __name__ == '__main__':
    main()
