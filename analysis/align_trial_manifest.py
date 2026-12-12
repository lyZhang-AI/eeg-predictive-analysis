import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from experiment_io import digest, write_json, checked_table

def parse_log(path):
    raw = Path(path).read_bytes()
    text = raw.decode('utf-16') if raw.startswith(b'\xff\xfe') else raw.decode('utf-8-sig', errors='replace')
    stamp = re.search(r'^SessionStartDateTimeUtc:\s*([^\r\n]+)', text, re.M)
    if not stamp:
        return []
    origin = datetime.strptime(stamp[1].strip(), '%Y/%m/%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()
    rows = []
    for block in re.findall(r'\*\*\* LogFrame Start \*\*\*(.*?)\*\*\* LogFrame End \*\*\*', text, re.S):
        values = dict(line.strip().split(': ', 1) for line in block.splitlines() if ': ' in line)
        if values.get('Marker1') not in ['1', '7'] or 'Sound' not in values:
            continue
        onsets = [float(v) for k, v in values.items() if k.endswith('.OnsetTime') and k.lower().startswith('response')]
        if len(onsets) != 1:
            continue
        rows.append(dict(marker=int(values['Marker1']), sound=Path(values['Sound'].replace('\\', '/')).name,
                         log_clock_s=origin + onsets[0] / 1000, block=values.get('Running', ''),
                         source=str(Path(path).resolve()), source_sha256=hashlib.sha256(raw).hexdigest()))
    return rows

def align_clocks(eeg, logs):
    if len(eeg) < 15 or len(logs) < 15:
        return []
    et = np.array([v['eeg_clock_s'] for v in eeg])
    ec = np.array([v['marker'] for v in eeg])
    lt = np.array([v['log_clock_s'] for v in logs])
    lc = np.array([v['marker'] for v in logs])
    diff = (lt[None, :] - et[:, None])[ec[:, None] == lc[None, :]]
    if len(diff) == 0:
        return []
    bins = np.floor((diff - diff.min()) / 0.1).astype(int)
    offset = np.median(diff[bins == np.bincount(bins).argmax()])
    slope = 1.0
    for _ in range(4):
        residual = np.abs(lt[None, :] - (offset + slope * et[:, None]))
        residual[ec[:, None] != lc[None, :]] = np.inf
        nearest = residual.argmin(axis=1)
        pairs = [(i, int(j)) for i, j in enumerate(nearest) if residual[i, j] < 0.1]
        pairs = [(i, j) for i, j in pairs if sum(other == j for _, other in pairs) == 1]
        if len(pairs) < 15:
            return []
        ii, jj = np.asarray(pairs).T
        slope, intercept = np.polyfit(et[ii], lt[jj] - lt[jj].mean(), 1)
        offset = intercept + lt[jj].mean()
    if not 0.995 < slope < 1.005:
        return []
    residual = np.abs(lt[None, :] - (offset + slope * et[:, None]))
    residual[ec[:, None] != lc[None, :]] = np.inf
    ordered = np.sort(residual, axis=1)
    result = []
    for i, j in pairs:
        margin = ordered[i, 1] - ordered[i, 0]
        if residual[i, j] <= 0.05 and margin >= 1:
            result.append({**eeg[i], **logs[j], 'clock_residual_ms': float(residual[i, j] * 1000)})
    return result

def align_manifest(c):
    target = Path(c['manifest'])
    if target.exists() and len(pd.read_csv(target)):
        from full_splits import validate_manifest
        provided = pd.read_csv(target, dtype={'sample_id': str, 'subject': str, 'template_id': str, 'stimulus_id': str})
        checked_table(provided, ['eeg_path'], 'provided trial manifest')
        validate_manifest(provided, c['expected_subjects'], c['expected_templates'])
        return provided
    rows = []
    provenance = []
    files = sorted(Path(c['continuous_dir']).glob('*.set'))
    if len(files) != c['expected_subjects']:
        raise ValueError(f'Expected {c["expected_subjects"]} continuous SET files')
    for path in files:
        sid_match = re.search(r'sub\d+', path.stem, re.I)
        if not sid_match:
            raise ValueError(f'No subject identifier in SET filename: {path.name}')
        subject = sid_match[0].lower()
        eeg = loadmat(path, simplify_cells=True)
        eeg = eeg.get('EEG', eeg)
        urevents = list(np.atleast_1d(eeg['urevent']))
        events = list(np.atleast_1d(eeg['event']))
        first = [dict(urevent=i + 1, marker=int(float(v['type'])), eeg_clock_s=float(v['latency']) / float(eeg['srate']))
                 for i, v in enumerate(urevents) if str(v['type']).removesuffix('.0') in ['1', '7']]
        matches = []
        logs_seen = set()
        for logfile in sorted((Path(c['behavior_dir']) / subject).glob('*.txt')):
            checksum = digest(logfile)
            if checksum in logs_seen:
                continue
            logs_seen.add(checksum)
            logs = parse_log(logfile)
            logs = list({(v['marker'], v['sound'], v['log_clock_s']): v for v in logs}.values())
            for block in sorted({v['block'] for v in logs}):
                selected = sorted([v for v in logs if v['block'] == block], key=lambda v: v['log_clock_s'])
                matches.extend(align_clocks(first, selected))
        by_event = {}
        for row in matches:
            by_event.setdefault(row['urevent'], []).append(row)
        unique = [group[0] for group in by_event.values() if len({v['sound'] for v in group}) == 1]
        emitted = 0
        for row in unique:
            name = re.fullmatch(r'(P|UN)([1-5])(b?[A-G])\.wav', row['sound'])
            if not name:
                continue
            candidates = [i for i, e in enumerate(events) if np.isscalar(e.get('urevent'))
                          and int(e['urevent']) == row['urevent'] + 2
                          and str(e['type']).removesuffix('.0') == ('3' if name[1] == 'P' else '9')]
            if len(candidates) != 1:
                continue
            sample_id = f'{subject}_event{candidates[0]:05d}'
            rows.append(dict(sample_id=sample_id, subject=subject, template_id=name[2],
                             stimulus_id=Path(row['sound']).stem, label=int(name[1] == 'P'),
                             eeg_path=str(path.resolve())))
            provenance.append(dict(sample_id=sample_id, source_sha256=row['source_sha256'],
                                   clock_residual_ms=row['clock_residual_ms']))
            emitted += 1
        if emitted == 0:
            raise ValueError(f'No verified stimulus identities for {subject}; supply matching raw logs or a verified full manifest')
    table = pd.DataFrame(rows).sort_values('sample_id')
    if table.sample_id.duplicated().any() or table.subject.nunique() != c['expected_subjects']:
        raise ValueError('Incomplete full-cohort manifest or duplicate trial identity')
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False)
    write_json(Path(c['dataset_dir']) / 'alignment_provenance.json', provenance)
