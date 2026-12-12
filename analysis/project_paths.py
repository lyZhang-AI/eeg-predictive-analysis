import os
import json
from pathlib import Path
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get('EEG_DATA_ROOT', str(PACKAGE_ROOT.parent))).resolve()
RESULTS = Path(os.environ.get('EEG_RESULTS_ROOT', str(PACKAGE_ROOT / 'outputs'))).resolve()
RESULTS.mkdir(parents=True, exist_ok=True)

PARAMETERS = json.loads((PACKAGE_ROOT / "configs/full_experiment.json").read_text(encoding="utf-8"))
ANALYSIS_CHANNELS = int(PARAMETERS["channels"])
SUBJECT_COUNT = int(PARAMETERS["expected_subjects"])
_continuous = Path(os.environ.get("EEG_CONTINUOUS_DIR", PARAMETERS["continuous_dir"]))
CONTINUOUS_DIR = _continuous.resolve() if _continuous.is_absolute() else (PACKAGE_ROOT / _continuous).resolve()
