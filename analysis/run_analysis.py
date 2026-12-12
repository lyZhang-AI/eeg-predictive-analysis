import argparse
from pathlib import Path
import subprocess
import sys
STAGES = {
    'rsa': 'recompute_eeg.py',
    'archived-rsa': 'archival37.py',
    'prebeat': 'prebeat37_controls.py',
    'full': 'full_pipeline.py',
}
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stages', nargs='+', choices=STAGES)
    args = parser.parse_args()
    for stage in args.stages:
        subprocess.run([sys.executable, '-B', '-X', 'utf8',
                        str(Path(__file__).with_name(STAGES[stage]))], check=True)
if __name__ == '__main__':
    main()
