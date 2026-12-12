import argparse
import importlib
from experiment_io import config

STAGES = {
    'align': ('align_trial_manifest', 'align_manifest'),
    'targets': ('prepare_uncertainty_targets', 'prepare_targets'),
    'build': ('build_full_dataset', 'prepare'),
    'splits': ('full_splits', 'export'),
    'audio': ('extract_audio_features', 'extract'),
    'train': ('train_full_experiment', 'run'),
    'evaluate': ('evaluate_full_experiment', 'evaluate'),
    'occlude': ('occlude_full_experiment', 'run'),
    'occlusion-stats': ('evaluate_full_experiment', 'evaluate_occlusion'),
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/full_experiment.json')
    parser.add_argument('--stages', nargs='+', choices=list(STAGES), default=list(STAGES))
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--fold-ids', nargs='+')
    parser.add_argument('--protocols', nargs='+', choices=['participant_wise', 'LOTO'])
    args = parser.parse_args()
    c = config(args.config)
    for stage in args.stages:
        module, method = STAGES[stage]
        function = getattr(importlib.import_module(module), method)
        if stage == 'train':
            function(c, args.fold_ids, args.models, args.seeds, args.protocols)
        else:
            function(c)

if __name__ == '__main__':
    main()
