function clean_ica(input_dir, output_dir, artifact_probability)
if nargin < 3, artifact_probability = 0.9; end
assert(artifact_probability > 0 && artifact_probability <= 1, 'Invalid probability.');
assert(~strcmpi(input_dir, output_dir), 'Use a separate output directory.');
files = dir(fullfile(input_dir, '*.set'));
assert(~isempty(files), 'No SET files found.');
if ~exist(output_dir, 'dir'), mkdir(output_dir); end
for i = 1:numel(files)
    assert(~exist(fullfile(output_dir, files(i).name), 'file'), 'Output already exists.');
    EEG = pop_loadset('filename', files(i).name, 'filepath', input_dir);
    assert(EEG.trials == 1, 'Expected continuous EEG.');
    EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, 'interrupt', 'on');
    EEG = pop_iclabel(EEG, 'default');
    thresholds = NaN(7, 2);
    thresholds(2:3, :) = repmat([artifact_probability, 1], 2, 1);
    EEG = pop_icflag(EEG, thresholds);
    EEG.etc.ica_cleaning.thresholds = thresholds;
    EEG.etc.ica_cleaning.removed_components = find(EEG.reject.gcompreject);
    EEG = pop_subcomp(EEG, [], 0);
    EEG = eeg_checkset(EEG);
    EEG = pop_saveset(EEG, 'filename', files(i).name, 'filepath', output_dir);
end
end
