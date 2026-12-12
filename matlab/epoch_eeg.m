function epoch_eeg(input_dir, output_dir, events, window_s, baseline_ms, threshold_uv)
if nargin < 6, threshold_uv = 70; end
assert(~strcmpi(input_dir, output_dir), 'Use a separate output directory.');
assert(numel(window_s) == 2 && window_s(1) < window_s(2), 'Invalid epoch window.');
if ~isempty(baseline_ms)
    assert(numel(baseline_ms) == 2 && baseline_ms(1) < baseline_ms(2), 'Invalid baseline.');
    assert(baseline_ms(1) >= window_s(1)*1000 && baseline_ms(2) <= window_s(2)*1000, ...
        'Baseline must be inside the epoch.');
end
assert(isscalar(threshold_uv) && threshold_uv > 0, 'Invalid rejection threshold.');
files = dir(fullfile(input_dir, '*.set'));
assert(~isempty(files), 'No SET files found.');
if ~exist(output_dir, 'dir'), mkdir(output_dir); end
for i = 1:numel(files)
    assert(~exist(fullfile(output_dir, files(i).name), 'file'), 'Output already exists.');
    EEG = pop_loadset('filename', files(i).name, 'filepath', input_dir);
    EEG = pop_epoch(EEG, events, window_s, 'epochinfo', 'yes');
    if ~isempty(baseline_ms), EEG = pop_rmbase(EEG, baseline_ms); end
    EEG = pop_eegthresh(EEG, 1, 1:EEG.nbchan, -threshold_uv, threshold_uv, ...
        EEG.xmin, EEG.xmax, 1, 1);
    EEG = pop_saveset(EEG, 'filename', files(i).name, 'filepath', output_dir);
end
end
