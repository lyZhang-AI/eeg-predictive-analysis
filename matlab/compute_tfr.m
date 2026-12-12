function result = compute_tfr(set_path, frequencies_hz, times_s, window_s, baseline_s)
assert(exist('ft_freqanalysis', 'file') ~= 0, 'Add FieldTrip to the MATLAB path.');
EEG = pop_loadset(set_path);
assert(EEG.trials > 1, 'Supply epoched EEG.');
assert(all(frequencies_hz > 0 & frequencies_hz < EEG.srate/2), 'Invalid frequencies.');
data = eeglab2fieldtrip(EEG, 'preprocessing', 'none');
cfg = [];
cfg.output = 'pow';
cfg.method = 'mtmconvol';
cfg.taper = 'hanning';
cfg.foi = frequencies_hz;
cfg.t_ftimwin = ones(numel(frequencies_hz), 1) .* window_s;
cfg.toi = times_s;
result = ft_freqanalysis(cfg, data);
if ~isempty(baseline_s)
    cfg = [];
    cfg.baseline = baseline_s;
    cfg.baselinetype = 'relative';
    result = ft_freqbaseline(cfg, result);
end
end
