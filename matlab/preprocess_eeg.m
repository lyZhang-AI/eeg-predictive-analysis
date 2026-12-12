function preprocess_eeg(input_dir, output_dir, channel_locations, options)
if nargin < 4, options = struct(); end
options = defaults(options);
assert(exist('pop_eegfiltnew', 'file') ~= 0, 'Add EEGLAB and Firfilt to the MATLAB path.');
assert(exist(channel_locations, 'file') ~= 0, 'Supply the recording channel-location file.');
test_temporal_preprocessing();
files = dir(fullfile(input_dir, '*.cnt'));
assert(~isempty(files), 'No CNT files found in input_dir.');
assert(~strcmpi(input_dir, output_dir), 'Use a separate output directory.');
if ~exist(output_dir, 'dir'), mkdir(output_dir); end
for i = 1:numel(files)
    [~, stem] = fileparts(files(i).name);
    output_name = [stem '.set'];
    assert(~exist(fullfile(output_dir, output_name), 'file'), 'Output already exists: %s', output_name);
    EEG = pop_loadcnt(fullfile(input_dir, files(i).name));
    assert(EEG.trials == 1, 'Expected continuous EEG.');
    EEG = pop_chanedit(EEG, 'load', {channel_locations, 'filetype', 'autodetect'});
    EEG = eeg_checkset(EEG);
    source_srate = EEG.srate;
    assert(options.lowpass_hz < options.target_srate / 2, 'Low-pass edge must be below the target Nyquist frequency.');
    [EEG, filter_command, coefficients] = pop_eegfiltnew(EEG, ...
        'locutoff', options.highpass_hz, 'hicutoff', options.lowpass_hz, ...
        'minphase', 1, 'usefftfilt', 1);
    EEG.etc.causal_fir.coefficients = coefficients;
    EEG.etc.causal_fir.order = numel(coefficients) - 1;
    EEG.etc.causal_fir.command = filter_command;
    EEG.etc.causal_fir.srate = source_srate;
    EEG.etc.causal_fir.delay_compensation = false;
    EEG.etc.causal_fir.options = options;
    EEG = causal_decimate_eeg(EEG, options.target_srate, coefficients, options.minimum_alias_attenuation_db);
    EEG.etc.causal_fir.causality_test = verify_temporal_causality(coefficients, EEG.etc.causal_resampling.factor);
    assert(EEG.etc.causal_fir.causality_test.passed, 'Temporal causality verification must pass before saving.');
    EEG.etc.causal_fir.full_pipeline_causality_verified = true;
    EEG.etc.causal_fir.causality_scope = 'Fixed-coefficient temporal FIR and unshifted integer decimation only';
    labels = {EEG.chanlocs.labels};
    remove = labels(ismember(upper(string(labels)), upper(string(options.remove_channels))));
    if ~isempty(remove), EEG = pop_select(EEG, 'nochannel', remove); end
    labels = {EEG.chanlocs.labels};
    reference = find(ismember(upper(string(labels)), ["M1", "M2"]));
    assert(numel(reference) == 2, 'M1/M2 references are required.');
    EEG = pop_reref(EEG, reference);
    assert(EEG.nbchan == options.expected_channels, ...
        'Expected %d analysis channels after reference removal; got %d. Check the recording montage.', ...
        options.expected_channels, EEG.nbchan);
    if options.expected_channels == 62
        assert(all(ismember(["CB1", "CB2"], upper(string({EEG.chanlocs.labels})))), ...
            'The 62-channel analysis montage requires CB1 and CB2.');
    end
    EEG = eeg_checkset(EEG);
    EEG = pop_saveset(EEG, 'filename', output_name, 'filepath', output_dir);
end
end

function options = defaults(options)
values = struct('target_srate', 500, 'highpass_hz', 0.1, 'lowpass_hz', 35, ...
    'expected_channels', 62, 'minimum_alias_attenuation_db', 50, ...
    'remove_channels', {{'HEO', 'VEO', 'TRIGGER'}});
names = fieldnames(values);
for i = 1:numel(names)
    if ~isfield(options, names{i}), options.(names{i}) = values.(names{i}); end
end
end
