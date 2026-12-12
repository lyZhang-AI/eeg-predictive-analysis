function run_preprocessing(config_file)
if nargin < 1, config_file = fullfile('configs', 'preprocessing.json'); end
[ok, info] = fileattrib(config_file);
assert(ok, 'Preprocessing configuration not found.');
root = fileparts(fileparts(info.Name));
config = jsondecode(fileread(info.Name));
fields = {'raw_dir', 'filtered_dir', 'cleaned_dir', 'channel_locations'};
for i = 1:numel(fields)
    value = config.(fields{i});
    if isempty(regexp(value, '^([A-Za-z]:[\\/]|[\\/])', 'once'))
        config.(fields{i}) = fullfile(root, value);
    end
end
rng(config.seed, 'twister');
options = struct('target_srate', config.target_srate, ...
    'highpass_hz', config.highpass_hz, 'lowpass_hz', config.lowpass_hz, ...
    'expected_channels', config.expected_channels, ...
    'minimum_alias_attenuation_db', config.minimum_alias_attenuation_db);
options.remove_channels = cellstr(string(config.remove_channels));
preprocess_eeg(config.raw_dir, config.filtered_dir, config.channel_locations, options);
clean_ica(config.filtered_dir, config.cleaned_dir, config.ica_threshold);
end
