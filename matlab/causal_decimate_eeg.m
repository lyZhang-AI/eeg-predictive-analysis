function EEG = causal_decimate_eeg(EEG, target_srate, coefficients, minimum_attenuation_db)
assert(EEG.trials == 1, 'Expected continuous EEG.');
source_srate = double(EEG.srate);
assert(isscalar(target_srate) && isfinite(target_srate) && target_srate > 0, 'Invalid target sampling rate.');
ratio = source_srate / target_srate;
factor = round(ratio);
assert(factor >= 1 && abs(ratio - factor) < 1e-10, ...
    'Causal decimation requires an integer rate ratio, such as 1000 to 500 Hz. No noncausal fallback is applied.');
assert(~isempty(coefficients) && all(isfinite(coefficients)), 'Missing FIR anti-alias coefficients.');
if factor > 1
    nfft = 2 ^ nextpow2(max(4096, 8 * numel(coefficients)));
    [response, frequencies] = freqz(double(coefficients), 1, nfft, source_srate);
    stopband = abs(response(frequencies >= target_srate / 2));
    attenuation_db = -20 * log10(max(max(stopband), realmin) / max(abs(response)));
    assert(attenuation_db >= minimum_attenuation_db, ...
        'The preceding causal FIR provides only %.2f dB anti-alias attenuation; %.2f dB required.', ...
        attenuation_db, minimum_attenuation_db);
else
    attenuation_db = Inf;
end
EEG.data = EEG.data(:, 1:factor:end);
for field = {'event', 'urevent'}
    name = field{1};
    if ~isfield(EEG, name) || isempty(EEG.(name)), continue; end
    for i = 1:numel(EEG.(name))
        latency = EEG.(name)(i).latency;
        assert(isnumeric(latency) && isscalar(latency), 'Invalid event latency.');
        EEG.(name)(i).latency = 1 + (double(latency) - 1) / factor;
        if isfield(EEG.(name), 'duration') && ~isempty(EEG.(name)(i).duration)
            assert(isnumeric(EEG.(name)(i).duration), 'Invalid event duration.');
            EEG.(name)(i).duration = double(EEG.(name)(i).duration) / factor;
        end
    end
end
EEG.srate = target_srate;
EEG.pnts = size(EEG.data, 2);
EEG.xmax = EEG.xmin + (EEG.pnts - 1) / target_srate;
EEG.times = EEG.xmin * 1000 + (0:EEG.pnts - 1) * 1000 / target_srate;
EEG.icaact = [];
EEG.etc.causal_resampling = struct('source_srate', source_srate, ...
    'target_srate', target_srate, 'factor', factor, 'first_source_sample', 1, ...
    'delay_compensation', false, 'alias_attenuation_db', attenuation_db, ...
    'method', 'Preceding causal FIR followed by unshifted sample selection');
end
