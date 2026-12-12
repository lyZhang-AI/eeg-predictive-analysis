function test_temporal_preprocessing()
assert(exist('pop_eegfiltnew', 'file') ~= 0, 'Add EEGLAB and Firfilt to the path.');
n = 4096;
cut = 2048;
time = 0:n - 1;
EEG = eeg_emptyset();
EEG.data = [sin(time / 19); cos(time / 37)];
EEG.nbchan = 2;
EEG.pnts = n;
EEG.trials = 1;
EEG.srate = 1000;
EEG.xmin = 0;
EEG.xmax = (n - 1) / EEG.srate;
EEG.times = time;
EEG.event = struct('type', '3', 'latency', 2049, 'duration', 20);
EEG.urevent = EEG.event;
changed = EEG;
changed.data(:, cut + 1:end) = changed.data(:, cut + 1:end) + 7;
[first, ~, coefficients] = pop_eegfiltnew(EEG, 'locutoff', 0.1, 'hicutoff', 35, 'minphase', 1, 'usefftfilt', 1);
second = pop_eegfiltnew(changed, 'locutoff', 0.1, 'hicutoff', 35, 'minphase', 1, 'usefftfilt', 1);
first = causal_decimate_eeg(first, 500, coefficients, 50);
second = causal_decimate_eeg(second, 500, coefficients, 50);
assert(first.srate == 500 && first.pnts == n / 2);
assert(first.event.latency == 1025 && first.urevent.latency == 1025);
assert(first.event.duration == 10);
assert(abs((first.event.latency - 1) / first.srate - (EEG.event.latency - 1) / EEG.srate) < 1e-12);
prefix = 1:cut / 2;
delta = max(abs(first.data(:, prefix) - second.data(:, prefix)), [], 'all');
assert(delta <= 1e-6, 'Actual EEGLAB filter plus decimation failed prefix invariance.');
check = verify_temporal_causality(coefficients, 2);
assert(check.passed);
invalid = EEG;
invalid.srate = 1024;
rejected = false;
try
    causal_decimate_eeg(invalid, 500, coefficients, 50);
catch
    rejected = true;
end
assert(rejected, 'An unsupported noninteger ratio must fail explicitly.');
end
