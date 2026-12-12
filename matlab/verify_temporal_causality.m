function result = verify_temporal_causality(coefficients, factor)
assert(exist('fir_filterdcpadded', 'file') ~= 0, 'Firfilt causal filtering helper is required.');
n = 4096;
cut = 2048;
time = (0:n - 1)';
probe = [sin(time / 19), cos(time / 37)];
changed = probe;
changed(cut + 1:end, :) = changed(cut + 1:end, :) + 7;
first = fir_filterdcpadded(coefficients, 1, probe, 1, 1);
second = fir_filterdcpadded(coefficients, 1, changed, 1, 1);
first = first(1:factor:end, :);
second = second(1:factor:end, :);
prefix = 1:floor((cut - 1) / factor) + 1;
delta = max(abs(first(prefix, :) - second(prefix, :)), [], 'all');
tolerance = 1e-8 * max(1, max(abs(first(prefix, :)), [], 'all'));
assert(delta <= tolerance, 'Temporal prefix invariance failed: %.3g > %.3g.', delta, tolerance);
result = struct('passed', true, 'maximum_prefix_difference', delta, ...
    'tolerance', tolerance, 'scope', 'Causal FIR helper and integer decimation', ...
    'test', 'Perturb all later samples and compare the retained prefix');
end
