# Vibration Trend Classification and Onset Estimation

Classifies a vibration time series as `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, or `insufficient_data`, and estimates the
onset time of the change when there is one.

Run: `python3 main.py` reads one JSON line per `.in` file from
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line per `.out`
file to `MAKEFUN_OUTPUT_DIR` with the same stem. Input keys: `timestamps`,
`values`. Output keys: `label`, `onset_time`.

Method (all values in log10): split off inactive floor readings on the
largest value gap; apply the insufficient-data rules (too few active
readings, too short a span, or a departure only at the very end); remove
isolated high glitches; analyse a rolling 80th-percentile series; detect
spikes by local elevation plus recovery; distinguish a step from a
sustained rise by comparing a two-constant fit against a two-segment
ramp anchored at the pre-change level. Pure Python 3 standard library.
