# IMU signal and condition diagnostics

These read-only experiments reuse the existing all9_full samples and the same
fold-01 base and best joint adapter. They neither regenerate C nor update the
generator. Train and Dev refer to the **generator's subject × character pair
split**, not the verifier's writer-disjoint split. By default no generator-Test
signal is opened, real or synthetic; --include-test is for final reporting
after fixing the settings, not development. Set a new output directory per run.

## Run on AutoDL

From the same repository and environment used for generation:

~~~bash
cd /root/autodl-tmp/OMC_IMU_Research
git fetch origin feature/imu-generation-eval
git switch feature/imu-generation-eval 2>/dev/null || git switch -c feature/imu-generation-eval --track origin/feature/imu-generation-eval
git merge --ff-only origin/feature/imu-generation-eval

S=generation/outputs/all9_full/samples
O=generation/outputs/all9_diagnostics
OMP_NUM_THREADS=4 python -m generation.diagnose_distribution \
  --samples-dir "$S" --output-dir "$O/distribution"
OMP_NUM_THREADS=4 python -m generation.probe_conditions \
  --samples-dir "$S" --output-dir "$O/probes"
~~~

Distribution uses CPU by default; add --device cuda if running on a GPU
instance. It reloads the verified backbone and adapter, but only calls the VAE
for reconstructions. The probes use CPU. Use the same frozen dataset metadata,
verification protocol and character config as the original sample run; the
commands validate the manifest and reject incompatible or modified inputs.

## 1. Where does the signal shift appear?

For each exact generator pair with saved C, choose one real record by
deterministic path order, never by resemblance to a generated sample. Analyze
Train (seen pair) and Dev (held-out pair) separately:

- **A**: raw real sequence.
- **B-pretrained**: the original VAE's deterministic posterior-mean reconstruction.
- **B-joint**: the same with the fine-tuned VAE LoRA attached.
- **C**: saved Flow + fine-tuned VAE signals, no new draws.

Both B arms see the same raw valid points, Train-only normalization and
geometrically valid zero padding, then are decoded back to the same true valid
length. This matches the current deterministic VAE training forward and its
posterior-mean Flow target; it is not a VAE posterior-sampling comparison.
C retains its original predicted length. Read the actual versus predicted
point counts and the same-pair/equal-duration subset before attributing a
difference to Flow. Absolute lengths and VAE padding context still matter; this
is a diagnostic, not proof of the source of the shift.

Outputs: **distribution_diagnostics.json** is the split summary and
**paired_signals.csv** provides per-real-pair/per-draw traceability. Compare
axis mean/RMS, SD, range, spectrum, autocorrelation, cross-axis correlation,
paired resampled DTW, and NN/PRDC/MMD in standardized features. The feature
name log_rms denotes the coordinate used internally; its raw-signal summary
is reported in original RMS units. Nearest neighbors exclude the same pair;
PRDC/MMD use a writer-balanced equal-count real Train reference and one saved
draw per pair. Train is also the only fit source for feature mean and scales.
C's prior Flow latent is not available; posterior diagnostics are for B only.
The paired distance breakdown shows dominant dimensions and families. Compare
original standardized results to the Train SD-floor sensitivity result
before interpreting a very large distance. Neither feature scaling proves
that a signal lies on a physical data manifold.

## 2. Do generated signals retain writer and character information?

Two fixed lightweight logistic probes predict writer and character. Both
models and their feature scalers fit on **real generator Train only**, for
both phase-resampled waveform and length-only representations. The default
dataset fits on 315 real records, with nine writer and 50 character labels.
No tuning or fitting on synthetic, Dev or Test outputs. Real Dev scores
against chance, Train majority, and length-only decide whether the waveform
probe is informative in a descriptive sense. A weak real baseline makes low
generated results inconclusive; a strong score is not proof of realism.

Read **condition_probes.json** and **condition_predictions.csv**. Start with
real Dev vs generated Dev on identical conditions. The report contains
per-draw and equal-weight per-condition mean-probability results, accuracy,
supported-class balanced accuracy, macro F1, coverage and confusion matrices.
Train is explicitly in-sample. The fixed phase representation omits
original length, padding and timestamps, but dynamics can still correlate
with duration. Multiple draws for one condition are not independent.

## Optional: Correct a descriptive EER without rerunning the verifier

Use existing paired test CSV only; this reports the FPR/FNR crossing with all
distinct thresholds and interpolation. It does not recalculate or replace the
real-Dev operating threshold used for TAR/FAR.

~~~bash
python -m generation.recompute_eer \
  --paired-trials PATH_TO_EXISTING_VERIFICATION/paired_test_trials.csv \
  --out "$O/eer_recomputed.json"
~~~
