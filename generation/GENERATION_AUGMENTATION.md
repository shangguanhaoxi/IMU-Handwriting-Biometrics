# IMU generation and verification augmentation

The generator and OMC verifier remain separate. The default K=10 verification
protocol allows synthetic outputs only for **A, F, lrx, sg, yl** and only for
the 35 verification-training characters that the generator has learned. It
prioritizes writer–character combinations absent from **generator** Train.
Those combinations can already have real recordings in **verification** Train.
No new writer, held-out character, or held-out writer is generated. A target
real sequence or its length is never passed to the sampler.

## Important: exploration versus independent evaluation

The existing epoch-96 joint adapter was fitted/model-selected with data from
all nine writers, including verification Dev/Test writers, and characters
outside verification Train. Restricting the output writer labels does **not**
undo that exposure. These commands require an explicit override for that
adapter and mark the result exploratory. A strict study requires training,
development selection and all generator preprocessing inside verification
Train, plus an appropriate fresh held-out verification cohort for a blind
result. The strict guard is conservative: generator manifests also must not
include held-out writers/characters (even as geometry metadata). This patch
does not retrain the generator or regenerate existing data splits.

## Commands from the repository root

Use the installed environment that trained the generator. If needed, install
the pinned LRF-IMU submodule and its package before the smoke. Keep all data and
output files local.

~~~bash
OMP_NUM_THREADS=2 python -m unittest discover -s generation/tests -p 'test_augmentation.py' -v
~~~

Smoke: up to five train-writer pairs, two noise draws per pair. Uses the existing
same-fold VAE/Flow base weights and the joint epoch-96 best adapter by default.

~~~bash
OUT=generation/outputs/verification_augmentation_smoke
python -m generation.sample --output-dir "$OUT/samples" \
  --limit-pairs 5 --samples-per-pair 2 --steps 10 --batch-size 4 --device cuda \
  --allow-exploratory
python -m generation.evaluate --samples-dir "$OUT/samples" \
  --out "$OUT/quality.json" --allow-exploratory
~~~

Full exploratory comparison. Use a new output directory; existing outputs are
never overwritten. Set batch size according to GPU memory. The modules have
separate --help options for data, metadata, base weights, adapter and protocol.

~~~bash
OUT=generation/outputs/verification_augmentation_full
python -m generation.sample --output-dir "$OUT/samples" \
  --samples-per-pair 5 --steps 10 --batch-size 4 --device cuda --allow-exploratory
python -m generation.evaluate --samples-dir "$OUT/samples" \
  --out "$OUT/quality.json" --allow-exploratory
python -m generation.verification_ab --samples-dir "$OUT/samples" \
  --output-dir "$OUT/verification" --synthetic-ratio 0.25 \
  --epochs 100 --batch-size 16 --seed 42 --device cuda --allow-exploratory
~~~

For a pipeline-only downstream smoke, use the full sample directory or a smoke
set with all five writers, a separate output directory and --epochs 1.
Do not interpret the one-epoch scores as results. A full test uses all available
real Dev/Test records and must not be used to choose synthesis/training settings.

## How to read the outputs

- **Primary:** verification/verification_comparison.json contains real-only
  versus real+synthetic test EER, AUC, TAR and achieved FAR using each arm's
  real-Dev threshold (target FAR defaults to 5%), and the same real K=10
  enrollment/query trials. Mean prototype is the default scorer; max similarity
  and top-k mean are optional, to be declared before a scored run.
  paired_test_trials.csv aligns per-trial changes; report separate results on
  the predefined unseen-character subset. Both arms use the same real samples
  in each epoch, seeds, number of optimizer updates, feature normalizer and VAT
  speed thresholds fitted from real Train, and architecture. The augmented
  arm adds synthetic draws to the same real minibatches. Best epoch uses only
  real Dev AUC (EER ties); both arms freeze before test scoring. These are
  verification metrics, not closed-set classification accuracy.
- **Diversity:** quality.json reports multiseed distances within each requested
  writer–character condition, resampled six-axis DTW, and exact repeats.
  Predicted length is fixed within a condition; this does not demonstrate
  duration diversity or recover a real repeat distribution from one recording.
- **Distribution / manifold proxies:** equal-count matched-condition kNN
  precision, recall, density and coverage, plus RBF MMD on normalized
  time-domain, spectral, autocorrelation and cross-axis features. Only real
  verification Train is used to standardize features; length is excluded from
  manifold features and evaluated separately. DTW to the single canonical real
  recording supplies a paired discrepancy diagnostic, not a required waveform
  match. RMS, amplitude, spectral centroid, constants, zeros and valid length
  statistics are reported separately.
- **Memorization diagnostic:** feature-space nearest-neighbor distance to real
  generator training examples within the verification training cohort,
  compared with the real leave-one-out distances, plus exact float32 matches.
  A low distance is not proof of memorization, and this does not cover the
  generator's out-of-cohort examples.
- **Signals:** samples/signals/*.npy contain [time,6] float32 values in original
  units (ax/ay/az/gx/gy/gz). samples.json records the valid point count and
  deterministic per-sample seed; tails are exactly zero and excluded from all
  metrics. No real Excel is modified. For verifier feature extraction only,
  synthetic time points receive uniform timestamps at the configured sample
  rate, and use the existing gravity policy. This is a modeling assumption,
  not recovered timing information.
