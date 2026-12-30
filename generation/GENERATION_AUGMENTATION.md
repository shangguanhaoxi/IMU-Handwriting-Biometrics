# IMU generation and verification augmentation

The generator and OMC verifier remain separate. Sampling defaults to **all nine
known writers and all learned characters**, prioritizing writer–character
combinations absent from **generator** Train. No target real sequence or target
record's length enters the sampler. The optional --writers verification-train
restricts a generation run to the verification training writer/character subset.

For downstream augmentation, only generated data for **A, F, lrx, sg, yl**
and verification-training characters enter OMC training under the default
protocol. The verifier filters out all other generated entries using their
manifest, without reading the excluded signal files. Discard counts are
reported by writer and reason. All verification Dev/Test enrollment and queries
use original real signals only.

## Important: exploration versus independent evaluation

The existing epoch-96 joint adapter was fitted/model-selected with data from
all nine writers, including verification Dev/Test writers, and characters
outside verification Train. Restricting the output writer labels does **not**
undo that exposure. These commands require an explicit override for that
adapter in the downstream verifier and mark the result exploratory. Standalone
sampling and signal quality evaluation do not require the override. A strict study requires training,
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

Smoke: up to nine pairs (round-robin over writers), two noise draws per pair. Uses the existing
same-fold VAE/Flow base weights and the joint epoch-96 best adapter by default.

~~~bash
OUT=generation/outputs/verification_augmentation_smoke
python -m generation.sample --output-dir "$OUT/samples" \
  --limit-pairs 9 --samples-per-pair 2 --steps 10 --batch-size 4 --device cuda
python -m generation.evaluate --samples-dir "$OUT/samples" --out "$OUT/quality.json"
~~~

Full exploratory comparison. Use a new output directory; existing outputs are
never overwritten. Set batch size according to GPU memory. The modules have
separate --help options for data, metadata, base weights, adapter and protocol.

~~~bash
OUT=generation/outputs/verification_augmentation_full
python -m generation.sample --output-dir "$OUT/samples" \
  --samples-per-pair 5 --steps 10 --batch-size 4 --device cuda
python -m generation.evaluate --samples-dir "$OUT/samples" --out "$OUT/quality.json"
python -m generation.verification_ab --samples-dir "$OUT/samples" \
  --output-dir "$OUT/verification" --synthetic-ratio 0.25 \
  --epochs 100 --batch-size 16 --seed 42 --device cuda --allow-exploratory
~~~

For a pipeline-only downstream smoke, use the full sample directory or a smoke
set that retains eligible synthetic samples for all five verification-training
writers after filtering, a separate output directory and --epochs 1.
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
- **Distribution / manifold proxies:** overall and per-writer kNN precision,
  recall, density, coverage, and RBF MMD on standardized time-domain, spectral,
  autocorrelation and cross-axis features. Counts are balanced inside each writer
  with one draw per generated condition, but character mixes may differ. Only
  real generator Train data for the chosen scope are used as reference and for
  standardization. Standalone evaluation does not read real generator Dev/Test.
  Length is excluded from manifold features. Paired length/DTW is only available
  for pairs observed in generator Train; it is normally unavailable in a
  missing-pairs run. RMS, amplitudes, spectral centroid, constants, zeros and
  lengths are reported separately.
- **Memorization diagnostic:** feature-space nearest-neighbor distance to real
  generator training examples within the standalone writer/character scope,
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
