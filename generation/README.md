# Generation

This directory contains the generative-model research code. It is kept separate from the existing omc/ recognition implementation and verification/ experiments.

## Project-specific handwriting generation plan

Before implementing project-specific generation code, read
[HANDWRITING_GENERATION_PLAN.md](HANDWRITING_GENERATION_PLAN.md). It defines the
Subject–Character missing-pair generation objective, pair-level data split,
variable-length zero-padding and masking, point-count statistics, conditional
Flow Matching design, and evaluation boundaries.

This plan is a research design document, not an implementation or a claim that
the handwriting generation experiments have already passed.

## Stage 1: prepare handwriting data and the pair-level split

The first project-specific implementation stage is the one-time metadata preparation
pipeline. It is independent of the OMC training code and does not modify files under
`omc/` or `verification/`.

From the repository root on AutoDL:

~~~bash
python -m pip install -r generation/requirements.txt

python -m generation.prepare_data \
  --data-path ../excel \
  --character-config imu_split_config.json \
  --output-dir generation/data \
  --seed 42 \
  --train-fraction 0.70 \
  --dev-fraction 0.10 \
  --test-fraction 0.20
~~~

The script discovers recordings under `<data-path>/<subject>/`, recognizes the
50-character inventory in `imu_split_config.json`, reads the six signal columns,
and records the number of valid numeric rows in each Excel file. All trials
belonging to the same `(subject_id, character_id)` pair are assigned to the same
split. The default split requires at least 20 Train pairs per subject and at
least 3 Train subjects per character.

The parser follows the current OMC spreadsheet convention: XLSX uses the first
six numeric columns as `ax, ay, az, gx, gy, gz`; legacy XLS uses separate
accelerometer/gyroscope sheets and aligns them by timestamps. It deliberately
does **not** apply gravity correction, resample XLSX sequences, time-warp, or
trim zero-valued rows. XLSX row order and row count are preserved. Legacy XLS channels are
timestamp-aligned, with gyroscope interpolation onto accelerometer timestamps
only when the two sheets need alignment; the 100 Hz fallback is used only when
legacy timestamps are absent and is not a model condition. Zero-valued rows
present in the source Excel are treated as observations, not inferred padding.
The gravity convention must be resolved before model training because the
current project metadata describes different provisional accelerometer
conventions for different subjects.

The output directory is ignored by Git because it contains data-derived CSV
metadata. The command writes:

- `sequence_lengths.csv`: one row per source file, including pair, split,
  relative path, SHA-256, and effective point count;
- `sequence_length_summary.csv`: overall, split-level, subject-level, and
  character-level length summaries;
- `generation_split.json`: the complete deterministic pair assignment,
  seed, split fractions, and Train coverage constraints;
- `length_model_train.json`: a two-factor additive log-length baseline fitted
  **only on Train**;
- `normalization.json`: six-channel population mean/std fitted over valid
  **Train points only**; padding is set to the normalized value corresponding
  to raw physical zero;
- `dataset_manifest.json`: channel order, sequence geometry, and leakage metadata;
- `ignored_files.csv`, `skipped_records.csv`, and `prepare_report.json`: QC records.

The unified input length is calculated from the longest valid sequence in the
scanned dataset and rounded upward to a multiple of 16. This is required by the
pinned LRF-IMU geometry: the VAE has a temporal stride of 4, and the Flow U-Net
has two factor-2 downsampling stages in latent space. No sequence is truncated
by this preparation step.

The first run refuses to overwrite existing metadata. If the source data or
split settings are intentionally changed, review the existing outputs and then
rerun with `--overwrite`. Parse failures stop preparation by default; inspect
`skipped_records.csv` before explicitly opting into `--allow-skipped`.

Run the synthetic unit tests from the repository root:

~~~bash
python -m unittest discover -s generation/tests -v
~~~

This stage prepares metadata and a Train-only normalizer. The accompanying
`generation.dataset.SequenceDataset` reads only the requested split, applies
the saved normalizer, right-pads to the manifest length, returns a valid-point
mask and a latent mask, and can cache parsed arrays in RAM to avoid reparsing
Excel files every epoch. It does not train the VAE or Flow model, save raw
participant signal arrays, or establish that the generation model has passed
an experiment.

## Stage 2: validate the original VAE reconstruction

After Stage 1 has completed successfully, install the pinned upstream package
from the initialized submodule and run the reconstruction diagnostic:

~~~bash
python -m pip install -e "generation/lrf_imu[training]"

python -m generation.validate_vae \
  --data-path ../excel \
  --metadata-dir generation/data \
  --vae-checkpoint generation/checkpoint-lrf/fold_01/vae.pt \
  --checkpoint-manifest generation/checkpoint-lrf/fold_01/manifest.json \
  --splits train dev \
  --batch-size 8 \
  --device auto
~~~

The validator checks the VAE checkpoint SHA-256 against its downloaded
manifest, loads the original six-channel VAE with strict state-dict matching,
and computes reconstruction errors only over valid (non-padding) points.
It reports normalized MAE/RMSE and per-axis errors converted back to the
original channel units. It evaluates Train and Dev, not Test, and writes only
metadata to `generation/outputs/vae_pretrained_validation.json`.

This is a diagnostic of whether the pretrained VAE can reconstruct the
handwriting signal under the selected input normalization and sequence
geometry. It does not fine-tune the VAE, validate Flow Matching, or establish
that generated samples are useful. Review both Train and Dev errors before
proceeding to VAE fine-tuning.

## LRF-IMU upstream implementation

The official public LRF-IMU repository is linked as a Git submodule:

- Upstream: https://github.com/aminsens/LRF-IMU
- Local path: generation/lrf_imu/
- Pinned upstream commit: ba333680db97a7bfeaf3e3540274b53dfb9d99c7
- Paper: Amin Rezaei, Morten Kjærgaard, and Jasper Schipperijn, *A latent rectified flow approach to generate synthetic wearable data – a LABDA solution*, Machine Learning: Health (2026), https://doi.org/10.1088/3049-477X/ae91ef

The upstream repository does not declare a repository license at the pinned commit. To avoid copying and redistributing source files without an explicit license, this project records the upstream source as a submodule rather than vendoring its files. Check the upstream licensing/permission before redistributing modified upstream code.

### Clone and initialize the source

For a fresh clone:

~~~bash
git clone --recurse-submodules https://github.com/shangguanhaoxi/IMU-Handwriting-Biometrics.git
cd IMU-Handwriting-Biometrics
~~~

For an existing checkout after pulling the parent repository:

~~~bash
git submodule sync --recursive
git submodule update --init --recursive
~~~

Install the upstream training dependencies in the intended Python environment:

~~~bash
cd generation/lrf_imu
python -m pip install -e ".[training]"
~~~

The upstream package supports Python 3.10+. The repository's own README and reproducibility documents are the source of truth for its environment and commands.

## Pretrained six-channel checkpoints

The checkpoint files are hosted separately from the GitHub source repository on Hugging Face:

- Model repository: https://huggingface.co/Aminrezaei/LRF-IMU
- Six-channel configuration: configs/six_channel_160_40.yaml
- Fold-specific matched pairs: checkpoints/six_channel/fold_XX/{vae.pt,flow.pt,manifest.json}
- The model card lists folds 01, 02, 03, 05, 08, 09, 10, 11, 12, 13, 14, 16.

Do not commit downloaded checkpoints or generated samples to this Git repository. The project ignores `generation/checkpoint-lrf/` so the downloaded weights, config, and manifest remain local to AutoDL.

The current project code expects this local layout:

~~~text
generation/checkpoint-lrf/
├── six_channel_160_40.yaml
└── fold_01/
    ├── vae.pt
    ├── flow.pt
    └── manifest.json
~~~

To download the matched fold while preserving the Hugging Face repository paths, then arrange the files in the layout above:

~~~bash
python -m pip install -U huggingface_hub
hf download Aminrezaei/LRF-IMU \
  model_index.json \
  configs/six_channel_160_40.yaml \
  checkpoints/six_channel/fold_01/manifest.json \
  checkpoints/six_channel/fold_01/vae.pt \
  checkpoints/six_channel/fold_01/flow.pt \
  --local-dir /tmp/lrf_imu_download

mkdir -p generation/checkpoint-lrf/fold_01
cp /tmp/lrf_imu_download/configs/six_channel_160_40.yaml \
   generation/checkpoint-lrf/six_channel_160_40.yaml
cp /tmp/lrf_imu_download/checkpoints/six_channel/fold_01/{manifest.json,vae.pt,flow.pt} \
   generation/checkpoint-lrf/fold_01/
~~~

Fold IDs refer to REALDISP participants, not this handwriting dataset. Keep the VAE, Flow, and manifest from the same fold together.

## Important transfer-learning constraints

The released six-channel model was trained on REALDISP right-thigh wearable IMU data: 50 Hz, 160-sample windows, six channels (three accelerometer + three gyroscope), a 48-by-40 latent representation, and four activity classes. Its activity labels are not handwriting-character labels.

For this project, treat the released weights only as candidate initialization weights. Before fine-tuning the Flow model, validate the VAE reconstruction on our six-axis handwriting signals. The pinned VAE implementation accepts temporal lengths divisible by its stride of 4; the Flow U-Net has two factor-2 downsampling stages, so its latent length must be divisible by 4 as well. Consequently, the combined input length must be divisible by 16. This is shape compatibility only: the released checkpoint was trained with 160 input points and 40 latent steps, so reconstruction quality at the handwriting dataset's longer length must be measured rather than assumed. The activity-conditioning interface also needs adaptation for character-conditioned generation. Preserve the upstream checkpoints and configs unchanged; implement project-specific adapters and experiments outside the submodule unless upstream permission and a deliberate fork are established.

The upstream model card documents unresolved differences between the paper description and historical checkpoint configuration (exact_paper_reproduction=false). Read MODEL_CARD.md, REPRODUCIBILITY.md, and docs/KNOWN_DISCREPANCIES.md before interpreting a result as an exact paper reproduction.
