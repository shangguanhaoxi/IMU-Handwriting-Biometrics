# Generation

This directory contains the generative-model research code. It is kept separate from the existing omc/ recognition implementation and verification/ experiments.

## Project-specific handwriting generation plan

Before implementing project-specific generation code, read
[HANDWRITING_GENERATION_PLAN.md](HANDWRITING_GENERATION_PLAN.md). It defines the
Subject–Character missing-pair generation objective, pair-level data split,
variable-length zero-padding and masking, point-count statistics, conditional
Flow Matching design, and evaluation boundaries.

The research plan records the scientific protocol. Project-specific data,
LoRA, joint-model, and training entrypoints are implemented, but no handwriting
generation training run has yet been executed or validated.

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

## Stage 2: joint VAE + Flow LoRA fine-tuning

The handwriting experiment does **not** train the VAE separately and then freeze
it for Flow training. The VAE and Flow U-Net are adapted together in one
optimization loop using LoRA.

From the repository root, install the pinned upstream implementation and run
the adapter/gradient tests:

~~~bash
python -m pip install -e "generation/lrf_imu[training]"
python -m unittest discover -s generation/tests -v
~~~

Then launch joint fine-tuning using the already prepared generation/data/
directory and a matched six-channel VAE/Flow checkpoint pair from the same
upstream fold:

~~~bash
python -m generation.train_joint \
  --data-path ../excel \
  --metadata-dir generation/data \
  --checkpoint-dir generation/checkpoint-lrf/fold_01 \
  --output-dir generation/outputs/joint_lora \
  --epochs 100 \
  --patience 15 \
  --batch-size 2 \
  --lora-rank 4 \
  --lora-alpha 8 \
  --vae-lr 5e-5 \
  --flow-lr 1e-4 \
  --embedding-lr 3e-4 \
  --device cuda
~~~

The default checkpoint directory must contain vae.pt, flow.pt, and
manifest.json. The trainer verifies both checkpoint hashes against the
manifest, then uses the upstream strict checkpoint loaders. It reads the
existing sequence_lengths.csv, dataset_manifest.json, and
normalization.json; it does not rescan or rewrite the prepared metadata.
The original Excel recordings must still be accessible through --data-path:
generation/data/ stores split/length/normalization metadata, not the raw IMU
arrays, and the Dataset loads source recordings by their recorded relative paths.

**Trainable parameters:**

- VAE Encoder LoRA and Decoder LoRA;
- Flow U-Net LoRA;
- newly initialized Subject and Character embeddings.

All original VAE and Flow backbone parameters remain frozen. LoRA is inserted
into ungrouped Linear, Conv1d, and ConvTranspose1d modules. The upstream
grouped/depthwise long-kernel convolutions remain frozen rather than receiving
an inefficient per-channel low-rank factorization. The original four-class
Activity embedding is not used for handwriting; its semantics are replaced
by Subject + Character conditioning.

**Joint gradient path:**

~~~text
                         ┌─ VAE decoder ─ reconstruction loss
IMU ─ VAE encoder ─ z0 ──┤
                         └─ Flow Matching loss ─ Flow U-Net
                              ↑
                    Subject + Character
~~~

The posterior mean z0 stays attached to the VAE encoder graph. Flow Matching
loss therefore updates Flow LoRA and VAE Encoder LoRA in the same backward
pass. The masked reconstruction + KL objective updates VAE Encoder and Decoder
LoRA. Both objectives are combined into one weighted loss and one optimizer
step; there is no standalone VAE fine-tuning stage.

Point masks exclude padded time steps from reconstruction loss. The
downsampled latent mask excludes padded latent positions from KL and Flow
Matching losses. Train is used for gradient updates; Dev is used for early
stopping and best-checkpoint selection; Test is not loaded by this trainer.

The output directory contains:

- best_joint_lora.pt: best Dev adapter-only checkpoint;
- last_joint_lora.pt: final-epoch adapter-only checkpoint;
- train_config.json: checkpoint identities, LoRA topology, split and loss configuration;
- history.csv: train/Dev total, VAE, reconstruction, KL and Flow losses;
- train_summary.json: best epoch and trainable parameter counts.

The .pt adapter checkpoint contains only trainable LoRA/embedding tensors,
optimizer state, and metadata. It does not duplicate the frozen pretrained
backbone weights. Keep the matched original VAE/Flow checkpoints available
when restoring adapters for sampling.

validate_vae.py remains available as an optional, read-only reconstruction
diagnostic. It is not a separate fine-tuning step and is not a prerequisite
for the joint training command.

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

For this project, treat the released weights only as candidate initialization weights. The VAE and Flow U-Net are jointly fine-tuned using LoRA; there is no standalone VAE fine-tuning stage. An optional read-only VAE reconstruction diagnostic is available, but it is not a prerequisite for the joint training loop. The pinned VAE implementation accepts temporal lengths divisible by its stride of 4; the Flow U-Net has two factor-2 downsampling stages, so its latent length must be divisible by 4 as well. Consequently, the combined input length must be divisible by 16. This is shape compatibility only: the released checkpoint was trained with 160 input points and 40 latent steps, so reconstruction quality at the handwriting dataset's longer length must be measured rather than assumed. The activity-conditioning interface is replaced by Subject + Character embeddings. Preserve the upstream checkpoints and configs unchanged; implement project-specific adapters and experiments outside the submodule unless upstream permission and a deliberate fork are established.

The upstream model card documents unresolved differences between the paper description and historical checkpoint configuration (exact_paper_reproduction=false). Read MODEL_CARD.md, REPRODUCIBILITY.md, and docs/KNOWN_DISCREPANCIES.md before interpreting a result as an exact paper reproduction.
