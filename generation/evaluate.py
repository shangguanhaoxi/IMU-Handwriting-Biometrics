"""Compare synthetic IMU structure/diversity against real verification-training signals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import wasserstein_distance

from .data import read_six_axis_record
from .sampling import metadata, read_json, scope, sha, write_json

METADATA_NAMES = ("dataset_manifest.json", "generation_split.json", "normalization.json",
                  "length_model_train.json", "sequence_lengths.csv")


def load_samples(out, protocol_path, split_path, metadata_dir, *,
                 downstream=False, allow_exploratory=False, allowed_pairs=None):
    from omc.data import load_split_config
    from verification.protocol import load_protocol

    out = Path(out)
    manifest, source, _, _ = metadata(metadata_dir)
    cfg = load_split_config(split_path)
    protocol = load_protocol(protocol_path, cfg["active_subjects"], cfg)
    audit = scope(protocol, cfg["train_characters"], manifest, source,
                  allow_exploratory=(not downstream or allow_exploratory))
    run = read_json(out / "run.json")
    seen = {(r["subject_id"], r["character_id"]) for r in source if r["split"] == "train"}
    writer_scope = run.get("writer_scope")
    if writer_scope == "all":
        writers = {s for s, _ in seen}
        characters = {c for _, c in seen}
    elif writer_scope == "verification-train":
        writers = set(protocol["train_subjects"])
        characters = set(cfg["train_characters"]) & {c for _, c in seen}
    else:
        raise ValueError("Unknown sample writer scope; generate a new schema-2 run")
    if (run.get("schema_version") != 2 or run.get("status") != "completed"
            or run.get("downstream_scope") != audit
            or run.get("allowed_writers") != sorted(writers)
            or run.get("allowed_characters") != sorted(characters)
            or run.get("protocol_sha256") != sha(protocol_path)
            or run.get("split_config_sha256") != sha(split_path)
            or run.get("generator_metadata_sha256") != {
                n: sha(Path(metadata_dir) / n) for n in METADATA_NAMES}
            or run.get("samples_sha256") != sha(out / "samples.json")
            or run.get("signal_axes") != ["ax", "ay", "az", "gx", "gy", "gz"]
            or run.get("layout") != "time,channel"):
        raise ValueError("Generation run/configuration mismatch, or incomplete sample provenance")
    records = read_json(out / "samples.json")
    if len(records) != run["record_count"] or not records:
        raise ValueError("Missing samples")
    keys, ids, seeds = set(), set(), set()
    for r in records:
        s, c, replica = r["subject"], r["character"], r["replicate"]
        rid = r["sample_id"]
        n, padded = r["valid_length"], r["padded_length"]
        if (s not in writers or c not in characters
                or not isinstance(replica, int) or replica < 0 or (s, c, replica) in keys
                or rid in ids or r["seed"] in seeds or r["path"] != f"signals/{rid}.npy"
                or "/" in rid or "\\" in rid or not rid.startswith("syn_")
                or not isinstance(n, int) or not 4 <= n <= padded
                or padded != ((n + 15) // 16) * 16
                or padded > manifest["sequence"]["model_input_length"]
                or r["pair_seen_in_generator_train"] != ((s, c) in seen)
                or (run["pair_policy"] == "missing_generator_train" and (s, c) in seen)):
            raise ValueError("Duplicate, out-of-scope or inconsistent generated sample")
        keys.add((s, c, replica))
        ids.add(rid)
        seeds.add(r["seed"])
    groups = Counter((r["subject"], r["character"]) for r in records)
    if (len(groups) != run["pair_count"]
            or set(groups.values()) != {run["samples_per_pair"]}
            or any(r["replicate"] >= run["samples_per_pair"] for r in records)
            or dict(Counter(r["subject"] for r in records)) != run["counts_by_writer"]):
        raise ValueError("Incomplete or unequal replicate counts")

    selected, rejected = [], Counter()
    train_writers, train_chars = set(protocol["train_subjects"]), set(cfg["train_characters"])
    for r in records:
        s, c = r["subject"], r["character"]
        if downstream and s not in train_writers:
            group = "dev" if s in protocol["dev_subjects"] else (
                "test" if s in protocol["test_subjects"] else "not_in_protocol")
            rejected[f"writer_{group}"] += 1
            continue
        if downstream and c not in train_chars:
            group = "val" if c in cfg["val_characters"] else (
                "test" if c in cfg["test_characters"] else "not_in_config")
            rejected[f"character_{group}"] += 1
            continue
        if allowed_pairs is not None and (s, c) not in allowed_pairs:
            rejected["diagnostic_pair_outside_scope"] += 1
            continue
        # The downstream verifier never opens discarded synthetic signal files.
        path = out / r["path"]
        if not path.resolve().is_relative_to(out.resolve()) or sha(path) != r["sha256"]:
            raise ValueError("Generated signal file outside run directory or corrupt")
        array = np.load(path, allow_pickle=False)
        n, padded = r["valid_length"], r["padded_length"]
        if (array.shape != (padded, 6) or array.dtype != np.float32
                or not np.isfinite(array).all() or np.any(array[n:] != 0)):
            raise ValueError("Generated signal has wrong shape/dtype, NaN/Inf or nonzero padding")
        selected.append({**r, "signal": array[:n]})
    if not selected:
        raise ValueError("No generated samples eligible for this analysis")
    selection = {
        "manifest_total": len(records), "loaded": len(selected),
        "loaded_by_writer": dict(Counter(r["subject"] for r in selected)),
        "discarded_not_loaded": len(records) - len(selected),
        "discarded_by_reason_writer_first": dict(rejected),
        "discarded_by_writer": dict(Counter(r["subject"] for r in records)
                                    - Counter(r["subject"] for r in selected)),
    }
    return selected, run, protocol, cfg, source, selection


def features(x):
    """Time/spectral features on valid points only; no length feature for manifold."""
    x = np.asarray(x, dtype=np.float64)
    centered = x - x.mean(0)
    fft = np.abs(np.fft.rfft(centered * np.hanning(len(x))[:, None], axis=0))**2
    f = np.fft.rfftfreq(len(x))
    total = np.maximum(fft.sum(0), 1e-12)
    bands = [fft[(f >= lo) & (f < hi)].sum(0) / total
             for lo, hi in ((0, .025), (.025, .05), (.05, .15), (.15, .500001))]
    rms = np.sqrt(np.mean(x*x, axis=0))
    corr = (centered.T @ centered
            / np.maximum(np.outer(np.linalg.norm(centered, axis=0),
                                  np.linalg.norm(centered, axis=0)), 1e-12))
    denom = np.maximum(np.sum(centered**2, axis=0), 1e-12)
    autocorr = [np.sum(centered[:-lag]*centered[lag:], axis=0) / denom
                for lag in (1, 2, 4) if len(x) > lag]
    while len(autocorr) < 3:
        autocorr.append(np.zeros(6))
    return np.concatenate([x.mean(0), np.log(np.maximum(rms, 1e-12)),
                           x.std(0), np.ptp(x, axis=0),
                           np.dot(f, fft) / total, *bands, *autocorr,
                           corr[np.triu_indices(6, 1)]])


def physical_dtw_inputs(x, scale, points=48):
    # Resampling here is metric-only; saved generated signals remain unmodified.
    t = np.linspace(0, 1, len(x))
    grid = np.linspace(0, 1, points)
    return np.stack([np.interp(grid, t, x[:, i] / scale[i]) for i in range(6)], axis=1)


def dtw(a, b):
    """Multichannel Euclidean DTW, cost divided by the sum of segment lengths."""
    d = cdist(a, b)
    previous = np.full(len(b) + 1, np.inf)
    previous[0] = 0
    for row in d:
        current = np.full_like(previous, np.inf)
        for j, v in enumerate(row, 1):
            current[j] = v + min(previous[j], current[j-1], previous[j-1])
        previous = current
    return float(previous[-1] / (len(a) + len(b)))


def summary(values):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return {"n": 0}
    return {"n": len(x), "mean": float(x.mean()), "median": float(np.median(x)),
            "p05": float(np.quantile(x, .05)), "p95": float(np.quantile(x, .95))}


def manifold(real, generated):
    """Equal-size feature manifold proxy: kNN PRDC and RBF MMD, not ground truth."""
    n = len(real)
    if n != len(generated) or n < 3:
        return {"available": False, "reason": "requires >=3 real and synthetic signals per group"}
    k = min(5, n - 1)
    rr, gg, rg = cdist(real, real), cdist(generated, generated), cdist(real, generated)
    positive = rr[rr > 0]
    sigma = float(np.median(positive)) if len(positive) else 1.
    mmd = float(np.exp(-(rr/sigma)**2/2).mean() + np.exp(-(gg/sigma)**2/2).mean()
                - 2*np.exp(-(rg/sigma)**2/2).mean())
    np.fill_diagonal(rr, np.inf)
    np.fill_diagonal(gg, np.inf)
    r_r = np.partition(rr, k-1, axis=1)[:, k-1]
    r_g = np.partition(gg, k-1, axis=1)[:, k-1]
    inside_real = rg <= r_r[:, None]
    inside_gen = rg <= r_g[None, :]
    return {"available": True, "n_per_group": n, "k": k, "rbf_sigma_real": sigma,
            "mmd2_biased": max(0., mmd),
            "knn_precision": float(inside_real.any(0).mean()),
            "knn_recall": float(inside_gen.any(1).mean()),
            "knn_density": float(inside_real.sum(0).mean()/k),
            "knn_coverage": float(inside_real.any(1).mean())}


def evaluate(records, real_records):
    groups = defaultdict(list)
    for r in records:
        groups[(r["subject"], r["character"])].append(r)
    real = np.stack([features(r["signal"]) for r in real_records])
    synth = np.stack([features(r["signal"]) for r in records])
    mean, std = real.mean(0), real.std(0)
    # Eliminate coordinates constant in real data instead of dividing by epsilon.
    mask = std > 1e-8
    if not mask.any():
        raise ValueError("Real training signals are degenerate in all quality features")
    re, sy = [(x[:, mask] - mean[mask]) / std[mask] for x in (real, synth)]
    raw_scale = np.std(np.concatenate([r["signal"] for r in real_records]), axis=0)
    raw_scale = np.where(raw_scale > 1e-8, raw_scale, 1.)
    real_by_pair = {}
    for i, row in enumerate(real_records):
        # Use first reproducibly ordered real recording if multiple exist.
        real_by_pair.setdefault((row["subject"], row["character"]), i)
    distances = cdist(sy, re)
    core_idx = [i for i, r in enumerate(real_records) if r["generator_train"]]
    if not core_idx:
        raise ValueError("No verifier-training record also belongs to the generator training split")
    rr = cdist(re[core_idx], re[core_idx])
    np.fill_diagonal(rr, np.inf)
    train_nn = distances[:, core_idx].min(1)
    train_ref = rr.min(1) if len(core_idx) > 1 else []
    inds = {r["sample_id"]: i for i, r in enumerate(records)}
    # A missing generator-training combination generally has no matched Train
    # recording. Compare equal real/synthetic counts per writer instead and
    # disclose the unmatched character mix. No generator Dev/Test data are read.
    real_by_writer, gen_by_writer = defaultdict(list), defaultdict(list)
    for i, r in enumerate(real_records):
        real_by_writer[r["subject"]].append(i)
    for key in sorted(groups):
        first = min(groups[key], key=lambda r: r["replicate"])
        gen_by_writer[key[0]].append(inds[first["sample_id"]])
    rng = np.random.default_rng(42)
    real_matched, synth_matched, by_writer = [], [], {}
    for writer in sorted(gen_by_writer):
        rs, gs = real_by_writer[writer], gen_by_writer[writer]
        n = min(len(rs), len(gs))
        ri = rng.permutation(rs)[:n].astype(int).tolist()
        gi = rng.permutation(gs)[:n].astype(int).tolist()
        real_matched.extend(ri)
        synth_matched.extend(gi)
        by_writer[writer] = {
            "real_train_records": len(rs), "generated_records": sum(
                len(items) for key, items in groups.items() if key[0] == writer),
            "generated_conditions": len(gs), "distribution": manifold(re[ri], sy[gi]),
            "generator_train_nearest_neighbor_distance": summary(
                [train_nn[i] for i, r in enumerate(records) if r["subject"] == writer]),
        }
    pair_report, paired_dtw, length_errors = [], [], []
    for key, variants in sorted(groups.items()):
        ids = [inds[r["sample_id"]] for r in variants]
        warped = [physical_dtw_inputs(r["signal"], raw_scale) for r in variants]
        ds = [dtw(x, y) for x, y in combinations(warped, 2)]
        unique = {r["signal"].tobytes() for r in variants}
        if key in real_by_pair:
            reference = real_records[real_by_pair[key]]["signal"]
            ref_curve = physical_dtw_inputs(reference, raw_scale)
            paired_dtw.extend(dtw(x, ref_curve) for x in warped)
            length_errors.append(len(variants[0]["signal"]) - len(reference))
        pair_report.append({"subject": key[0], "character": key[1], "n": len(ids),
                            "exact_unique": len(unique), "feature_distances": summary(pdist(sy[ids])),
                            "resampled_dtw": summary(ds)})
    length_real = [len(r["signal"]) for r in real_records]
    length_gen = [len(r["signal"]) for r in records]
    lengths = {"real_points": summary(length_real), "generated_points": summary(length_gen),
               "wasserstein_points_unmatched_cohorts": float(wasserstein_distance(length_real, length_gen)),
               "paired_n": len(length_errors)}
    if length_errors:
        lengths.update(paired_MAE_points=float(np.abs(length_errors).mean()),
                       paired_RMSE_points=float(np.square(length_errors).mean()**.5))
    axis_quality = {}
    for name, first in (("mean", 0), ("rms", 6), ("std", 12), ("peak_to_peak", 18),
                        ("spectral_centroid_cycles_per_point", 24)):
        axis_quality[name] = [
            {"axis": axis,
             "real": summary(np.exp(real[:, first+i]) if name == "rms" else real[:, first+i]),
             "synthetic": summary(np.exp(synth[:, first+i]) if name == "rms" else synth[:, first+i])}
            for i, axis in enumerate(("ax", "ay", "az", "gx", "gy", "gz"))
        ]
    core_exact = {real_records[i]["signal"].astype(np.float32).tobytes() for i in core_idx}
    return {
        "real_reference_n": len(real_records), "generated_n": len(records),
        "feature_dimensions_retained": int(mask.sum()),
        "axis_quality": axis_quality, "length": lengths,
        "sanity": {"all_zero_samples": sum(not np.any(r["signal"]) for r in records),
                   "any_constant_channel_samples": sum(bool(np.any(np.ptp(r["signal"], axis=0) < 1e-8))
                                                       for r in records)},
        "distribution": manifold(re[real_matched], sy[synth_matched]),
        "per_writer": by_writer,
        "nearest_neighbor": {
            "generated_to_real_generator_train": summary(train_nn),
            "leave_one_out_generator_train_to_train": summary(train_ref),
            "generator_training_reference_n": len(core_idx),
            "exact_float32_matches": sum(r["signal"].tobytes() in core_exact for r in records),
        },
        "diversity": {
            "conditions": len(groups),
            "conditions_with_multiple_draws": sum(len(rows) > 1 for rows in groups.values()),
            "duplicate_draws": sum(row["n"] - row["exact_unique"] for row in pair_report),
            "per_condition": pair_report,
        },
        "dtw_to_one_real_record_per_condition": summary(paired_dtw),
        "limitations": [
            "PRDC and MMD are proxies in handcrafted standardized features, not a proof of a physical manifold.",
            "Distribution takes one draw per condition and balances real/synthetic sample counts within each writer; character mixes may differ.",
            "References/scaling use only real generator Train for the selected writer/character scope.",
            "Paired length/DTW metrics are available only when the requested pair has a real generator Train record.",
            "Same-condition diversity cannot be validated against a repeat distribution with one real recording.",
            "Nearest-neighbor distances and exact matches diagnose, but do not certify absence of memorization.",
            "DTW resamples to 48 points and divides accumulated cost by 96. Raw signals are not resampled.",
        ],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples-dir", required=True, type=Path)
    p.add_argument("--data-path", default="../excel", type=Path)
    p.add_argument("--metadata-dir", default="generation/data", type=Path)
    p.add_argument("--protocol", default="verification/multitemplate_protocol.json", type=Path)
    p.add_argument("--split-config", default="imu_split_config.json", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--allow-exploratory", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.out.exists():
        p.error("Use a new output file")
    records, run, _, _, source, selection = load_samples(
        a.samples_dir, a.protocol, a.split_config, a.metadata_dir)
    root = a.data_path.resolve()
    writers = {r["subject"] for r in records}
    allowed_chars = set(run["allowed_characters"])
    real = []
    for r in sorted(source, key=lambda row: row["file_path"]):
        subject, char = r["subject_id"], r["character_id"]
        if r["split"] != "train" or subject not in writers or char not in allowed_chars:
            continue
        path = (root / r["file_path"]).resolve()
        if not path.is_relative_to(root) or sha(path) != r["sha256"]:
            raise ValueError("Real reference source changed or outside data root")
        x = read_six_axis_record(path)
        if len(x) != int(r["valid_length"]):
            raise ValueError("Source length changed")
        if len(x) < 4:
            raise ValueError("Real reference shorter than four points")
        real.append({"signal": x, "subject": subject, "character": char,
                     "generator_train": r["split"] == "train"})
    result = evaluate(records, real)
    result.update(analysis="standalone_generation", reference_scope="real_generator_train_only",
                  writer_scope=run["writer_scope"], sample_selection=selection,
                  samples_manifest_sha256=run["samples_sha256"])
    a.out.parent.mkdir(exist_ok=True, parents=True)
    write_json(a.out, result)
    print(f"Saved quality and diversity metrics to {a.out}", flush=True)


if __name__ == "__main__":
    main()
