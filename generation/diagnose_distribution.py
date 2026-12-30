"""Locate distribution shifts without regenerating data or updating a model."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .dataset import normalize_and_pad
from .diagnostic_data import add_inputs, canonical, paired_inputs
from .evaluate import dtw, features, manifold, physical_dtw_inputs, summary
from .sampling import load_adapter, restore, sha, write_json

AXES = ("ax", "ay", "az", "gx", "gy", "gz")
FAMILIES = ["mean", "log_rms", "std", "peak_to_peak", "spectral_centroid",
            "psd_0_025", "psd_025_05", "psd_05_15", "psd_15_50",
            "autocorr_lag1", "autocorr_lag2", "autocorr_lag4"]
FEATURE_NAMES = [f"{field}:{axis}" for field in FAMILIES for axis in AXES] + [
    "corr:" + AXES[i] + "/" + AXES[j] for i in range(6) for j in range(i+1, 6)
]


def reconstruct(vae, x, norm, device):
    """Same true point count, 16-aligned physical-zero padding, deterministic mean."""
    import torch

    n = len(x)
    padded = (n+15)//16*16
    standard, _ = normalize_and_pad(x, valid_length=n, target_length=padded,
                                    mean=norm["mean"], std=norm["std"])
    with torch.inference_mode():
        z, logvar = vae.encode(torch.from_numpy(standard[None]).to(device))
        decoded = vae.decode(z)
        if (z.shape != (1, 48, padded//4) or logvar.shape != z.shape
                or decoded.shape != (1, 6, padded)):
            raise ValueError("VAE encode/decode geometry changed")
    raw = decoded[0, :, :n].T.float().cpu().numpy()
    raw = raw * np.asarray(norm["std"], np.float32) + np.asarray(norm["mean"], np.float32)
    valid_z = z[0, :, :(n+3)//4].float().cpu().numpy()
    if not np.isfinite(raw).all() or not np.isfinite(valid_z).all():
        raise ValueError("Nonfinite VAE reconstruction/latent")
    return raw, {"posterior_mean_avg": float(valid_z.mean()),
                 "posterior_mean_rms": float(np.sqrt(np.mean(valid_z**2))),
                 "posterior_mean_temporal_sd_avg": float(valid_z.std(1).mean())}


def scaling(train_features):
    """Tiny-SD sensitivity: report familiar z-distance and a train-only scale floor."""
    mean, sd = train_features.mean(0), train_features.std(0)
    family = np.asarray([n.split(":")[0] for n in FEATURE_NAMES])
    if len(sd) != len(family):
        raise ValueError("Feature names do not match quality feature implementation")
    kept = sd > 1e-8  # match earlier evaluation convention
    if not kept.any():
        raise ValueError("Real Train reference features are constant")
    floor = np.full_like(sd, 1e-8)
    for group in set(family):
        ind = family == group
        nonzero = sd[ind & kept]
        if len(nonzero):
            floor[ind] = max(1e-8, .01 * float(np.median(nonzero)))
    return mean, sd, kept, floor


def feature_report(matrix):
    return {name: summary(np.exp(matrix[:, j]) if name.startswith("log_rms:") else matrix[:, j])
            for j, name in enumerate(FEATURE_NAMES)}


def contributions(delta, names):
    part = np.mean(delta**2, axis=0)
    total = float(part.sum())
    families = defaultdict(float)
    for name, val in zip(names, part, strict=True):
        families[name.split(":")[0]] += float(val)
    return {
        "total_mean_squared_z_distance": total,
        "top_dimensions": [
            {"feature": names[i], "mean_squared_contribution": float(part[i]),
             "fraction": float(part[i] / total) if total else 0.}
            for i in np.argsort(-part, kind="stable")[:10]],
        "family_fraction": {k: v/total if total else 0. for k, v in sorted(families.items())},
    }


def nearest(query, keys, reference, reference_keys):
    d = cdist(query, reference)
    for i, key in enumerate(keys):
        d[i, [j for j, ref in enumerate(reference_keys) if ref == key]] = np.inf
    vals = d.min(1)
    return summary(vals[np.isfinite(vals)])


def ref_indices(ref_keys, query_keys):
    """Equal reference/query counts per writer, using feature-blind deterministic order."""
    groups = defaultdict(list)
    candidates = defaultdict(list)
    for i, key in enumerate(ref_keys):
        groups[key[0]].append(i)
    for i, key in enumerate(query_keys):
        candidates[key[0]].append(i)
    left, right = [], []
    for writer in sorted(candidates):
        n = min(len(groups[writer]), len(candidates[writer]))
        left.extend(groups[writer][:n])
        right.extend(candidates[writer][:n])
    return left, right


def arm_metrics(arm_rows, true_by_key, train, train_keys, scalers):
    a = np.stack([features(r["signal"]) for r in arm_rows])
    b = np.stack([features(true_by_key[r["key"]]["signal"]) for r in arm_rows])
    mean, sd, keep, floor = scalers
    normalized = lambda x, denom: (x[:, keep] - mean[keep]) / denom[keep]
    names = np.asarray(FEATURE_NAMES)[keep]
    keys = [r["key"] for r in arm_rows]
    first = list(dict.fromkeys(keys))
    first_index = {}
    for i, key in enumerate(keys):
        first_index.setdefault(key, i)
    i, j = ref_indices(train_keys, first)
    summary_by_scale = {}
    for name, denom in (("original_train_sd", sd), ("train_sd_floor", np.maximum(sd, floor))):
        qa, ref = normalized(a, denom), normalized(train, denom)
        summary_by_scale[name] = {
            "nn_to_train_excluding_same_pair": nearest(qa, keys, ref, train_keys),
            "train_reference_distribution_one_draw_per_pair": manifold(
                ref[i], qa[[first_index[first[k]] for k in j]]),
            "matched_real_feature_distance": summary(np.linalg.norm(
                (a[:, keep] - b[:, keep]) / denom[keep], axis=1)),
            "paired_distance_contributions": contributions(
                (a[:, keep] - b[:, keep]) / denom[keep], names),
        }
    return {"samples": len(arm_rows), "pairs": len(first), "raw_and_spectral_features": feature_report(a),
            "feature_scaling_sensitivity": summary_by_scale}


def diagnose(a):
    import torch
    from lrf_imu.checkpoints import load_vae_checkpoint

    _, norm, real, by_key, run, selection = paired_inputs(a)
    adapter = load_adapter(a.adapter)
    model, identity = restore(a.adapter, a.metadata_dir, a.checkpoint_dir, a.device, adapter)
    if (sha(a.adapter) != run["adapter_sha256"]
            or any(run["base_checkpoint"][k] != identity[k] for k in
                   ("vae_sha256", "flow_sha256", "manifest_sha256", "fold"))):
        raise ValueError("C was generated with a different adapter/backbone; comparisons not matched")
    # Do not retain Flow on the GPU: diagnostics only call the VAE, no sampling.
    tuned = model.vae
    del model
    original, _ = load_vae_checkpoint(a.checkpoint_dir / "vae.pt", channels=6, latent_channels=48,
                                      down_levels=2, device=torch.device(a.device))
    original.eval()
    ref = canonical(real["train"])
    train_keys = sorted(ref)
    train = np.stack([features(ref[key]["signal"]) for key in train_keys])
    scale = scaling(train)
    keep, floor = scale[2:]
    coil = np.maximum(np.asarray(norm["std"], dtype=float), 1e-8)
    outputs, pair_rows = {}, []
    for split, all_rows in real.items():
        rows = canonical(all_rows)
        keys = [key for key in sorted(rows) if key in by_key]
        if not keys:
            outputs[split] = {"matched_pairs": 0, "real_pairs": len(rows),
                              "reason": "No saved C for this generator split"}
            continue
        latent = defaultdict(list)
        arms = defaultdict(list)
        pair_stats = defaultdict(list)
        for key in keys:
            truth = rows[key]["signal"]
            base, base_latent = reconstruct(original, truth, norm, a.device)
            joint, joint_latent = reconstruct(tuned, truth, norm, a.device)
            curve = physical_dtw_inputs(truth, coil)
            group = {"A_real": [(truth, "")], "B_pretrained_vae": [(base, "")],
                     "B_joint_lora_vae": [(joint, "")],
                     "C_saved_flow_vae": [(r["signal"], r["replicate"]) for r in by_key[key]]}
            for name, latent_row in (("B_pretrained_vae", base_latent), ("B_joint_lora_vae", joint_latent)):
                for k, val in latent_row.items():
                    latent[name, k].append(val)
            for arm, entries in group.items():
                for signal, draw in entries:
                    arms[arm].append({"key": key, "signal": signal})
                    cost = dtw(physical_dtw_inputs(signal, coil), curve)
                    n, m = len(truth), len(signal)
                    rmse = float(np.mean((signal.astype(float)-truth)**2)**.5) if n == m else None
                    row = {"generator_split": split, "subject": key[0], "character": key[1],
                           "real_path": rows[key]["file_path"], "arm": arm, "draw": draw,
                           "true_points": n, "output_points": m, "points_error": m-n,
                           "resampled_dtw": cost, "aligned_rmse_equal_length_only": rmse}
                    pair_rows.append(row)
                    pair_stats[arm].append(row)
        arm_reports = {}
        for name, samples in arms.items():
            met = arm_metrics(samples, rows, train, train_keys, scale)
            same = [r for r in pair_stats[name] if r["points_error"] == 0]
            met["pair_discrepancy"] = {
                "resampled_dtw_all": summary([r["resampled_dtw"] for r in pair_stats[name]]),
                "resampled_dtw_equal_length_subset": summary([r["resampled_dtw"] for r in same]),
                "absolute_points_error": summary([abs(r["points_error"]) for r in pair_stats[name]]),
                "aligned_rmse_equal_length_subset": summary([r["aligned_rmse_equal_length_only"] for r in same]),
            }
            arm_reports[name] = met
        c_equal = {(r["subject"], r["character"]) for r in pair_stats["C_saved_flow_vae"]
                   if r["points_error"] == 0}
        equal_comparison = {
            name: {"sample_count": len(selected),
                   "resampled_dtw": summary([r["resampled_dtw"] for r in selected]),
                   "aligned_rmse": summary([r["aligned_rmse_equal_length_only"] for r in selected])}
            for name, selected in (
                (name, [r for r in stats if (r["subject"], r["character"]) in c_equal
                        and r["points_error"] == 0])
                for name, stats in pair_stats.items())
        }
        outputs[split] = {
            "matched_pairs": len(keys), "real_pairs": len(rows),
            "c_equals_true_length_pairs": len(c_equal),
            "same_pair_equal_length_arm_comparison": equal_comparison,
            "unmatched_real_pairs": len(rows)-len(keys),
            "canonical_duplicate_real_records_omitted": len(all_rows)-len(rows),
            "arms": arm_reports,
            "reconstruction_latent_statistics_valid_latent_points": {
                name: {metric: summary(v) for (arm, metric), v in latent.items() if arm == name}
                for name in ("B_pretrained_vae", "B_joint_lora_vae")},
        }
        print(f"{split}: compared {len(keys)} real pairs across four arms", flush=True)
    if not pair_rows:
        raise ValueError("No matched pair comparisons")
    a.output_dir.mkdir(parents=True)
    with (a.output_dir / "paired_signals.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0]))
        w.writeheader()
        w.writerows(pair_rows)
    report = {
        "sample_manifest_sha256": run["samples_sha256"], "selection": selection,
        "reference_real_generator_train_pairs": len(train_keys),
        "test_included": a.include_test,
        "train_feature_dimensions": [
            {"feature": name, "train_sd": float(sd), "sd_floor": float(f),
             "floored_if_retained": bool(k and sd<f), "retained": bool(k)}
            for name, sd, f, k in zip(FEATURE_NAMES, scale[1], floor, keep, strict=True)],
        "by_generator_split": outputs,
        "limits": [
            "A and both B arms use matching recordings and true valid lengths with the same Train-only normalization.",
            "B decodes posterior mean deterministically. Joint model.forward_vae explicitly uses deterministic=True; Flow trains against masked posterior mean, not a VAE posterior sample.",
            "C is existing Flow + joint VAE with predicted duration; neither Flow sampling nor training was run here.",
            "Feature MMD, PRDC and NN depend on the feature metric; they do not identify a physical manifold.",
            "NN excludes same condition; PRDC/MMD compare writer-balanced samples to real Train; Train overlap is expected.",
            "Scale floor uses 1% of median retained Train SD within each feature family. Rank instability under the floor diagnoses metric sensitivity, not signal quality itself.",
            "C unequal length/padding context and generated-vs-encoded latent differences are confounders; A/B/C cannot establish causality.",
            "DTW uses fixed 48-point resampling and Train per-axis scaling for the metric only. Raw aligned RMSE mixes units and is a descriptive cross-arm check only. Spectra are in cycles per point, not Hz.",
        ],
    }
    write_json(a.output_dir / "distribution_diagnostics.json", report)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_inputs(p)
    p.add_argument("--checkpoint-dir", default="generation/checkpoint-lrf/fold_01", type=Path)
    p.add_argument("--adapter", default="generation/outputs/joint_lora_r4_full/best_joint_lora.pt", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    diagnose(p.parse_args(argv))


if __name__ == "__main__":
    main()
