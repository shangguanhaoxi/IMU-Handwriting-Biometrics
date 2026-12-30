"""Matched real-only versus real-plus-generated unseen-writer verification."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from omc.data import FeatureDataset, build_features
from omc.engine import fix_seed, get_device, train_epoch
from omc.gravity import correct_gravity, load_gravity_config, validate_gravity_subjects
from omc.model import BoundedUncertaintyWeighting, OMC
from verification.protocol import SCORING_METHODS, choose_far_threshold, create_trials, score_trials
from verification.run import embed_rows, grouped_scores, load_feature_records, make_data, write_csv
from .evaluate import load_samples
from .sampling import sha, write_json


def own_rows(records, real_train, protocol, cfg, a, gravity, thresholds):
    valid_subjects = {s: i for i, s in enumerate(protocol["train_subjects"])}
    if {r["subject"] for r in real_train} != set(valid_subjects):
        raise ValueError("Real training rows do not span the configured training writers")
    rows = []
    for r in records:
        s, c = r["subject"], r["character"]
        if s not in valid_subjects or c not in cfg["train_characters"]:
            raise ValueError("Synthetic augmentation outside verification training cohort")
        raw = r["signal"]
        if len(raw) < a.min_length:
            raise ValueError(f"Synthetic sample {r['sample_id']} shorter than --min-length")
        t = np.arange(len(raw), dtype=np.float64) / a.sample_rate
        # Generator uses raw acquisition conventions. Correct gravity once,
        # using the same verification policy as for real records.
        x, _ = correct_gravity(raw, t, s, gravity)
        seq, glob, speed = build_features(x, t, a.input_mode, a.seq_len, a.velocity_detrend)
        if not (np.isfinite(seq).all() and np.isfinite(glob).all() and np.isfinite(speed)):
            raise ValueError("Nonfinite synthetic verification features")
        rows.append({"subject": s, "character": c, "path": "synthetic:" + r["sample_id"],
                     "split": "train", "seq": seq, "global": glob, "speed": speed,
                     "identity": valid_subjects[s],
                     "velocity": int(np.searchsorted(thresholds, speed, side="right"))})
    return rows


def synthetic_cycle(synth, n, seed, epoch):
    # Rotate coverage across epochs and balance the added writer exposure.
    if not len(synth) or n < 1:
        return []
    ids = defaultdict(list)
    for i, row in enumerate(synth):
        ids[row["subject"]].append(i)
    rng = np.random.default_rng(seed + 0x938A)
    schedule = [rng.permutation(ids[k]).tolist() for k in sorted(ids)]
    return [schedule[i % len(schedule)][(i // len(schedule)) % len(schedule[i % len(schedule)])]
            for i in range((epoch - 1)*n, epoch*n)]


def train_batches(real_ds, synth_ds, synth_rows, batch_size, ratio, seed, epoch):
    """Identical real batches and optimizer update counts in both arms."""
    gen = torch.Generator().manual_seed(seed + epoch)
    loader = DataLoader(real_ds, batch_size=batch_size, shuffle=True, generator=gen)
    n = round(len(real_ds)*ratio) if synth_ds is not None else 0
    if synth_ds is not None and n == 0:
        raise ValueError("Synthetic ratio is too small to add a row")
    picks = synthetic_cycle(synth_rows, n, seed, epoch)
    position = ptr = 0
    for batch in loader:
        position += batch["seq"].shape[0]
        wanted = round(position * n / len(real_ds))
        if wanted > ptr:
            extra = [synth_ds[i] for i in picks[ptr:wanted]]
            for k in ("seq", "global", "identity", "velocity"):
                batch[k] = torch.cat([batch[k], torch.stack([r[k] for r in extra])])
        ptr = wanted
        yield batch


def trials_for(model, records, stats, protocol, group, a, device):
    writers = protocol[group + "_subjects"]
    cohort = [r for r in records if r["subject"] in writers]
    if any(r["path"].startswith("synthetic:") for r in cohort):
        raise ValueError("Synthetic record in evaluation cohort")
    embeddings = embed_rows(model, cohort, stats, device, a.batch_size)
    return create_trials(cohort, embeddings, writers, protocol["enrollment_characters"],
                         method=a.method, top_k=protocol.get("top_k", 3))


def train_arm(name, real, synthetic, rows, stats, protocol, device, a, output):
    fix_seed(a.seed)
    arch = {"seq_dim": real[0]["seq"].shape[-1], "global_dim": len(real[0]["global"]),
            "num_classes": len(protocol["train_subjects"]), "dim": a.dim, "depth": a.depth,
            "heads": a.heads, "embed_dim": a.embed_dim, "ff_mult": a.ff_mult,
            "conv_kernel": a.conv_kernel, "dropout": a.dropout,
            "use_emf": not a.no_emf, "use_vat": not a.no_vat, "input_mode": a.input_mode}
    model = OMC(**arch).to(device)
    model.arcface.scale, model.arcface.margin = a.arc_scale, a.arc_margin
    awl = BoundedUncertaintyWeighting().to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(awl.parameters()),
                            lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr*.05)
    real_ds = FeatureDataset(real, stats)
    synth_ds = FeatureDataset(synthetic, stats) if synthetic else None
    best = (-np.inf, np.inf)
    history = []
    out = output / name
    out.mkdir()
    saved = out / "best.pt"
    for epoch in range(1, a.epochs + 1):
        bat = train_batches(real_ds, synth_ds, synthetic, a.batch_size,
                            a.synthetic_ratio, a.seed, epoch)
        loss = train_epoch(model, awl, bat, opt, device, a.ort_lambda, not a.no_arcface)
        sched.step()
        dev = trials_for(model, rows, stats, protocol, "dev", a, device)
        threshold = choose_far_threshold(dev, protocol["target_dev_far"])
        met = score_trials(dev, threshold)
        history.append({"epoch": epoch, "dev_auc": met["roc_auc"],
                        "dev_eer": met["eer_approx"], **{"loss_" + k: v for k, v in loss.items()}})
        if (met["roc_auc"] > best[0] + 1e-6 or
                (abs(met["roc_auc"] - best[0]) <= 1e-6 and met["eer_approx"] < best[1] - 1e-6)):
            best = met["roc_auc"], met["eer_approx"]
            torch.save({"model_state": model.state_dict(), "architecture": arch,
                        "dev_threshold": threshold, "dev_metrics": met, "epoch": epoch}, saved)
        print(f"arm={name} epoch={epoch}/{a.epochs} DEV AUC={met['roc_auc']:.4f} "
              f"DEV EER={met['eer_approx']:.4f}", flush=True)
    write_csv(out / "history.csv", history)
    return saved


def test_frozen(path, rows, stats, protocol, device, a):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = OMC(**ck["architecture"]).to(device)
    model.load_state_dict(ck["model_state"])
    trials = trials_for(model, rows, stats, protocol, "test", a, device)
    threshold = ck["dev_threshold"]
    held = [r for r in trials if r["character"] in protocol["unseen_test_characters"]]
    for r in trials:
        r["accepted"] = int(r["similarity"] >= threshold)
    return {
        "best_dev_epoch": ck["epoch"], "dev": ck["dev_metrics"],
        "fixed_threshold_from_dev": threshold,
        "test_all_non_enrollment_chars": score_trials(trials, threshold),
        "test_unseen_chars": score_trials(held, threshold),
        "test_per_owner": grouped_scores(trials, threshold, protocol["test_subjects"]),
    }, trials


def pair_trials(baseline, augmented):
    keys = ("owner", "query_subject", "character", "path", "genuine")
    pairs = []
    for a, b in zip(baseline, augmented, strict=True):
        if any(a[k] != b[k] for k in keys):
            raise ValueError("Verification test trial alignment differs between arms")
        pairs.append({**{k: a[k] for k in keys},
                      "real_only_score": a["similarity"], "augmented_score": b["similarity"],
                      "real_only_accept": a["accepted"], "augmented_accept": b["accepted"]})
    return pairs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--metadata-dir", type=Path, default="generation/data")
    p.add_argument("--data-path", type=Path, default="../excel")
    p.add_argument("--split-config", type=Path, default="imu_split_config.json")
    p.add_argument("--gravity-config", type=Path, default="imu_gravity_config.json")
    p.add_argument("--protocol", type=Path, default="verification/multitemplate_protocol.json")
    p.add_argument("--method", choices=SCORING_METHODS, default="mean_prototype")
    p.add_argument("--device", default="auto")
    p.add_argument("--input-mode", choices=["accgyro6", "acc3"], default="accgyro6")
    p.add_argument("--allow-exploratory", action="store_true")
    for key in ("no_emf", "no_vat", "no_arcface", "velocity_detrend"):
        p.add_argument("--" + key.replace("_", "-"), action="store_true")
    for key, default in dict(epochs=100, seed=42, seq_len=256, min_length=16, batch_size=16,
                             dim=64, depth=6, heads=4, embed_dim=128, ff_mult=2,
                             conv_kernel=15).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    for key, default in dict(lr=1e-3, weight_decay=1e-4, sample_rate=100., dropout=.1,
                             ort_lambda=.1, arc_scale=30., arc_margin=.35,
                             synthetic_ratio=.25).items():
        p.add_argument("--" + key.replace("_", "-"), type=float, default=default)
    a = p.parse_args(argv)
    if a.output_dir.exists():
        p.error("Use a new output directory")
    if (min(a.epochs, a.batch_size, a.sample_rate, a.lr, a.seq_len) <= 0
            or a.seed < 0 or a.min_length < 4 or not 0 < a.synthetic_ratio <= 1):
        p.error("Invalid training config or synthetic ratio (expected (0,1])")
    generated, sample_run, protocol, cfg, _, selection = load_samples(
        a.samples_dir, a.protocol, a.split_config, a.metadata_dir,
        downstream=True, allow_exploratory=a.allow_exploratory)
    print(json.dumps({"synthetic_selection": selection}, ensure_ascii=False), flush=True)
    protocol["_train_characters"] = cfg["train_characters"]
    gravity = load_gravity_config(a.gravity_config)
    validate_gravity_subjects(gravity, cfg["active_subjects"])
    a.allow_skipped = False
    rows, _, _ = load_feature_records(a, cfg["active_subjects"], cfg, gravity)
    real, stats, thresholds = make_data(rows, protocol)
    synth = own_rows(generated, real, protocol, cfg, a, gravity, thresholds)
    if {r["subject"] for r in synth} != set(protocol["train_subjects"]):
        raise ValueError("Downstream A/B needs synthetic records for every training writer")
    if a.method == "topk_mean" and not 1 <= protocol.get("top_k", 3) <= len(protocol["enrollment_characters"]):
        raise ValueError("Invalid protocol top_k")
    device = get_device(a.device)
    output = a.output_dir
    output.mkdir(parents=True)
    fit_cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    write_json(output / "run_config.json", {"args": fit_cfg, "scope": sample_run["downstream_scope"],
               "synthetic_selection": selection,
               "gravity_config_sha256": sha(a.gravity_config), "protocol_sha256": sha(a.protocol),
               "split_config_sha256": sha(a.split_config),
               "samples_manifest_sha256": sample_run["samples_sha256"],
               "train_real_by_writer": dict(Counter(r["subject"] for r in real)),
               "synthetic_available_by_writer": dict(Counter(r["subject"] for r in synth)),
               "fit_statistics_source": "same real train records for both arms"})
    torch.save({"stats": stats, "velocity_thresholds": thresholds}, output / "shared_train_stats.pt")
    arms = {"real_only": [], "real_plus_synthetic": synth}
    # Fit/select both arms before scoring any test trial.
    ckpts = {name: train_arm(name, real, added, rows, stats, protocol, device, a, output)
             for name, added in arms.items()}
    scored = {name: test_frozen(ck, rows, stats, protocol, device, a) for name, ck in ckpts.items()}
    report = {name: v[0] for name, v in scored.items()}
    pairs = pair_trials(scored["real_only"][1], scored["real_plus_synthetic"][1])
    write_csv(output / "paired_test_trials.csv", pairs)
    bands = ("test_all_non_enrollment_chars", "test_unseen_chars")
    changes = {band: {k: report["real_plus_synthetic"][band][k] - report["real_only"][band][k]
                      for k in ("eer_approx", "roc_auc", "tar", "far")} for band in bands}
    summary = {
        "primary": "test EER; TAR and achieved FAR at each model's real-Dev-calibrated threshold",
        "target_dev_far": protocol["target_dev_far"], "method": a.method,
        "scope": sample_run["downstream_scope"], "synthetic_selection": selection,
        "dev_test_enrollment_and_queries": "real_only", "arms": report, "delta_augmented_minus_baseline": changes,
        "test_trial_identity_sha256": hashlib.sha256(json.dumps(
            [{k: r[k] for k in ("owner", "query_subject", "character", "path", "genuine")} for r in pairs],
            ensure_ascii=False).encode()).hexdigest(),
        "training": {"real_records_per_epoch_both": len(real),
                     "extra_synthetic_draws_per_augmented_epoch": round(len(real)*a.synthetic_ratio),
                     "optimizer_updates_per_epoch_both": (len(real)+a.batch_size-1)//a.batch_size,
                     "real_normalization_and_velocity_thresholds_shared": True,
                     "equal_seeds_and_real_order": True},
        "limits": [
            "Augmented minibatches contain extra generated examples; updates and real exposure are matched.",
            "Synthetic timestamps are uniform at the verification preprocessing sample-rate assumption.",
            "Test trials are correlated and only a few writers are independent.",
            "No claim of biometric security, intentional presentation-attack testing, or blind replication.",
        ],
    }
    write_json(output / "verification_comparison.json", summary)
    print(f"Saved comparison to {output}; exploratory={sample_run['downstream_scope']['exploratory']}", flush=True)


if __name__ == "__main__":
    main()
