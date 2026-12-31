"""Frozen Flow integration and matched-noise condition intervention diagnostics."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import time

import numpy as np

from .data import predict_length, read_six_axis_record
from .dataset import normalize_and_pad
from .diagnose_distribution import arm_metrics, scaling
from .diagnostic_data import canonical
from .evaluate import dtw, features, physical_dtw_inputs, summary
from .probe_conditions import arrays, classifier, metrics, phase_features
from .sampling import metadata, restore, load_adapter, reverse_batch, sample_seed, sha, write_json

METHODS = ("euler:10", "euler:20", "euler:40", "euler:80", "heun:20", "heun:40")


def inputs(args):
    manifest, rows, norm, length_model = metadata(args.metadata_dir)
    root = args.data_path.resolve()
    real = {"train": [], "dev": []}
    for r in sorted(rows, key=lambda r: r["file_path"]):
        if r["split"] not in real:
            continue
        path = (root / r["file_path"]).resolve()
        if not path.is_relative_to(root) or sha(path) != r["sha256"]:
            raise ValueError("Real source outside data root or changed")
        x = read_six_axis_record(path)
        if int(r["valid_length"]) != len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid source signal")
        real[r["split"]].append({**r, "key": (r["subject_id"], r["character_id"]), "signal": x})
    if not all(real.values()):
        raise ValueError("Real Train and Dev required")
    return manifest, rows, norm, length_model, real


def balanced_anchors(rows, limit):
    by_writer = defaultdict(list)
    for key in sorted(rows):
        by_writer[key[0]].append(key)
    keys = [v[i] for i in range(max(map(len, by_writer.values()), default=0))
            for v in by_writer.values() if i < len(v)]
    return keys if limit is None else keys[:limit]


def method_setting(value):
    method, steps = value.split(":")
    steps = int(steps)
    if method not in ("euler", "heun") or steps < 1:
        raise ValueError("Expected euler:N or heun:N with positive steps")
    return method, steps


def fit_probes(real):
    result = {}
    for i, name in enumerate(("subject", "character")):
        x, lengths, y = arrays(real["train"], i)
        dx, dl, dy = arrays(real["dev"], i)
        if len(set(y)) < 2 or not set(dy) <= set(y):
            raise ValueError("Probe label inventory invalid")
        cl = classifier().fit(x, y)
        lc = classifier().fit(lengths, y)
        from collections import Counter
        counts = Counter(y)
        majority = min(counts, key=lambda k: (-counts[k], k))
        wave = metrics(dy, cl.predict(dx), cl.classes_, majority)
        length = metrics(dy, lc.predict(dl), cl.classes_, majority)
        baseline = max(wave["uniform_random_accuracy"], wave["train_majority_accuracy"], length["accuracy"])
        gate = wave["accuracy"] >= baseline + .05 and wave["balanced_accuracy_supported_classes"] > wave["uniform_random_accuracy"]
        result[name] = (cl, majority, {"waveform": wave, "length_only": length, "passes_descriptive_gate": bool(gate)})
    return result


def encode(vae, signal, norm, device):
    import torch
    n = len(signal)
    padded = (n + 15)//16*16
    standardized, _ = normalize_and_pad(signal, valid_length=n, target_length=padded,
                                       mean=norm["mean"], std=norm["std"])
    with torch.inference_mode():
        z, _ = vae.encode(torch.from_numpy(standardized[None]).to(device))
    z = z[0, :, :(n+3)//4].float().cpu().numpy()
    if z.shape != (48, (n+3)//4) or not np.isfinite(z).all():
        raise ValueError("Invalid VAE posterior mean")
    return z


def latent_stats(z):
    return {"rms": float(np.sqrt(np.mean(z**2))), "temporal_sd": float(z.std(1).mean()),
            "channel_mean": z.mean(1).tolist(), "channel_rms": np.sqrt((z**2).mean(1)).tolist(),
            "channel_temporal_sd": z.std(1).tolist()}


def aggregate_latents(items):
    stats = [latent_stats(z) for z in items]
    return {k: summary([r[k] for r in stats]) if k in ("rms", "temporal_sd")
            else {"mean_per_channel": np.mean([r[k] for r in stats], axis=0).tolist(),
                  "median_per_channel": np.median([r[k] for r in stats], axis=0).tolist()}
            for k in stats[0]}


def plan_sampling(anchors, by_key, length_model, draws, seed, methods):
    plan = []
    for key in anchors:
        n = len(by_key[key]["signal"])
        for mode, length in (("true", n), ("predicted", predict_length(length_model, *key))):
            for draw in range(draws):
                noise = sample_seed(seed, *key, draw)
                for setting in methods:
                    method, steps = method_setting(setting)
                    plan.append(dict(anchor=key, key=key, mode=mode, draw=draw, variant=setting,
                                     seed=noise, length=length, method=method, steps=steps))
    return plan


def plan_control(anchors, by_key, permitted, draws, seed, setting, length_model, mode):
    method, steps = method_setting(setting)
    plan, skipped = [], []
    for key in anchors:
        others_s = sorted(k for k in permitted if k[1] == key[1] and k[0] != key[0])
        others_c = sorted(k for k in permitted if k[0] == key[0] and k[1] != key[1])
        if not others_s or not others_c:
            skipped.append(list(key))
            continue
        length = len(by_key[key]["signal"]) if mode == "true" else predict_length(length_model, *key)
        for draw in range(draws):
            noise = sample_seed(seed, *key, 2*draw)
            alt_noise = sample_seed(seed, *key, 2*draw+1)
            rng = np.random.default_rng(noise)
            target_s = others_s[int(rng.integers(len(others_s)))]
            target_c = others_c[int(rng.integers(len(others_c)))]
            for variant, target, sd in (("base", key, noise), ("subject", target_s, noise),
                                        ("character", target_c, noise), ("noise", key, alt_noise)):
                plan.append(dict(anchor=key, key=target, mode=mode, draw=draw, variant=variant,
                                 seed=sd, length=length, method=method, steps=steps))
    return plan, skipped


def execute(model, plan, state, norm, args, out):
    import torch
    subs = {v: i for i, v in enumerate(state["subject_ids"])}
    chars = {v: i for i, v in enumerate(state["character_ids"])}
    buckets = defaultdict(list)
    for i, r in enumerate(plan):
        if not 4 <= r["length"] <= state["config"]["input_length"]:
            raise ValueError("Length outside supported geometry")
        r["sample_id"] = f"sample_{i:06d}"
        buckets[(r["method"], r["steps"], (r["length"]+15)//16*16)].append(r)
    (out / "samples").mkdir()
    done = 0
    timings = defaultdict(list)
    for (method, steps, _), group in sorted(buckets.items()):
        for start in range(0, len(group), args.batch_size):
            batch = group[start:start+args.batch_size]
            if args.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            values, latent = reverse_batch(model, [subs[r["key"][0]] for r in batch],
                                           [chars[r["key"][1]] for r in batch],
                                           [r["length"] for r in batch], [r["seed"] for r in batch],
                                           steps, norm, args.device, method=method, return_latent=True)
            if args.device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter()-t0
            timings[f"{method}:{steps}"].append((len(batch), elapsed))
            for r, x, z in zip(batch, values, latent, strict=True):
                n = r["length"]
                r["signal"], r["latent"] = x[:n], z[:, :(n+3)//4]
                filename = "samples/" + r["sample_id"] + ".npz"
                np.savez_compressed(out / filename, signal=r["signal"], latent=r["latent"])
                r["path"] = filename
            done += len(batch)
            print(f"generated={done}/{len(plan)} solver={method}:{steps}", flush=True)
    return {k: {"samples": sum(n for n, _ in v), "batched_seconds": sum(t for _, t in v),
                "batches": len(v), "seconds_per_sample": sum(t for _, t in v)/sum(n for n, _ in v)}
            for k, v in timings.items()}


def add_predictions(plan, probes):
    x = np.stack([phase_features(r["signal"]) for r in plan])
    for name, (cl, _, _) in probes.items():
        ids = 0 if name == "subject" else 1
        p = cl.predict_proba(x)
        lookup = {v: i for i, v in enumerate(cl.classes_)}
        for r, prob in zip(plan, p, strict=True):
            r[name+"_prediction"] = str(cl.classes_[prob.argmax()])
            r[name+"_target_probability"] = float(prob[lookup[r["key"][ids]]])
            r[name+"_probabilities"] = {str(k): float(prob[i]) for k,i in lookup.items()}


def score_group(group, probes):
    result = {}
    for name, (cl, majority, _) in probes.items():
        idx = 0 if name == "subject" else 1
        result[name] = metrics(np.asarray([r["key"][idx] for r in group]),
                               np.asarray([r[name+"_prediction"] for r in group]), cl.classes_, majority)
    return result


def sampling_report(plan, anchor_real, train, real_latent, norm, probes):
    train_keys = sorted(train)
    tf = np.stack([features(train[k]["signal"]) for k in train_keys])
    scalers = scaling(tf)
    groups = defaultdict(list)
    for r in plan:
        groups[(anchor_real[r["key"]]["split"], r["mode"], r["variant"])].append(r)
    outputs = {}
    for (split, mode, setting), batch in sorted(groups.items()):
        quality = arm_metrics(batch, anchor_real, tf, train_keys, scalers)
        quality["resampled_dtw"] = summary([dtw(physical_dtw_inputs(r["signal"], norm["std"]),
                                 physical_dtw_inputs(anchor_real[r["key"]]["signal"], norm["std"])) for r in batch])
        quality["generated_latent"] = aggregate_latents([r["latent"] for r in batch])
        keys = list(dict.fromkeys(r["key"] for r in batch))
        quality["real_encoded_latent_true_length"] = aggregate_latents([real_latent[k] for k in keys])
        quality["condition_probes"] = score_group(batch, probes)
        # Direct comparison to same-pair encoded posterior mean only for equal point counts.
        equal = [r for r in batch if r["length"] == len(anchor_real[r["key"]]["signal"])]
        quality["latent_rmse_to_real_equal_length"] = summary([
            float(np.sqrt(np.mean((r["latent"]-real_latent[r["key"]])**2))) for r in equal])
        method, steps = method_setting(setting)
        quality["solver_steps"] = steps
        quality["model_evaluations_per_sample"] = steps*(2 if method == "heun" else 1)
        outputs.setdefault(split, {}).setdefault(mode, {})[setting] = quality
    return outputs


def solver_pairs(plan, norm):
    """Paired solver sensitivity at identical anchor, length, draw and noise."""
    groups = defaultdict(dict)
    for r in plan:
        groups[(r["key"], r["mode"], r["draw"])][r["variant"]] = r
    rows = []
    for (key, mode, draw), variants in groups.items():
        # Highest-step Heun is a numerical reference, not a ground-truth signal.
        ref_name = max(variants, key=lambda k: (method_setting(k)[1], method_setting(k)[0] == "heun"))
        ref = variants[ref_name]
        for name, r in variants.items():
            assert r["length"] == ref["length"] and r["seed"] == ref["seed"]
            rows.append({"subject": key[0], "character": key[1], "length_mode": mode,
                         "draw": draw, "steps": r["steps"], "solver": name, "reference_solver": ref_name,
                         "sample": r["sample_id"], "reference_sample": ref["sample_id"],
                         "latent_rmse": float(np.sqrt(np.mean((r["latent"]-ref["latent"])**2))),
                         "signal_normalized_rmse": float(np.sqrt(np.mean(((r["signal"]-ref["signal"])/norm["std"])**2)))})
    return rows


def control_report(plan, norm, probes):
    paired = defaultdict(dict)
    for r in plan:
        paired[(r["anchor"], r["draw"])][r["variant"]] = r
    comparisons = []
    for (anchor, draw), group in paired.items():
        b = group["base"]
        for variant in ("subject", "character", "noise"):
            a = group[variant]
            assert a["length"] == b["length"] and (a["seed"] == b["seed"]) == (variant != "noise")
            row = dict(anchor_subject=anchor[0], anchor_character=anchor[1], draw=draw,
                       arm=variant, target_subject=a["key"][0], target_character=a["key"][1],
                       base_sample=b["sample_id"], changed_sample=a["sample_id"],
                       latent_rmse=float(np.sqrt(np.mean((a["latent"]-b["latent"])**2))),
                       signal_normalized_rmse=float(np.sqrt(np.mean(((a["signal"]-b["signal"])/norm["std"])**2))),
                       signal_dtw=dtw(physical_dtw_inputs(a["signal"], norm["std"]),
                                      physical_dtw_inputs(b["signal"], norm["std"])))
            for name in probes:
                row[name+"_prediction_changed"] = a[name+"_prediction"] != b[name+"_prediction"]
                row[name+"_target_probability"] = a[name+"_target_probability"]
                target = a["key"][0 if name == "subject" else 1]
                row["base_"+name+"_target_probability"] = b[name+"_probabilities"][target]
                row[name+"_target_probability_delta"] = a[name+"_target_probability"] - b[name+"_probabilities"][target]
                row[name+"_matches_target"] = a[name+"_prediction"] == target
            comparisons.append(row)
    result = {}
    for variant in ("subject", "character", "noise"):
        rows = [r for r in comparisons if r["arm"] == variant]
        result[variant] = {k: summary([r[k] for r in rows]) for k in
                           ("latent_rmse", "signal_normalized_rmse", "signal_dtw",
                            "subject_prediction_changed", "character_prediction_changed",
                            "subject_target_probability_delta", "character_target_probability_delta",
                            "subject_matches_target", "character_matches_target")}
        result[variant]["condition_probes"] = score_group([r for r in plan if r["variant"] == variant], probes)
    result["base"] = score_group([r for r in plan if r["variant"] == "base"], probes)
    return result, comparisons


def run(args):
    if args.output_dir.exists() or min(args.draws, args.batch_size) < 1 or (args.limit_pairs is not None and args.limit_pairs < 1):
        raise ValueError("Use new output directory and positive counts")
    _, source, norm, length_model, real = inputs(args)
    state = load_adapter(args.adapter)
    model, identity = restore(args.adapter, args.metadata_dir, args.checkpoint_dir, args.device, state)
    train, dev = canonical(real["train"]), canonical(real["dev"])
    chosen = dev if args.split == "dev" else train if args.split == "train" else {**train, **dev}
    anchors = balanced_anchors(chosen, args.limit_pairs)
    probes = fit_probes(real)
    if args.experiment == "sampling":
        if len(set(args.methods)) != len(args.methods):
            raise ValueError("Duplicate solver settings")
        plan = plan_sampling(anchors, chosen, length_model, args.draws, args.seed, args.methods)
        skipped = []
    else:
        plan, skipped = plan_control(anchors, chosen, set(train)|set(dev), args.draws, args.seed,
                                     args.method, length_model, args.length_mode)
    if not plan:
        raise ValueError("No eligible matched conditions")
    out = args.output_dir
    out.mkdir(parents=True)
    write_json(out / "run.json", {"status": "in_progress", "experiment": args.experiment,
                                 "planned_samples": len(plan), "test_signal_files_read": False,
                                 "adapter_sha256": sha(args.adapter)})
    for r in plan:
        r["anchor_split"] = chosen[r["anchor"]]["split"]
    timings = execute(model, plan, state, norm, args, out)
    add_predictions(plan, probes)
    if args.experiment == "sampling":
        (out / "real_latents").mkdir()
        real_z = {}
        for i, key in enumerate(anchors):
            z = encode(model.vae, chosen[key]["signal"], norm, args.device)
            real_z[key] = z
            np.save(out / "real_latents" / f"real_{i:04d}.npy", z, allow_pickle=False)
        write_json(out / "real_latent_index.json", [{"key": list(k), "path": f"real_latents/real_{i:04d}.npy"} for i,k in enumerate(anchors)])
        report = sampling_report(plan, chosen, train, real_z, norm, probes)
        rows = solver_pairs(plan, norm)
        with (out / "solver_pairs.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    else:
        report, rows = control_report(plan, norm, probes)
        with (out / "intervention_pairs.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    records = [{**{k: v for k,v in r.items() if k not in ("signal","latent")},
                "anchor": list(r["anchor"]), "key": list(r["key"]),
                "latent_stats": latent_stats(r["latent"])} for r in plan]
    write_json(out / "samples.json", records)
    write_json(out / "report.json", {"status": "completed", "experiment": args.experiment,
               "anchor_split": args.split, "draws_per_anchor": args.draws, "seed": args.seed,
               "planned_samples": len(plan), "skipped_anchors": skipped, "solver_timing": timings,
               "probe_real_dev": {k:v[2] for k,v in probes.items()}, "results": report,
               "limits": ["Only generator Train/Dev recordings read; generator previously exposed all nine writers.",
                          "Probe is a condition diagnostic, not open-set verification. Failed real Dev gate invalidates strong condition claims.",
                          "True- and predicted-length noise share seed, not necessarily identical tensor geometry.",
                          "Heun uses two model evaluations per step. Timing includes decode and device transfer, not disk.",
                          "Control alternatives selected without looking at signal values, with fixed anchor length and no held-out Test combinations.",
                          "PRDC/MMD are feature-space metrics, DTW resampling is metric-only."]})
    write_json(out / "run.json", {"status": "completed", "experiment": args.experiment,
                                 "planned_samples": len(plan), "test_signal_files_read": False,
                                 "adapter_sha256": sha(args.adapter), "samples_sha256": sha(out / "samples.json"),
                                 "metadata_sha256": {name: sha(args.metadata_dir / name) for name in (
                                     "dataset_manifest.json", "generation_split.json", "normalization.json",
                                     "length_model_train.json", "sequence_lengths.csv")},
                                 "base_checkpoint": {k:v for k,v in identity.items() if not k.endswith("_path")}})
    print(f"completed {len(plan)} samples: {out}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=("sampling", "control"))
    p.add_argument("--metadata-dir", type=Path, default=Path("generation/data"))
    p.add_argument("--data-path", type=Path, default=Path("../excel"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("generation/checkpoint-lrf/fold_01"))
    p.add_argument("--adapter", type=Path, default=Path("generation/outputs/joint_lora_r4_full/best_joint_lora.pt"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--split", choices=("dev", "train", "both"), default="dev")
    p.add_argument("--draws", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--limit-pairs", type=int)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--method", default="euler:10")
    p.add_argument("--length-mode", choices=("true", "predicted"), default="true")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
