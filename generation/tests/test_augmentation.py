"""Synthetic-only CPU regression, including checkpoint and entry-point round trip."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from generation.evaluate import dtw, manifold
from generation.sampling import candidates, read_json, reverse_batch, sample_seed, scope, sha, write_json
from generation.verification_ab import pair_trials, train_batches


class GuardAndMetricTests(unittest.TestCase):
    def test_scope_and_candidate_writer_character_filter(self):
        protocol = {"train_subjects": ["A", "B"], "dev_subjects": ["C"], "test_subjects": ["D"]}
        rows = [{"subject_id": s, "character_id": c, "split": "train"}
                for s, c in (("A", "一"), ("B", "山"), ("D", "三"))]
        manifest = {"dataset": {"subject_ids": ["A", "B", "D"], "character_ids": ["一", "山", "三"]}}
        with self.assertRaises(ValueError):
            scope(protocol, ["一", "山"], manifest, rows)
        audit = scope(protocol, ["一", "山"], manifest, rows, True)
        self.assertTrue(audit["exploratory"])
        self.assertEqual(audit["generator_manifest_extra_writers"], ["D"])
        self.assertEqual(candidates(protocol["train_subjects"], ["一", "山"], rows), [("A", "山"), ("B", "一")])
        self.assertNotEqual(sample_seed(42, "A", "山", 0), sample_seed(42, "A", "山", 1))

    def test_manifold_identity(self):
        x = np.arange(24).reshape(6, 4)
        result = manifold(x, x)
        self.assertAlmostEqual(result["mmd2_biased"], 0)
        for key in ("knn_precision", "knn_recall", "knn_coverage"):
            self.assertEqual(result[key], 1)
        self.assertEqual(dtw(x, x), 0)

    def test_reverse_euler_and_padding(self):
        class Fake:
            def __init__(self):
                self.vae = self
                self.times = []

            def decode(self, z):
                return z[:, :6].repeat_interleave(4, dim=-1)

            def forward_flow(self, z, t, subject, char):
                self.times.append(t.clone())
                return torch.ones_like(z)

        norm = {"mean": [2] * 6, "std": [3] * 6}
        f = Fake()
        output = reverse_batch(f, [0], [1], [17], [42], 2, norm, "cpu")
        torch.testing.assert_close(torch.cat(f.times), torch.tensor([1., .5]))
        expected = (torch.randn((48, 8), generator=torch.Generator().manual_seed(42))
                    [:6].repeat_interleave(4, -1).T[:17] - 1) * 3 + 2
        np.testing.assert_allclose(output[0, :17], expected.numpy(), atol=1e-6)
        np.testing.assert_array_equal(output[0, 17:], 0)

    def test_heun_integral_latent_and_mask(self):
        class Fake:
            vae = None
            def __init__(self):
                self.vae = self
                self.times = []
            def decode(self, z):
                return z[:, :6].repeat_interleave(4, -1)
            def forward_flow(self, z, t, subject, char):
                self.times.extend(t.tolist())
                return torch.ones_like(z) * t[:, None, None]
        f = Fake()
        _, z = reverse_batch(f, [0], [0], [17], [42], 2,
                             {"mean":[0]*6, "std":[1]*6}, "cpu",
                             method="heun", return_latent=True)
        self.assertEqual(f.times, [1., .5, .5, 0.])
        original = torch.randn((48,8), generator=torch.Generator().manual_seed(42)).numpy()
        np.testing.assert_allclose(z[0,:,:5], original[:,:5]-.5, atol=1e-6)
        np.testing.assert_array_equal(z[0,:,5:], 0)

    def test_same_training_batch_order_and_updates(self):
        train = [{"identity": torch.tensor(i)} for i in range(10)]
        # Only the synthetic branch needs tensor keys used by the augmented loader.
        for row in train:
            for key in ("seq", "global", "velocity"):
                row[key] = row["identity"]
        fake = [{**train[i], "subject": s, "identity": torch.tensor(10 + i)}
                for i, s in enumerate(("A", "B"))]
        a = list(train_batches(train, None, [], 4, .5, 3, 1))
        b = list(train_batches(train, fake, fake, 4, .5, 3, 1))
        self.assertEqual(len(a), len(b))
        for pure, mixed in zip(a, b):
            torch.testing.assert_close(pure["identity"], mixed["identity"][:len(pure["identity"])])
        self.assertEqual(sum(len(x["identity"]) for x in b), 15)

    def test_pair_alignment_checks_character(self):
        a = {"owner": "A", "query_subject": "B", "character": "一", "path": "sample",
             "genuine": 0, "similarity": .1, "accepted": 0}
        with self.assertRaises(ValueError):
            pair_trials([a], [{**a, "character": "二"}])
        self.assertEqual(pair_trials([a], [a])[0]["augmented_accept"], 0)


class ActualModelSmoke(unittest.TestCase):
    def test_sample_metrics_verification_cli_with_synthetic_fixture(self):
        import pandas as pd
        from lrf_imu.checkpoints import save_flow_checkpoint, save_vae_checkpoint
        from lrf_imu.models.flow import LatentDiffusionUNet1D
        from lrf_imu.models.vae import LatentVAE1D

        from generation.data import fit_additive_length_model
        from generation.evaluate import main as quality
        from generation.joint_model import JointLoRAModel
        from generation.lora import inject_lora, trainable_state_dict
        from generation.sample import main as sample
        from generation.verification_ab import main as compare

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.manual_seed(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, metadata, base = (root / k for k in ("raw", "metadata", "base"))
            for d in (dataset, metadata, base):
                d.mkdir()
            writers = list("ABCDEFGHI")
            chars = ["一", "人", "山", "小", "日"]
            cfg = root / "split.json"
            proto = root / "protocol.json"
            gravity = root / "gravity.json"
            write_json(cfg, {"active_subjects": writers, "train_characters": chars[:3],
                             "val_characters": chars[3:4], "test_characters": chars[4:]})
            write_json(proto, {"train_subjects": writers[:5], "dev_subjects": writers[5:7],
                               "test_subjects": writers[7:], "enrollment_characters": chars[:1],
                               "unseen_test_characters": chars[4:],
                               "query_policy": "all_characters_not_enrolled", "target_dev_far": .05})
            write_json(gravity, {"linear_acceleration_subjects": writers,
                                 "raw_acceleration_subjects": [],
                                 "raw_gravity_removal": {"method": "mean"}})
            rows = []
            rng = np.random.default_rng(5)
            for i, writer in enumerate(writers):
                folder = dataset / writer
                folder.mkdir()
                for j, char in enumerate(chars):
                    n = 19 + (i+j) % 4
                    target = folder / (char + ".xlsx")
                    x = rng.normal(loc=i*.1, scale=.8+j*.05, size=(n, 6))
                    pd.DataFrame(x).to_excel(target, header=False, index=False, engine="openpyxl")
                    leave_train_char_out = j == i % 3
                    leave_held_char_out = j == 3 + i % 2
                    rows.append({"subject_id": writer, "character_id": char,
                                 "split": "dev" if leave_train_char_out else
                                          "test" if leave_held_char_out else "train",
                                 "valid_length": n, "sha256": sha(target),
                                 "file_path": target.relative_to(dataset).as_posix()})
            with (metadata / "sequence_lengths.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            write_json(metadata / "generation_split.json", {"assignments": {
                r["subject_id"] + "::" + r["character_id"]: r["split"] for r in rows}})
            normalizer = {"fit_split": "train", "mean": [0.]*6, "std": [1.]*6}
            write_json(metadata / "normalization.json", normalizer)
            write_json(metadata / "length_model_train.json", fit_additive_length_model(rows, max_length=32))
            mf = metadata / "dataset_manifest.json"
            write_json(mf, {"sequence": {"model_input_length": 32}, "normalization": normalizer,
                            "dataset": {"subject_ids": writers, "character_ids": chars,
                                        "record_count": len(rows), "split_sample_counts": {
                                s: sum(r["split"] == s for r in rows) for s in ("train", "dev", "test")}}})

            v = LatentVAE1D(in_ch=6)
            f = LatentDiffusionUNet1D(model_ch=8, width_profile="custom")
            save_vae_checkpoint(v, base / "vae.pt")
            save_flow_checkpoint(f, base / "flow.pt", channels=6, val_loss=0.)
            files = {k: sha(base / (k + ".pt")) for k in ("vae", "flow")}
            write_json(base / "manifest.json", {"fold": "synthetic_fixture", "files": files})
            model = JointLoRAModel(v, f, num_subjects=len(writers), num_characters=len(chars))
            lora = {"rank": 2, "alpha": 4., "dropout": 0.}
            inject_lora(v, **lora, freeze_base=True)
            inject_lora(f, **lora, freeze_base=True)
            ck = root / "joint.pt"
            torch.save({
                "schema_version": 1, "checkpoint_type": "joint_vae_flow_lora",
                "base_weights_included": False, "epoch": 1, "subject_ids": writers,
                "character_ids": chars, "config": {"input_length": 32, "latent_channels": 48,
                                                  "flow_width": 8, "lora": lora},
                "base_checkpoint_identity": {"vae_sha256": files["vae"], "flow_sha256": files["flow"],
                    "manifest_sha256": sha(base / "manifest.json"), "fold": "synthetic_fixture"},
                "data_manifest_sha256": sha(mf), "vae_lora": trainable_state_dict(model.vae),
                "flow_lora_and_conditions": trainable_state_dict(model.flow),
            }, ck)

            options = ["--protocol", str(proto), "--split-config", str(cfg),
                       "--metadata-dir", str(metadata)]
            samples = root / "samples"
            sample_args = options + ["--adapter", str(ck), "--checkpoint-dir", str(base),
                                     "--output-dir", str(samples), "--device", "cpu",
                                     "--steps", "2", "--samples-per-pair", "2"]
            sample(sample_args)
            run = read_json(samples / "run.json")
            self.assertTrue(run["downstream_scope"]["exploratory"])
            self.assertEqual(run["record_count"], 36)
            self.assertEqual(set(run["counts_by_writer"]), set(writers))
            eval_args = options + ["--samples-dir", str(samples), "--data-path", str(dataset)]
            quality(eval_args + ["--out", str(root / "quality.json")])
            report = read_json(root / "quality.json")
            self.assertEqual(report["diversity"]["conditions_with_multiple_draws"], 18)
            self.assertEqual(report["real_reference_n"], 27)
            self.assertEqual(set(report["per_writer"]), set(writers))
            self.assertTrue(report["distribution"]["available"])
            # Remove excluded signals to prove that the downstream CLI never reads them.
            for r in read_json(samples / "samples.json"):
                if r["subject"] not in writers[:5] or r["character"] not in chars[:3]:
                    (samples / r["path"]).unlink()
            with self.assertRaises(ValueError):
                compare(eval_args + ["--output-dir", str(root / "blocked"), "--epochs", "1"])
            compare(eval_args + ["--allow-exploratory", "--gravity-config", str(gravity), "--device", "cpu",
                                 "--output-dir", str(root / "ab"), "--epochs", "1",
                                 "--seq-len", "16", "--dim", "8", "--heads", "2", "--depth", "1",
                                 "--embed-dim", "8", "--batch-size", "2"])
            result = read_json(root / "ab" / "verification_comparison.json")
            self.assertEqual(set(result["arms"]), {"real_only", "real_plus_synthetic"})
            self.assertEqual(result["training"]["real_records_per_epoch_both"], 15)
            self.assertEqual(result["training"]["optimizer_updates_per_epoch_both"], 8)
            self.assertEqual(result["dev_test_enrollment_and_queries"], "real_only")
            self.assertEqual(result["synthetic_selection"]["loaded"], 10)
            self.assertEqual(result["synthetic_selection"]["discarded_not_loaded"], 26)
            self.assertEqual(set(result["synthetic_selection"]["loaded_by_writer"]), set(writers[:5]))
            self.assertEqual(
                result["synthetic_selection"]["discarded_by_reason_writer_first"],
                {"writer_dev": 8, "writer_test": 8, "character_val": 6, "character_test": 4},
            )


            # Reuse a separate all-pairs fixture to verify both diagnostic strata.
            # No raw or saved synthetic Test file should be opened by either CLI.
            from generation.diagnose_distribution import main as diagnose
            from generation.probe_conditions import main as probes

            saved_all = root / "all_pairs"
            sample(options + ["--adapter", str(ck), "--checkpoint-dir", str(base),
                             "--output-dir", str(saved_all), "--device", "cpu",
                             "--steps", "1", "--samples-per-pair", "2", "--all-pairs"])
            held = {(r["subject_id"], r["character_id"]) for r in rows if r["split"] == "test"}
            for r in rows:
                if r["split"] == "test":
                    (dataset / r["file_path"]).unlink()
            for r in read_json(saved_all / "samples.json"):
                if (r["subject"], r["character"]) in held:
                    (saved_all / r["path"]).unlink()
            diagnostic_args = options + ["--samples-dir", str(saved_all), "--data-path", str(dataset)]
            diagnose(diagnostic_args + ["--adapter", str(ck), "--checkpoint-dir", str(base),
                                        "--output-dir", str(root / "distribution")])
            distribution = read_json(root / "distribution" / "distribution_diagnostics.json")
            self.assertFalse(distribution["test_included"])
            self.assertEqual(set(distribution["by_generator_split"]), {"train", "dev"})
            self.assertEqual(distribution["selection"]["discarded_not_loaded"], 18)
            self.assertEqual(distribution["by_generator_split"]["dev"]["matched_pairs"], 9)
            self.assertEqual(distribution["by_generator_split"]["dev"]["arms"]
                             ["B_joint_lora_vae"]["pair_discrepancy"]["absolute_points_error"]["mean"], 0)
            probes(diagnostic_args + ["--output-dir", str(root / "probes")])
            condition = read_json(root / "probes" / "condition_probes.json")
            self.assertFalse(condition["test_included"])
            subject = condition["tasks"]["subject"]
            self.assertEqual(subject["training_records"], 27)
            self.assertEqual(subject["generator_split_results"]["dev"]["generated_draws"], 18)
            self.assertEqual(subject["generator_split_results"]["dev"]["generated_equal_weight_pair"]
                             ["phase_waveform"]["n"], 9)
            from generation.diagnose_flow import main as flow_diagnostics
            flow_args = ["--metadata-dir", str(metadata), "--data-path", str(dataset),
                         "--adapter", str(ck), "--checkpoint-dir", str(base), "--device", "cpu",
                         "--limit-pairs", "3", "--batch-size", "2"]
            flow_diagnostics(["sampling"] + flow_args + ["--output-dir", str(root / "solver")])
            report = read_json(root / "solver" / "report.json")
            self.assertEqual(report["planned_samples"], 36)
            self.assertEqual(set(report["results"]["dev"]), {"true", "predicted"})
            self.assertEqual(len(report["results"]["dev"]["true"]), 6)
            self.assertEqual(report["results"]["dev"]["true"]["heun:40"]["model_evaluations_per_sample"], 80)
            self.assertTrue((root / "solver" / "solver_pairs.csv").exists())
            entries = read_json(root / "solver" / "samples.json")
            self.assertEqual(len(entries), 36)
            for r in entries:
                with np.load(root / "solver" / r["path"], allow_pickle=False) as z:
                    self.assertEqual(z["latent"].shape, (48, (r["length"]+3)//4))
                    self.assertEqual(z["signal"].shape, (r["length"], 6))
                    self.assertTrue(np.isfinite(z["latent"]).all())
            flow_diagnostics(["control"] + flow_args + ["--method", "heun:2", "--draws", "2",
                             "--output-dir", str(root / "control")])
            report = read_json(root / "control" / "report.json")
            self.assertEqual(report["planned_samples"], 24)
            groups = {}
            for r in read_json(root / "control" / "samples.json"):
                groups.setdefault((tuple(r["anchor"]), r["draw"]), {})[r["variant"]] = r
            for anchor, group in groups.items():
                b = group["base"]
                self.assertEqual(group["subject"]["seed"], b["seed"])
                self.assertEqual(group["character"]["seed"], b["seed"])
                self.assertNotEqual(group["noise"]["seed"], b["seed"])
                self.assertNotEqual(group["subject"]["key"][0], b["key"][0])
                self.assertEqual(group["subject"]["key"][1], b["key"][1])
                self.assertEqual(group["character"]["key"][0], b["key"][0])
                self.assertNotEqual(group["character"]["key"][1], b["key"][1])
                self.assertTrue(all(r["length"] == b["length"] for r in group.values()))
                self.assertTrue(all(tuple(r["key"]) not in held for r in group.values()))



class OfflineEerTests(unittest.TestCase):
    def test_perfect_and_tied_scores(self):
        from generation.recompute_eer import eer
        y = np.array([1, 1, 0, 0])
        self.assertEqual(eer(y, np.array([3., 2., 1., 0.]))["eer_interpolated"], 0.)
        self.assertEqual(eer(y, np.zeros(4))["eer_interpolated"], .5)


if __name__ == "__main__":
    unittest.main()
