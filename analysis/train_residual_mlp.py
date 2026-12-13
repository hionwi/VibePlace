#!/usr/bin/env python3
"""Train compact Dense/Tanh models on the fixed 108-D legacy_fusion view.

Laboratory Linux only; numpy and torch are required. Example:
  python train_residual_mlp.py --features /path/to/features-v1 \
      --extra-features /path/to/legacy_views.npz --output /path/to/residual-v1

The unchanged whole-batch four-fold split is inherited from explore_tabular_models.
Every candidate's selected weights and validation predictions are retained. Test
predictions are computed for the prespecified ridge anchor and one validation-
selected winner per neural family. Existing test-guided exploration is disclosed.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
from pathlib import Path
import platform
import socket
import sys
import time

if sys.platform != "linux":
    raise SystemExit("Run this research experiment on the laboratory Linux host; Windows is for editing and transfer.")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import explore_tabular_models as base


VERSION = "vibeplace-legacy-residual-tanh-v1"
CLASSES = base.CLASSES
ANCHOR_SCALE = 3.0


class TinyTanh(nn.Module):
    """Two affine layers with optional frozen ridge affine skip branch."""
    def __init__(self, dimensions, hidden, family, anchor=None, anchor_scale=ANCHOR_SCALE):
        super().__init__()
        self.family = family
        self.anchor_scale = float(anchor_scale)
        self.hidden = nn.Linear(dimensions, hidden)
        self.output = nn.Linear(hidden, 4)
        if family == "residual":
            base.require(anchor is not None and anchor.shape == (dimensions + 1, 4), "Invalid residual anchor")
            self.register_buffer("anchor_weight", anchor[:-1].detach().clone())
            self.register_buffer("anchor_bias", anchor[-1].detach().clone())
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def correction(self, inputs):
        value = self.output(torch.tanh(self.hidden(inputs)))
        # Softmax is invariant to a common offset; remove it for the residual penalty.
        return value - value.mean(dim=1, keepdim=True)

    def forward(self, inputs):
        value = self.correction(inputs)
        if self.family == "residual":
            value = self.anchor_scale * (inputs @ self.anchor_weight + self.anchor_bias) + value
        return value


def configs():
    candidates = []
    for hidden in (8, 16):
        for penalty in (.05, .5):
            candidates.append({"candidate_id": f"residual_h{hidden}_p{penalty:g}", "family": "residual",
                               "hidden": hidden, "weight_decay": .01, "residual_penalty": penalty,
                               "anchor_logit_scale": ANCHOR_SCALE})
    for hidden in (4, 8, 16):
        for decay in (.01, .1):
            candidates.append({"candidate_id": f"plain_h{hidden}_wd{decay:g}", "family": "plain",
                               "hidden": hidden, "weight_decay": decay, "residual_penalty": 0.0,
                               "anchor_logit_scale": None})
    return candidates


@torch.inference_mode()
def predict(model, values):
    model.eval()
    return torch.cat([model(chunk).softmax(dim=1) for chunk in values.split(1024)]).cpu().numpy()


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def save_outputs(path, indices, y, groups, probabilities):
    np.savez_compressed(path, indices=indices, y=y[indices], groups=groups[indices], probabilities=probabilities,
                        class_order=np.asarray(CLASSES), prefix_seconds=np.asarray(3.0))


def parameter_npz(path, state, mean, std):
    np.savez(path, **{name: value.numpy() for name, value in state.items()}, mean=mean, std=std)


def finalized(directory, files):
    base.write_json(directory / "COMPLETED.json", {"finished_at_utc": base.now(),
                    "sha256": {name: base.sha256(directory / name) for name in files}})


def fit_anchor(x_train, target, weights, x_val, y_val, val_groups):
    ones = torch.ones((len(x_train), 1), device=x_train.device)
    extended = torch.cat([x_train, ones], dim=1)
    extended_val = torch.cat([x_val, torch.ones((len(x_val), 1), device=x_val.device)], dim=1)
    gram = extended.T @ (extended * weights[:, None]) / weights.sum()
    rhs = extended.T @ (F.one_hot(target, 4).float() * weights[:, None]) / weights.sum()
    identity = torch.eye(gram.shape[0], device=x_train.device)
    regularizer = identity.clone()
    regularizer[-1, -1] = 0
    rows, winner = [], None
    for alpha in base.RIDGE_ALPHAS:
        coefficients = torch.linalg.solve(gram + alpha * regularizer + 1e-7 * identity, rhs)
        probabilities = (extended_val @ coefficients).softmax(dim=1).cpu().numpy()
        validation = base.metrics(y_val, probabilities, val_groups)
        row = {"alpha": alpha, "validation": validation}
        rows.append(row)
        if winner is None or base.preference(validation) > base.preference(winner["validation"]):
            winner = {**row, "coefficients": coefficients.detach().clone(), "probabilities": probabilities.copy()}
    return winner, rows


def fit_neural(args, config, x_train, target, weights, x_val, y_val, val_groups, anchor, seed):
    base.seed_all(seed)
    model = TinyTanh(x_train.shape[1], config["hidden"], config["family"], anchor).to(x_train.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=config["weight_decay"])
    generator = torch.Generator(device=x_train.device).manual_seed(seed)
    initial = base.metrics(y_val, predict(model, x_val), val_groups)
    history = [{"epoch": 0, "validation": initial, "training_loss": None}]
    best_loss = initial["batch_balanced"]["cross_entropy"]
    best_state, best_epoch, waiting = cpu_state(model), 0, 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator, device=x_train.device)
        loss_sum = 0.0
        for positions in order.split(256):
            optimizer.zero_grad(set_to_none=True)
            x = x_train[positions]
            losses = F.cross_entropy(model(x), target[positions], reduction="none", label_smoothing=.05)
            if config["family"] == "residual":
                losses = losses + config["residual_penalty"] * model.correction(x).square().mean(dim=1)
            loss = (losses * weights[positions]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(positions)
        validation = base.metrics(y_val, predict(model, x_val), val_groups)
        # Validation loss is ordinary unsmoothed CE with equal total batch weight.
        value = validation["batch_balanced"]["cross_entropy"]
        history.append({"epoch": epoch, "validation": validation, "training_loss": loss_sum / len(x_train)})
        if value < best_loss - 1e-6:
            best_loss, best_epoch, waiting = value, epoch, 0
            best_state = cpu_state(model)
        else:
            waiting += 1
        if waiting >= args.patience:
            break
    model.load_state_dict(best_state)
    return model, best_epoch, history


def run_fold(args, fold, features, y, groups, lookup, records, provenance):
    directory = args.output / f"fold_{fold}"
    directory.mkdir()
    train, val, test = base.split_indices(groups, lookup, fold)
    split = {"fold_id": fold, "train_indices": train.tolist(), "val_indices": val.tolist(), "test_indices": test.tolist(),
             "train_groups": np.unique(groups[train]).tolist(), "val_groups": np.unique(groups[val]).tolist(),
             "test_groups": np.unique(groups[test]).tolist()}
    base.write_json(directory / "split.json", split)
    mean, std = base.fit_norm(features, train, groups)
    norm = {"mean": mean.tolist(), "std": std.tolist(), "clip": [-8, 8], "minimum_std": 1e-5,
            "fitted_on": "training_batches_only", "training_groups": split["train_groups"], "weighting": "equal total batch weight"}
    base.write_json(directory / "normalization.json", norm)
    device = torch.device(args.device)
    x_train = torch.as_tensor(np.clip((features[train] - mean) / std, -8, 8), device=device)
    x_val = torch.as_tensor(np.clip((features[val] - mean) / std, -8, 8), device=device)
    target = torch.as_tensor(y[train], dtype=torch.long, device=device)
    weights = torch.as_tensor(base.sample_weights(groups[train]), dtype=torch.float32, device=device)
    anchor, anchor_grid = fit_anchor(x_train, target, weights, x_val, y[val], groups[val])
    base.write_json(directory / "anchor_validation_grid.json", anchor_grid)
    anchor_state = {"coefficients": anchor["coefficients"].detach().cpu().clone()}
    anchor_dir = directory / "ridge_anchor"
    anchor_dir.mkdir()
    parameter_npz(anchor_dir / "parameters.npz", anchor_state, mean, std)
    save_outputs(anchor_dir / "validation_outputs.npz", val, y, groups, anchor["probabilities"])
    torch.save({"trained": True, "family": "ridge_anchor", "alpha": anchor["alpha"], "state_dict": anchor_state,
                "normalization": norm, "split": split, "class_order": CLASSES, "provenance": provenance,
                "test_used_for_selection": False}, anchor_dir / "checkpoint.pt")
    print(f"FOLD {fold} selected ridge alpha {anchor['alpha']}", flush=True)
    rows, winners = [], {}
    for candidate_number, config in enumerate(configs()):
        candidate_dir = directory / "candidates" / config["candidate_id"]
        candidate_dir.mkdir(parents=True)
        seed = args.seed + fold * 1009 + candidate_number * 101
        started = time.monotonic()
        model, selected_epoch, history = fit_neural(args, config, x_train, target, weights, x_val, y[val], groups[val], anchor["coefficients"], seed)
        validation_probabilities = predict(model, x_val)
        validation = base.metrics(y[val], validation_probabilities, groups[val])
        state = cpu_state(model)
        with torch.inference_mode():
            residual_rms = float(model.correction(x_val).square().mean().sqrt())
        row = {"config": config, "seed": seed, "selected_epoch": selected_epoch, "epochs_completed": len(history) - 1,
               "validation": validation, "ridge_anchor_alpha": anchor["alpha"], "validation_neural_output_rms": residual_rms,
               "trainable_parameter_count": sum(value.numel() for value in model.parameters()),
               "stored_tensor_bytes": sum(value.numel() * value.element_size() for value in state.values()),
               "elapsed_training_seconds": time.monotonic() - started,
               "checkpoint": str(candidate_dir / "checkpoint.pt"), "test_evaluated": False}
        checkpoint = {"trained": selected_epoch > 0, "training_attempt_complete": True, "family": config["family"],
                      "config": config, "state_dict": state, "normalization": norm, "split": split, "class_order": CLASSES,
                      "feature_dimensions": 108, "view": args.view, "selected_epoch": selected_epoch,
                      "seed": seed, "provenance": provenance, "test_used_for_selection": False,
                      "initial_anchor_retained": config["family"] == "residual" and selected_epoch == 0}
        torch.save(checkpoint, candidate_dir / "checkpoint.pt")
        parameter_npz(candidate_dir / "parameters.npz", state, mean, std)
        save_outputs(candidate_dir / "validation_outputs.npz", val, y, groups, validation_probabilities)
        base.write_json(candidate_dir / "result.json", row)
        base.write_json(candidate_dir / "history.json", history)
        finalized(candidate_dir, ("checkpoint.pt", "parameters.npz", "validation_outputs.npz", "result.json", "history.json"))
        rows.append(row)
        family = config["family"]
        if family not in winners or base.preference(validation) > base.preference(winners[family]["row"]["validation"]):
            winners[family] = {"row": copy.deepcopy(row), "state_dict": state}
        print(f"FOLD {fold} {config['candidate_id']} epoch={selected_epoch} val_BA={validation['batch_balanced']['balanced_accuracy']:.5f}", flush=True)
        del model
    base.write_json(directory / "validation_grid.json", {"candidate_count": len(rows), "candidates": rows,
                    "selection": provenance["configuration_selection"]})
    # Test tensor is first created after all candidates and family winners are fixed.
    x_test = torch.as_tensor(np.clip((features[test] - mean) / std, -8, 8), device=device)
    ridge_probabilities = (torch.cat([x_test, torch.ones((len(x_test), 1), device=device)], dim=1) @ anchor["coefficients"]).softmax(dim=1).cpu().numpy()
    selected = {"ridge_anchor": {"probabilities": ridge_probabilities, "directory": anchor_dir,
                                "selection": {"alpha": anchor["alpha"]}, "validation": anchor["validation"],
                                "selected_epoch": None, "validation_neural_output_rms": 0.0}}
    for family, winner in winners.items():
        config = winner["row"]["config"]
        model = TinyTanh(108, config["hidden"], family, anchor["coefficients"]).to(device)
        model.load_state_dict(winner["state_dict"])
        selected_dir = directory / (family + "_selected")
        selected_dir.mkdir()
        selected[family] = {"probabilities": predict(model, x_test), "directory": selected_dir,
                            "selection": winner["row"], "validation": winner["row"]["validation"],
                            "selected_epoch": winner["row"]["selected_epoch"],
                            "validation_neural_output_rms": winner["row"]["validation_neural_output_rms"]}
        save_outputs(selected_dir / "validation_outputs.npz", val, y, groups, predict(model, x_val))
        parameter_npz(selected_dir / "parameters.npz", winner["state_dict"], mean, std)
        torch.save({"trained": winner["row"]["selected_epoch"] > 0, "training_attempt_complete": True, "family": family,
                    "config": config, "state_dict": winner["state_dict"], "normalization": norm, "split": split,
                    "class_order": CLASSES, "feature_dimensions": 108, "view": args.view,
                    "selected_epoch": winner["row"]["selected_epoch"], "provenance": provenance,
                    "initial_anchor_retained": family == "residual" and winner["row"]["selected_epoch"] == 0,
                    "test_used_for_selection": False}, selected_dir / "checkpoint.pt")
        del model
    results = []
    for family, value in selected.items():
        target_dir, probabilities = value["directory"], value["probabilities"]
        save_outputs(target_dir / "test_outputs.npz", test, y, groups, probabilities)
        result = {"fold_id": fold, "family": family, "selection": value["selection"], "validation": value["validation"],
                  "test": base.metrics(y[test], probabilities, groups[test]), "n_test_records": len(test),
                  "test_groups": split["test_groups"], "selected_epoch": value["selected_epoch"],
                  "validation_neural_output_rms": value["validation_neural_output_rms"],
                  "parameters_file_bytes": (target_dir / "parameters.npz").stat().st_size,
                  "test_used_for_selection": False}
        base.write_json(target_dir / "result.json", result)
        with (target_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_index", "record_id", "batch_index", "true_surface", "predicted_surface", *["prob_" + name for name in CLASSES]])
            for i, index in enumerate(test):
                writer.writerow([int(index), records[index]["record_id"], int(groups[index]), CLASSES[int(y[index])],
                                 CLASSES[int(probabilities[i].argmax())], *probabilities[i].tolist()])
        finalized(target_dir, ("checkpoint.pt", "parameters.npz", "validation_outputs.npz", "test_outputs.npz", "result.json", "predictions.csv"))
        results.append(result)
        print(f"TEST fold={fold} family={family} accuracy={result['test']['pooled']['accuracy']:.5f}", flush=True)
    return results


def aggregate(args, results, provenance, count):
    families = {}
    for family in ("ridge_anchor", "residual", "plain"):
        outputs = []
        folder = family if family == "ridge_anchor" else family + "_selected"
        for fold in range(4):
            with np.load(args.output / f"fold_{fold}" / folder / "test_outputs.npz", allow_pickle=False) as source:
                outputs.append({name: source[name].copy() for name in ("indices", "y", "groups", "probabilities")})
        combined = {name: np.concatenate([row[name] for row in outputs]) for name in outputs[0]}
        base.require(len(combined["indices"]) == count and len(np.unique(combined["indices"])) == count, "Invalid held-out record coverage")
        base.require(len(np.unique(combined["groups"])) == 16, "Invalid held-out group coverage")
        families[family] = {"pooled_oof": base.metrics(combined["y"], combined["probabilities"], combined["groups"]),
                            "folds": [row for row in results if row["family"] == family]}
        np.savez_compressed(args.output / (family + "_oof.npz"), **combined)
    summary = {"version": VERSION, "completed_at_utc": base.now(), "n_records": count, "n_groups": 16,
               "provenance": provenance, "families": families,
               "interpretation": "Exploratory model search after existing test inspection, with unchanged whole-batch folds. Validation selects configurations and epochs; test does not fit model/ensemble weights. Batches contain correlated repeats and folds share training data. Cross-paper accuracy is contextual because datasets and protocols differ. On-device latency and unknown-surface rejection remain unmeasured."}
    base.write_json(args.output / "aggregate.json", summary)
    lines = ["# Tiny tanh and ridge-residual models", "", summary["interpretation"], "",
             f"Fixed view `{args.view}`, 108 features; {count:,} records and 16 complete collection batches.", "",
             "| Family | Pooled held-out accuracy | Batch-balanced macro recall | Batch-balanced macro F1 |", "|---|---:|---:|---:|"]
    for family, value in families.items():
        raw, balanced = value["pooled_oof"]["pooled"], value["pooled_oof"]["batch_balanced"]
        lines.append(f"| {family} | {raw['accuracy']:.2%} | {balanced['balanced_accuracy']:.2%} | {balanced['macro_f1']:.2%} |")
    lines += ["", "| Family | Fold | Selected epoch | Test accuracy | Bed / desk / shelf / sofa recall | Parameter file KiB |", "|---|---:|---:|---:|---|---:|"]
    for result in results:
        recalls = " / ".join(f"{result['test']['pooled']['class_recall'][name]:.1%}" for name in CLASSES)
        lines.append(f"| {result['family']} | {result['fold_id']} | {result['selected_epoch']} | {result['test']['pooled']['accuracy']:.2%} | {recalls} | {result['parameters_file_bytes'] / 1024:.1f} |")
    lines += ["", "The ridge anchor is frozen, with alpha chosen on validation batches. Residual models start with zero output-layer weights and a fixed anchor-logit scale of 3. Each candidate includes its epoch-0 initialization in validation checkpoint selection. A selected residual epoch 0 therefore retains the linear anchor and must be reported as such. Plain epoch-0 selections retain random initialization; checkpoint trained flags state this explicitly.", "",
              "Candidate epochs minimize unsmoothed validation batch-balanced cross-entropy. Family configurations maximize validation batch-balanced macro recall with cross-entropy as tie-breaker. All ten candidates retain their selected weights, history and validation predictions. Candidate test predictions are saved only for the selected family winners and the prespecified ridge control. No ensemble is fitted here.", "",
              "Phone computation uses normalization/clipping, affine layers, tanh, and a frozen affine skip for residual models. Reported file sizes include container overhead; inference latency requires device measurements.", ""]
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    finalized(args.output, ("aggregate.json", "report.md", "ridge_anchor_oof.npz", "residual_oof.npz", "plain_oof.npz"))
    for family, value in families.items():
        print(f"OOF {family}: {value['pooled_oof']['pooled']['accuracy']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--extra-features", required=True, type=Path)
    parser.add_argument("--view", default="legacy_fusion")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=18)
    args = parser.parse_args()
    args.features, args.extra_features, args.output = args.features.resolve(), args.extra_features.resolve(), args.output.resolve()
    base.require(args.features != args.output and args.features not in args.output.parents, "Keep outputs outside the read-only feature cache")
    base.require(not args.output.exists() or not any(args.output.iterdir()), "Use a new empty output directory")
    base.require(args.max_epochs > 0 and args.patience > 0, "Invalid training bounds")
    if args.device == "cuda":
        base.require(torch.cuda.is_available(), "CUDA unavailable")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    base.seed_all(args.seed)
    arrays, manifest, lookup, records, hashes = base.load_features(args.features)
    extra_metadata = base.read_json(args.extra_features.with_suffix(".json"))
    base.require(extra_metadata.get("status") == "complete", "External features are incomplete")
    for key, filename in (("records_sha256", "records.json"), ("manifest_sha256", "manifest.json")):
        base.require(extra_metadata.get(key) == hashes[filename], "External feature source/order mismatch")
    with np.load(args.extra_features, allow_pickle=False) as source:
        base.require(args.view in source.files, "Requested feature view is absent")
        features = np.array(source[args.view], dtype=np.float32, copy=True)
    base.require(features.shape == (len(arrays["y"]), 108) and np.isfinite(features).all(), "Expected a finite [N,108] legacy_fusion view")
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {"version": VERSION, "started_at_utc": base.now(), "source_sha256": base.sha256(Path(__file__)),
                  "helper_source_sha256": base.sha256(Path(base.__file__)), "source_features": str(args.features),
                  "feature_hashes": hashes, "extra_features": str(args.extra_features),
                  "extra_features_sha256": base.sha256(args.extra_features), "extra_metadata": extra_metadata,
                  "view": args.view, "dimensions": 108, "class_order": CLASSES, "prefix_seconds": 3,
                  "seed": args.seed, "candidates": configs(), "anchor_alphas": base.RIDGE_ALPHAS,
                  "split": "test batch rank i, validation rank (i+1)%4, remaining two ranks train; all four surfaces",
                  "configuration_selection": "Validation batch-balanced macro recall, then validation CE; enumeration order breaks exact ties",
                  "checkpoint_selection": "Minimum unsmoothed validation batch-balanced CE; initialization epoch 0 is eligible",
                  "training": {"optimizer": "AdamW", "learning_rate": .001, "batch_size": 256, "label_smoothing": .05,
                               "max_epochs": args.max_epochs, "patience": args.patience, "gradient_clip_norm": 5,
                               "loss_weighting": "equal total weight per training batch",
                               "residual_penalty": "config coefficient times mean squared centered neural correction logits"},
                  "test_used_for_selection": False, "study_status": "Exploratory follow-up after current test inspection",
                  "environment": {"hostname": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
                                  "numpy": np.__version__, "torch": str(torch.__version__), "device": args.device,
                                  "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                                  "cuda_runtime": str(torch.version.cuda), "command": sys.argv}}
    base.write_json(args.output / "protocol.json", provenance)
    started = time.monotonic()
    results = []
    y, groups = np.asarray(arrays["y"]), np.asarray(arrays["group"])
    for fold in range(4):
        results.extend(run_fold(args, fold, features, y, groups, lookup, records, provenance))
    aggregate(args, results, provenance, len(y))
    print(f"Completed in {time.monotonic() - started:.1f} laboratory seconds: {args.output}", flush=True)


if __name__ == "__main__":
    main()
