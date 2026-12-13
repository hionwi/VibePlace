#!/usr/bin/env python3
"""Fresh 75%-training refits of validation-selected measured-pose experiments.

Original outer tests are unchanged. Read the completed inner selection, freeze its
view/configuration/epoch budget, refit normalization and weights on all 12 nontest
groups, and evaluate the fixed final model once. Run on laboratory Linux only.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import platform
import socket
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import train_cnn as base
import explore_tabular_models as tab
import train_pose_conditioned as pose


VERSION = "vibeplace-pose-inner-selected-refit-v1"


def load_plan(args, family, fold, groups, lookup, hashes, current_sources, source_cache):
    directory = args.selected_run / f"fold_{fold}"
    if fold not in source_cache:
        marker = base.load_json(directory / "COMPLETED.json")
        for name in ("validation_grid.json", "split.json"):
            if base.sha256_file(directory / name) != marker["artifacts"][name]:
                raise ValueError(f"Source selection artifact changed: {directory / name}")
        source_cache[fold] = (marker, base.load_json(directory / "validation_grid.json"))
    marker, grid = source_cache[fold]
    relative = family + "/model.pt"
    checkpoint_path = directory / relative
    if base.sha256_file(checkpoint_path) != marker["artifacts"][relative]:
        raise ValueError(f"Source selected model changed: {checkpoint_path}")
    source = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not source.get("trained") or source["family"] != family or source["fold_id"] != fold:
        raise ValueError("Selected family/fold/training status mismatch")
    if source["class_order"] != tab.CLASSES or source["provenance"]["feature_hashes"] != hashes:
        raise ValueError("Selected experiment and raw cache/class order differ")
    for name, digest in source["provenance"]["source_hashes"].items():
        if name not in current_sources or current_sources[name] != digest:
            raise ValueError(f"Frozen pose implementation changed: {name}")
    candidates = [candidate for candidate in grid["candidates"] if candidate["family"] == family]
    if not candidates:
        raise ValueError(f"No validation candidates for {family}")
    winner = max(candidates, key=lambda candidate: tab.preference(candidate["validation"]))
    if winner["view"] != source["view"] or winner["configuration"] != source["configuration"]:
        raise ValueError("Stored model disagrees with validation-only winning configuration")
    train, val, test = tab.split_indices(groups, lookup, fold)
    for name, expected in (("train_indices", train), ("val_indices", val), ("test_indices", test)):
        if not np.array_equal(source["split"][name], expected):
            raise ValueError(f"Original exact index set changed: {name}")
    refit = np.sort(np.concatenate([train, val]))
    if len(np.unique(groups[refit])) != 12 or np.intersect1d(refit, test).size:
        raise ValueError("Refit must contain exactly the 12 nontest groups")
    if not np.array_equal(np.sort(np.concatenate([refit, test])), np.arange(len(groups))):
        raise ValueError("Record universe changed")
    training = source["provenance"]["training"]
    config = source["configuration"]
    epochs = None
    if family.endswith("mlp"):
        epochs = int(source["selected_epoch"])
        if epochs != winner["selected_epoch"] or not 1 <= epochs <= int(training["max_epochs"]):
            raise ValueError("Invalid frozen MLP epoch budget")
        expected = {"hidden": 64, "dropout": .2, "weight_decay": .003, "learning_rate": .001, "label_smoothing": .03}
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError("Selected MLP settings differ from frozen PoseMLP implementation")
        history = winner["history"]
        if len(history) < epochs or history[epochs - 1]["epoch"] != epochs:
            raise ValueError("Selected epoch missing from inner-validation history")
        chosen_loss = history[epochs - 1]["validation"]["batch_balanced"]["cross_entropy"]
        if chosen_loss > min(row["validation"]["batch_balanced"]["cross_entropy"] for row in history) + 1e-6:
            raise ValueError("Source epoch is not the recorded validation-loss choice")
    else:
        alpha = float(config["alpha_shared_across_faces"])
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Invalid selected ridge alpha")
    plan = {"protocol": VERSION, "family": family, "fold_id": fold, "view": source["view"],
            "dimensions": int(source["dimensions"]), "configuration": config,
            "fixed_epochs": epochs, "seed": int(training["seed"]) + fold * 1009,
            "batch_size": int(training["batch_size"]), "selected_validation": winner["validation"],
            "selection_checkpoint": str(checkpoint_path.resolve()),
            "selection_checkpoint_sha256": marker["artifacts"][relative],
            "selection_grid_sha256": marker["artifacts"]["validation_grid.json"],
            "inner_train_indices": train.tolist(), "inner_val_indices": val.tolist(),
            "refit_train_indices": refit.tolist(), "test_indices": test.tolist(),
            "refit_train_groups": np.unique(groups[refit]).tolist(), "test_groups": np.unique(groups[test]).tolist(),
            "fresh_initialization": True, "outer_test_exactly_unchanged": True,
            "refit_validation_or_test_early_stopping": False}
    del source
    return plan


def verify_views(args, arrays, records, hashes, groups, lookup, plans):
    protocol = base.load_json(args.selected_run / "protocol.json")
    if protocol["feature_hashes"] != hashes:
        raise ValueError("Source pose protocol refers to different cache bytes")
    required = sorted(set(plan["view"] for plan in plans))
    paths = [Path(item["path"]) for item in protocol["extra_features"]]
    derived, external = pose.extract_views(argparse.Namespace(extra_features=paths, views=",".join(required)), arrays, records, hashes)
    if external != protocol["extra_features"]:
        raise ValueError("External source feature provenance changed since inner selection")
    gate, audit = pose.measured_gate(records, groups, lookup)
    cached_path = args.selected_run / "pose_feature_views.npz"
    with np.load(cached_path, allow_pickle=False) as source:
        if not np.array_equal(source["measured_face"], gate):
            raise ValueError("Cached measured face differs from sensor-derived z sign")
        for view in required:
            if view not in source.files or not np.array_equal(derived[view], source[view]):
                raise ValueError(f"Fresh fixed-DSP features differ from the inner experiment cache: {view}")
    for plan in plans:
        if derived[plan["view"]].shape != (len(records), plan["dimensions"]):
            raise ValueError("Selected view dimensions changed")
    validation = {"source_protocol_sha256": base.sha256_file(args.selected_run / "protocol.json"),
                  "source_view_archive_sha256": base.sha256_file(cached_path),
                  "method": "Recompute fixed per-record DSP from hash-verified inputs and compare selected views bit-for-bit to saved inner-run matrices",
                  "verified_views": required, "measured_gate_recomputed": True,
                  "external_sources": external, "gate_audit": audit}
    return derived, gate, validation


def refit_mlp(plan, x, y, groups, gate, device):
    base.set_seed(plan["seed"])
    model = pose.PoseMLP(x.shape[1], plan["family"], hidden=plan["configuration"]["hidden"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["configuration"]["learning_rate"],
                                 weight_decay=plan["configuration"]["weight_decay"])
    weights = torch.as_tensor(tab.sample_weights(groups), dtype=torch.float32, device=device)
    targets = torch.as_tensor(y, dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(plan["seed"])
    history = []
    for epoch in range(1, plan["fixed_epochs"] + 1):
        started = time.monotonic()
        model.train()
        total_loss, correct, observed = 0.0, 0, 0
        order = torch.randperm(len(x), generator=generator, device=device)
        for positions in order.split(plan["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[positions], gate[positions])
            losses = F.cross_entropy(logits, targets[positions], reduction="none", label_smoothing=plan["configuration"]["label_smoothing"])
            loss = (losses * weights[positions]).mean()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite refit MLP loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(positions)
            correct += int((logits.argmax(1) == targets[positions]).sum())
            observed += len(positions)
        # No validation/test query and no scheduler or early stop in fresh refitting.
        history.append({"epoch": epoch, "training_weighted_smoothed_ce": total_loss / observed,
                        "train_accuracy": correct / observed, "elapsed_epoch_seconds": time.monotonic() - started})
        print(f"REFIT {plan['family']} fold={plan['fold_id']} epoch={epoch}/{plan['fixed_epochs']} train_acc={correct/observed:.4f}", flush=True)
    return model, {"state_dict": base.cpu_state(model)}, history


def run_model(args, plan, views, gate, y, groups, records, lookup, source_validation, environment, run_signature):
    family, fold = plan["family"], plan["fold_id"]
    directory = args.output / f"fold_{fold}" / family
    directory.mkdir(parents=True, exist_ok=True)
    marker_path = directory / "COMPLETED.json"
    plan_hash = base.signature(plan)
    if marker_path.exists():
        marker = base.load_json(marker_path)
        if marker["run_signature"] != run_signature or marker["plan_sha256"] != plan_hash:
            raise ValueError("Completed refit plan or provenance differs")
        for name, expected in marker["artifacts"].items():
            if base.sha256_file(directory / name) != expected:
                raise ValueError(f"Completed artifact changed: {name}")
        print(f"RESUME {family} fold {fold}", flush=True)
        return
    previous = [path for path in directory.iterdir() if path.is_file()]
    if previous:
        archived = directory / ("interrupted_" + base.now().replace(":", "").replace("+", "_"))
        archived.mkdir()
        for path in previous:
            path.rename(archived / path.name)
    base.write_json(directory / "selection_plan.json", plan)
    train, test = np.asarray(plan["refit_train_indices"]), np.asarray(plan["test_indices"])
    view = views[plan["view"]]
    conditional = bool(plan["configuration"]["per_face_normalization"])
    norm = pose.normalization_for(view, train, groups, gate, conditional)
    norm_json = {"mean": norm["mean"].tolist(), "std": norm["std"].tolist(), "conditional": conditional,
                 "fitted_on": "all_12_non_outer_test_groups", "training_groups": plan["refit_train_groups"],
                 "outer_test_groups": plan["test_groups"], "clip_standardized_features": [-8, 8]}
    base.write_json(directory / "normalization.json", norm_json)
    np.savez(directory / "normalization.npz", mean=norm["mean"], std=norm["std"])
    device = torch.device(args.device)
    x = torch.as_tensor(pose.apply_norm(view, train, norm, gate), device=device)
    train_gate = torch.as_tensor(gate[train], dtype=torch.long, device=device)
    model, history = None, []
    started = time.monotonic()
    print(f"REFIT START {family} fold={fold} view={plan['view']} n={len(train)} epochs={plan['fixed_epochs']}", flush=True)
    try:
        if family.endswith("ridge"):
            target = torch.as_tensor(y[train], dtype=torch.long, device=device)
            coefficients = pose.ridge_coefficients(x, target, groups[train], train_gate,
                                                   float(plan["configuration"]["alpha_shared_across_faces"]), conditional)
            state = {"coefficients": coefficients.detach().cpu()}
        else:
            model, state, history = refit_mlp(plan, x, y[train], groups[train], train_gate, device)
        base.write_json(directory / "history.json", history)
        checkpoint = {"trained": True, "training_complete": True, "protocol": VERSION,
                      "family": family, "fold_id": fold, "class_order": tab.CLASSES,
                      "view": plan["view"], "dimensions": plan["dimensions"], "configuration": plan["configuration"],
                      "state": state, "norm": norm_json, "seed": plan["seed"], "selection_plan": plan,
                      "selected_epoch": plan["fixed_epochs"], "epochs_completed": len(history),
                      "train_indices": train.tolist(), "val_indices": [], "test_indices": test.tolist(),
                      "inner_train_indices": plan["inner_train_indices"], "inner_val_indices": plan["inner_val_indices"],
                      "source_validation": source_validation, "environment": environment,
                      "run_signature": run_signature, "test_used_for_selection": False,
                      "checkpoint_rule": "fixed final refit; no validation/test selection during refit"}
        # Persist final fitted parameters before any outer-test inference.
        base.save_checkpoint(directory / "model.pt", checkpoint)
        test_x = torch.as_tensor(pose.apply_norm(view, test, norm, gate), device=device)
        test_gate = torch.as_tensor(gate[test], dtype=torch.long, device=device)
        if family.endswith("ridge"):
            probabilities = pose.ridge_probabilities(test_x, test_gate, coefficients)
        else:
            probabilities = pose.mlp_probabilities(model, test_x, test_gate)
        test_metrics = tab.metrics(y[test], probabilities, groups[test])
        np.savez_compressed(directory / "test_outputs.npz", indices=test, y=y[test], groups=groups[test],
                            gate=gate[test], probabilities=probabilities)
        with open(directory / "predictions.csv", "w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["feature_row", "record_id", "batch_id", "measured_face", "true_surface", "predicted_surface", *["probability_" + label for label in tab.CLASSES]])
            for position, index in enumerate(test):
                writer.writerow([int(index), records[index]["record_id"], records[index]["batch_id"], int(gate[index]),
                                 tab.CLASSES[int(y[index])], tab.CLASSES[int(probabilities[position].argmax())], *probabilities[position].tolist()])
        held = []
        for group in np.unique(groups[test]):
            mask = groups[test] == group
            held.append({"group": int(group), "batch_id": lookup[int(group)]["batch_id"], "surface": lookup[int(group)]["surface"],
                         "records": int(mask.sum()), "accuracy": float(np.mean(probabilities[mask].argmax(1) == y[test][mask]))})
        result = {"protocol": VERSION, "family": family, "fold_id": fold, "view": plan["view"],
                  "run_signature": run_signature, "plan_sha256": plan_hash,
                  "test": test_metrics, "held_out_batches": held, "test_records": len(test),
                  "refit_train_groups": 12, "refit_train_records": len(train), "prior_train_groups": 8,
                  "prior_train_records": len(plan["inner_train_indices"]), "outer_test_exactly_unchanged": True,
                  "fixed_epochs": plan["fixed_epochs"], "epochs_completed": len(history),
                  "selected_configuration": plan["configuration"], "selected_inner_validation": plan["selected_validation"],
                  "elapsed_refit_seconds": time.monotonic() - started, "completed_at_utc": base.now()}
        base.write_json(directory / "result.json", result)
        artifacts = ["model.pt", "normalization.json", "normalization.npz", "selection_plan.json", "history.json",
                     "result.json", "test_outputs.npz", "predictions.csv"]
        base.write_json(marker_path, {"run_signature": run_signature, "plan_sha256": plan_hash,
                                     "artifacts": {name: base.sha256_file(directory / name) for name in artifacts},
                                     "completed_at_utc": result["completed_at_utc"]})
        print(f"REFIT COMPLETE {family} fold={fold}: BA={test_metrics['batch_balanced']['balanced_accuracy']:.5f}", flush=True)
    except Exception as error:
        base.write_json(directory / "failure.json", {"time_utc": base.now(), "error": str(error), "run_signature": run_signature})
        raise
    finally:
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()


def aggregate(args, environment, run_signature):
    families = {}
    # Include any compatible completed families from an earlier invocation of this same refit.
    for family in pose.FAMILIES:
        parts, results = [], []
        for fold in range(4):
            directory = args.output / f"fold_{fold}" / family
            marker_path = directory / "COMPLETED.json"
            if not marker_path.is_file():
                continue
            marker = base.load_json(marker_path)
            if marker["run_signature"] != run_signature:
                raise ValueError("Cannot aggregate a different refit protocol/cache")
            for name in ("result.json", "test_outputs.npz"):
                if base.sha256_file(directory / name) != marker["artifacts"][name]:
                    raise ValueError("Changed completed refit output")
            results.append(base.load_json(directory / "result.json"))
            with np.load(directory / "test_outputs.npz", allow_pickle=False) as source:
                parts.append({key: source[key].copy() for key in ("indices", "y", "groups", "gate", "probabilities")})
        if not parts:
            continue
        combined = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        if len(np.unique(combined["indices"])) != len(combined["indices"]):
            raise ValueError("Duplicate outer-test record across folds")
        families[family] = {"complete_fourfold": {row["fold_id"] for row in results} == {0, 1, 2, 3},
                            "completed_folds": [row["fold_id"] for row in results], "records": len(combined["y"]),
                            "metrics": tab.metrics(combined["y"], combined["probabilities"], combined["groups"]),
                            "fold_results": results}
        np.savez_compressed(args.output / (family + "_oof.npz"), **combined)
    result = {"protocol": VERSION, "run_signature": run_signature, "updated_at_utc": base.now(),
              "environment": environment, "families": families,
              "comparison": "Original outer tests unchanged. Training increases from 8 to 12 groups after inner validation; normalization and model are refitted from scratch. This is not a pure architecture gain."}
    base.write_json(args.output / "aggregate.json", result)
    lines = ["# Refit of validation-selected planar/pose models", "", result["comparison"], "",
             "Each original completed pose experiment fixes a signal view and configuration on its "
             "inner validation set. Its MLP epoch budget is also frozen. Fixed signal features are "
             "recomputed from hash-verified sources and compared bit-for-bit with the saved selection "
             "cache. Source code, checkpoints, exact index sets and label order are checked.", "",
             "A fresh model and fresh normalization then fit all 12 non-test groups. MLP refitting "
             "has no early stopping, validation evaluation or test feedback; it runs exactly the "
             "selected epochs. Ridge refits the selected shared alpha. Final parameters are saved "
             "before the four unchanged outer-test groups are evaluated once.", "",
             "The optional pose input remains measured pre-gravity z sign, with no filename pose or "
             "continuous gravity vector as a predictor. All records, including the low-|z| quality "
             "case, retain their original test membership.", "",
             "| Family | Completed folds | Full four-fold | Accuracy | Equal-batch BA | Equal-batch macro-F1 |",
             "|---|---|---|---:|---:|---:|"]
    for family, value in families.items():
        raw, weighted = value["metrics"]["pooled"], value["metrics"]["batch_balanced"]
        lines.append(f"| {family} | {value['completed_folds']} | {value['complete_fourfold']} | {raw['accuracy']:.4f} | "
                     f"{weighted['balanced_accuracy']:.4f} | {weighted['macro_f1']:.4f} |")
    lines += ["", "| Family | Fold | Frozen view | Fixed epochs | Refit records | Test BA |",
              "|---|---:|---|---:|---:|---:|"]
    for family, value in families.items():
        for fold in value["fold_results"]:
            lines.append(f"| {family} | {fold['fold_id']} | {fold['view']} | {fold['fixed_epochs']} | "
                         f"{fold['refit_train_records']} | {fold['test']['batch_balanced']['balanced_accuracy']:.4f} |")
    lines += ["", "These are exploratory results on reused collection groups. The same outer tests "
              "have informed earlier model searches, so this refit does not create a fresh confirmatory "
              "evaluation. More training poses, new normalization and greater optimization exposure "
              "all distinguish this 75%-training protocol from the earlier 50%-training experiment. "
              "Within-batch records are correlated; no independent-trial significance is claimed.", "",
              "A paper's reported percentage is contextual because its data and protocol differ. "
              "Unknown-surface rejection, phone latency and adaptive stopping remain separate tests. "
              "Inner validation mainly covered one measured face per fold, which still limits the "
              "reliability of configurations chosen for conditional models."]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--selected-run", "--selection-root", dest="selected_run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--families", default="plain_ridge,plain_mlp,sign_mlp")
    parser.add_argument("--folds", default="0,1,2,3")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Research must run on the authorized laboratory Linux host")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Requested CUDA is unavailable; no automatic fallback")
    args.features, args.selected_run, args.output = args.features.resolve(), args.selected_run.resolve(), args.output.resolve()
    if args.output in (args.features, args.selected_run) or args.selected_run in args.output.parents:
        parser.error("Use a separate new refit output directory")
    args.families, args.folds = args.families.split(","), [int(value) for value in args.folds.split(",")]
    if not args.families or len(set(args.families)) != len(args.families) or any(value not in pose.FAMILIES for value in args.families):
        parser.error("Invalid/repeated family")
    if not args.folds or len(set(args.folds)) != len(args.folds) or any(value not in range(4) for value in args.folds):
        parser.error("Invalid/repeated fold")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    source_dir = Path(__file__).resolve().parent
    sources = {name: base.sha256_file(source_dir / name) for name in
               ("refit_pose.py", "train_pose_conditioned.py", "explore_tabular_models.py", "train_cnn.py", "torch_mobile_model.py")}
    arrays, manifest, lookup, records, hashes = tab.load_features(args.features)
    y, groups = np.asarray(arrays["y"]), np.asarray(arrays["group"])
    source_cache = {}
    plans = [load_plan(args, family, fold, groups, lookup, hashes, sources, source_cache)
             for family in args.families for fold in args.folds]
    views, gate, validation = verify_views(args, arrays, records, hashes, groups, lookup, plans)
    run_signature = base.signature({"version": VERSION, "source_hashes": sources, "feature_hashes": hashes,
                                    "source_protocol_sha256": validation["source_protocol_sha256"],
                                    "source_view_archive_sha256": validation["source_view_archive_sha256"]})
    environment = {"protocol": VERSION, "started_at_utc": base.now(), "hostname": socket.gethostname(),
                   "platform": platform.platform(), "python": sys.version, "torch": str(torch.__version__), "numpy": np.__version__,
                   "device": args.device, "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                   "source_hashes": sources, "feature_hashes": hashes, "command": sys.argv,
                   "source_protocol_sha256": validation["source_protocol_sha256"], "strict_FP32": True}
    request_id = base.signature({"plans": plans, "run_signature": run_signature})[:16]
    base.write_json(args.output / ("frozen_selection_plans_" + request_id + ".json"), plans)
    base.write_json(args.output / ("feature_verification_" + request_id + ".json"), validation)
    base.write_json(args.output / "environment.json", environment)
    for plan in plans:
        run_model(args, plan, views, gate, y, groups, records, lookup, validation, environment, run_signature)
        aggregate(args, environment, run_signature)
    print(f"All requested pose refits completed: {args.output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
