#!/usr/bin/env python3
"""Audit the frozen B1 compression bundle without a GPU or third-party packages.

Default operation is read-only. --output writes an audit JSON; inside the bundle,
only the reserved VERIFICATION.json output is allowed. No inference is performed.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import sys
from datetime import datetime, timezone


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(root, name):
    relative = PurePosixPath(str(name).replace("\\", "/"))
    require(not relative.is_absolute() and bool(relative.parts), f"Invalid relative path: {name}")
    require(all(part not in {".", ".."} and ":" not in part for part in relative.parts),
            f"Unsafe relative path: {name}")
    path = root.joinpath(*relative.parts)
    require(path.resolve().is_relative_to(root.resolve()), f"Path escapes root: {name}")
    require(not path.is_symlink(), f"Symlink is not an archived file: {name}")
    return path


def close(actual, expected, label):
    require(math.isfinite(float(actual)) and math.isfinite(float(expected)) and
            math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-10),
            f"{label}: {actual!r} != {expected!r}")


def manifest_check(root):
    manifest = read_json(root / "MANIFEST.json")
    files = manifest["files"]
    require(isinstance(files, dict) and files, "MANIFEST.files must be a nonempty object")
    listed = set()
    for name, record in files.items():
        path = safe_path(root, name)
        relative = path.relative_to(root).as_posix()
        require(relative not in listed, f"Duplicate normalized manifest path: {name}")
        listed.add(relative)
        require(path.is_file(), f"Missing file: {name}")
        require(path.stat().st_size == record["bytes"], f"Size mismatch: {name}")
        require(sha256(path) == record["sha256"], f"SHA256 mismatch: {name}")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.is_file() and "__pycache__" not in p.relative_to(root).parts
              and p.relative_to(root).as_posix() not in {"MANIFEST.json", "VERIFICATION.json"}}
    require(actual == listed, f"Manifest inventory mismatch: unlisted={sorted(actual-listed)}, missing={sorted(listed-actual)}")
    return {"files": len(files), "total_bytes": sum(v["bytes"] for v in files.values())}


def locks_check(root):
    source = root / "source_snapshot"
    locks = {"baseline_tuning/lock.json": "protected_files", "latent_exit/lock.json": "files",
             "latent_two/lock.json": "files", "baseline_next/diagnostic_lock.json": "files"}
    counts = {}
    for name, key in locks.items():
        entries = read_json(source / name)[key]
        require(bool(entries), f"Empty source lock: {name}")
        for relative, expected in entries.items():
            path = safe_path(source, relative)
            require(path.is_file(), f"{name}: missing {relative}")
            require(sha256(path) == expected, f"{name}: hash mismatch for {relative}")
        counts[name] = len(entries)
    for name in ["e3/frozen_v1.json", "baseline_next/frozen_b1.json"]:
        entries = read_json(source / name)["training_contract"]["source_sha256"]
        for relative, expected in entries.items():
            path = safe_path(source, relative)
            require(path.is_file() and sha256(path) == expected, f"{name}: source hash mismatch for {relative}")
        counts[name] = len(entries)
    return counts


def data_check(root):
    manifest = read_json(root / "data/manifest.json")
    data = {}
    for split, count, start in [("train", 2000, 0), ("validation", 200, 2000)]:
        path = root / f"data/{split}.jsonl"
        rows = read_jsonl(path)
        ids = [row["id"] for row in rows]
        require(len(rows) == count and len(set(ids)) == count, f"Wrong {split} size or duplicate IDs")
        require(ids == manifest["splits"][split]["ids"], f"{split} IDs/order differ from original data manifest")
        require(ids == [f"gsm8k-aug-train-{i}" for i in range(start, start+count)], f"Unexpected fixed {split} IDs")
        require(sha256(path) == manifest["splits"][split]["sha256"], f"{split} data hash differs from original manifest")
        data[split] = rows
    require(not ({x["id"] for x in data["train"]} & {x["id"] for x in data["validation"]}), "Train/validation ID overlap")
    return data


def training_check(root):
    directories = [root / "results/b1/training", root / "results/two_step/training"]
    configs = [read_json(p / "config.json") for p in directories]
    differences = {key for key in configs[0].keys() | configs[1].keys() if configs[0].get(key) != configs[1].get(key)}
    require(differences == {"latent_steps"} and [c["latent_steps"] for c in configs] == [4, 2],
            f"Training config differences must be exactly latent_steps 4 -> 2: {sorted(differences)}")
    contracts = [read_json(p / "contract.json") for p in directories]
    orders = [read_json(p / "sample_order.json") for p in directories]
    require(orders[0] == orders[1], "Training sample orders differ")
    require(len(orders[0]) == 750 and all(len(batch) == 8 for batch in orders[0]), "Unexpected 750-update / batch-8 sample order")
    for key in ["initialization_sha256", "data_files_sha256", "order_sha256", "optimizer_policy", "runtime"]:
        require(contracts[0][key] == contracts[1][key], f"Training contracts differ: {key}")
    for directory, config, contract in zip(directories, configs, contracts):
        rows = read_jsonl(directory / "train_log.jsonl")
        require(len(rows) == 750 and [r["update"] for r in rows] == list(range(1, 751)),
                f"Training log must contain updates 1..750: {directory.name}")
        require(contract["updates"] == 750 and contract["full_budget_updates"] == 750,
                "Training contract budget is not 750 updates")
        require(contract["config"] == config, "Training contract and config disagree")
        # Historical contract hashes json.dumps(order), not the pretty-printed
        # sample_order.json bytes (the bundle manifest checks those separately).
        order_hash = hashlib.sha256(json.dumps(read_json(directory / "sample_order.json")).encode()).hexdigest()
        require(order_hash == contract["order_sha256"], "Sample-order hash differs from contract")
        for split in ["train", "validation"]:
            require(sha256(root / f"data/{split}.jsonl") == contract["data_files_sha256"][split], "Training data hash differs from contract")
    return {"updates_per_model": 750, "presentations_per_model": 6000,
            "config_only_difference": {"latent_steps": [4, 2]},
            "shared_initialization_sha256": contracts[0]["initialization_sha256"]}


def load_extractor(path):
    """Load the frozen extraction implementation, excluding its numpy summary code.

    importlib creates an isolated module. AST selection includes only re,
    Fraction, NUMBER, numeric and extract from the original source; no local
    package __init__, numpy, torch, or model code is imported or executed.
    """
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Import) and all(alias.name == "re" for alias in node.names):
            selected.append(node)
        elif isinstance(node, ast.ImportFrom) and node.module == "fractions":
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "NUMBER" for t in node.targets):
            selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in {"numeric", "extract"}:
            selected.append(node)
    spec = importlib.util.spec_from_file_location("frozen_b1_answer_extractor", path)
    require(spec is not None, "Cannot load frozen answer extractor")
    module = importlib.util.module_from_spec(spec)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), module.__dict__)
    require(callable(getattr(module, "extract", None)), "Frozen metrics source has no extract function")
    return module.extract


def validate_answer(output, gold, extract, label):
    prediction = extract(output["raw_output"])
    gold_value = extract(str(gold))
    require(gold_value is not None, f"Unparseable gold: {label}")
    correct = prediction is not None and prediction == gold_value
    require(output["prediction"] == prediction and type(output["correct"]) is bool and output["correct"] == correct,
            f"Prediction/correct flag disagrees with frozen extraction rule: {label}")
    return correct


def arm_metrics(rows, arms, baseline):
    baseline_correct = {r["id"] for r in rows if r["outputs"][baseline]["correct"]}
    result = {}
    for arm in arms:
        correct = {r["id"] for r in rows if r["outputs"][arm]["correct"]}
        times = [statistics.median(r["outputs"][arm]["seconds"]) for r in rows]
        ratios = [statistics.median(r["outputs"][baseline]["seconds"])/t for r,t in zip(rows, times)]
        result[arm] = {"n": len(rows), "correct": len(correct), "em": len(correct)/len(rows),
                       "retained_ids": sorted(correct & baseline_correct), "lost_ids": sorted(baseline_correct-correct),
                       "gained_ids": sorted(correct-baseline_correct), "mean_seconds": statistics.mean(times),
                       "median_seconds": statistics.median(times), "p95_seconds": sorted(times)[math.ceil(.95*len(times))-1],
                       "median_paired_speedup": statistics.median(ratios),
                       "mean_answer_tokens": statistics.mean(r["outputs"][arm]["answer_tokens"] for r in rows),
                       "parse_failures": sum(r["outputs"][arm]["prediction"] is None for r in rows),
                       "capped": sum(r["outputs"][arm]["stop_reason"] == "length" for r in rows)}
    return result


def paired_csv_check(directory, rows, arms, baseline):
    archived = read_csv(directory / "paired.csv")
    require(len(archived) == len(rows)*len(arms), "Wrong paired.csv row count")
    lookup = {r["id"]: r for r in rows}
    seen = set()
    for record in archived:
        arm = record.get("arm", record.get("steps"))
        key = (record["id"], arm)
        require(key not in seen and arm in arms and record["id"] in lookup, "Duplicate/unknown paired.csv row")
        seen.add(key)
        row = lookup[record["id"]]
        output = row["outputs"][arm]
        require(record["gold"] == str(row["answer"]), "paired.csv gold mismatch")
        require(record["prediction"] == (output["prediction"] or ""), "paired.csv prediction mismatch")
        require(record["correct"] == str(output["correct"]), "paired.csv correctness mismatch")
        close(record["median_seconds"], statistics.median(output["seconds"]), "paired.csv median_seconds")
        close(record["answer_tokens"], output["answer_tokens"], "paired.csv answer_tokens")
        if "retained" in record:
            b = row["outputs"][baseline]["correct"]
            expected = {"retained": b and output["correct"], "lost": b and not output["correct"],
                        "gained": not b and output["correct"]}
            require(all(record[k] == str(v) for k,v in expected.items()), "paired.csv retained/lost/gained mismatch")
            close(record["answer_nll"], output["answer_nll"], "paired.csv answer_nll")
            close(record["nll_delta_vs4"], output["answer_nll"]-row["outputs"][baseline]["answer_nll"], "paired.csv nll_delta")


def results_check(root, validation):
    extract = load_extractor(root / "source_snapshot/e1/metrics.py")
    ids = [r["id"] for r in validation]
    gold = {r["id"]: r for r in validation}
    b1 = read_jsonl(root / "results/b1/validation/validation.predictions.jsonl")
    require([r["id"] for r in b1] == ids, "Original B1 validation IDs/order mismatch")
    for row in b1:
        require(row["answer"] == gold[row["id"]]["answer"], "Original B1 gold mismatch")
        validate_answer(row, row["answer"], extract, f"B1/{row['id']}")
        require(row["latent_steps"] == 4, "Original B1 used a non-four-step budget")
        require(math.isfinite(row["latency_seconds"]) and row["latency_seconds"] > 0, "Invalid original B1 latency")
    require(sum(r["correct"] for r in b1) == 12, "Original B1 result is not 12/200")
    b1_csv = read_csv(root / "results/b1/validation/summary.csv")
    require(len(b1_csv) == 1, "Unexpected original B1 summary rows")
    close(b1_csv[0]["n"], 200, "Original B1 n")
    close(b1_csv[0]["em"], .06, "Original B1 EM")
    close(b1_csv[0]["mean_seconds"], statistics.mean(r["latency_seconds"] for r in b1), "Original B1 latency mean")
    all_rows, all_metrics = {}, {}
    sessions = [("early_exit", ["4", "3", "2"], "4"), ("two_step", ["b1_4", "b1_2", "two_2"], "b1_4")]
    for name, arms, baseline in sessions:
        directory = root / f"results/{name}/validation200"
        rows = read_jsonl(directory / "predictions.jsonl")
        require([r["id"] for r in rows] == ids, f"{name}: validation IDs/order mismatch")
        config = read_json(directory / "config.json")
        require(config["sample_ids"] == ids and config["batch_size"] == 1 and config["repeats"] == 3 and config["greedy"] is True,
                f"{name}: fixed evaluation settings mismatch")
        require(config["precision"] == "BF16 weights and autocast", f"{name}: precision mismatch")
        complete = read_json(directory / "complete.json")
        require(complete["status"] == "complete" and complete["no_parameter_updates"] is True, f"{name}: incomplete evaluation")
        for relative, expected in complete["files"].items():
            require(sha256(safe_path(directory, relative)) == expected, f"{name}: original completion hash mismatch for {relative}")
        for row in rows:
            require(row["answer"] == gold[row["id"]]["answer"] and row["question"] == gold[row["id"]]["question"], f"{name}: question/gold mismatch")
            require(set(row["outputs"]) == set(arms), f"{name}: arm names mismatch")
            require(len(row["orders"]) == 3 and all({str(a) for a in order} == set(arms) and len(order)==3 for order in row["orders"]),
                    f"{name}: missing interleaved arm orders")
            for arm, output in row["outputs"].items():
                validate_answer(output, row["answer"], extract, f"{name}/{arm}/{row['id']}")
                require(len(output["seconds"]) == 3 and all(isinstance(t, (int,float)) and not isinstance(t,bool) and math.isfinite(t) and t>0 for t in output["seconds"]),
                        f"{name}/{arm}/{row['id']}: invalid timing repetitions")
        metrics = arm_metrics(rows, arms, baseline)
        summary = read_json(directory / "summary.json")
        archived = summary if name == "early_exit" else summary["arms"]
        require(set(archived) == set(arms), f"{name}: summary arm names mismatch")
        for arm in arms:
            require(metrics[arm]["correct"] == (12 if arm == baseline else 6), f"{name}/{arm}: unexpected total correct")
            for key, expected in metrics[arm].items():
                if key in {"median_seconds", "p95_seconds"} and key not in archived[arm]:
                    continue
                if isinstance(expected, list):
                    require(archived[arm][key] == expected, f"{name}/{arm}: {key} mismatch")
                else:
                    close(archived[arm][key], expected, f"{name}/{arm}/{key}")
        if name == "two_step":
            early = {r["id"] for r in rows if r["outputs"]["b1_2"]["correct"]}
            trained = {r["id"] for r in rows if r["outputs"]["two_2"]["correct"]}
            comparison = {"retained_ids": sorted(early&trained), "lost_ids": sorted(early-trained), "gained_ids": sorted(trained-early)}
            require(summary["trained_vs_early_exit"] == comparison, "Two-step vs early-exit paired summary mismatch")
            require([len(comparison[k]) for k in comparison] == [2,4,4], "Unexpected trained/early-exit paired counts")
        paired_csv_check(directory, rows, arms, baseline)
        all_rows[name], all_metrics[name] = rows, metrics
    for index, original in enumerate(b1):
        early = all_rows["early_exit"][index]["outputs"]
        matched = all_rows["two_step"][index]["outputs"]
        for key in ["token_ids", "raw_output", "prediction", "correct"]:
            require(original[key] == early["4"][key] == matched["b1_4"][key], f"B1 four-step parity mismatch: {original['id']}/{key}")
            require(early["2"][key] == matched["b1_2"][key], f"B1 two-step parity mismatch: {original['id']}/{key}")
    overlap = len({r["id"] for r in all_rows["early_exit"] if r["outputs"]["3"]["correct"] and r["outputs"]["2"]["correct"]})
    require(overlap == 3, "Early-exit K3/K2 correct-set intersection is not 3")
    return all_metrics


def summary_check(root, metrics):
    rows = read_csv(root / "results/summary.csv")
    require(len(rows) == 6, "results/summary.csv must contain six rows")
    sessions = {"frozen_b1_early_exit": ("early_exit", "4"), "matched_two_step_training": ("two_step", "b1_4")}
    seen = set()
    for row in rows:
        experiment, arm = row["experiment"], row["arm"]
        require(experiment in sessions, f"Unexpected summary experiment: {experiment}")
        name, baseline = sessions[experiment]
        require(arm in metrics[name] and (experiment,arm) not in seen, "Unknown/duplicate summary arm")
        seen.add((experiment,arm))
        value, control = metrics[name][arm], metrics[name][baseline]
        k = int(arm[-1])
        expected = {"n": 200, "training_latent_steps": 2 if arm=="two_2" else 4, "inference_latent_steps": k,
                    "latent_step_reduction_pct": (4-k)/4*100, "correct": value["correct"], "accuracy_pct": value["em"]*100,
                    "accuracy_delta_vs_b1_pp": (value["em"]-control["em"])*100,
                    "retained_b1_correct": len(value["retained_ids"]), "lost_b1_correct": len(value["lost_ids"]),
                    "gained_correct": len(value["gained_ids"]), "mean_latency_ms": value["mean_seconds"]*1000,
                    "mean_latency_reduction_vs_same_session_b1_pct": (1-value["mean_seconds"]/control["mean_seconds"])*100,
                    "median_paired_speedup": value["median_paired_speedup"], "mean_answer_tokens": value["mean_answer_tokens"],
                    "answer_parse_failures": value["parse_failures"], "answer_truncated": value["capped"]}
        for key, number in expected.items():
            close(row[key], number, f"summary.csv/{experiment}/{arm}/{key}")
        require(row["baseline"] == "B1" and row["split"] == "gsm8k_aug_validation200", "Summary baseline/split mismatch")
        require(row["timing"] == "mean of per-question medians of 3 interleaved repeats", "Summary timing definition mismatch")
        require(row["source_sha256"] == sha256(root / f"results/{name}/validation200/summary.json"), "Summary source hash mismatch")
    return {"rows": 6, "timing": "mean of per-question medians of three repeats; sessions kept separate"}


def verify_bundle(bundle_dir=None):
    """Return a JSON-serializable audit report; never write or run inference."""
    root = Path(bundle_dir or Path(__file__).resolve().parent).resolve()
    report = {"schema_version": 1, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "ok": False, "checks": [], "metrics": {}}
    try:
        for name, function in [("manifest", manifest_check), ("source_locks", locks_check), ("training_controls", training_check)]:
            details = function(root)
            report["checks"].append({"name": name, "ok": True, "details": details})
        data = data_check(root)
        report["checks"].append({"name": "fixed_data", "ok": True, "details": {"train": 2000, "validation": 200, "id_overlap": 0}})
        report["metrics"] = results_check(root, data["validation"])
        report["checks"].append({"name": "raw_predictions_and_paired_results", "ok": True})
        details = summary_check(root, report["metrics"])
        report["checks"].append({"name": "six_row_summary", "ok": True, "details": details})
        report["ok"] = True
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent,
                        help="Bundle root (default: directory containing this script)")
    parser.add_argument("--output", type=Path, help="Optional JSON audit destination; omitted means read-only")
    args = parser.parse_args()
    root = args.bundle.resolve()
    if args.output:
        destination = args.output.resolve()
        if destination.is_relative_to(root) and destination != root / "VERIFICATION.json":
            parser.error("Inside the bundle, --output must be VERIFICATION.json to preserve the manifest inventory.")
    report = verify_bundle(root)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    for check in report["checks"]:
        print(f"PASS {check['name']}")
    if report["ok"]:
        print("PASS: archive hashes, controls, raw predictions, paired timings and six-row summary agree.")
        print("No model weights loaded; no training or inference performed.")
    else:
        print(f"FAIL: {report['error']}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
