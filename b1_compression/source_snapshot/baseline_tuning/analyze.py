"""CPU-only validation comparison; no test-set reads, no model training."""
import argparse
from collections import Counter
import itertools
import json
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_tuning.protocol import ROOT, RATES, configuration, read_json, read_rows, require, sha, write_json, lr_scale
from e1.metrics import extract
from e4.analyze import compare, equation, normalize, write_csv

OLD = {"v1": "e3_runs/control_diagnostics", "v2": "e3_runs/control_v2_validation", "v3": "e3_runs/control_v3_validation"}


def collect(directory, name):
    cfg = read_json(directory / "config.json")
    require(cfg["split"] == "validation" and cfg["train_updates"] == 750 and cfg["limit"] == 200 and cfg["explain"],
            "Only final full validation exports accepted")
    require(cfg["precision"] == "BF16 weights and autocast" and cfg["greedy"] and cfg["batch_size"] == 1,
            "Evaluation policy differs")
    require(cfg["inference_source_sha256"] == sha(ROOT / "e3/common.py"), "Inference source changed")
    base = read_json(ROOT / "e3/config.json")
    if name in RATES:
        configuration(name, base, cfg["config"])
        complete = read_json(directory / "complete.json")
        c = complete["training_contract"]
        require(complete["variant"] == name and c["variant"] == name and c["config"] == cfg["config"], "Candidate identity differs")
        require(c["pilot_updates"] == 0 and c["updates"] == c["full_budget_updates"] == 750, "Pilot/incomplete run rejected")
        require(complete["checkpoint_sha256"] == cfg["checkpoint_sha256"], "Checkpoint identity differs")
        lock = read_json(ROOT / "baseline_tuning/lock.json")
        for key in ("initialization_sha256", "order_sha256", "data_files_sha256"):
            require(c[key] == lock[key], f"Candidate provenance differs: {key}")
        for source, digest in c["source_sha256"].items():
            require(sha(ROOT / source) == digest, f"Candidate source differs: {source}")
        for filename, digest in complete["files"].items():
            require(sha(directory / filename) == digest, f"Export changed: {filename}")
    else:
        expected = dict(base, learning_rate=1e-4) if name == "v2" else base
        require(cfg["config"] == expected, "Historical config differs")
        historical = read_json(ROOT / "baseline_tuning/lock.json")["old_evaluation_files"][name]
        for filename, digest in historical.items():
            require(sha(directory / filename) == digest, f"Historical export changed: {name}/{filename}")
    validation = read_rows(ROOT / "e3/data/validation.jsonl")
    require(sha(ROOT / "e3/data/validation.jsonl") == read_json(ROOT / "baseline_tuning/lock.json")["data_files_sha256"]["validation"],
            "Validation bytes changed")
    predictions = read_rows(directory / "validation.predictions.jsonl")
    decoded = read_rows(directory / "validation.decoded.jsonl")
    require([r["id"] for r in predictions] == [r["id"] for r in decoded] == [r["id"] for r in validation], "ID/order mismatch")
    metrics = Counter()
    steps = []
    frequencies = [Counter() for _ in range(5)]
    import re
    for pred, dec, gold in zip(predictions, decoded, validation):
        require(pred["question"] == dec["question"] == gold["question"] and pred["cot"] == dec["reference"] == gold["cot"], "Question/reference mismatch")
        require(extract(str(pred["answer"])) == extract(str(dec["gold"])) == extract(str(gold["answer"])), "Gold mismatch")
        answer = extract(pred["raw_output"])
        correct = answer == extract(str(gold["answer"]))
        require(pred["prediction"] == dec["prediction"] == answer and pred["correct"] == dec["correct"] == correct, "Stored score mismatch")
        require(len(dec["decoded_steps"]) == len(dec["supervision_slots"]) == 5, "Wrong slot count")
        refs = re.findall(r"<<.*?>>", gold["cot"])
        expected_refs = refs if len(refs) <= 5 else refs[:4] + ["".join(refs[4:])]
        require([normalize(x) for x in dec["supervision_slots"] if x != "[PAD]"] == [normalize(x) for x in expected_refs], "Supervision mismatch")
        metrics.update(n=1, correct=int(correct), parse_failures=int(answer is None), answer_capped=int(pred["stop_reason"] == "length"))
        for i, (slot, ref) in enumerate(zip(dec["decoded_steps"], dec["supervision_slots"])):
            require(slot["slot"] == i and slot["consumed_by_reasoner"] == (i < 4), "Slot semantics changed")
            frequencies[i][normalize(slot["text"])] += 1
            metrics.update(all_slots=1, arithmetic_valid=int(equation(slot["text"])["arithmetic_valid"] is True), explanation_capped=int(slot["capped"]))
            item = dict(model=name, id=gold["id"], slot=i, generated=slot["text"], reference=ref, valid_reference=ref != "[PAD]")
            if ref != "[PAD]":
                result = compare(slot["text"], ref)
                metrics["valid_slots"] += 1
                for key in ("strict_match", "conservative_equivalent", "operand_match", "operator_match", "result_match"):
                    metrics[key] += int(result[key] is True)
                    item[key] = result[key]
            steps.append(item)
    require(metrics["n"] == 200 and metrics["valid_slots"] == 478 and metrics["all_slots"] == 1000, "Unexpected denominator")
    summary = dict(model=name, learning_rate=cfg["config"]["learning_rate"], **metrics, em=metrics["correct"] / 200,
        slots=[dict(slot=i, unique=len(f), most_common=f.most_common(5), max_frequency=f.most_common(1)[0][1]) for i,f in enumerate(frequencies)])
    return summary, predictions, steps


def paired(a, b):
    require([r["id"] for r in a] == [r["id"] for r in b], "Paired IDs differ")
    return dict(shared_correct=[x["id"] for x,y in zip(a,b) if x["correct"] and y["correct"]],
        gained=[x["id"] for x,y in zip(a,b) if not x["correct"] and y["correct"]],
        lost=[x["id"] for x,y in zip(a,b) if x["correct"] and not y["correct"]],
        changed_answers=[x["id"] for x,y in zip(a,b) if x["prediction"] != y["prediction"]])


def training_summary(directory, name):
    c = read_json(directory / "contract.json")
    require(c["variant"] == name and c["pilot_updates"] == 0 and c["updates"] == 750, "Wrong formal training run")
    rows = read_rows(directory / "train_log.jsonl")
    require([r["update"] for r in rows] == list(range(1, 751)), "Incomplete/duplicate training log")
    for i,r in enumerate(rows):
        require(r["lr"] == RATES[name] * lr_scale(i), "LR schedule changed")
        require(all(math.isfinite(v) for v in [r["grad_norm"], *r["losses"].values()]), "Nonfinite training")
    return dict(epochs=[{k:sum(x["losses"][k] for x in rows[i:i+250]) / 250 for k in rows[0]["losses"]} for i in (0,250,500)],
                gradient_max=max(r["grad_norm"] for r in rows), sessions=read_rows(directory / "sessions.jsonl"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--b1", type=Path)
    p.add_argument("--b2", type=Path)
    p.add_argument("--b1-run", type=Path, help="Local copied training metadata directory")
    p.add_argument("--b2-run", type=Path, help="Local copied training metadata directory")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    require(not args.output.exists(), "Use a fresh analysis directory")
    directories = {n:ROOT / v for n,v in OLD.items()}
    for name in RATES:
        if getattr(args, name):
            directories[name] = getattr(args, name)
    summaries, predictions, steps, provenance, training = [], {}, [], {}, {}
    for name, directory in directories.items():
        s, preds, local = collect(directory, name)
        summaries.append(s)
        predictions[name] = preds
        steps.extend(local)
        provenance[name] = {f:sha(directory / f) for f in ("config.json", "validation.predictions.jsonl", "validation.decoded.jsonl")}
        if name in RATES:
            # Use the explicitly saved training path if accessible; otherwise mark unavailable.
            c = read_json(directory / "complete.json")["training_contract"]
            run = getattr(args, name + "_run") or Path(c["run_directory"])
            if (run / "contract.json").is_file():
                require(read_json(run / "contract.json") == c, "Training and validation contracts differ")
            training[name] = training_summary(run, name) if (run / "train_log.jsonl").is_file() else None
    pairs = {f"{a}_to_{b}":paired(predictions[a], predictions[b]) for a,b in itertools.combinations(directories,2)}
    ranking = sorted(summaries, key=lambda s:(-s["correct"], -s["conservative_equivalent"], s["learning_rate"]))
    args.output.mkdir(parents=True)
    write_json(args.output / "summary.json", dict(models=summaries, ranking=[s["model"] for s in ranking],
        pairing=pairs, training=training, note="Exploratory ranking only; +1 or +2 correct is not evidence of stable improvement. Reused validation and prior test-informed v1 selection remain limitations."))
    write_json(args.output / "provenance.json", dict(inputs=provenance, sources={n:sha(ROOT / n) for n in
        ("baseline_tuning/analyze.py", "e4/analyze.py", "e1/metrics.py")}, test_data_read=False))
    keys = list(dict.fromkeys(k for r in steps for k in r))
    write_csv(args.output / "steps.csv", [{k:r.get(k) for k in keys} for r in steps])
    answer_rows = []
    for a,b in itertools.combinations(directories,2):
        for x,y in zip(predictions[a],predictions[b]):
            answer_rows.append(dict(before=a, after=b, id=x["id"], question=x["question"], gold=x["gold_normalized"],
                before_prediction=x["prediction"], after_prediction=y["prediction"], before_correct=x["correct"],
                after_correct=y["correct"], gained=not x["correct"] and y["correct"], lost=x["correct"] and not y["correct"]))
    write_csv(args.output / "answer_pairs.csv", answer_rows)
    lines = ["# Baseline learning-rate comparison", "", "Validation only; final step 750; BF16 weights + autocast.", "",
        "| Model | Correct /200 | Strict /478 | Compatible /478 | Arithmetic valid /1000 |", "|---|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(f"| {s['model']} | {s['correct']} | {s['strict_match']} | {s['conservative_equivalent']} | {s['arithmetic_valid']} |")
    lines += ["", "Ranking (EM, compatible slots, lower LR): " + ", ".join(s["model"] for s in ranking), "",
              "This is an exploratory ordering, not a claim of reliable improvement. A gain of 1–2 questions is weak evidence. No active baseline is changed.",
              "", "All paired gained/lost IDs, parse failures, truncation, operands/operators/results and per-slot template frequencies are in summary.json and steps.csv.",
              "Missing training logs are null, not zero. Validation has been reused; historical v1 selection used test results."]
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(json.dumps([{k:s[k] for k in ("model", "correct", "strict_match", "conservative_equivalent")} for s in summaries], indent=2))


if __name__ == "__main__":
    main()
