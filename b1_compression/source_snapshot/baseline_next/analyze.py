"""Paired diagnostic summaries. Average donors first; bootstrap questions."""
import argparse
import math
from pathlib import Path
import random
import statistics
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_next.protocol import read_json, read_rows, require, sha, write_json


def distribution(values):
    if not values:
        return dict(n=0, mean=None, median=None, positive_fraction=None)
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                positive_fraction=sum(v > 0 for v in values) / len(values))


def question_delta(rows, branch, first_token=False):
    values = []
    for row in rows:
        if branch == "answer":
            d = [x["output"]["answer_nll"] - row["normal"]["answer_nll"] for x in row["answer_swaps"]]
        else:
            key = "first_token_nll" if first_token else "mean_nll"
            # Equal weight per eligible slot within each question, then per question.
            d = [statistics.mean(x["score"][key] - s["normal_score"][key] for x in s["swaps"])
                 for s in row["slots"] if s["swaps"]]
        if d:
            values.append(statistics.mean(d))
    out = distribution(values)
    if values:
        rng = random.Random(11)
        means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(2000))
        out["question_bootstrap_95_interval"] = [means[49], means[1949]]
        out["own_over_swap_geometric_token_probability_ratio"] = math.exp(out["mean"])
    return out


def summarize(records):
    summary = {}
    for split in ("train", "validation"):
        rows = [r for r in records if r["split"] == split]
        pairs = [(r, x) for r in rows for x in r["answer_swaps"]]
        slots = [s for r in rows for s in r["slots"]]
        spairs = [(s, x) for s in slots for x in s["swaps"]]
        summary[split] = dict(n=len(rows), normal_correct=sum(r["normal"]["correct"] for r in rows),
            normal_parse_failures=sum(r["normal"]["prediction"] is None for r in rows),
            normal_capped=sum(r["normal"]["capped"] for r in rows),
            answer_swap_pairs=len(pairs), swapped_correct_pairs=sum(x["output"]["correct"] for _, x in pairs),
            changed_answer_tokens=sum(r["normal"]["token_ids"] != x["output"]["token_ids"] for r, x in pairs),
            changed_numeric_answers=sum(r["normal"]["prediction"] != x["output"]["prediction"] for r, x in pairs),
            gained_pairs=sum(not r["normal"]["correct"] and x["output"]["correct"] for r, x in pairs),
            lost_pairs=sum(r["normal"]["correct"] and not x["output"]["correct"] for r, x in pairs),
            swapped_parse_failures=sum(x["output"]["prediction"] is None for _, x in pairs),
            swapped_capped=sum(x["output"]["capped"] for _, x in pairs),
            answer_nll_delta=question_delta(rows, "answer"),
            active_slots=len(slots), eligible_slots=sum(bool(s["swaps"]) for s in slots),
            normal_strict_slots=sum(s["normal_match"]["strict_match"] for s in slots),
            normal_compatible_slots=sum(s["normal_match"]["conservative_equivalent"] is True for s in slots),
            explanation_swap_pairs=len(spairs),
            changed_explanation_pairs=sum(s["normal_free"]["token_ids"] != x["free"]["token_ids"] for s, x in spairs),
            normal_strict_paired=sum(s["normal_match"]["strict_match"] for s, _ in spairs),
            swapped_strict_pairs=sum(x["match"]["strict_match"] for _, x in spairs),
            normal_compatible_paired=sum(s["normal_match"]["conservative_equivalent"] is True for s, _ in spairs),
            swapped_compatible_pairs=sum(x["match"]["conservative_equivalent"] is True for _, x in spairs),
            normal_explanations_capped=sum(s["normal_free"]["capped"] for s in slots),
            swapped_explanations_capped=sum(x["free"]["capped"] for _, x in spairs),
            explanation_nll_delta=question_delta(rows, "explanation"),
            explanation_first_token_nll_delta=question_delta(rows, "explanation", first_token=True),
            by_slot=[])
        for slot in range(5):
            selected = [s for s in slots if s["slot"] == slot]
            deltas = [statistics.mean(x["score"]["mean_nll"] - s["normal_score"]["mean_nll"] for x in s["swaps"])
                      for s in selected if s["swaps"]]
            summary[split]["by_slot"].append(dict(slot=slot, consumed_by_reasoner=slot < 4,
                active=len(selected), eligible=len(deltas),
                unique_normal_texts=len({s["normal_free"]["text"].strip() for s in selected}),
                nll_delta=distribution(deltas)))
    summary["interpretation"] = (
        "Delta = mismatched NLL minus own NLL; positive favors own latent. "
        "Probability ratio is geometric per-token, NOT sequence probability or answer EM. "
        "Answer NLL conditions on the true fixed answer prefix and includes answer tokens + EOS. "
        "Explanation NLL includes all target tokens + EOS; first-token NLL is also reported. "
        "Bootstrap resamples recipient questions after donor/slot averaging; donors are shared, "
        "so intervals are descriptive and conditional on this fixed donor pool, not population inference. "
        "Changed output alone is not evidence of useful or faithful reasoning. "
        "Different-answer reasoner swaps keep the recipient question; explanation swaps require active "
        "same-slot, valid, unequal-result references. These are different interventions. "
        "Single checkpoint/seed, small reused validation subset. No automatic training decision.")
    return summary


def analyze(run):
    complete = read_json(run / "complete.json")
    require(complete["status"] == "complete", "Diagnostic is incomplete")
    for name, digest in complete["files"].items():
        require(sha(run / name) == digest, f"Modified diagnostic output: {name}")
    cfg = read_json(run / "config.json")
    records = read_rows(run / "interventions.jsonl")
    for split, ids in cfg["sample_ids"].items():
        require([r["id"] for r in records if r["split"] == split] == ids, "Missing/duplicate/out-of-order records")
    summary = summarize(records)
    summary["checks"] = complete["checks"]
    summary["smoke"] = cfg["smoke"]
    write_json(run / "summary.json", summary)
    lines = ["# B1 latent-swap diagnostic", "", "Smoke check only." if cfg["smoke"] else "Fixed train64 / validation64; BF16 weights + autocast.", "",
             "Positive NLL delta favors the recipient's own latent. Swapped counts use donor pairs, not unique questions.", "",
             "| Split | Own answer correct | Answer pairs | Swap correct pairs | Answer NLL delta | Explanation NLL delta | First-token delta |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return "NA" if value is None else f"{value:.6f}"
    for split in ("train", "validation"):
        s = summary[split]
        lines.append(f"| {split} | {s['normal_correct']}/{s['n']} | {s['answer_swap_pairs']} | {s['swapped_correct_pairs']} | "
                     f"{fmt(s['answer_nll_delta']['mean'])} | {fmt(s['explanation_nll_delta']['mean'])} | {fmt(s['explanation_first_token_nll_delta']['mean'])} |")
    lines += ["", summary["interpretation"], "", "Review per-question records, eligible-slot coverage, first-token effects and free-generation correctness before selecting a training objective."]
    (run / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    args = p.parse_args()
    analyze(args.run)
    print("COMPLETE", args.run / "REPORT.md")
