"""Scenario-stratified paired inference and figures for frozen simulation runs."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math

import numpy as np

from run_paired_dispatch import csv_table, journal_read, read, required_runs, run_dir, write

METRICS = {
    "true_revisit_rate": "higher", "true_missed_confirmation_rate": "lower",
    "ghost_created": "lower", "ghost_completed": "lower", "confirmation_delay_s": "lower",
    "total_path_m": "lower", "total_time_s": "lower", "path_per_true_revisit_m": "lower",
    "timeouts": "lower", "collisions": "lower", "min_clearance_m": "higher",
    "unreachable_viewpoints": "lower", "budget_rejections": "lower", "nonpositive_skips": "lower",
    "true_first_completions": "higher", "true_repeat_completions": "lower",
}


def holm(p_values):
    """Adjusted p-values, returned in original order."""
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [None] * len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(order) - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def infer(differences, stat, key):
    d = np.asarray(differences, dtype=float)
    n = len(d)
    if not n:
        return dict(n=0, delta=None, ci_low=None, ci_high=None, p_flip=None, p_sign=None, dz=None)
    mean = float(d.mean())
    seed = int(hashlib.sha256(f'{stat["statistics_seed"]}:{key}'.encode()).hexdigest()[:16], 16)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(n, size=(stat["bootstrap_replicates"], n))
    low, high = np.quantile(d[draws].mean(axis=1), [0.025, 0.975])
    nperm = stat["randomization_replicates"]
    flips = rng.integers(0, 2, size=(nperm, n), dtype=np.int8) * 2 - 1
    flipped = (flips * d).mean(axis=1)
    p_flip = (1 + np.count_nonzero(np.abs(flipped) >= abs(mean) - 1e-12)) / (1 + nperm)
    pos, neg = int(np.count_nonzero(d > 0)), int(np.count_nonzero(d < 0))
    nt = pos + neg
    p_sign = min(1.0, 2 * sum(math.comb(nt, j) for j in range(min(pos, neg) + 1)) / 2 ** nt) if nt else 1.0
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    return dict(n=n, delta=mean, ci_low=float(low), ci_high=float(high), p_flip=float(p_flip),
                p_sign=p_sign, dz=mean / sd if sd else None)


def descriptive(values):
    if not values:
        return dict(n=0, mean=None, sd=None, median=None, q1=None, q3=None, iqr=None)
    a = np.asarray(values)
    q1, median, q3 = np.quantile(a, [.25, .5, .75])
    return dict(n=len(a), mean=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else None,
                median=float(median), q1=float(q1), q3=float(q3), iqr=float(q3 - q1))


def evaluate_acceptance(pairs, protocol):
    stat = protocol["statistics"]
    primary = { (r["scenario"], r["contrast"], r["metric"]): r for r in pairs }
    margin = stat["noninferiority_margin"]
    criteria = []
    for baseline in ("B1", "B2"):
        contrast = f"B4-{baseline}"
        cells = []
        for scene in [*stat["main_scenarios"], "correlated_fp"]:
            completion = primary[(scene, contrast, "true_revisit_rate")]
            ghost = primary[(scene, contrast, "ghost_completed")]
            noninferior = completion["n"] == len(protocol["evaluation_seeds"]) and completion["ci_low"] >= -margin
            ghost_efficient = (ghost["ci_high"] is not None and ghost["ci_high"] < 0
                               and ghost.get("p_holm", ghost["p_flip"]) < stat["alpha"]
                               and ghost["n_improved"] > ghost["n"] / 2)
            resource = []
            for metric in ("total_path_m", "total_time_s"):
                r = primary[(scene, contrast, metric)]
                if (r["ci_high"] is not None and r["ci_high"] < 0 and r["n_improved"] > r["n"] / 2
                        and completion["delta"] is not None and abs(completion["delta"]) <= margin):
                    resource.append(metric)
            cells.append({"scenario": scene, "completion_noninferior": noninferior,
                          "ghost_reduction": ghost_efficient, "resource_reductions": resource,
                          "joint_condition": noninferior and (ghost_efficient or bool(resource))})
        main = cells[:-1]
        passed = (all(row["completion_noninferior"] for row in main)
                  and sum(row["joint_condition"] for row in main) >= 2 and cells[-1]["joint_condition"])
        criteria.append({"contrast": contrast, "passed": passed, "cells": cells})
    return {"met": all(c["passed"] for c in criteria), "margin": margin, "by_contrast": criteria}


def figures(root, protocol, rows, summary, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = protocol["statistics"]["main_scenarios"]
    methods = protocol["methods"]
    means = {(r["scenario"], r["method"], r["metric"]): r["mean"] for r in summary}
    note = "Simulated · raw_confidence · 24 paired seeds · calibration unavailable (data_gap)"
    output = root / "figures"
    output.mkdir(exist_ok=False)

    def save(fig, name):
        fig.text(.5, .012, note, fontsize=8, ha="center")
        fig.tight_layout(rect=(0, .04, 1, 1))
        fig.savefig(output / f"{name}.png", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for i, (metric, title) in enumerate((("true_revisit_rate", "True revisit completion"),
                                         ("ghost_completed", "Ghost revisit completions"))):
        for method in methods:
            axes[i].plot(range(3), [means.get((s, method, metric)) for s in main], marker="o", label=method)
        axes[i].set_xticks(range(3), ("Low", "Medium synthetic", "High"))
        axes[i].set_ylabel(title)
    axes[0].legend()
    save(fig, "error_curves")

    for metric, label, name in (
        ("ghost_completed", "Mean ghost completions", "true_vs_ghost"),
        ("total_path_m", "Mean executed path (m)", "true_vs_path"),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True)
        for ax, sc in zip(axes, main):
            for m in methods:
                x, y = [means.get((sc, m, k)) for k in (metric, "true_revisit_rate")]
                if x is None or y is None:
                    continue
                ax.scatter(x, y)
                ax.annotate(m, (x, y), xytext=(4, 4), textcoords="offset points")
            ax.set(title=sc, xlabel=label)
        axes[0].set_ylabel("Mean true revisit completion rate")
        save(fig, name)

    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    for ax, metric in zip(axes, ("true_revisit_rate", "ghost_completed")):
        select = [r for r in pairs if r["metric"] == metric and r["scenario"] in main
                  and r["contrast"] in {"B4-B1", "B4-B2", "B4-B3", "B3-B2"} and r["delta"] is not None]
        for i, r in enumerate(select):
            ax.errorbar(r["delta"], i, xerr=[[r["delta"] - r["ci_low"]], [r["ci_high"] - r["delta"]]], fmt="o")
        ax.set_yticks(range(len(select)), [f'{r["scenario"].split("_")[0]} {r["contrast"]}' for r in select])
        ax.axvline(0, color="gray", linestyle="--")
        ax.set_title(metric)
    save(fig, "paired_confidence_intervals")

    correlated = [row for row in rows if row["scenario"] == "correlated_fp" and row["status"] == "ok"
                  and row["method"] == "B4"]
    if correlated:
        case = max(correlated, key=lambda row: (row["ghost_completed"], row["ghost_created"],
                                               row["true_missed_confirmation_rate"], -row["seed"]))
        path = run_dir(root, case["scenario"], case["seed"], "B4")
        events = journal_read(path / "events.jsonl.gz")
        inputs = root / "inputs" / case["scenario"] / str(case["seed"])
        public, private = read(inputs / "public.json"), read(inputs / "truth.json")
        trajectory = np.array([r["pose"][:2] for r in events if r["type"] == "trajectory"])
        fig, ax = plt.subplots(figsize=(7.6, 5.0))
        ax.plot(*trajectory.T, color="#243b61", label="Executed path")
        for rect in protocol["map"]["interior_obstacles"]:
            from matplotlib.patches import Rectangle
            r0, r1, c0, c1 = rect
            scale = protocol["map"]["resolution_m"]
            ax.add_patch(Rectangle((c0 * scale, r0 * scale), (c1 - c0) * scale, (r1 - r0) * scale,
                                   facecolor="0.82", edgecolor="0.45"))
        truth = np.array([r["position"] for r in private["truth"]])
        ax.scatter(*truth.T, marker="*", s=110, color="#19794c", label="Evaluator truth")
        grouped = defaultdict(list)
        for row in public["frames"]:
            for det, source in zip(row["detections"], private["observation_provenance"][str(row["frame_id"])]):
                if source.startswith("burst-"):
                    grouped[source].append(det["world_xy"])
        for i, pts in enumerate(grouped.values()):
            ax.plot(*np.asarray(pts).T, marker=".", color="#ba5d31", label="Persistent fake observations" if i == 0 else None)
        ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)",
               title=f'Correlated FP · B4 seed {case["seed"]} · ghosts completed {case["ghost_completed"]}')
        ax.legend()
        save(fig, "correlated_fp_failure_case")
        write(root / "failure_case.json", case)


def analyze(root, protocol):
    if (root / "analysis.json").exists():
        raise FileExistsError("analysis already finalized")
    rows = []
    for _, _, scene, seed, method in required_runs(root, protocol):
        path = run_dir(root, scene, seed, method) / "result.json"
        if path.exists():
            rows.append(read(path))
        else:
            rows.append({"scenario": scene, "seed": seed, "method": method, "status": "missing"})
    index = {(r["scenario"], r["seed"], r["method"]): r for r in rows if r["status"] == "ok"}
    stat = protocol["statistics"]
    summary, pairs, seed_differences = [], [], []
    for scene in protocol["scenarios"]:
        for method in protocol["methods"] + protocol["ablations"]:
            by_method = [r for (s, _, m), r in index.items() if s == scene and m == method]
            for metric in METRICS:
                summary.append({"scenario": scene, "method": method, "metric": metric,
                                "successful_runs": len(by_method), "missing_or_failed_runs": 24 - len(by_method),
                                **descriptive([r[metric] for r in by_method if r[metric] is not None])})
        for a, b in [*stat["comparisons"], *[[m, "B4"] for m in protocol["ablations"]]]:
            for metric, direction in METRICS.items():
                deltas = []
                for seed in protocol["evaluation_seeds"]:
                    left, right = index.get((scene, seed, a), {}), index.get((scene, seed, b), {})
                    av, bv = left.get(metric), right.get(metric)
                    delta = av - bv if av is not None and bv is not None else None
                    seed_differences.append({"scenario": scene, "seed": seed, "contrast": f"{a}-{b}",
                                             "metric": metric, "a_value": av, "b_value": bv, "delta": delta,
                                             "missing_reason": ("run_missing_or_failed" if not left or not right else
                                                                "metric_unavailable" if delta is None else "")})
                    if delta is not None:
                        deltas.append(delta)
                pairs.append({"scenario": scene, "contrast": f"{a}-{b}", "metric": metric,
                              "positive_is": "better" if direction == "higher" else "worse",
                              "n_improved": sum(d > 0 if direction == "higher" else d < 0 for d in deltas),
                              **infer(deltas, stat, (scene, a, b, metric))})
    primary = [r for r in pairs if r["scenario"] in stat["main_scenarios"]
               and r["metric"] in stat["primary_metrics"]
               and r["contrast"] in {f"{a}-{b}" for a, b in stat["comparisons"]}]
    for row, p in zip(primary, holm([r["p_flip"] if r["p_flip"] is not None else 1 for r in primary])):
        row["p_holm"] = p if row["p_flip"] is not None else None
    csv_table(root / "summary.csv", summary)
    csv_table(root / "paired_comparisons.csv", pairs)
    csv_table(root / "paired_seed_differences.csv", seed_differences)
    csv_table(root / "main_results.csv", [r for r in summary if r["scenario"] in stat["main_scenarios"]
                                         and r["method"] in protocol["methods"]])
    editable = [r for r in summary if r["method"] in ("B4", *protocol["ablations"])]
    csv_table(root / "ablations.csv", editable + [{"method": "A4", "metric": "blocked_data_gap"}])
    safe = {"budget_rejections", "timeouts", "collisions", "min_clearance_m", "unreachable_viewpoints"}
    csv_table(root / "safety.csv", [r for r in summary if r["metric"] in safe])
    figures(root, protocol, rows, summary, pairs)
    write(root / "analysis.json", {
        "protocol_hash": protocol["protocol_hash"], "scope": protocol["scope"],
        "acceptance": evaluate_acceptance(pairs, protocol), "holm_family_n": len(primary),
        "missing_or_failed": [r for r in rows if r["status"] != "ok"],
        "total_runs": len(rows), "successful_runs": len(index), "A4": "blocked_data_gap",
        "primary": primary,
    })
