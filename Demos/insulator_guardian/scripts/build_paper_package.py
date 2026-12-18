"""Build paper tables and figures from archived results without running simulations."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean


RESULTS = Path(__file__).resolve().parents[2] / "results"
FORMAL = RESULTS / "paired_dispatch" / "stage5_v1-b3d0d6d5f81d"
AUDIT = RESULTS / "stage6_negative_audit"
PACKAGE = RESULTS / "paper_evidence_package"
SBR_SOURCES = (
    RESULTS / "sequential_belief_dev" / "dev_runs.csv",
    RESULTS / "sequential_belief_horizon_dev" / "horizon_dev_runs.csv",
)
MARKER = "<!-- formal-run-counts -->"
SCENE_LABELS = ("Low error", "Medium error", "High error")
METRICS = ("true_revisit_rate", "ghost_created", "ghost_completed", "total_path_m")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_runs(protocol, runs, development):
    main = protocol["statistics"]["main_scenarios"]
    all_scenes = list(protocol["scenarios"])
    stress = [scene for scene in all_scenes if scene not in main]
    methods, ablations = protocol["methods"], protocol["ablations"]
    seeds = protocol["evaluation_seeds"]
    require((len(main), len(stress), len(seeds), len(methods), len(ablations)) ==
            (3, 11, 24, 5, 3), "Unexpected frozen protocol dimensions")
    require(set(main) <= set(all_scenes) and len(set(seeds)) == len(seeds)
            and set(seeds).isdisjoint(protocol["development_seeds"]), "Invalid protocol splits")
    expected = {(scene, seed, method) for scene in all_scenes for seed in seeds
                for method in methods + ablations}
    observed = Counter((row["scenario"], int(row["seed"]), row["method"]) for row in runs)
    require(all(count == 1 for count in observed.values()), "Duplicate formal run keys")
    require(set(observed) == expected, "Missing or unexpected formal run keys")
    require(all(row["status"] == "ok" and row["protocol_hash"] == protocol["protocol_hash"]
                for row in runs), "Failed run or inconsistent protocol hash")
    public_inputs = {}
    for row in runs:
        key = row["scenario"], row["seed"]
        public_inputs.setdefault(key, set()).add(row["public_input_hash"])
    require(all(len(values) == 1 and "" not in values for values in public_inputs.values()),
            "A paired cell did not use one shared public input")
    require(protocol["calibration_ablation"] == "blocked_data_gap", "Unexpected A4 status")
    for rows, scene_count, arm_count in zip(development, (3, 4), (7, 12), strict=True):
        keys = {(row["scenario"], int(row["seed"]), row["method"]) for row in rows}
        require({seed for _, seed, _ in keys} == set(protocol["development_seeds"]),
                "Unexpected SBR development seed")
        require(len({scene for scene, _, _ in keys}) == scene_count
                and len({arm for _, _, arm in keys}) == arm_count
                and len(rows) == len(keys) == scene_count * len(protocol["development_seeds"]) * arm_count,
                "Incomplete or duplicate SBR development rows")
    main_count = sum(scene in main and method in methods for scene, _, method in observed)
    stress_count = sum(scene in stress and method in methods for scene, _, method in observed)
    ablation_count = sum(method in ablations for _, _, method in observed)
    require(main_count + stress_count + ablation_count == len(runs), "Inconsistent run counts")
    return main_count, stress_count, ablation_count


def count_text(counts):
    main, stress, ablations = counts
    return (
        f"B0—B4 主场景 3×24×5={main:,} 次，压力场景 11×24×5={stress:,} 次，"
        f"方法比较合计 {main + stress:,} 次。A1—A3 的 14×24×3={ablations:,} 次消融单列，"
        f"全部正式运行合计 {sum(counts):,} 次。A4 为 `blocked_data_gap`。"
        "单步 SBR 与有限时域 SBR 仅使用开发种子 71、83，均在正式运行之外。"
    )


def update_scope(path, scope):
    body = path.read_text(encoding="utf-8")
    require(body.count(MARKER) == 2, f"Missing or duplicate scope markers in {path}")
    before, _, after = body.split(MARKER)
    path.write_text(f"{before}{MARKER}\n\n{scope}\n\n{MARKER}{after}", encoding="utf-8")


def verify_statistics(protocol, runs, summary, paired):
    main = protocol["statistics"]["main_scenarios"]
    arms = protocol["methods"] + protocol["ablations"]
    seeds = protocol["evaluation_seeds"]
    indexed = {(r["scenario"], r["method"], int(r["seed"])): r for r in runs}
    summaries = {(r["scenario"], r["method"], r["metric"]): r for r in summary}
    for scene in protocol["scenarios"]:
        for arm in arms:
            for metric in METRICS:
                item = summaries[scene, arm, metric]
                values = [float(indexed[scene, arm, seed][metric]) for seed in seeds]
                require(int(item["n"]) == len(seeds) and abs(mean(values) - float(item["mean"])) < 1e-12,
                        f"Run mean does not match summary for {scene}/{arm}/{metric}")
    contrasts = protocol["statistics"]["comparisons"]
    metrics = protocol["statistics"]["primary_metrics"]
    expected = {(scene, f"{left}-{right}", metric)
                for scene in main for left, right in contrasts for metric in metrics}
    primary = [r for r in paired if (r["scenario"], r["contrast"], r["metric"]) in expected]
    require(len(primary) == len(expected) == 24 and
            {(r["scenario"], r["contrast"], r["metric"]) for r in primary} == expected,
            "Wrong Holm family")
    for row in primary:
        left, right = row["contrast"].split("-")
        scene, metric = row["scenario"], row["metric"]
        delta = mean(float(indexed[scene, left, seed][metric]) - float(indexed[scene, right, seed][metric])
                     for seed in seeds)
        require(int(row["n"]) == len(seeds) and abs(float(row["delta"]) - delta) < 1e-12,
                f"Incorrect paired mean for {scene}/{row['contrast']}/{metric}")
    return summaries, primary


def write_formal_tables(protocol, scope, summary, primary, analysis, all_capped):
    main = protocol["statistics"]["main_scenarios"]
    methods = protocol["methods"]
    stat = protocol["statistics"]
    alpha = stat["alpha"]
    minimum = min(float(row["p_holm"]) for row in primary)
    high = next(row for row in primary if (row["scenario"], row["contrast"], row["metric"]) ==
                ("high_error", "B4-B1", "true_revisit_rate"))
    lines = ["# 正式实验结果汇总表", "", scope, "",
             f"输入为冻结协议 `{protocol['protocol_hash']}`、`runs.csv`、`summary.csv`、"
             "`paired_comparisons.csv` 和 `analysis.json`。", "",
             "## 表 1  主场景方法均值", "",
             "| 场景 | 方法 | 真实复检完成率 | 幽灵创建（次／运行） | 幽灵完成（次／运行） | 执行路径（m） |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]

    def formatted(values):
        rate, create, complete, path = values
        return f"{rate:.2%} | {create:.3f} | {complete:.3f} | {path:.2f}"

    for scene in main:
        for arm in methods:
            values = [float(summary[scene, arm, metric]["mean"]) for metric in METRICS]
            lines.append(f"| `{scene}` | `{arm}` | {formatted(values)} |")
    for arm in methods:
        values = [mean(float(summary[scene, arm, metric]["mean"]) for scene in main) for metric in METRICS]
        lines.append(f"| 主三档等权汇总 | `{arm}` | {formatted(values)} |")
    lines += ["", f"每个场景×方法为 {len(protocol['evaluation_seeds'])} 次，主三档等权汇总每方法 "
              f"{len(main) * len(protocol['evaluation_seeds'])} 次。"
              f"{all_capped:,} 次正式运行触及 {protocol['mission']['max_steps']} 步上限。", "",
              "## 表 2  冻结主比较族", "",
              f"每项比较按场景内种子配对，95% 区间来自 {stat['bootstrap_replicates']:,} 次配对百分位 Bootstrap。"
              f"双侧符号翻转检验使用 {stat['randomization_replicates']:,} 次随机化，Holm 校正覆盖全部 24 项。"
              "真实复检差用百分点（pp），幽灵完成差用次／运行。区间为逐比较区间。", "",
              "| 场景 | 对比 | 指标 | 均值差 | 95% CI | d_z | p_flip | p_Holm | 达到门槛 |",
              "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- |"]
    for row in primary:
        is_rate = row["metric"] == "true_revisit_rate"
        scale, digits = (100, 2) if is_rate else (1, 4)
        delta, lo, hi = [float(row[field]) * scale for field in ("delta", "ci_low", "ci_high")]
        effect = f"{float(row['dz']):+.3f}" if row["dz"] else "—"
        verdict = "是" if float(row["p_holm"]) <= alpha else "否"
        metric = "真实复检（pp）" if is_rate else "幽灵完成（次／运行）"
        lines.append(f"| `{row['scenario']}` | `{row['contrast']}` | {metric} | {delta:+.{digits}f} | "
                     f"[{lo:+.{digits}f}, {hi:+.{digits}f}] | {effect} | {float(row['p_flip']):.4f} | "
                     f"{float(row['p_holm']):.4f} | {verdict} |")
    margin = stat["noninferiority_margin"] * 100
    lo, hi = (float(high[field]) * 100 for field in ("ci_low", "ci_high"))
    verdict = "未建立非劣效" if lo < -margin else "达到非劣效界值"
    acceptance = "通过" if analysis["acceptance"]["met"] else "未通过"
    lines += ["", "## 表 3  冻结验收及消融覆盖", "",
              f"- Holm 家族最小校正 p = {minimum:.4f}，冻结验收{acceptance}。",
              f"- 高误差 B4−B1 真实复检差 {float(high['delta']) * 100:.2f} pp，"
              f"95% CI [{lo:+.2f}, {hi:+.2f}] pp，预设下界 −{margin:.2f} pp，{verdict}。",
              "- A1—A3 逐场景描述性数据见原始 `ablations.csv`。A4 为 `blocked_data_gap`。",
              "", "图 1 和图 2 位于 [figures](figures/)。", ""]
    (PACKAGE / "FORMAL_RESULTS_TABLES.md").write_text("\n".join(lines), encoding="utf-8")


def figure_data(protocol, summary, primary, development):
    main = protocol["statistics"]["main_scenarios"]
    losses = [r for r in read_csv(AUDIT / "loss_breakdown.csv")
              if r["scenario"] in main and r["method"] == "B4"]
    values = [sum(int(r[key] or 0) for r in losses) for key in
              ("true_completed_and_matched", "true_path_budget_rejection", "true_nonpositive_utility_skip",
               "true_started_navigation_at_task_timeout")]
    targets = sum(int(r["frozen_truth_count"]) for r in losses)
    tasks = [r for r in read_csv(AUDIT / "task_lifecycle_attribution.csv")
             if r["scenario"] in main and r["method"] in ("B3", "B4") and not r["matched"]]
    funnel = {arm: [sum(bool(r[field]) for r in tasks if r["method"] == arm)
                    for field in ("created", "started", "completed")] for arm in ("B3", "B4")}
    return {
        "fig1": {scene: {arm: {metric: float(summary[scene, arm, metric]["mean"])
                              for metric in protocol["statistics"]["primary_metrics"]}
                         for arm in protocol["methods"]} for scene in main},
        "fig2": primary,
        "fig3": {"targets": targets, "loss_chain": values + [targets - sum(values)], "ghost_funnel": funnel},
        "fig4": [{scene: {arm: {metric: mean(float(row[metric]) for row in rows
                                            if row["scenario"] == scene and row["method"] == arm)
                               for metric in ("true_revisit_rate", "realized_misjudgment_risk")}
                          for arm in dict.fromkeys(row["method"] for row in rows)}
                  for scene in dict.fromkeys(row["scenario"] for row in rows)} for rows in development],
    }


def write_figures(data, statistics, seed_count, main_run_count, development_seeds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    output = PACKAGE / "figures"
    output.mkdir(exist_ok=True)
    colors = ("#9ba5ac", "#4477aa", "#228833", "#aa3377", "#cc8844")

    def save(fig, stem):
        fig.savefig(output / f"{stem}.png", dpi=180)
        fig.savefig(output / f"{stem}.pdf", metadata={"CreationDate": None})
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for ax, metric, label in zip(axes, statistics["primary_metrics"],
                                 ("True revisit completion rate", "Ghost completions per run"), strict=True):
        for i, arm in enumerate(next(iter(data["fig1"].values()))):
            ax.bar([x + (i - 2) * .15 for x in range(3)],
                   [cell[arm][metric] for cell in data["fig1"].values()],
                   width=.14, color=colors[i], label=arm)
        ax.set(xticks=range(3), xticklabels=SCENE_LABELS, ylabel=label, ylim=(0, None))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylim(0, 1)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(ncol=5, loc="upper center", fontsize=8)
    axes[1].set_ylim(0, max(row["ghost_completed"] for group in data["fig1"].values()
                            for row in group.values()) * 1.22)
    fig.suptitle(f"Formal main scenarios · {seed_count} evaluation seeds per scenario · {main_run_count} runs")
    save(fig, "fig1_formal_b0_b4_main")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True, layout="constrained")
    for ax, metric in zip(axes, statistics["primary_metrics"], strict=True):
        rows = [r for r in data["fig2"] if r["metric"] == metric]
        scale = 100 if metric == "true_revisit_rate" else 1
        labels = []
        for i, row in enumerate(rows):
            lo, delta, hi = [float(row[field]) * scale for field in ("ci_low", "delta", "ci_high")]
            ax.hlines(i, lo, hi, color="#4477aa")
            ax.scatter(delta, i, color="#23435e", s=20, zorder=3)
            labels.append(f"{SCENE_LABELS[statistics['main_scenarios'].index(row['scenario'])]} · {row['contrast']}")
        ax.axvline(0, color="#777777", lw=1)
        ax.set_yticks(range(len(rows)), labels)
    margin = -100 * statistics["noninferiority_margin"]
    axes[0].axvline(margin, color="#aa3377", linestyle="--")
    axes[0].set_title(f"Dashed line: {margin:g} pp noninferiority margin", fontsize=9)
    axes[0].set_xlabel("True revisit difference (percentage points)")
    axes[1].set_xlabel("Ghost completion difference (count per run)")
    axes[0].invert_yaxis()
    fig.suptitle(f"Formal paired differences · {seed_count} pairs per contrast · 95% pointwise bootstrap CI")
    save(fig, "fig2_b4_paired_differences_ci")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    loss = data["fig3"]
    names = ["Matched\ncomplete", "Path budget\nrejected", "Utility\n≤ 0", "Navigation\ndeadline", "Other"]
    bars = ax.bar(names, loss["loss_chain"], color=colors[1])
    ax.bar_label(bars, padding=3)
    ax.set(ylabel="Simulated defects", title=f"B4 target outcomes · {loss['targets']} targets",
           ylim=(0, max(loss["loss_chain"]) * 1.17))
    for i, (arm, counts) in enumerate(loss["ghost_funnel"].items()):
        bars = bx.bar([x + (i - .5) * .32 for x in range(3)], counts, width=.30,
                      label=arm, color=colors[i + 3])
        bx.bar_label(bars, padding=3)
    bx.set(xticks=range(3), xticklabels=["Created", "Started", "Completed"], ylabel="Ghost tasks",
           title=f"Frozen ghost criteria · {len(SCENE_LABELS) * seed_count} runs per method", ylim=(0, 68))
    bx.legend()
    save(fig, "fig3_b4_failure_loss_chain")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), layout="constrained")
    for ax, round_data, title in zip(axes, data["fig4"], ("Round 1: single step", "Round 2: finite horizon"),
                                      strict=True):
        # Annotate each cell with both metrics so the same color scale covers all scenarios and arms.
        arms = list(next(iter(round_data.values())))
        rates = [[cell[arm]["true_revisit_rate"] for cell in round_data.values()] for arm in arms]
        heat = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set(xticks=range(len(round_data)), xticklabels=[key.split("_", 1)[0] for key in round_data],
               yticks=range(len(arms)), yticklabels=[a.removeprefix("SBR_").replace("mismatch_", "") for a in arms],
               title=title)
        for x, cell in enumerate(round_data.values()):
            for y, arm in enumerate(arms):
                rate = cell[arm]["true_revisit_rate"]
                risk = cell[arm]["realized_misjudgment_risk"]
                ax.text(x, y, f"{rate:.1%}\n{risk:g}", ha="center", va="center",
                        color="white" if rate > .66 else "#172b39", fontsize=8)
    fig.colorbar(heat, ax=axes, format=PercentFormatter(1), label="True revisit completion rate", shrink=.75)
    seeds = ", ".join(map(str, development_seeds))
    fig.suptitle(f"Exploratory development only · seeds {seeds} · cell: completion rate / realized risk")
    save(fig, "fig4_sbr_exploratory_dev")


def main():
    protocol = read_json(FORMAL / "protocol.json")
    runs = read_csv(FORMAL / "runs.csv")
    development = [read_csv(path) for path in SBR_SOURCES]
    counts = verify_runs(protocol, runs, development)
    summary, primary = verify_statistics(protocol, runs, read_csv(FORMAL / "summary.csv"),
                                         read_csv(FORMAL / "paired_comparisons.csv"))
    analysis = read_json(FORMAL / "analysis.json")
    require(analysis["total_runs"] == analysis["successful_runs"] == len(runs)
            and analysis["holm_family_n"] == len(primary), "Inconsistent frozen analysis")
    scope = count_text(counts)
    all_capped = sum(row["stop_reason"] == "mission_step_limit" for row in runs)
    data = figure_data(protocol, summary, primary, development)
    require(data["fig3"]["loss_chain"] == [89, 66, 29, 23, 9] and
            data["fig3"]["ghost_funnel"] == {"B3": [54, 32, 21], "B4": [54, 10, 10]},
            "Figure 3 does not match the stage 6 audit")
    report = [
        "# 正式运行计数核验", "", scope, "",
        f"- 协议 SHA 标识 `{protocol['protocol_hash']}`。",
        "- 将 `protocol.json` 的场景、评估种子、方法和消融组成预期键集合，逐行对账 `runs.csv`。",
        f"- 键由场景、种子和方法组成。共 {len(runs):,} 个唯一键，成功 {len(runs):,}，"
        "缺失、重复、意外组合和失败均为 0。每场景×种子共享同一公开输入哈希。",
        f"- 每方法比较臂 {counts[0] // 5 + counts[1] // 5} 次，每消融臂 {counts[2] // 3} 次。"
        f"全部方案共 {all_capped:,} 次达到步数上限。",
        "- 评估种子 3101—3124。单步开发 CSV 有 42 条，有限时域开发 CSV 有 96 条，"
        "均使用 71、83。两轮分别记录，第二轮包含单步对照。",
        "- 从运行表复算 14 个场景、8 个方案的 4 项均值，共 448 项。"
        "复算了正式 24 项配对均值差，区间和检验结果沿用冻结统计档案。",
        "- 图表从保存的 CSV／JSON 派生。运行该脚本只读取既有结果。", "",
    ]
    (PACKAGE / "RUN_COUNT_VERIFICATION.md").write_text("\n".join(report), encoding="utf-8")
    (PACKAGE / "figure_data.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for filename in ("PAPER_EVIDENCE_MATRIX.md", "PAPER_OUTLINE.md"):
        update_scope(PACKAGE / filename, scope)
    write_formal_tables(protocol, scope, summary, primary, analysis, all_capped)
    write_figures(data, protocol["statistics"], len(protocol["evaluation_seeds"]), counts[0],
                  protocol["development_seeds"])
    print(f"Verified {len(runs)} formal runs: {counts}; development CSV rows: "
          f"{[len(rows) for rows in development]}")


if __name__ == "__main__":
    main()
