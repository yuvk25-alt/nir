import csv
import json
import os
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import psutil
from scipy.stats import rankdata

from config import RANDOM_SEED, WORK_DIR

CASE = "lung_010"
OUTPUT = WORK_DIR / "stage6"
PATCHES = WORK_DIR / "stage3" / "patches.npz"
SHELL_DATA = WORK_DIR / "stage4" / "shell.npz"
SHELL_TABLE = SHELL_DATA.parent / "shell_widths.csv"
CAM_DATA = WORK_DIR / "stage5" / "maps.npz"
WIDTHS = (1, 2, 3, 4)
PERCENTS = (5, 10, 20)
TRIALS = 2000
LAYERS = (4, 3, 2, 1)
REAL_MAPS = (
    *(f"cam_stage{i}_{target}" for i in LAYERS for target in ("tumor", "shell")),
    "uncertainty_entropy", "uncertainty_margin",
)
CONTROLS = ("geometry_both", "geometry_inner_only", "ideal_errors")
EVENTS = ("errors", "fp", "fn")
REGIONS = ("both", "inner", "outer")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def top_count(n, percent):
    return max(1, (n * percent + 50) // 100)


def ranked_selection(scores, priority, k, allowed):
    candidates = np.flatnonzero(allowed)
    if candidates.size < k:
        return None
    order = np.lexsort((priority[candidates], -scores[candidates]))
    selected = candidates[order[:k]]
    cutoff = scores[selected[-1]]
    tie_pool = int(np.count_nonzero(scores[candidates] == cutoff))
    tie_used = int(np.count_nonzero(scores[selected] == cutoff))
    check(len(selected) == k and len(np.unique(selected)) == k, "Top selection size or uniqueness failed")
    return selected, {
        "score_cutoff": float(cutoff),
        "cutoff_tie_voxels": tie_pool if tie_pool > 1 else 0,
        "cutoff_tied_selected": tie_used if tie_pool > 1 else 0,
        "cutoff_tie_split": 0 < tie_used < tie_pool,
        "selected_zero_fraction": float(np.mean(scores[selected] == 0)),
    }


def random_counts(n, inner_n, fp_n, fn_n, k, rng, matched_inner=None):
    """Draw counts with exactly the law of sampling voxels without replacement."""
    outer_n = n - inner_n
    if matched_inner is not None:
        inner_k = np.full(TRIALS, matched_inner)
    elif inner_n == 0 or outer_n == 0:
        inner_k = np.full(TRIALS, 0 if inner_n == 0 else k)
    else:
        inner_k = rng.hypergeometric(inner_n, outer_n, k, size=TRIALS)
    outer_k = k - inner_k

    def draw(positive, population, draws):
        if positive == 0:
            return np.zeros(TRIALS, dtype=int)
        if positive == population:
            return draws
        return rng.hypergeometric(positive, population - positive, draws)

    fp = draw(fp_n, inner_n, inner_k)
    fn = draw(fn_n, outer_n, outer_k)
    check(np.all(fp <= inner_k) and np.all(fn <= outer_k), "Invalid random draw counts")
    return {"errors": fp + fn, "fp": fp, "fn": fn}


def distribution(counts, n, k, events):
    if not events:
        return {}
    values = counts * (n / (k * events))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {"mean": float(values.mean()), "q025": float(lo), "q975": float(hi)}


def synthetic_checks():
    n, inner_n, fp_n, fn_n = 10_000, 5_000, 1_500, 500
    k = top_count(n, 10)
    errors = np.zeros(n, dtype=bool)
    errors[:fp_n] = True
    errors[inner_n:inner_n + fn_n] = True
    baseline = float(errors.mean())
    allowed = np.ones(n, dtype=bool)
    priority = np.random.default_rng(RANDOM_SEED).permutation(n)
    rng = np.random.default_rng(RANDOM_SEED)
    values = rng.random(n)
    trials = random_counts(n, inner_n, fp_n, fn_n, k, rng)["errors"]
    stats = distribution(trials, n, k, fp_n + fn_n)
    for label, scores in (("ideal", errors.astype(float)), ("random", values), ("constant", np.zeros(n))):
        selected, details = ranked_selection(scores, priority, k, allowed)
        metric = float(errors[selected].mean() / baseline)
        if label == "ideal":
            check(metric == 1 / baseline, "Synthetic ideal map failed")
        else:
            check(stats["q025"] <= metric <= stats["q975"], f"Synthetic {label} outside random interval")
        if label == "constant":
            check(details["cutoff_tie_voxels"] == n and details["selected_zero_fraction"] == 1,
                  "Constant-map ties handled incorrectly")
        print(f"PASS synthetic {label}: score={metric:.6f}, selected={k}")
    check(abs(stats["mean"] - 1) < 0.02 and stats["q025"] <= 1 <= stats["q975"],
          "Uniform random control does not center near 1")
    matched = random_counts(n, inner_n, fp_n, fn_n, k, rng, matched_inner=k)["errors"]
    match_stats = distribution(matched, n, k, fp_n + fn_n)
    check(abs(match_stats["mean"] - 1.5) < 0.03, "Stratified random control failed")
    print(f"PASS synthetic random {TRIALS} draws: mean={stats['mean']:.6f}, "
          f"interval=[{stats['q025']:.6f}, {stats['q975']:.6f}], "
          f"all-inner matched mean={match_stats['mean']:.6f} (expected 1.5)")


def load_inputs():
    meta = json.loads((PATCHES.parent / "checks.json").read_text(encoding="utf-8"))
    check(meta["case"] == CASE, "Unexpected case")
    with np.load(CAM_DATA) as cam, np.load(SHELL_DATA) as shell, np.load(PATCHES) as patch:
        for field in ("affine", "spacing_mm"):
            check(np.array_equal(cam[field], shell[field]) and np.array_equal(cam[field], patch[field]),
                  f"Geometry mismatch for {field}")
        check(float(cam["shell_mm"]) == float(shell["shell_mm"]) == 2, "Expected the original 2 mm band")
        tumor, band = shell["tumor"], shell["shell"]
        check(np.array_equal(tumor, cam["tumor"]) and np.array_equal(band, cam["shell"]),
              "Stage 4 and stage 5 target masks differ")
        check(tumor.shape == tuple(meta["patch_size"]) and np.array_equal(cam["prediction"], patch["prediction"]),
              "Stage 3 and stage 5 patch masks differ")
        distance = shell["distance_mm"]
        physician = patch["physician"].astype(bool)
        check(distance.shape == physician.shape == tumor.shape and
              np.isfinite(distance).all() and (distance >= 0).all(), "Invalid distance or mask geometry")
        fp = tumor & ~physician
        fn = ~tumor & physician
        check(np.array_equal(distance <= 2, band) and np.array_equal(tumor & band, shell["inner"])
              and np.array_equal(~tumor & band, shell["outer"]), "Stored 2 mm band cannot be reproduced")
        check(np.array_equal(fp & band, shell["fp"]) and np.array_equal(fn & band, shell["fn"])
              and np.array_equal((fp | fn) & band, shell["errors"]),
              "Stored 2 mm errors disagree with the original aligned masks")
        maps = {}
        max_band = distance <= max(WIDTHS)
        for key in REAL_MAPS:
            array = cam[key]
            check(array.shape == tumor.shape and np.isfinite(array).all(), f"Invalid map: {key}")
            maps[key] = array[max_band]
        inputs = {
            "shape": tumor.shape, "tumor": tumor, "max_band": max_band, "affine": patch["affine"],
            "ct": patch["ct"], "maps": maps, "distance": distance[max_band], "inner": tumor[max_band],
            "fp": fp[max_band], "fn": fn[max_band],
        }
    print(f"PASS inputs: shape={tumor.shape}, maps={len(maps)}, 2 mm band={np.count_nonzero(band)}, "
          f"FP={np.count_nonzero(fp & band)}, FN={np.count_nonzero(fn & band)}")
    return inputs


def write_rows(filename, rows):
    destination = OUTPUT / filename
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)


def spearman_row(scores, width, region, n, index):
    first, second = (rankdata(scores[f"cam_stage{index}_{target}"]) for target in ("tumor", "shell"))
    defined = np.ptp(first) > 0 and np.ptp(second) > 0
    rho = float(np.corrcoef(first, second)[0, 1]) if defined else ""
    return {"case": CASE, "width_mm": width, "region": region, "layer": index, "voxels": n,
            "spearman_rho": rho, "status": "ok" if defined else "undefined_constant_map"}


def matched_expectation(n, inner_n, positives, selected_inner, k, event):
    outside_n = n - inner_n
    fp_rate = positives["fp"] / inner_n if inner_n else 0
    fn_rate = positives["fn"] / outside_n if outside_n else 0
    expected_fp = selected_inner * fp_rate
    expected_fn = (k - selected_inner) * fn_rate
    expected = {"errors": expected_fp + expected_fn, "fp": expected_fp, "fn": expected_fn}
    return expected[event] / (k * positives[event] / n)


def score_region(inputs, width, region, indices, priority, rng):
    n = len(indices)
    distances = inputs["distance"][indices]
    inner = inputs["inner"][indices]
    fp, fn = (inputs[event][indices] for event in ("fp", "fn"))
    events = {"errors": fp | fn, "fp": fp, "fn": fn}
    positives = {key: int(np.count_nonzero(event)) for key, event in events.items()}
    inner_n = int(np.count_nonzero(inner))
    values = {name: scores[indices] for name, scores in inputs["maps"].items()}
    ranks = [spearman_row(values, width, region, n, index) for index in LAYERS]
    values.update(geometry_both=-distances, geometry_inner_only=-distances,
                  ideal_errors=events["errors"].astype(float))
    all_allowed = np.ones(n, dtype=bool)
    records, primary = [], {}
    for percent in PERCENTS:
        k = top_count(n, percent)
        uniform = random_counts(n, inner_n, positives["fp"], positives["fn"], k, rng)
        stratified = {}
        for name in (*values, "random_uniform"):
            selection = None
            if name != "random_uniform":
                allowed = inner if name == "geometry_inner_only" else all_allowed
                selection = ranked_selection(values[name], priority[indices], k, allowed)
                if width == 2 and region == "both" and percent == 10 and name in (
                    "cam_stage3_tumor", "cam_stage3_shell",
                ):
                    primary[name] = indices[selection[0]]
            selected, details = selection if selection is not None else (None, {})
            selected_inner = int(np.count_nonzero(inner[selected])) if selected is not None else None
            if selected_inner is not None and selected_inner not in stratified:
                stratified[selected_inner] = random_counts(
                    n, inner_n, positives["fp"], positives["fn"], k, rng, matched_inner=selected_inner
                )
            for event, mask in events.items():
                positive = positives[event]
                rate = positive / n
                unif = distribution(uniform[event], n, k, positive)
                status = "ok"
                if positive == 0:
                    status = "undefined_no_baseline_events"
                elif selection is None and name != "random_uniform":
                    status = "not_applicable_too_few_eligible_voxels"
                hits = int(np.count_nonzero(mask[selected])) if selected is not None else None
                precision = hits / k if hits is not None else None
                metric = precision / rate if positive and precision is not None else None
                analytic = None
                match = {}
                if positive and selected_inner is not None:
                    match = distribution(stratified[selected_inner][event], n, k, positive)
                    analytic = matched_expectation(n, inner_n, positives, selected_inner, k, event)
                if positive and metric is not None:
                    check(metric <= (min(k, positive) / k) / rate + 1e-12, "Score above its attainable ceiling")
                records.append({
                    "case": CASE, "width_mm": width, "region": region, "top_percent": percent,
                    "map": name, "event": event, "status": status, "region_voxels": n, "selected_k": k,
                    "region_event_voxels": positive, "baseline_event_fraction": rate,
                    "selected_event_voxels": hits, "selected_event_fraction": precision,
                    "metric": unif.get("mean") if name == "random_uniform" else metric,
                    "ceiling_inverse_base_rate": 1 / rate if positive else None,
                    "attainable_ceiling": (min(k, positive) / k) / rate if positive else None,
                    "mean_selected_distance_mm": float(distances[selected].mean()) if selected is not None else None,
                    "region_inner_fraction": inner_n / n, "selected_inner_voxels": selected_inner,
                    "selected_inner_fraction": selected_inner / k if selected_inner is not None else None,
                    "selected_zero_fraction": details.get("selected_zero_fraction"),
                    "score_cutoff": details.get("score_cutoff"),
                    "cutoff_tie_voxels": details.get("cutoff_tie_voxels"),
                    "cutoff_tied_selected": details.get("cutoff_tied_selected"),
                    "cutoff_tie_split": details.get("cutoff_tie_split"),
                    "random_draws": TRIALS, "random_seed": RANDOM_SEED,
                    "uniform_mean": unif.get("mean"), "uniform_q025": unif.get("q025"),
                    "uniform_q975": unif.get("q975"), "stratified_mean": match.get("mean"),
                    "stratified_q025": match.get("q025"), "stratified_q975": match.get("q975"),
                    "stratified_expected": analytic,
                    "metric_over_stratified_expected": metric / analytic if metric is not None and analytic else None,
                })
    return records, ranks, primary


def evaluate(inputs):
    with SHELL_TABLE.open(encoding="utf-8", newline="") as stream:
        prior = {int(float(r["width_mm"])): r for r in csv.DictReader(stream)}
    rng = np.random.default_rng(RANDOM_SEED)
    priority = np.random.default_rng(RANDOM_SEED).permutation(len(inputs["distance"]))
    records, ranks, highlight = [], [], {}
    for width in WIDTHS:
        band = inputs["distance"] <= width
        observed = (int(band.sum()), int((band & inputs["fp"]).sum()), int((band & inputs["fn"]).sum()))
        check(observed == tuple(int(prior[width][name]) for name in ("shell_voxels", "fp_voxels", "fn_voxels")),
              f"Counts differ from stage 4 for {width} mm")
        print(f"PASS {width} mm band: shell={observed[0]}, FP={observed[1]}, FN={observed[2]}")
        for region, side in (("both", band), ("inner", band & inputs["inner"]), ("outer", band & ~inputs["inner"])):
            indices = np.flatnonzero(side)
            check(indices.size > 0, f"Empty evaluation region: {width} mm, {region}")
            metrics, correlation, selected = score_region(inputs, width, region, indices, priority, rng)
            records.extend(metrics)
            ranks.extend(correlation)
            highlight.update(selected)
    check(len(records) == len(WIDTHS) * len(REGIONS) * len(PERCENTS) *
          (len(REAL_MAPS) + len(CONTROLS) + 1) * len(EVENTS), "Wrong metric row count")
    check(len(highlight) == 2, "Missing main selections for overlay")
    return records, ranks, highlight


LABELS = {
    **{f"cam_stage{i}_{target}": f"Stage {i} | {'tumor' if target == 'tumor' else 'band'}"
       for i in LAYERS for target in ("tumor", "shell")},
    "uncertainty_entropy": "Uncertainty | entropy",
    "uncertainty_margin": "Uncertainty | margin",
    "geometry_both": "Geometry | both sides",
    "geometry_inner_only": "Geometry | inner side",
    "ideal_errors": "Ideal | error mask",
}


def save_figures(inputs, primary, highlight):
    os.environ.setdefault("MPLCONFIGDIR", str(WORK_DIR / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    baseline = primary["random_uniform"]
    names = [name for name in LABELS if name in primary]
    rows = [primary[name] for name in names]
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.axvspan(baseline["uniform_q025"], baseline["uniform_q975"], color="#dce4ec", label="Uniform 95% interval")
    ax.axvline(1, color="#7b8490", linewidth=1, linestyle="--")
    ax.hlines(positions, [row["stratified_q025"] for row in rows], [row["stratified_q975"] for row in rows],
              color="#008a8b", linewidth=3, label="Matched 95% interval")
    ax.scatter([row["metric"] for row in rows], positions, marker="D", s=32, color="#b34220",
               zorder=3, label="Observed")
    ax.set_yticks(positions, [LABELS[name] for name in names])
    ax.invert_yaxis()
    ax.set_xlabel("Error enrichment")
    ax.set_title(f"{CASE} | top 10% in the 2 mm band")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(OUTPUT / "metrics.png", dpi=160)
    plt.close(fig)

    orientation = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(inputs["affine"]),
        nib.orientations.axcodes2ornt(("L", "A", "S")),
    )
    sizes = nib.affines.voxel_sizes(inputs["affine"])[np.argsort(orientation[:, 0])]
    def orient(array):
        return nib.orientations.apply_orientation(array, orientation)

    full_indices = np.flatnonzero(inputs["max_band"])
    band = inputs["distance"] <= 2
    fields = {"ct": orient(inputs["ct"]), "tumor": orient(inputs["tumor"])}
    for key in ("fp", "fn"):
        volume = np.zeros(inputs["shape"], dtype=bool)
        volume.ravel()[full_indices[inputs[key] & band]] = True
        fields[key] = orient(volume)
    for key, selected in highlight.items():
        volume = np.zeros(inputs["shape"], dtype=bool)
        volume.ravel()[full_indices[selected]] = True
        fields[key] = orient(volume)
    occupy = fields["tumor"].sum(axis=(0, 1))
    center = np.average(np.arange(len(occupy)), weights=occupy)
    fp_slices, fn_slices = (fields[kind].any(axis=(0, 1)) for kind in ("fp", "fn"))
    shared = (fields["cam_stage3_tumor"].any(axis=(0, 1)) & fields["cam_stage3_shell"].any(axis=(0, 1))
              & (occupy > 0))
    candidates = np.flatnonzero(shared & fp_slices & fn_slices)
    if not candidates.size:
        candidates = np.flatnonzero(shared & (fp_slices | fn_slices))
    if not candidates.size:
        candidates = np.flatnonzero(occupy)
    z = int(candidates[np.argmin(abs(candidates - center))])
    gray = fields["ct"][:, :, z].T
    lo, hi = np.percentile(gray, [2, 98])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), layout="constrained")
    error_colors = (("fp", "#ed5e4d", "False positive"), ("fn", "#6db3ff", "False negative"))
    for ax, target in zip(axes, ("tumor", "shell")):
        key = f"cam_stage3_{target}"
        ax.imshow(gray, cmap="gray", origin="lower", aspect=sizes[1] / sizes[0], vmin=lo, vmax=hi)
        for kind, color, _ in error_colors:
            plane = fields[kind][:, :, z].T
            if plane.any():
                ax.contourf(plane, levels=[0.5, 1.5], colors=[color], alpha=0.85)
        y, x = np.where(fields[key][:, :, z].T)
        ax.scatter(x, y, s=6, facecolors="none", edgecolors="#fff366", linewidths=0.42)
        ax.contour(fields["tumor"][:, :, z].T, levels=[0.5], colors=["white"], linewidths=0.8)
        ax.set_title(f"Stage 3 | {'tumor target' if target == 'tumor' else 'band target'}")
        for x_pos, y_pos, marker in ((.05, .5, "R"), (.95, .5, "L"), (.5, .95, "A"), (.5, .05, "P")):
            ax.text(x_pos, y_pos, marker, transform=ax.transAxes, ha="center", va="center", color="white",
                    fontsize=8, bbox={"facecolor": "#171717", "edgecolor": "none", "pad": 1.5})
        ax.set_xlim(-0.5, gray.shape[1] - 0.5)
        ax.set_ylim(-0.5, gray.shape[0] - 0.5)
        ax.axis("off")
        mark = fields[key][:, :, z]
        fp = fields["fp"][:, :, z]
        fn = fields["fn"][:, :, z]
        print(f"PASS overlay {target}: slice={z}, selected={np.count_nonzero(mark)}, "
              f"FP={np.count_nonzero(fp)}, FN={np.count_nonzero(fn)}, "
              f"selected_errors={np.count_nonzero(mark & (fp | fn))}")
    legend = [Patch(color=color, label=label) for _, color, label in error_colors]
    legend.extend((
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="none", markeredgecolor="#9f8700",
               label="Selected voxel"),
        Line2D([], [], color="#636363", label="Model contour"),
    ))
    fig.legend(handles=legend, loc="outside lower center", ncols=4, fontsize=8)
    fig.suptitle(f"{CASE} | axial slice {z} | top 10% within the 2 mm band")
    fig.savefig(OUTPUT / "stage3_top10_overlay.png", dpi=160)
    plt.close(fig)


def main():
    started = perf_counter()
    OUTPUT.mkdir(exist_ok=True)
    outputs = [OUTPUT / name for name in ("metrics.csv", "spearman.csv", "metrics.png", "stage3_top10_overlay.png")]
    inputs = (Path(__file__), Path(__file__).with_name("config.py"), PATCHES,
              PATCHES.parent / "checks.json", SHELL_DATA, SHELL_TABLE, CAM_DATA)
    if all(p.is_file() for p in outputs) and min(p.stat().st_mtime_ns for p in outputs) >= max(
        p.stat().st_mtime_ns for p in inputs
    ):
        print("Using completed stage 6 results")
        return
    synthetic_checks()
    data = load_inputs()
    metrics, ranks, highlight = evaluate(data)
    primary = {r["map"]: r for r in metrics if r["width_mm"] == 2 and r["region"] == "both"
               and r["top_percent"] == 10 and r["event"] == "errors"}
    for name, row in primary.items():
        print(f"{name}: metric={row['metric']:.6f}, uniform=[{row['uniform_q025']:.6f},"
              f" {row['uniform_q975']:.6f}], inner={row['selected_inner_fraction']}, "
              f"matched_mean={row['stratified_mean']}, matched=[{row['stratified_q025']}, "
              f"{row['stratified_q975']}]")
    check(primary["ideal_errors"]["metric"] == primary["ideal_errors"]["ceiling_inverse_base_rate"],
          "Observed ideal map does not attain the main theoretical ceiling")
    print(f"PASS main ideal: metric={primary['ideal_errors']['metric']:.6f}")
    save_figures(data, primary, highlight)
    write_rows("spearman.csv", ranks)
    write_rows("metrics.csv", metrics)
    peak = psutil.Process().memory_info().peak_wset / 2**20
    print(f"PASS stage 6: {len(metrics)} metric rows, {len(ranks)} Spearman rows, "
          f"wall={perf_counter() - started:.2f} s, peak={peak:.1f} MiB")


if __name__ == "__main__":
    main()
