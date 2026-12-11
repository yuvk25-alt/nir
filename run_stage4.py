import csv
import json
import os
import subprocess
import sys
from time import perf_counter

import nibabel as nib
import numpy as np
import psutil
from scipy import ndimage as ndi

from config import MARGIN_MM, MODEL_DIR, MSD_DIR, SHELL_MM, WORK_DIR, configure_nnunet

CASE = "lung_010"
STAGE3 = WORK_DIR / "stage3"
OUTPUT = WORK_DIR / "stage4"
WIDTHS = (1, 2, 3, 4)
VOLUME_TOLERANCE = 0.03
SPHERE_TOLERANCE = 0.05
MAX_BYTES = 12_000_000_000
CONNECTIVITY = ndi.generate_binary_structure(3, 3)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def boundary_distance(mask, spacing):
    """Estimate interface distance by correcting opposite-label center distances."""
    inside, nearest_background = ndi.distance_transform_edt(
        mask, sampling=spacing, return_indices=True
    )
    outside, nearest_foreground = ndi.distance_transform_edt(
        ~mask, sampling=spacing, return_indices=True
    )
    # At the nearest opposite-label center, its own EDT measures the local
    # center separation. Half that separation estimates the interface offset.
    correction = np.where(mask, outside[tuple(nearest_background)],
                          inside[tuple(nearest_foreground)]) / 2
    return inside + outside - correction


def validate_sphere(width):
    spacing = np.array([0.8, 0.8, 1.2])
    radius = 30.0
    half_size = np.ceil((radius + width) / spacing).astype(int) + 2
    axes = np.ix_(*(np.arange(-n, n + 1) * step for n, step in zip(half_size, spacing)))
    sphere = sum(axis**2 for axis in axes) <= radius**2
    measured = np.count_nonzero(boundary_distance(sphere, spacing) <= width) * spacing.prod()
    expected = 4 * np.pi / 3 * ((radius + width)**3 - (radius - width)**3)
    relative_error = abs(measured / expected - 1)
    print(f"Sphere: R={radius:g} mm, spacing={spacing.tolist()}, band={width:g} mm, "
          f"measured={measured:.3f} mm3, theory={expected:.3f} mm3, error={relative_error:.4%}")
    check(relative_error <= SPHERE_TOLERANCE, "Sphere volume error exceeds 5%")
    print("PASS: anisotropic sphere volume within 5%")

    for axis, step in enumerate(spacing):
        halfspace = np.indices((9, 9, 9))[axis] >= 4
        expected = np.abs(np.arange(9) - 3.5) * step
        observed = np.moveaxis(boundary_distance(halfspace, spacing), axis, 0)[:, 4, 4]
        check(np.allclose(observed, expected), f"Incorrect distance to planar interface, axis {axis}")
    print("PASS: interface distances agree with an exact planar boundary on all 3 axes")


def foreground_bounds(mask):
    coords = np.nonzero(mask)
    check(coords[0].size > 0, "Empty foreground")
    return tuple(slice(c.min(), c.max() + 1) for c in coords)


def describe_components(mask, doctor, source, offset, start, stop, spacing, affine):
    bounds = foreground_bounds(mask)
    labels, _ = ndi.label(mask[bounds], structure=CONNECTIVITY)
    origin = np.array([s.start for s in bounds])
    doctor_crop = doctor[bounds]
    rows = []
    for label, box in enumerate(ndi.find_objects(labels), 1):
        component = labels[box] == label
        location = np.array(np.nonzero(component)).T
        grid = location + np.array([s.start for s in box]) + origin + offset
        within = ((grid >= start) & (grid < stop)).all(axis=1)
        overlap = int(np.count_nonzero(component & doctor_crop[box]))
        center = grid.mean(axis=0)
        ras = nib.affines.apply_affine(affine, center - start)
        rows.append({
            "case": CASE, "source": source, "component": label,
            "voxels": len(grid), "volume_ml": len(grid) * spacing.prod() / 1000,
            "center_z": center[0], "center_y": center[1], "center_x": center[2],
            "center_r_mm": ras[0], "center_a_mm": ras[1], "center_s_mm": ras[2],
            "entirely_in_patch": bool(within.all()),
            "voxels_in_patch": int(within.sum()), "voxels_outside_patch": int((~within).sum()),
            "overlaps_physician": overlap > 0, "overlap_voxels": overlap,
            "touches_patch_face": bool(np.any(within & ((grid == start) | (grid == stop - 1)).any(axis=1))),
        })
    rows.sort(key=lambda row: (-row["voxels"], row["component"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
        print(f"Component {source} #{rank}: voxels={row['voxels']}, "
              f"ml={row['volume_ml']:.6f}, center=({row['center_z']:.2f}, "
              f"{row['center_y']:.2f}, {row['center_x']:.2f}), "
              f"entirely_in_patch={row['entirely_in_patch']}, outside={row['voxels_outside_patch']}, "
              f"physician_overlap={row['overlap_voxels']}")
    largest = np.zeros_like(mask)
    largest[bounds] = labels == rows[0]["component"]
    return rows, largest


def preprocess_masks(metadata, patch_pilot, patch_doctor, spacing):
    configure_nnunet()
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from run_stage3 import extract_patch

    plans = PlansManager(str(MODEL_DIR / "plans.json"))
    cfg = plans.get_configuration("3d_fullres")
    dataset = json.loads((MODEL_DIR / "dataset.json").read_text(encoding="utf-8-sig"))
    ct = WORK_DIR / "val13" / "images" / f"{CASE}_0000.nii.gz"
    physician = MSD_DIR / "labelsTr" / f"{CASE}.nii.gz"
    pilot = WORK_DIR / "stage2_pilot" / "predictions" / f"{CASE}.nii.gz"
    check(np.array_equal(cfg.spacing, spacing) and list(plans.transpose_forward) == [0, 1, 2],
          "Unexpected working grid spacing or axis order")
    preprocessor = cfg.preprocessor_class(verbose=False)
    start = np.asarray(metadata["patch_start"])
    size = np.asarray(metadata["patch_size"])
    full_masks = []
    for path, saved, name in ((pilot, patch_pilot, "pilot"), (physician, patch_doctor, "physician")):
        print(f"Preprocessing full {name} mask as seg (no network)", flush=True)
        data, mask, props = preprocessor.run_case([str(ct)], str(path), plans, cfg, dataset)
        del data
        check(list(mask.shape[1:]) == metadata["grid_shape"] and
              props["bbox_used_for_cropping"] == metadata["ct_crop_bbox"],
              f"Working grid mismatch for {name}")
        check(set(np.unique(mask)) <= {-1, 0, 1}, f"Unexpected labels for {name}")
        mask = mask[0] == 1
        check(np.array_equal(extract_patch(mask, start, size), saved),
              f"Resampled {name} does not match stage 3 patch")
        print(f"PASS: {name} full grid={mask.shape}; stage 3 patch identical", flush=True)
        full_masks.append(mask)
    return *full_masks, physician


def physician_volume(native_path, full_mask, patch_mask, spacing):
    native = nib.load(native_path)
    values = np.asanyarray(native.dataobj)
    check(set(np.unique(values)) <= {0, 1}, "Unexpected original physician labels")
    native_step = abs(np.linalg.det(native.affine[:3, :3]))
    working_step = spacing.prod()
    volumes = []
    for grid, array, step in (
        ("native", values, native_step), ("working_full", full_mask, working_step),
        ("working_patch", patch_mask, working_step),
    ):
        count = int(np.count_nonzero(array))
        volumes.append({"case": CASE, "grid": grid, "voxels": count, "voxel_mm3": step,
                        "volume_ml": count * step / 1000})
    reference = volumes[0]["volume_ml"]
    check(reference > 0, "Original physician mask has zero volume")
    for row in volumes:
        relative = abs(row["volume_ml"] / reference - 1)
        row["relative_deviation"] = relative
        print(f"Physician {row['grid']}: {row['voxels']} x {row['voxel_mm3']:.9f} mm3 = "
              f"{row['volume_ml']:.6f} mL; delta={relative:.4%}")
        check(relative <= VOLUME_TOLERANCE, f"Physician volume differs by >3% in {row['grid']}")
    check(abs(reference / 12.19 - 1) <= VOLUME_TOLERANCE, "Original physician volume differs from 12.19 mL")
    print("PASS: independent native, full working grid and patch volumes within 3%")
    return volumes


def write_rows(name, rows):
    destination = OUTPUT / name
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)


def evaluate_segmentation():
    metadata = json.loads((STAGE3 / "checks.json").read_text(encoding="utf-8"))
    check(metadata["case"] == CASE, "Unexpected case in stage 3")
    with np.load(STAGE3 / "patches.npz") as archive:
        prediction = archive["prediction"].astype(bool)
        patch_pilot = archive["pilot"].astype(bool)
        doctor = archive["physician"].astype(bool)
        spacing = archive["spacing_mm"]
        affine = archive["affine"]
        ct = archive["ct"]
    start = np.asarray(metadata["patch_start"])
    stop = np.asarray(metadata["patch_stop_exclusive"])
    check(prediction.shape == doctor.shape == patch_pilot.shape == ct.shape
          == tuple(stop - start) == tuple(metadata["patch_size"])
          and np.array_equal(spacing, metadata["spacing_mm"]), "Unexpected stage 3 patch geometry")

    pilot, full_doctor, native_path = preprocess_masks(metadata, patch_pilot, doctor, spacing)
    patch_rows, tumor = describe_components(prediction, doctor, "patch_prediction",
                                            start, start, stop, spacing, affine)
    pilot_rows, _ = describe_components(pilot, full_doctor, "pilot_working_grid",
                                         np.zeros(3, dtype=int), start, stop, spacing, affine)
    total_outside = sum(row["voxels_outside_patch"] for row in pilot_rows)
    check(total_outside == metadata["tumor_outside_voxels"], "Pilot outside count differs from stage 3")
    separate = [row for row in pilot_rows if row["voxels_in_patch"] == 0]
    all_outside_one_component = len(separate) == 1 and separate[0]["voxels"] == total_outside
    print(f"PASS: outside pilot voxels={total_outside}; "
          f"all belong to one separate component={all_outside_one_component}")
    print(f"Selected largest patch component: {patch_rows[0]['voxels']} voxels; "
          f"removed other components={len(patch_rows) - 1}, "
          f"voxels={int(np.count_nonzero(prediction)) - patch_rows[0]['voxels']}")
    write_rows("components.csv", patch_rows + pilot_rows)
    write_rows("physician_volume.csv", physician_volume(native_path, full_doctor, doctor, spacing))
    return tumor, doctor, ct, spacing, affine


def segment_errors(model, doctor, shell):
    fp = shell & model & ~doctor
    fn = shell & ~model & doctor
    check(np.array_equal(fp | fn, shell & (model != doctor)) and not np.any(fp & fn),
          "FP/FN are not a disjoint partition of the disagreements in the band")
    return fp, fn


def evaluate_band(tumor, doctor, distance, width):
    shell = distance <= width
    inner, outer = shell & tumor, shell & ~tumor
    fp, fn = segment_errors(tumor, doctor, shell)
    shell_count = int(np.count_nonzero(shell))
    inner_count = int(np.count_nonzero(inner))
    outer_count = int(np.count_nonzero(outer))
    core = int(np.count_nonzero(tumor & ~shell))
    if core == 0:
        path = WORK_DIR / "exclusions.csv"
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(("case", "stage", "reason"))
            writer.writerow((CASE, 4, f"Empty inner core at {width:g} mm"))
        raise ValueError(f"No tumor core at {width:g} mm; recorded in exclusions.csv")
    check(inner_count > 0 and outer_count > 0 and inner_count + outer_count == shell_count,
          f"Empty or invalid band at {width:g} mm")
    max_distance = float(distance[shell].max())
    check(np.isfinite(max_distance) and max_distance <= width and np.all(distance[shell] >= 0),
          f"Invalid boundary distance in {width:g} mm band")
    fp_count, fn_count = int(np.count_nonzero(fp)), int(np.count_nonzero(fn))
    errors = fp_count + fn_count
    print(f"PASS: {width:g} mm: shell={shell_count}, max_distance={max_distance:.6f} mm, "
          f"core={core}, FP={fp_count}, FN={fn_count}")
    row = {
        "case": CASE, "width_mm": width, "shell_voxels": shell_count, "inner_voxels": inner_count,
        "outer_voxels": outer_count, "core_voxels": core,
        "fraction_of_tumor_in_shell": inner_count / (inner_count + core),
        "fraction_of_shell_inside_tumor": inner_count / shell_count,
        "error_voxels": errors, "error_fraction": errors / shell_count,
        "fp_voxels": fp_count, "fn_voxels": fn_count,
        "fp_fraction_of_shell": fp_count / shell_count, "fn_fraction_of_shell": fn_count / shell_count,
        "fp_fraction_of_errors": fp_count / errors if errors else "",
        "fn_fraction_of_errors": fn_count / errors if errors else "",
        "metric_upper_bound_1_over_error_fraction": shell_count / errors if errors else "",
        "max_band_distance_mm": max_distance,
    }
    return row, {"shell": shell, "inner": inner, "outer": outer, "fp": fp, "fn": fn,
                 "errors": fp | fn}


def save_overlay(ct, doctor, tumor, masks, affine, width):
    os.environ.setdefault("MPLCONFIGDIR", str(WORK_DIR / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    orientation = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(affine),
        nib.orientations.axcodes2ornt(("L", "A", "S")),
    )
    fields = {key: nib.orientations.apply_orientation(value, orientation)
              for key, value in {"ct": ct, "doctor": doctor, "tumor": tumor, **masks}.items()}
    counts = fields["tumor"].sum(axis=(0, 1))
    occupied = np.flatnonzero(counts)
    center = np.average(occupied, weights=counts[occupied])
    both_errors = fields["fp"].any(axis=(0, 1)) & fields["fn"].any(axis=(0, 1))
    candidates = occupied[both_errors[occupied]]
    if not candidates.size:
        candidates = occupied
    z = int(candidates[np.argmin(abs(candidates - center))])
    planes = {key: array[:, :, z].T for key, array in fields.items()}
    spacing = nib.affines.voxel_sizes(affine)[np.argsort(orientation[:, 0])]
    lo, hi = np.percentile(planes["ct"], [2, 98])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), layout="constrained")
    panels = (
        ("Boundary band", (("inner", "#36dfc6", "Inner band"), ("outer", "#947dff", "Outer band"))),
        ("Errors within band", (("fp", "#f25c54", "False positive"), ("fn", "#6db3ff", "False negative"))),
    )
    contours = (("doctor", "#ffda50", "solid", "Physician"), ("tumor", "#ffffff", "dashed", "Model"))
    for ax, (title, fills) in zip(axes, panels):
        ax.imshow(planes["ct"], cmap="gray", origin="lower", vmin=lo, vmax=hi,
                  aspect=spacing[1] / spacing[0])
        legend = []
        for key, color, label in fills:
            plane = planes[key]
            if plane.any():
                ax.contourf(plane, levels=[0.5, 1.5], colors=[color], alpha=0.75)
            legend.append(Patch(facecolor=color, label=label))
        for key, color, style, label in contours:
            if planes[key].any():
                ax.contour(planes[key], levels=[0.5], colors=[color], linestyles=style, linewidths=1.1)
            legend.append(Line2D([0], [0], color=color, linestyle=style, label=label))
        for x, y, marker in ((.05, .5, "R"), (.95, .5, "L"), (.5, .95, "A"), (.5, .05, "P")):
            ax.text(x, y, marker, transform=ax.transAxes, ha="center", va="center",
                    color="white", fontsize=9, bbox={"facecolor": "#171717", "edgecolor": "none", "pad": 2})
        ax.set_title(title)
        ax.legend(handles=legend, loc="upper right", fontsize=7, facecolor="#343434",
                  labelcolor="white", framealpha=0.92)
        ax.axis("off")
    fig.suptitle(f"{CASE} | axial patch slice {z} | {width:g} mm")
    temporary = OUTPUT / "overlay.tmp"
    fig.savefig(temporary, format="png", dpi=150)
    plt.close(fig)
    temporary.replace(OUTPUT / "overlay.png")
    print(f"PASS: axial preview saved; slice={z}, anterior up, "
          f"visible FP={np.count_nonzero(planes['fp'])}, FN={np.count_nonzero(planes['fn'])}")


def run_case():
    OUTPUT.mkdir(exist_ok=True)
    tumor, doctor, ct, spacing, affine = evaluate_segmentation()
    validate_sphere(SHELL_MM)
    control_band = boundary_distance(doctor, spacing) <= SHELL_MM
    fp, fn = segment_errors(doctor, doctor, control_band)
    check(control_band.any() and not fp.any() and not fn.any(), "Identical-mask control failed")
    print(f"PASS: physician vs physician, band={np.count_nonzero(control_band)}, FP=0, FN=0")
    del fp, fn, control_band
    bounds = foreground_bounds(tumor)
    clearance = min(min(b.start, size - b.stop) * step for b, size, step in zip(bounds, tumor.shape, spacing))
    print(f"Largest component: minimum clearance to patch face={clearance:.4f} mm; "
          f"covers {SHELL_MM:g} mm plus {MARGIN_MM:g} mm={clearance >= SHELL_MM + MARGIN_MM}")
    distance = boundary_distance(tumor, spacing)
    rows = []
    primary = None
    for width in sorted({*WIDTHS, SHELL_MM}):
        row, masks = evaluate_band(tumor, doctor, distance, width)
        rows.append(row)
        if width == SHELL_MM:
            primary = masks
    write_rows("shell_widths.csv", rows)
    with (OUTPUT / "shell.tmp").open("wb") as stream:
        np.savez_compressed(stream, **primary, tumor=tumor, distance_mm=distance,
                            spacing_mm=spacing, affine=affine, shell_mm=SHELL_MM)
    (OUTPUT / "shell.tmp").replace(OUTPUT / "shell.npz")
    save_overlay(ct, doctor, tumor, primary, affine, SHELL_MM)
    (OUTPUT / "completed.json").write_text(json.dumps({"shell_mm": SHELL_MM}), encoding="utf-8")


def main():
    stamp = OUTPUT / "completed.json"
    if stamp.is_file() and all((OUTPUT / file).is_file() for file in (
        "components.csv", "physician_volume.csv", "shell_widths.csv", "shell.npz", "overlay.png"
    )) and json.loads(stamp.read_text(encoding="utf-8"))["shell_mm"] == SHELL_MM:
        print(f"Using completed stage 4 results: {OUTPUT}")
        return
    started = perf_counter()
    peak = 0
    reason = ""
    with subprocess.Popen([sys.executable, "-u", __file__, "--worker"]) as worker:
        process = psutil.Process(worker.pid)
        while worker.poll() is None:
            try:
                family = [process, *process.children(recursive=True)]
            except psutil.NoSuchProcess:
                break
            rss = 0
            for member in family:
                try:
                    rss += member.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak = max(peak, rss)
            if peak > MAX_BYTES:
                reason = "12 GB memory limit"
                for member in family:
                    try:
                        member.kill()
                    except psutil.NoSuchProcess:
                        pass
                break
            try:
                worker.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                pass
        worker.wait()
    print(f"wall={perf_counter() - started:.2f} s, peak process tree={peak / 2**30:.3f} GiB, "
          f"exit={worker.returncode}, stop_reason={reason or 'None'}")
    raise SystemExit(1 if reason else worker.returncode)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        run_case()
    else:
        main()
