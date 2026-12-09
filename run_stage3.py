import json
import os
import random
import subprocess
import sys
from time import perf_counter

import psutil

from config import MODEL_DIR, MSD_DIR, RANDOM_SEED, WORK_DIR, configure_nnunet

CASE = "lung_010"
OUTPUT = WORK_DIR / "stage3"
REPORT = OUTPUT / "checks.json"
PATCHES = OUTPUT / "patches.npz"
PREVIEW = OUTPUT / "lung_010_overlay.png"
CHECKPOINT = "checkpoint_best.pth"
MIN_DICE = 0.9
SHELL_ALLOWANCE_MM = 2.0
MIN_MARGIN_MM = 10.0
MAX_SECONDS = 3600
MAX_BYTES = 12_000_000_000


def check(condition, message):
    if not condition:
        raise ValueError(message)


def save_overlay(volume, doctor, prediction, affine, hu_stats):
    os.environ.setdefault("MPLCONFIGDIR", str(WORK_DIR / ".mplconfig"))
    import matplotlib
    import nibabel as nib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    orientation = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(affine),
        nib.orientations.axcodes2ornt(("L", "A", "S")),
    )
    ct, doctor, prediction = (
        nib.orientations.apply_orientation(array, orientation)
        for array in (volume, doctor, prediction)
    )
    sizes = nib.affines.voxel_sizes(affine)[np.argsort(orientation[:, 0])]
    # Select a slice near the center of the model foreground for this preview.
    counts = prediction.sum(axis=(0, 1))
    if not counts.any():
        counts = doctor.sum(axis=(0, 1))
    occupied = np.flatnonzero(counts)
    check(occupied.size > 0, "No foreground in either mask on the patch preview")
    center = np.average(occupied, weights=counts[occupied])
    z = int(occupied[np.argmin(abs(occupied - center))])
    mean, std = float(hu_stats["mean"]), float(hu_stats["std"])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(ct[:, :, z].T, cmap="gray", origin="lower", aspect=sizes[1] / sizes[0],
              vmin=(-1000 - mean) / std, vmax=(400 - mean) / std)
    legend = []
    for array, label, color, line in (
        (doctor, "Physician", "#ffd84d", "solid"),
        (prediction, "Patch prediction", "#35e6ff", "dashed"),
    ):
        plane = array[:, :, z].T
        if plane.any():
            ax.contour(plane, levels=[0.5], colors=[color], linestyles=[line], linewidths=1.5)
        else:
            label += " (absent on slice)"
        legend.append(Line2D([0], [0], color=color, linestyle=line, label=label))
    for x, marker in ((0.025, "R"), (0.975, "L")):
        ax.text(x, 0.5, marker, transform=ax.transAxes, ha="center", color="white")
    ax.text(0.5, 0.975, "A", transform=ax.transAxes, ha="center", va="top", color="white")
    ax.text(0.5, 0.025, "P", transform=ax.transAxes, ha="center", va="bottom", color="white")
    ax.set_title(f"{CASE} | axial slice {z} of the patch")
    ax.legend(handles=legend, loc="upper right", fontsize=8)
    ax.axis("off")
    temporary = PREVIEW.with_suffix(".tmp")
    fig.savefig(temporary, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    temporary.replace(PREVIEW)
    check(plt.imread(PREVIEW).size > 0, "Empty preview")
    print(f"PASS: readable axial PNG; LAS display with anterior up, axial patch slice={z}")


def extract_patch(array, start, size):
    import numpy as np

    stop = start + size
    lower = np.maximum(0, start)
    upper = np.minimum(array.shape, stop)
    source = tuple(slice(a, b) for a, b in zip(lower, upper))
    destination = tuple(slice(a - s, b - s) for a, b, s in zip(lower, upper, start))
    patch = np.zeros(tuple(size), dtype=array.dtype)
    patch[destination] = array[source]
    return patch


def measure_coverage(pilot, start, stop, spacing):
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    coords = np.argwhere(pilot)
    tumor_lower, tumor_upper = coords.min(axis=0), coords.max(axis=0) + 1
    radius = SHELL_ALLOWANCE_MM + MIN_MARGIN_MM
    padding = np.ceil(radius / spacing).astype(int)
    lower, upper = tumor_lower - padding, tumor_upper + padding
    background = np.ones(upper - lower, dtype=bool)
    background[tuple((coords - lower).T)] = False
    clearance_region = distance_transform_edt(background, sampling=spacing) <= radius
    overlap_lower = np.clip(start - lower, 0, upper - lower)
    overlap_upper = np.clip(stop - lower, 0, upper - lower)
    overlap = tuple(slice(a, b) for a, b in zip(overlap_lower, overlap_upper))
    rounded_box_voxels = int(np.maximum(0, overlap_upper - overlap_lower).prod())
    inside = ((coords >= start) & (coords < stop)).all(axis=1)
    tumor_out = int(np.count_nonzero(~inside))
    region_count = int(np.count_nonzero(clearance_region))
    region_out = region_count - int(np.count_nonzero(clearance_region[overlap]))
    print(f"{'PASS' if region_out == 0 else 'CHECK'}: {radius:g} mm clearance; "
          f"pilot tumor outside={tumor_out}/{len(coords)} ({tumor_out / len(coords):.6%}), "
          f"clearance region outside={region_out}/{region_count} ({region_out / region_count:.6%})")
    print(f"Pilot tumor bounding box (stop exclusive): {tumor_lower.tolist()} .. {tumor_upper.tolist()}")
    return {
        "tumor_outside_fraction": tumor_out / len(coords),
        "tumor_outside_voxels": tumor_out,
        "expanded_box_outside_fraction": 1 - rounded_box_voxels / int((upper - lower).prod()),
        "clearance_region_voxels": region_count,
        "clearance_outside_voxels": region_out,
        "clearance_outside_fraction": region_out / region_count,
        "pilot_tumor_bbox": [tumor_lower.tolist(), tumor_upper.tolist()],
    }


def run_case():
    configure_nnunet()
    os.environ["nnUNet_compile"] = "false"
    import nibabel as nib
    import numpy as np
    import torch
    from nnunetv2.configuration import default_num_processes
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from prepare_val13 import selection

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(min(torch.get_num_threads(), default_num_processes))
    check(CASE in selection(), f"{CASE} is not in validation fold 0")

    model = nnUNetPredictor(device=torch.device("cpu"), perform_everything_on_device=False,
                           use_mirroring=False)
    model.initialize_from_trained_model_folder(
        str(MODEL_DIR), use_folds=(0,), checkpoint_name=CHECKPOINT
    )
    network = model.network.eval()
    model.list_of_parameters.clear()  # The first fold's weights are already in the network.
    plans = model.plans_manager
    configuration = model.configuration_manager
    raw_plans = json.loads((MODEL_DIR / "plans.json").read_text(encoding="utf-8-sig"))
    planned = raw_plans["configurations"]["3d_fullres"]
    facts = {
        "network_class": f"{type(network).__module__}.{type(network).__qualname__}",
        "patch_size": list(planned["patch_size"]),
        "spacing_mm": list(planned["spacing"]),
        "transpose_forward": list(raw_plans["transpose_forward"]),
    }
    for key, value in facts.items():
        print(f"{key}={value}")
    check(facts["network_class"] == planned["architecture"]["network_class_name"]
          and facts["patch_size"] == list(configuration.patch_size)
          and facts["spacing_mm"] == list(configuration.spacing)
          and facts["transpose_forward"] == list(plans.transpose_forward),
          "Checkpoint configuration differs from plans.json 3d_fullres")
    with (OUTPUT / "network.txt").open("w", encoding="utf-8") as file:
        print(network, file=file)
    print(f"PASS: loaded architecture matches plans.json; CPU threads={torch.get_num_threads()}")

    ct_path = WORK_DIR / "val13" / "images" / f"{CASE}_0000.nii.gz"
    doctor_path = MSD_DIR / "labelsTr" / f"{CASE}.nii.gz"
    pilot_path = WORK_DIR / "stage2_pilot" / "predictions" / f"{CASE}.nii.gz"
    ct = nib.load(ct_path)
    for path in (doctor_path, pilot_path):
        mask = nib.load(path)
        check(ct.shape == mask.shape and np.array_equal(ct.affine, mask.affine),
              f"Original geometry mismatch: {path.name}")
    check(plans.image_reader_writer_class.__name__ == "SimpleITKIO",
          "Patch orientation expects the verified SimpleITKIO (z, y, x) reader")
    preprocessor = configuration.preprocessor_class(verbose=True)

    # Inference preprocessing determines the CT values. Both masks go through the same
    # preprocessor as seg, with matching crop and resampling verified against that CT.
    print("Preprocessing CT in inference mode")
    ct_grid, support, props = preprocessor.run_case(
        [str(ct_path)], None, plans, configuration, model.dataset_json
    )
    del support
    bbox = props["bbox_used_for_cropping"]
    grid_shape = ct_grid.shape[1:]
    masks = {}
    minus_one = {}
    for name, path in (("pilot", pilot_path), ("physician", doctor_path)):
        print(f"Preprocessing {name} mask as seg")
        repeated_ct, mask_grid, mask_props = preprocessor.run_case(
            [str(ct_path)], str(path), plans, configuration, model.dataset_json
        )
        check(mask_props["bbox_used_for_cropping"] == bbox
              and mask_grid.shape == (1, *grid_shape)
              and np.array_equal(repeated_ct, ct_grid),
              f"Preprocessed image or geometry differs for {name} mask")
        del repeated_ct
        labels = np.unique(mask_grid).tolist()
        check(set(labels) <= {-1, 0, 1} and 1 in labels, f"Unexpected {name} labels: {labels}")
        minus_one[name] = int(np.count_nonzero(mask_grid == -1))
        masks[name] = (mask_grid[0] == 1).astype(np.uint8)
        del mask_grid
        print(f"PASS: {name} grid={grid_shape}, labels={labels}, -1 mapped to background={minus_one[name]}")

    size = np.asarray(configuration.patch_size)
    spacing = np.asarray(configuration.spacing)
    coords = np.argwhere(masks["pilot"])
    center = coords.mean(axis=0)
    start = np.rint(center - (size - 1) / 2).astype(int)
    stop = start + size
    coverage = measure_coverage(masks["pilot"], start, stop, spacing)
    print(f"patch_start={start.tolist()}, patch_stop_exclusive={stop.tolist()}, "
          f"padding_before={np.maximum(0, -start).tolist()}, "
          f"padding_after={np.maximum(0, stop - grid_shape).tolist()}")
    patch = extract_patch(ct_grid[0], start, size)
    del ct_grid
    pilot = extract_patch(masks["pilot"], start, size)
    doctor = extract_patch(masks["physician"], start, size)
    del masks
    check(patch.shape == tuple(size) == pilot.shape == doctor.shape, "Patch size mismatch")
    print(f"PASS: CT, pilot and physician patches have planned shape {patch.shape}")

    forward_start = perf_counter()
    with torch.inference_mode():
        logits = network(torch.from_numpy(patch)[None, None])
        check(tuple(logits.shape) == (1, 2, *size), f"Unexpected network output: {logits.shape}")
        check(torch.isfinite(logits).all().item(), "Nonfinite logits")
        prediction = logits.argmax(dim=1)[0].numpy().astype(np.uint8)
        probability = logits.softmax(dim=1)[0, 1].numpy().copy()
    forward_seconds = perf_counter() - forward_start
    labels = np.unique(prediction).tolist()
    check(set(labels) <= {0, 1}, f"Unexpected prediction labels: {labels}")
    check(np.isfinite(probability).all() and probability.min() >= 0 and probability.max() <= 1,
          "Invalid softmax probabilities")
    print(f"PASS: one CPU forward in {forward_seconds:.2f} s, logits_shape={list(logits.shape)}, "
          f"finite logits and probabilities, argmax labels={labels}")
    del logits

    # SimpleITKIO supplies z,y,x. The preprocessor then permutes those axes.
    # Resize maps voxel centers with (index + 0.5) * scale - 0.5.
    scale = np.asarray(props["shape_after_cropping_and_before_resampling"]) / grid_shape
    original_axes = np.array([2, 1, 0])[plans.transpose_forward]
    index_transform = np.eye(4)
    index_transform[:3, :3] = np.eye(3)[:, original_axes] * scale
    index_transform[original_axes, 3] = np.asarray(bbox)[:, 0] + (start + 0.5) * scale - 0.5
    affine = ct.affine @ index_transform
    save_overlay(patch, doctor, prediction, affine, plans.foreground_intensity_properties_per_channel["0"])

    pred_count = int(np.count_nonzero(prediction))
    pilot_count = int(np.count_nonzero(pilot))
    check(pilot_count > 0, "No pilot tumor inside patch")
    intersection = int(np.count_nonzero(prediction & pilot))
    dice = 2 * intersection / (pred_count + pilot_count)
    print(f"Dice patch vs pilot={dice:.8f}, min={MIN_DICE}, "
          f"prediction={pred_count}, pilot={pilot_count}, intersection={intersection}")
    with PATCHES.with_suffix(".tmp").open("wb") as file:
        np.savez(file, ct=patch, physician=doctor, pilot=pilot, prediction=prediction,
                 tumor_probability=probability, spacing_mm=spacing, affine=affine)
    PATCHES.with_suffix(".tmp").replace(PATCHES)
    report = {
        **facts, "case": CASE, "grid_shape": list(grid_shape), "ct_crop_bbox": bbox,
        "patch_start": start.tolist(), "patch_stop_exclusive": stop.tolist(),
        "tumor_center": center.tolist(), "minus_one_mapped_to_background": minus_one,
        **coverage,
        "shell_allowance_mm": SHELL_ALLOWANCE_MM, "margin_mm": MIN_MARGIN_MM,
        "forward_seconds": forward_seconds, "dice_patch_vs_pilot": dice,
        "prediction_voxels": pred_count, "pilot_voxels": pilot_count, "intersection_voxels": intersection,
    }
    REPORT.with_suffix(".tmp").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    REPORT.with_suffix(".tmp").replace(REPORT)
    check(dice >= MIN_DICE, f"STOP: patch Dice {dice:.8f} below {MIN_DICE}")
    print(f"PASS: patch Dice >= {MIN_DICE}")


def main():
    if all(path.is_file() for path in (REPORT, PATCHES, PREVIEW)):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        print("Saved stage 3 result:")
        print(json.dumps(report, indent=2))
        check(report["dice_patch_vs_pilot"] >= MIN_DICE, "STOP: saved patch Dice below 0.9")
        return
    OUTPUT.mkdir(exist_ok=True)
    started = perf_counter()
    worker = subprocess.Popen([sys.executable, "-u", __file__, "--worker"])
    process = psutil.Process(worker.pid)
    peak_bytes = 0
    reason = None
    try:
        while worker.poll() is None:
            try:
                children = process.children(recursive=True)
            except psutil.NoSuchProcess:
                break
            current = 0
            for member in [process, *children]:
                try:
                    current += member.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak_bytes = max(peak_bytes, current)
            remaining = MAX_SECONDS - (perf_counter() - started)
            if peak_bytes > MAX_BYTES or remaining <= 0:
                reason = "12 GB memory limit" if peak_bytes > MAX_BYTES else "one-hour time limit"
                for member in [process, *children]:
                    try:
                        member.kill()
                    except psutil.NoSuchProcess:
                        pass
                break
            try:
                worker.wait(timeout=min(0.25, remaining))
            except subprocess.TimeoutExpired:
                pass
    finally:
        if worker.poll() is None:
            worker.kill()
        worker.wait()
    line = (f"wall={perf_counter() - started:.2f} s, peak process tree={peak_bytes / 2**30:.3f} GiB "
            f"({peak_bytes} bytes), exit={worker.returncode}, stop_reason={reason}")
    print(line)
    (OUTPUT / "resources.txt").write_text(line + "\n", encoding="utf-8")
    raise SystemExit(1 if reason else worker.returncode)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        run_case()
    else:
        main()
