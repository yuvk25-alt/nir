import csv
import json
import math
import os
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
import psutil

from config import MODEL_DIR, RANDOM_SEED, WORK_DIR, configure_nnunet
from run_stage3 import CASE, CHECKPOINT, check

STAGE3 = WORK_DIR / "stage3"
STAGE4 = WORK_DIR / "stage4"
OUTPUT = WORK_DIR / "stage5"
MAPS = OUTPUT / "maps.npz"
LAYERS = (4, 3, 2, 1)
TARGETS = ("tumor", "shell")
MAX_BYTES = 12_000_000_000
CONTROL_TOLERANCE = 1e-5


def load_inputs():
    metadata = json.loads((STAGE3 / "checks.json").read_text(encoding="utf-8"))
    check(metadata["case"] == CASE, "Input is not lung_010")
    with np.load(STAGE3 / "patches.npz") as archive:
        patch = {key: archive[key] for key in ("ct", "prediction", "tumor_probability", "spacing_mm", "affine")}
    with np.load(STAGE4 / "shell.npz") as archive:
        check(float(archive["shell_mm"]) == 2, "Stage 4 shell is not 2 mm")
        for key in ("spacing_mm", "affine"):
            check(np.array_equal(archive[key], patch[key]), f"Geometry mismatch: {key}")
        for key in TARGETS:
            array = archive[key]
            check(array.shape == patch["ct"].shape and array.any() and np.all((array == 0) | (array == 1)),
                  f"Invalid or empty target: {key}")
            patch[key] = array.astype(bool)
    check(patch["ct"].shape == tuple(metadata["patch_size"]) == patch["prediction"].shape,
          "Stage 3 patch shape mismatch")
    check(patch["ct"].dtype == np.float32 and np.isfinite(patch["ct"]).all(), "Invalid stage 3 CT")
    check(np.array_equal(patch["spacing_mm"], metadata["spacing_mm"]), "Unexpected patch spacing")
    check(np.all(patch["prediction"][patch["tumor"]] == 1), "Tumor target is outside the stage 3 prediction")
    patch["patch_start"] = np.asarray(metadata["patch_start"])
    patch["patch_stop_exclusive"] = np.asarray(metadata["patch_stop_exclusive"])
    patch["transpose_forward"] = np.asarray(metadata["transpose_forward"])
    print(f"PASS geometry: patch={patch['ct'].shape}, "
          f"tumor={patch['tumor'].sum()}, shell_2mm={patch['shell'].sum()}", flush=True)
    return patch


def load_network(patch, print_modules):
    configure_nnunet()
    os.environ["nnUNet_compile"] = "false"
    import torch
    from nnunetv2.configuration import default_num_processes
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(min(torch.get_num_threads(), default_num_processes))
    torch.use_deterministic_algorithms(True)
    predictor = nnUNetPredictor(device=torch.device("cpu"), perform_everything_on_device=False,
                               use_mirroring=False)
    predictor.initialize_from_trained_model_folder(
        str(MODEL_DIR), use_folds=(0,), checkpoint_name=CHECKPOINT
    )
    network = predictor.network.eval()
    predictor.list_of_parameters.clear()
    cfg = predictor.configuration_manager
    check(tuple(cfg.patch_size) == patch["ct"].shape and np.array_equal(cfg.spacing, patch["spacing_mm"]),
          "The loaded model and patch geometry differ")
    modules = dict(network.named_modules())
    if print_modules:
        lines = [f"{name or '(root)'}\t{type(module).__name__}" for name, module in modules.items()]
        (OUTPUT / "named_modules.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"named_modules(): {len(lines)} entries saved; required entries:")
    check(len(network.decoder.stages) == len(network.decoder.seg_layers) == 5
          and not network.decoder.deep_supervision, "Unexpected decoder or deep supervision active")
    for index in range(5):
        stage_name, head_name = f"decoder.stages.{index}", f"decoder.seg_layers.{index}"
        check(modules[stage_name] is network.decoder.stages[index]
              and modules[head_name] is network.decoder.seg_layers[index], "Named module identity mismatch")
        head = modules[head_name]
        check(isinstance(head, torch.nn.Conv3d) and head.kernel_size == (1, 1, 1)
              and head.out_channels == 2, f"Unexpected segmentation head: {head_name}")
        if print_modules:
            print(f"{stage_name}: {type(modules[stage_name]).__name__}; "
                  f"{head_name}: Conv3d {head.in_channels}->{head.out_channels}, kernel={head.kernel_size}")
    network.requires_grad_(False)
    check(not any(p.requires_grad for p in network.parameters()), "A model parameter still requires gradient")
    print(f"PASS CPU/eval/frozen parameters: {type(network).__name__}, "
          f"threads={torch.get_num_threads()}, seed={RANDOM_SEED}", flush=True)
    return network, modules


def top_fraction_in_shell(cam, shell):
    values = cam.ravel()
    k = round(0.10 * values.size)
    cutoff = np.partition(values, values.size - k)[values.size - k]
    above = values > cutoff
    ties = np.flatnonzero(values == cutoff)
    n_ties = k - int(np.count_nonzero(above))
    rng = np.random.default_rng(RANDOM_SEED)
    selected_ties = rng.choice(ties, size=n_ties, replace=False)
    region = shell.ravel()
    inside = int(np.count_nonzero(above & region) + np.count_nonzero(region[selected_ties]))
    return k, inside, inside / k, float(cutoff), n_ties


def run_layer(network, module, index, image, patch):
    import torch
    import torch.nn.functional as F

    captured = []

    def capture(_module, _inputs, output):
        check(not output.requires_grad, "Autograd graph was created before the chosen layer")
        leaf = output.detach().requires_grad_(True)
        captured.append(leaf)
        return leaf

    start = perf_counter()
    hook = module.register_forward_hook(capture)
    try:
        logits = network(image)
    finally:
        hook.remove()

    shape = patch["ct"].shape
    check(len(captured) == 1 and captured[0].is_leaf, "Hook did not return exactly one leaf activation")
    activation = captured[0]
    check(activation.ndim == 5 and activation.shape[0] == 1 and
          activation.shape[1] == network.decoder.seg_layers[index].in_channels and
          torch.isfinite(activation).all().item(), "Invalid captured activation")
    check(tuple(logits.shape) == (1, 2, *shape) and torch.isfinite(logits).all().item(),
          "Invalid logits or output shape")
    tumor_logits = logits[0, 1]
    logits_np = tumor_logits.detach().numpy()
    maps = {}
    rows = []
    with torch.no_grad():
        probability = logits.softmax(dim=1)[0, 1].numpy().copy()
        prediction = logits.argmax(dim=1)[0].numpy()
    check(np.array_equal(prediction, patch["prediction"]), "Argmax differs from stage 3")
    check(np.allclose(probability, patch["tumor_probability"], rtol=1e-5, atol=1e-6),
          "Softmax differs from stage 3")
    native_shape = tuple(activation.shape[2:])
    step = patch["spacing_mm"] * np.asarray(shape) / native_shape
    for position, target in enumerate(TARGETS):
        region = patch[target]
        scalar = tumor_logits[torch.from_numpy(region)].sum(dtype=torch.float64)
        scalar_actual = float(scalar.detach())
        manual = math.fsum(logits_np[region])
        check(math.isclose(scalar_actual, manual, rel_tol=1e-12, abs_tol=1e-9),
              f"Objective does not match the independent logit sum for {target}")
        grad, = torch.autograd.grad(scalar, activation, retain_graph=position + 1 < len(TARGETS))
        finite = torch.isfinite(grad).all().item()
        nonzero = int(torch.count_nonzero(grad))
        check(finite and nonzero > 0 and grad.shape == activation.shape, f"Invalid gradient for {target}")
        weights = grad.mean(dim=(0, 2, 3, 4))
        gradient_max = float(grad.abs().max())
        del grad
        if index == 4:
            expected = network.decoder.seg_layers[index].weight[1, :, 0, 0, 0] * (
                np.count_nonzero(region) / math.prod(native_shape)
            )
            check(torch.allclose(weights, expected, rtol=CONTROL_TOLERANCE, atol=1e-9),
                  "Control gradient mean disagrees with the 1x1x1 head formula")
        with torch.no_grad():
            native_cam = torch.einsum("c,czyx->zyx", weights, activation.detach()[0]).clamp_min_(0)
            if native_shape != shape:
                native_cam = F.interpolate(
                    native_cam[None, None], size=shape, mode="trilinear", align_corners=False
                )[0, 0]
            cam = native_cam.numpy()
        check(cam.shape == shape and np.isfinite(cam).all() and cam.max() > 0,
              f"Empty or invalid CAM for {target}")
        maps[target] = cam
        k, overlap, fraction, cutoff, n_ties = top_fraction_in_shell(cam, patch["shell"])
        rows.append({
            "layer": f"decoder.stages.{index}", "target": target,
            "target_voxels": int(np.count_nonzero(region)), "objective": scalar_actual, "manual_sum": manual,
            "gradient_nonzero": nonzero, "gradient_max_abs": gradient_max, "gradient_finite": finite,
            "map_shape": "x".join(map(str, cam.shape)), "zero_fraction": float(np.mean(cam == 0)),
            "top10_voxels": k, "top10_in_shell_voxels": overlap, "top10_fraction_in_shell": fraction,
            "top10_cutoff": cutoff, "top10_ties_selected": n_ties,
        })
        print(f"PASS layer={index} target={target}: grad finite, nonzero={nonzero}, "
              f"shape={cam.shape}, objective={scalar_actual:.10f}, manual={manual:.10f}, "
              f"top10_in_shell={fraction:.4%}", flush=True)

    a, b = (maps[target] for target in TARGETS)
    correlation = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    normalized_difference = float(np.max(np.abs(a / a.max() - b / b.max())))
    check(np.isfinite(correlation), f"Undefined CAM correlation at layer {index}")
    scale_error = ""
    if index == 4:
        expected_scale = np.count_nonzero(patch["shell"]) / np.count_nonzero(patch["tumor"])
        scale_error = float(np.max(np.abs(b - expected_scale * a)) / b.max())
        check(correlation >= 1 - CONTROL_TOLERANCE and scale_error <= CONTROL_TOLERANCE,
              "Control CAMs are not proportional to the target voxel counts")
        print(f"PASS control: r={correlation:.10f}, scale={expected_scale:.10f}, "
              f"relative_residual={scale_error:.3g}", flush=True)
    else:
        check(normalized_difference > CONTROL_TOLERANCE, "Main layer CAMs coincide after scaling")
        print(f"PASS distinct CAMs: layer={index}, r={correlation:.10f}, "
              f"peak_normalized_max_difference={normalized_difference:.6f}", flush=True)
    summary = {
        "layer": f"decoder.stages.{index}", "role": "linear_control" if index == 4 else "main",
        "channels": activation.shape[1], "native_shape": "x".join(map(str, native_shape)),
        "step_z_mm": step[0], "step_y_mm": step[1], "step_x_mm": step[2],
        "pearson_r": correlation, "peak_normalized_max_difference": normalized_difference,
        "control_scale_relative_error": scale_error, "seconds": perf_counter() - start,
    }
    return maps, probability, summary, rows


def write_rows(filename, rows):
    final = OUTPUT / filename
    temporary = final.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(final)


def calculate(repeat=False):
    patch = load_inputs()
    network, modules = load_network(patch, print_modules=not repeat)
    import torch
    from scipy.special import xlogy

    image = torch.from_numpy(patch["ct"])[None, None]
    reference = np.load(MAPS) if repeat else None
    arrays = {key: patch[key] for key in (
        "prediction", "tumor", "shell", "spacing_mm", "affine",
        "patch_start", "patch_stop_exclusive", "transpose_forward",
    )}
    layers, targets, checks = [], [], []
    try:
        for index in LAYERS:
            maps, probability, summary, rows = run_layer(
                network, modules[f"decoder.stages.{index}"], index, image, patch
            )
            if index == LAYERS[0]:
                arrays["tumor_probability"] = probability
            check(np.array_equal(probability, arrays["tumor_probability"]),
                  "Hook changed the forward probabilities")
            for target, cam in maps.items():
                key = f"cam_stage{index}_{target}"
                if repeat:
                    saved = reference[key]
                    check(np.array_equal(saved, cam), f"Independent repeat differs for {key}")
                    checks.append({"layer": summary["layer"], "target": target,
                                   "exact_array_equal": True, "max_abs_difference": 0.0})
                    print(f"PASS independent repeat {key}: exact_array_equal=True, max_abs_difference=0", flush=True)
                else:
                    arrays[key] = cam
            layers.append(summary)
            targets.extend(rows)
        probability = arrays["tumor_probability"]
        uncertainty = {
            "uncertainty_entropy": -(xlogy(probability, probability) + xlogy(1 - probability, 1 - probability)),
            "uncertainty_margin": 1 - np.abs(2 * probability - 1),
        }
        for key, array in uncertainty.items():
            check(array.shape == probability.shape and np.isfinite(array).all(), f"Invalid uncertainty array {key}")
            arrays[key] = array
        print(f"PASS softmax unchanged: max_abs_difference_from_stage3="
              f"{np.max(np.abs(probability - patch['tumor_probability'])):.8g}, argmax_equal=True", flush=True)
        if repeat:
            for key, array in arrays.items():
                check(np.array_equal(reference[key], array), f"Independent repeat differs for {key}")
            write_rows("repeat_checks.csv", checks)
            print("PASS independent repeat: probabilities, uncertainties, masks and geometry identical", flush=True)
        else:
            with MAPS.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(stream, **arrays, shell_mm=2.0)
            MAPS.with_suffix(".tmp").replace(MAPS)
            write_rows("layers.csv", layers)
            write_rows("targets.csv", targets)
    finally:
        if reference is not None:
            reference.close()


def save_figures():
    os.environ.setdefault("MPLCONFIGDIR", str(WORK_DIR / ".mplconfig"))
    import matplotlib
    import nibabel as nib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    with np.load(STAGE3 / "patches.npz") as archive:
        ct = archive["ct"]
    with np.load(MAPS) as maps:
        affine = maps["affine"]
        orientation = nib.orientations.ornt_transform(
            nib.orientations.io_orientation(affine),
            nib.orientations.axcodes2ornt(("L", "A", "S")),
        )
        tumor = nib.orientations.apply_orientation(maps["tumor"], orientation)
        ct = nib.orientations.apply_orientation(ct, orientation)
        counts = tumor.sum(axis=(0, 1))
        occupied = np.flatnonzero(counts)
        center = np.average(occupied, weights=counts[occupied])
        z = int(occupied[np.argmin(abs(occupied - center))])
        gray = ct[:, :, z].T
        lo, hi = np.percentile(gray, [2, 98])
        spacing = nib.affines.voxel_sizes(affine)[np.argsort(orientation[:, 0])]
        for group, filename in (((4,), "control.png"), ((3, 2, 1), "main_layers.png")):
            fig, axes = plt.subplots(len(group), 2, squeeze=False, figsize=(7.1, 3.15 * len(group)),
                                     layout="constrained")
            for row, index in enumerate(group):
                for col, target in enumerate(TARGETS):
                    ax = axes[row, col]
                    cam = maps[f"cam_stage{index}_{target}"]
                    plane = nib.orientations.apply_orientation(cam, orientation)[:, :, z].T / cam.max()
                    ax.imshow(gray, cmap="gray", origin="lower", aspect=spacing[1] / spacing[0], vmin=lo, vmax=hi)
                    ax.imshow(plane, cmap="magma", origin="lower", vmin=0, vmax=1,
                              alpha=0.82 * np.sqrt(plane), interpolation="nearest")
                    ax.contour(tumor[:, :, z].T, levels=[0.5], colors=["#54e6ef"], linewidths=0.85)
                    ax.set_title(f"Decoder stage {index} | {'Tumor' if target == 'tumor' else '2 mm band'}", fontsize=9)
                    for x, y, marker in ((.05, .5, "R"), (.95, .5, "L"), (.5, .95, "A"), (.5, .05, "P")):
                        ax.text(x, y, marker, transform=ax.transAxes, ha="center", va="center",
                                color="white", fontsize=7,
                                bbox={"facecolor": "#171717", "edgecolor": "none", "pad": 1.4})
                    ax.axis("off")
            fig.suptitle(f"{CASE} | axial slice {z} | Seg-Grad-CAM")
            fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="magma"), ax=axes,
                         label="CAM / maximum of the same volume", shrink=0.75)
            destination = OUTPUT / filename
            temporary = destination.with_suffix(".tmp")
            fig.savefig(temporary, format="png", dpi=155)
            plt.close(fig)
            temporary.replace(destination)
            check(plt.imread(destination).size > 0, f"Unreadable preview {filename}")
            print(f"PASS axial preview {filename}: slice={z}, anterior up", flush=True)


def monitored_step(mode):
    start = perf_counter()
    peak = 0
    with subprocess.Popen([sys.executable, "-u", __file__, mode]) as worker:
        process = psutil.Process(worker.pid)
        stopped = False
        while worker.poll() is None:
            try:
                family = [process, *process.children(recursive=True)]
            except psutil.NoSuchProcess:
                break
            used = 0
            for member in family:
                try:
                    used += member.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak = max(peak, used)
            if peak > MAX_BYTES:
                stopped = True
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
    row = {"step": mode.lstrip("-"), "wall_seconds": perf_counter() - start,
           "peak_tree_gib": peak / 2**30, "peak_bytes": peak, "exit_code": worker.returncode}
    print(f"{row['step']}: wall={row['wall_seconds']:.2f} s, peak_tree={row['peak_tree_gib']:.3f} GiB, "
          f"exit={worker.returncode}, memory_limit_exceeded={stopped}", flush=True)
    if stopped:
        raise SystemExit("Stopped on the 12 GB memory limit")
    if worker.returncode != 0:
        raise SystemExit(worker.returncode)
    return row


def main():
    OUTPUT.mkdir(exist_ok=True)
    expected = ("maps.npz", "layers.csv", "targets.csv", "repeat_checks.csv",
                "resources.csv", "control.png", "main_layers.png", "named_modules.txt")
    if all((OUTPUT / name).is_file() for name in expected):
        print(f"Using completed stage 5 results: {OUTPUT}")
        return
    resources = [monitored_step(mode) for mode in ("--compute", "--verify", "--figures")]
    write_rows("resources.csv", resources)
    print("PASS stage 5: Seg-Grad-CAM maps and uncertainty saved")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args in (["--compute"], ["--verify"]):
        calculate(repeat=args == ["--verify"])
    elif args == ["--figures"]:
        save_figures()
    elif not args:
        main()
    else:
        raise SystemExit("Use run_stage5.py without arguments")
