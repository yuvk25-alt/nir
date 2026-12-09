import csv
import filecmp
import random
import shutil
import subprocess
import sys
from time import perf_counter

import psutil

from config import MSD_DIR, RANDOM_SEED, WORK_DIR, configure_nnunet

CASE = "lung_010"
PILOT = WORK_DIR / "stage2_pilot"
INPUT_DIR = PILOT / "input"
OUTPUT_DIR = PILOT / "predictions"
SCAN = INPUT_DIR / f"{CASE}_0000.nii.gz"
PREDICTION = OUTPUT_DIR / f"{CASE}.nii.gz"
TIME_LIMIT_S = 3600


def predict_entry():
    configure_nnunet()
    import numpy as np
    import torch
    from nnunetv2.inference.predict_from_raw_data import predict_entry_point

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    sys.argv.pop(1)
    predict_entry_point()


def run_prediction():
    flags = [
        "-i", str(INPUT_DIR), "-o", str(OUTPUT_DIR),
        "-d", "502", "-c", "3d_fullres", "-f", "0",
        "-chk", "checkpoint_best.pth", "-device", "cpu",
        "--disable_tta", "-npp", "1", "-nps", "1",
    ]
    started = perf_counter()
    peak_tree = 0
    peak_main = 0
    timed_out = False
    log_path = PILOT / "predict.log"
    print(subprocess.list2cmdline(["nnUNetv2_predict", *flags]), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        child = subprocess.Popen([sys.executable, "-u", __file__, "--predict", *flags],
                                 stdout=log, stderr=subprocess.STDOUT)
        process = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                descendants = process.children(recursive=True)
                main_memory = process.memory_info()
                total = main_memory.rss
                for descendant in descendants:
                    try:
                        total += descendant.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak_tree = max(peak_tree, total)
                peak_main = max(peak_main, main_memory.peak_wset)
            except psutil.NoSuchProcess:
                break
            remaining = TIME_LIMIT_S - (perf_counter() - started)
            if remaining <= 0:
                timed_out = True
                for member in [process, *descendants]:
                    try:
                        member.kill()
                    except psutil.NoSuchProcess:
                        pass
                psutil.wait_procs(descendants, timeout=5)
                break
            try:
                child.wait(timeout=min(0.25, remaining))
            except subprocess.TimeoutExpired:
                pass
        child.wait()
    elapsed = perf_counter() - started
    line = (f"Pilot {CASE}: wall={elapsed:.2f} s, sampled peak tree working set="
            f"{peak_tree / 1024**2:.1f} MiB, root peak working set={peak_main / 1024**2:.1f} MiB, "
            f"exit={child.returncode}, timeout={timed_out}")
    (PILOT / "resources.txt").write_text(line + "\n", encoding="utf-8")
    print(line, flush=True)
    if timed_out or child.returncode != 0:
        print(log_path.read_text(encoding="utf-8", errors="replace"))
        raise SystemExit("Prediction stopped at the one-hour limit" if timed_out else "Prediction failed")


def evaluate():
    import nibabel as nib
    import numpy as np
    from prepare_val13 import require, save_preview

    files = {path.name for path in OUTPUT_DIR.glob("*.nii.gz")}
    require(files == {PREDICTION.name}, f"Expected just {PREDICTION.name}, found {sorted(files)}")
    print(f"PASS: 1 prediction file ({PREDICTION.name})")
    ct = nib.load(SCAN)
    predicted = nib.load(PREDICTION)
    reference = nib.load(MSD_DIR / "labelsTr" / f"{CASE}.nii.gz")
    require(ct.shape == predicted.shape == reference.shape,
            f"Shape mismatch: input={ct.shape}, prediction={predicted.shape}, reference={reference.shape}")
    print(f"PASS: input, prediction and physician mask shapes equal {ct.shape}")
    require(np.array_equal(ct.affine, predicted.affine) and np.array_equal(ct.affine, reference.affine),
            f"Affine mismatch: input vs prediction max abs diff={np.max(abs(ct.affine - predicted.affine))}\n"
            f"input affine:\n{ct.affine}\nprediction affine:\n{predicted.affine}")
    print("PASS: input, prediction and physician mask affine matrices match exactly")
    mask = np.asanyarray(predicted.dataobj)
    require(np.all((mask == 0) | (mask == 1)), "Prediction labels outside {0, 1}")
    print("PASS: prediction labels within {0, 1}")
    truth = np.asanyarray(reference.dataobj)
    predicted_count = np.count_nonzero(mask)
    reference_count = np.count_nonzero(truth)
    intersection = np.count_nonzero((mask == 1) & (truth == 1))
    dice = 2 * intersection / (predicted_count + reference_count)
    print(f"Dice {CASE}={dice:.8f}, predicted_voxels={predicted_count}, "
          f"reference_voxels={reference_count}, intersection={intersection}")
    with (PILOT / "dice_lung_010.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "dice", "predicted_voxels", "reference_voxels", "intersection_voxels"))
        writer.writerow((CASE, f"{dice:.8f}", predicted_count, reference_count, intersection))
    if predicted_count == 0:
        path = WORK_DIR / "exclusions.csv"
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(("case", "stage", "reason"))
            writer.writerow((CASE, 2, "Empty model mask"))
        raise SystemExit("FAIL: empty model mask; exclusions=1")
    print("PASS: model mask contains tumor voxels; exclusions=0")
    preview = PILOT / f"{CASE}_overlay.png"
    save_preview(CASE, ct, truth, nib.affines.voxel_sizes(ct.affine), preview, predicted=mask)
    print(f"Overlay saved: {preview.name}")


def main():
    from prepare_val13 import selection

    if CASE not in selection():
        raise ValueError(f"{CASE} is not in validation fold 0")
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    source = WORK_DIR / "val13" / "images" / SCAN.name
    if not SCAN.exists():
        temp = SCAN.with_suffix(".tmp")
        shutil.copyfile(source, temp)
        temp.replace(SCAN)
    if not filecmp.cmp(source, SCAN, shallow=False) or set(INPUT_DIR.iterdir()) != {SCAN}:
        raise ValueError("Pilot input must contain only an identical copy of the lung_010 CT")
    print(f"PASS: isolated input contains only {SCAN.name}", flush=True)
    if PREDICTION.is_file() and (PILOT / "resources.txt").is_file():
        print("Existing prediction found. Validating saved output.")
    else:
        run_prediction()
    evaluate()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--predict"]:
        predict_entry()
    else:
        main()
