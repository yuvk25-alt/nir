import csv
import filecmp
import json
import os
import random
import shutil
from time import perf_counter

from config import MODEL_DIR, MSD_DIR, RANDOM_SEED, WORK_DIR

os.environ.setdefault("MPLCONFIGDIR", str(WORK_DIR / ".mplconfig"))

import matplotlib
import nibabel as nib
import numpy as np
import psutil

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPECTED = set("lung_006 lung_010 lung_033 lung_034 lung_041 lung_042 lung_046 lung_048 lung_059 lung_065 lung_066 lung_070 lung_079".split())
OUTPUT = WORK_DIR / "val13"
FIELDS = ("case", "shape", "spacing_mm", "tumor_volume_ml")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def selection():
    splits = json.loads((MODEL_DIR / "fold_0" / "splits_final.json").read_text(encoding="utf-8-sig"))
    require(isinstance(splits, list) and len(splits) == 5, "Expected a list of five folds")
    for fold in splits:
        require(isinstance(fold, dict) and all(
            isinstance(fold.get(key), list) and all(isinstance(item, str) for item in fold[key])
            for key in ("train", "val")
        ), "Each fold must contain train and val lists of strings")
    validation = splits[0]["val"]
    print("fold[0].val =", ", ".join(sorted(validation)), flush=True)
    require(len(validation) == 13 and set(validation) == EXPECTED, "Unexpected fold 0 validation cases")
    overlap = set(validation).intersection(splits[0]["train"])
    require(not overlap, f"Fold 0 train/val overlap: {overlap}")
    print("PASS: exact match (13 cases), train/val overlap=0", flush=True)
    labels = json.loads((MODEL_DIR / "dataset.json").read_text(encoding="utf-8-sig"))["labels"]
    require(labels == {"background": 0, "cancer": 1}, f"Unexpected model labels: {labels}")
    print(f"PASS: model labels={labels}", flush=True)
    return sorted(validation)


def save_preview(case, image, mask, spacing, path, predicted=None):
    # Radiological convention: patient right is on the left, anterior is up.
    orientation = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(image.affine),
        nib.orientations.axcodes2ornt(("L", "A", "S")),
    )
    mask = nib.orientations.apply_orientation(mask, orientation)
    counts = np.count_nonzero(mask, axis=(0, 1))
    center = np.dot(np.arange(len(counts)), counts) / counts.sum()
    occupied = np.flatnonzero(counts)
    z = int(occupied[np.argmin(abs(occupied - center))])
    x_axis, y_axis, z_axis = np.argsort(orientation[:, 0])
    original_z = z if orientation[z_axis, 1] > 0 else image.shape[z_axis] - 1 - z
    slab = [slice(None)] * 3
    slab[z_axis] = slice(original_z, original_z + 1)
    ct_slice = nib.orientations.apply_orientation(
        np.asarray(image.dataobj[tuple(slab)]), orientation
    )[:, :, 0]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(ct_slice.T, cmap="gray", origin="lower",
              vmin=-1000, vmax=400, aspect=spacing[y_axis] / spacing[x_axis])
    ax.contour(mask[:, :, z].T, levels=[0.5], colors=["#ffd84d"], linewidths=1.2)
    title = f"{case} | axial slice {z} | physician (yellow)"
    if predicted is not None:
        prediction_slice = nib.orientations.apply_orientation(predicted, orientation)[:, :, z]
        if np.any(prediction_slice):
            ax.contour(prediction_slice.T, levels=[0.5], colors=["#35e6ff"],
                       linewidths=1.3, linestyles="dashed")
            title += " | model (cyan)"
        else:
            title += " | model absent on slice"
    ax.set_title(title, fontsize=10)
    for x, marker in ((0.02, "R"), (0.98, "L")):
        ax.text(x, 0.5, marker, transform=ax.transAxes, color="white", ha="center")
    ax.axis("off")
    temp = path.with_suffix(".tmp")
    fig.savefig(temp, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    temp.replace(path)


def prepare_case(case, preview):
    candidates = [MSD_DIR / "imagesTr" / f"{case}{suffix}.nii.gz" for suffix in ("_0000", "")]
    images = [path for path in candidates if path.is_file()]
    require(len(images) == 1, f"Expected exactly one CT, found {len(images)}")
    source = images[0]
    label_path = MSD_DIR / "labelsTr" / f"{case}.nii.gz"
    require(label_path.is_file(), f"Physician mask missing: {label_path.name}")
    destination = OUTPUT / "images" / f"{case}_0000.nii.gz"
    preview_path = OUTPUT / "previews" / f"{case}.png"
    row_path = OUTPUT / "case_info" / f"{case}.json"
    signature = [[str(path), path.stat().st_size, path.stat().st_mtime_ns] for path in (source, label_path)]
    if row_path.is_file() and destination.is_file() and (not preview or preview_path.is_file()):
        saved = json.loads(row_path.read_text(encoding="utf-8"))
        if saved["sources"] == signature and filecmp.cmp(source, destination, shallow=False):
            print(f"PASS {case}: reused verified copy and case information", flush=True)
            return saved["row"]
    image = nib.load(source)
    label = nib.load(label_path)
    require(len(image.shape) == 3 and image.shape == label.shape,
            f"Shape mismatch: CT={image.shape}, mask={label.shape}")
    require(np.array_equal(image.affine, label.affine),
            f"Affine mismatch (maximum absolute difference {np.max(abs(image.affine - label.affine))})")
    mask = np.asanyarray(label.dataobj)
    require(np.all((mask == 0) | (mask == 1)), "Physician mask contains values outside {0, 1}")
    tumor_voxels = np.count_nonzero(mask)
    require(tumor_voxels > 0, "Physician mask is empty")
    spacing = nib.affines.voxel_sizes(image.affine)
    voxel_volume = abs(np.linalg.det(image.affine[:3, :3]))
    require(np.isfinite(voxel_volume) and voxel_volume > 0, "Invalid voxel volume")
    volume = tumor_voxels * voxel_volume / 1000
    row = dict(zip(FIELDS, (case, " x ".join(map(str, image.shape)),
                           " x ".join(map(str, spacing)), float(volume))))
    if preview:
        save_preview(case, image, mask, spacing, preview_path)
    if not destination.is_file() or not filecmp.cmp(source, destination, shallow=False):
        temp = destination.with_suffix(".tmp")
        shutil.copyfile(source, temp)
        require(filecmp.cmp(source, temp, shallow=False), "Copied CT differs from source")
        temp.replace(destination)
    temp = row_path.with_suffix(".tmp")
    temp.write_text(json.dumps({"row": row, "sources": signature}), encoding="utf-8")
    temp.replace(row_path)
    print(f"PASS {case}: CT={source.name}, mask={label_path.name}, shape={image.shape}, "
          f"affine=equal, labels within {{0, 1}}, tumor={volume:.4f} mL, copy=identical", flush=True)
    return row


def write_exclusions(case, error):
    path = WORK_DIR / "exclusions.csv"
    entry = {"case": case, "stage": "1", "reason": str(error)}
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open(encoding="utf-8", newline="") as stream:
            if entry in csv.DictReader(stream):
                return
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=entry)
        if not exists:
            writer.writeheader()
        writer.writerow(entry)


def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    cases = selection()
    for folder in ("images", "previews", "case_info"):
        (OUTPUT / folder).mkdir(parents=True, exist_ok=True)
    rows = []
    started = perf_counter()
    for index, case in enumerate(cases):
        try:
            rows.append(prepare_case(case, preview=index < 3))
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
            write_exclusions(case, error)
            print(f"FAIL {case}: {error}. Exclusions this run: 1", flush=True)
            raise
        if index == 0:
            peak_mb = psutil.Process().memory_info().peak_wset / 1024**2
            print(f"Pilot {case}: {perf_counter() - started:.2f} s, peak working set {peak_mb:.1f} MiB",
                  flush=True)
    require({path.name for path in (OUTPUT / "images").glob("*.nii.gz")} ==
            {f"{case}_0000.nii.gz" for case in cases}, "Unexpected contents in copied CT directory")
    require({path.name for path in (OUTPUT / "previews").glob("*.png")} ==
            {f"{case}.png" for case in cases[:3]}, "Unexpected preview files")
    for case in cases[:3]:
        preview_data = plt.imread(OUTPUT / "previews" / f"{case}.png")
        require(preview_data.size > 0, f"Empty preview: {case}")
    table = WORK_DIR / "val13_info.csv"
    with table.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    table.with_suffix(".tmp").replace(table)
    with table.open(encoding="utf-8", newline="") as stream:
        require([row["case"] for row in csv.DictReader(stream)] == cases, "Invalid table contents")
    print("PASS: 13 CT copies, 13 CSV rows, 3 readable PNG previews; exclusions=0", flush=True)


if __name__ == "__main__":
    main()
