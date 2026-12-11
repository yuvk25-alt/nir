import os
from pathlib import Path

MSD_DIR = Path(r"C:\path\to\Task06_Lung")
NNUNET_RESULTS = Path(r"C:\path\to\nnUNet_results")
WORK_DIR = Path(__file__).resolve().parent
MODEL_DIR = NNUNET_RESULTS / "Dataset502_MSDLung" / "nnUNetTrainer__nnUNetPlans__3d_fullres"
RANDOM_SEED = 42
SHELL_MM = 2.0
MARGIN_MM = 10.0


def configure_nnunet():
    for name, path in {
        "nnUNet_results": NNUNET_RESULTS,
        "nnUNet_raw": WORK_DIR / "nnUNet_raw",
        "nnUNet_preprocessed": WORK_DIR / "nnUNet_preprocessed",
    }.items():
        if name != "nnUNet_results":
            path.mkdir(exist_ok=True)
        os.environ[name] = str(path)
