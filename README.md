# RSNA Heart Detection from Chest X-rays

Deep-learning pipeline for detecting and localizing the heart on RSNA chest X-ray DICOM images. The project prepares the RSNA dataset, augments images, trains a ResNet18-based regressor to predict bounding boxes, and logs results with TensorBoard.

## Highlights
- Preprocesses RSNA DICOMs to normalized 224×224 grayscale `.npy` tensors with associated bounding boxes.
- Custom `CardiacDataset` with optional imgaug transforms for affine + contrast augmentation and per-image normalization (mean 0.494, std 0.252). @Dataset.py#8-41
- ResNet18 backbone adapted for single-channel input and 4-coordinate bounding box regression, optimized with Adam + MSE loss and logged via PyTorch Lightning and TensorBoard.
- Trained weights and checkpoints (see `weight.ckpt` and `logs/`) for quick reuse.

## Repository layout
- `Preprocessing.ipynb` — converts RSNA DICOMs to normalized `.npy` arrays, draws sample boxes, computes train mean/std, and writes train/val splits.
- `Train.ipynb` — builds dataloaders, defines the Lightning model, trains, logs to TensorBoard, and shows validation demos.
- `Dataset.py` — reusable PyTorch `Dataset` implementation for loading processed images and labels. @Dataset.py#8-41
- `Processed-Heart-Detection/` — generated train/val `.npy` files plus `train_subjects.npy` and `val_subjects.npy` index lists.
- `rsna_heart_detection.csv` — bounding-box labels (x0, y0, w, h) keyed by study UID.
- `stage_2_train_images/`, `stage_2_test_images/` — raw RSNA DICOMs (not tracked in git).
- `weight.ckpt`, `logs/` — saved checkpoints and TensorBoard runs.

## Data & preprocessing
1) Place RSNA stage 2 DICOMs under `stage_2_train_images/` (and optionally `stage_2_test_images/`). Ensure `rsna_heart_detection.csv` is present.
2) Run `Preprocessing.ipynb` to:
   - Read DICOMs with `pydicom`, resize to 224×224, scale to `[0,1]` float16.
   - Save each study as `{split}/{study_uid}.npy` inside `Processed-Heart-Detection/`.
   - Split first 400 studies into `train` and the remainder into `val` (see notebook cell loop).
   - Compute normalization stats: mean ≈ 0.494, std ≈ 0.253 (used during loading). @Dataset.py#39-41
   - Persist subject lists to `train_subjects.npy` and `val_subjects.npy`.

## Environment setup
Use Python ≥3.9 (CUDA optional but recommended).

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision pytorch-lightning imgaug pydicom opencv-python pandas numpy matplotlib tensorboard
```

If using GPU, install the CUDA-matched PyTorch build from https://pytorch.org/get-started/locally/.

## Training workflow
1) Activate the environment and ensure processed data exists (`Processed-Heart-Detection/train|val` and subject index files).
2) Open `Train.ipynb` and run all cells, or adapt the notebook cells into a script. Key components:
   - **Augmentation**: Gamma contrast + affine scale/rotate/translate via imgaug.
   - **Dataloaders**: configurable batch size and workers using `CardiacDataset`. @Dataset.py#8-41
   - **Model**: ResNet18 with 1-channel stem and 4-dim head for `(x0, y0, x1, y1)` regression.
   - **Optimization**: Adam (lr=1e-4), MSE loss, 100 epochs by default.
   - **Logging/CKPT**: TensorBoard logger and `ModelCheckpoint` on validation loss.
3) Monitor training with TensorBoard:

```bash
tensorboard --logdir logs
```

## Evaluation and demo
- The notebook reports a validation mean absolute error around 5–6 pixels per coordinate (illustrative from the saved run).
- To reuse a checkpoint for inference:

```python
import torch
from Train import CardiacDetectionModel  # or copy the class definition from Train.ipynb
from Dataset import CardiacDataset
import numpy as np

ckpt_path = "weight.ckpt"  # or a checkpoint in logs/lightning_logs/.../checkpoints/
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CardiacDetectionModel.load_from_checkpoint(ckpt_path, map_location=device).to(device).eval()

dataset = CardiacDataset("rsna_heart_detection.csv", "Processed-Heart-Detection/val_subjects.npy", "Processed-Heart-Detection/val", augs=None)
img, _ = dataset[0]
pred = model(img.unsqueeze(0).to(device)).detach().cpu()[0]
print(pred)
```

## Tips
- Keep the mean/std in sync between preprocessing and training; they are hard-coded in the dataset loader. @Dataset.py#39-41
- If you change image size or augmentations, regenerate processed data or adjust the dataset accordingly.
- For faster dataloading on multi-core machines, increase `num_workers` and consider `persistent_workers=True` in the notebook.

## References
- RSNA Pneumonia Detection Challenge dataset (used here for heart-region labels).
- PyTorch Lightning documentation for training and logging utilities.
