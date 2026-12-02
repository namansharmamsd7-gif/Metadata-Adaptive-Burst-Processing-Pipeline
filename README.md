# Metadata-Adaptive Burst Processing Pipeline

A research and development pipeline for metadata-aware processing of multi-frame RAW bursts, with an emphasis on validating RAW/CFA structure, aligning burst frames, preparing supervision data, training and running a reconstruction model, and evaluating merged outputs.

> **Project status:** experimental/research code. The repository contains the pipeline scripts and CSV/JSON audit and evaluation outputs. It does not contain the source HDR+ dataset, trained model checkpoints, or generated image products. Individual scripts may use project-specific paths and configuration values that must be updated for another machine.

## 1. Project overview

The project investigates a metadata-adaptive burst-processing workflow. Rather than treating every input burst as an arbitrary image stack, it extracts and audits capture metadata and RAW-layout information, validates the CFA/channel interpretation, prepares aligned burst data and supervision targets, and evaluates downstream reconstruction outputs.

The codebase includes tooling for:

- Metadata and EXIF inventory/extraction.
- RAW pixel decoding, packed-RAW integrity, CFA mapping, green-plane mapping, and lens-shading audits.
- Reference-frame and supervision-pair analysis.
- Multi-frame alignment (MFA) and alignment quality assurance.
- Burst fusion and merged-DNG evaluation.
- MA-NAFNet training-data preparation, training, inference, and tests.
- Optional Real-ESRGAN x2 super-resolution experiments.
- Quantitative evaluation and reproducible CSV/JSON reports.

The current repository is a collection of research scripts rather than a packaged command-line application. Read each script's configuration and path settings before running it. Do not assume that every script is a standalone end-to-end entry point.

## 2. Dataset and input data

The development work has used a curated subset of the Google HDR+ dataset, containing multi-frame RAW burst data and merged/reference files. The dataset is **not included** in this repository. Obtain the data separately and make sure its use follows the dataset's licence and terms.

The original working dataset was approximately 36 GB. Keep source RAW files, TIFFs, large binary intermediates, and any restricted data outside Git. Update paths in the relevant scripts to point to the local dataset and working directories.

## 3. Processing workflow

The repository contains scripts supporting the following stages. The exact execution order and required inputs can vary by experiment/version; use the relevant script's configuration and comments as the source of truth.

### 3.1 Metadata inventory and extraction

Metadata inventory and extraction scripts collect capture/RAW metadata for subsequent analysis. The repository includes ExifTool inventory processing and multiple metadata-extraction versions.

### 3.2 RAW and CFA validation

Audit scripts examine RAW decoding and structural assumptions, including packed-pixel integrity, canonical CFA channels, green-plane mapping, lens-shading consistency, and related metadata features. These checks are important because an incorrect CFA interpretation or channel ordering can invalidate later alignment, fusion, and reconstruction results.

### 3.3 Reference selection and supervision preparation

Scripts analyze supervision pairs, prepare supervision targets, and generate data for model training. Scene-level split manifests and readiness/error reports are retained under `outputs/` where available.

### 3.4 Multi-frame alignment and quality assurance

The MFA scripts align frames in a burst, with separate versions/fixes retained for experiment traceability. Alignment QA and validation scripts produce diagnostic and summary reports. Review the selected script before running it because versioned scripts may represent different experiment states.

### 3.5 Burst fusion and merged output evaluation

Fusion scripts combine aligned burst information and support evaluation of merged outputs. The output reports record diagnostics and quantitative measurements for the experiments that generated them.

### 3.6 MA-NAFNet training and inference

The repository includes scripts for preparing MA-NAFNet training data, training the model, running inference, and testing parts of the workflow. The packed Bayer/channel convention used in this work is:

`[R, G_on_R_row, G_on_B_row, B]`

The documented model output is float32, linear, camera-native RGB. It is not automatically white-balanced, colour-corrected, tone-mapped, gamma-encoded, or converted to JPEG by the model stage; later display rendering is a separate operation.

### 3.7 Super-resolution experiments

A Real-ESRGAN x2 experiment is included. In the documented evaluation path, super-resolution is applied to a display-like sRGB representation after tone mapping. Therefore, those results should not be interpreted as linear HDR-radiance reconstruction measurements.

### 3.8 Evaluation

Evaluation scripts calculate image-quality metrics such as MAE, MSE, RMSE, PSNR, and SSIM. CSV and JSON outputs are retained under `outputs/metadata_adaptive_pipeline_v1/` to preserve aggregate and scene-level diagnostics. Metrics must be interpreted in the colour space, scale, and reference domain used by the corresponding evaluation script.

## 4. Repository layout

```text
Metadata-Adaptive-Burst-Processing-Pipeline/
├── metadata_adaptive_pipeline_v1/
│   ├── scripts/                 # Python pipeline, audit, training, and evaluation scripts
│   └── README.txt               # Original pipeline notes, if present
├── outputs/
│   └── metadata_adaptive_pipeline_v1/
│       ├── alignment/            # Alignment outputs/reports
│       ├── evaluation/           # Evaluation and audit reports
│       ├── metadata/             # Metadata outputs
│       ├── training/             # Training-related reports/outputs
│       └── ...                   # Other experiment-specific report folders
├── README.md
├── requirements.txt
└── .gitignore
```

The actual output subfolders depend on which experiments have been run. The repository keeps CSV and JSON files from the pipeline output tree; it intentionally excludes generated image files and large binary assets.

## 5. Python scripts included

The script directory contains versioned and experiment-specific utilities. The current inventory includes:

| Script | Main area indicated by the script name |
|---|---|
| `align_burst_v1.py` | Burst alignment |
| `align_burst_v1_MFA_FIXED.py` | MFA-fixed burst alignment variant |
| `apply_realesrgan_x2_ma_nafnet.py` | Real-ESRGAN x2 application in the MA-NAFNet workflow |
| `apply_supervision_reference_exposure_scale_v1.py` | Supervision reference exposure scaling |
| `audit_cfa_green_mapping_v1.py` | CFA green-plane mapping audit |
| `audit_cfa_mapping_v2.py` | CFA mapping audit, version 2 |
| `audit_fusion_compatibility_v1.py` | Fusion compatibility audit |
| `audit_metadata_features_v1.py` | Metadata feature audit |
| `audit_supervision_pairs_v1.py` | Supervision-pair audit |
| `convert_hdrplus_merged_dng_to_linear_rgb_v1.py` | Merged-DNG conversion to linear RGB |
| `evaluate_merged_dng_and_sr.py` | Merged-DNG and SR evaluation |
| `evaluate_merged_dng_and_sr_v2.py` | Merged-DNG and SR evaluation, version 2 |
| `extract_metadata_v1.py` | Metadata extraction, version 1 |
| `extract_metadata_v2.py` | Metadata extraction, version 2 |
| `fuse_aligned_raw_bursts_v1.py` | Fusion of aligned RAW bursts |
| `infer_ma_nafnet_v1.py` | MA-NAFNet inference |
| `ma_nafnat_v1.py` | Versioned MA-NAFNet-related module (filename retained as present) |
| `ma_nafnet_v1.py` | MA-NAFNet-related module |
| `prepare_ma_nafnet_training_data_v1.py` | MA-NAFNet training-data preparation |
| `prepare_supervision_targets_batch_v1.py` | Batch supervision-target preparation |
| `prepare_supervision_target_v1.py` | Supervision-target preparation |
| `process_exiftool_inventory_v1.py` | ExifTool inventory processing |
| `qa_alignment_v1.py` | Alignment QA |
| `recursive_ifd_audit.py` | Recursive IFD/metadata audit |
| `run_batch_alignment_v1.py` | Batch alignment |
| `run_batch_alignment_v1_MFA_FIXED.py` | MFA-fixed batch-alignment variant |
| `run_dual_mfa_datasets_v1.py` | Running MFA over two datasets |
| `test_ma_nafnet_v1.py` | MA-NAFNet test utility |
| `test_prepare_ma_nafnet_training_data_v1.py` | Training-data preparation test |
| `train_ma_nafnet_v1.py` | MA-NAFNet training |
| `validate_mfa_pipeline_v1.py` | MFA pipeline validation |

There are intentionally multiple versioned scripts. They are retained for experiment history and comparison; the presence of a script does not imply that it is the recommended/latest entry point. In particular, compare versioned/fixed variants and check their paths/configuration before choosing one.

## 6. Environment and dependencies

The dependency pins in `requirements.txt` were collected from the development Python environment by scanning imports across the 31 Python source files and matching third-party modules to installed distributions. They represent the captured development environment, not a fully minimized dependency set. Some dependencies may only be needed by specific experiments.

The recorded environment used Python 3.11.x. The original development machine was Windows 11 with an NVIDIA GPU. CUDA-enabled PyTorch is platform- and driver-dependent; see the installation instructions below and the official PyTorch installation page.

### Create an environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the pinned dependencies:

```powershell
python -m pip install -r requirements.txt
```

The requirements file pins the CUDA 13.0 PyTorch wheels used in the recorded environment. If your system does not support that CUDA build, replace the PyTorch installation with the appropriate CPU/CUDA build from the official selector: <https://pytorch.org/get-started/locally/>.

For the recorded PyTorch 2.14.1 / torchvision 0.29.1 CUDA 13.0 pairing, the official wheel index is:

```powershell
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
```

If that command is used instead, remove or comment out the `torch` and `torchvision` pins in `requirements.txt` first to avoid installing the same packages twice.

### Verify the environment

```powershell
python -c "import torch, torchvision, cv2, rawpy, numpy, pandas, skimage, tifffile; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available()); print('OpenCV:', cv2.__version__)"
```

## 7. Running the scripts

There is no single universal command for the whole repository. Each experiment script may have its own path variables, input assumptions, and output destinations.

Recommended approach:

1. Read the script header, configuration section, and argument parser (if present).
2. Update dataset, checkpoint, and output paths for your machine.
3. Confirm that the required input files exist before starting a long run.
4. Run audit/validation scripts before relying on downstream model or fusion results.
5. Keep generated binary data and checkpoints outside the repository unless there is a specific reason to version them.

Where supported, inspect command-line options with:

```powershell
python .\metadata_adaptive_pipeline_v1\scripts\SCRIPT_NAME.py --help
```

Not every script is guaranteed to implement `--help`.

## 8. Evaluation notes and interpretation

The project uses MAE, MSE, RMSE, PSNR, and SSIM in different evaluation stages. Do not compare values across reports without checking:

- whether the values are computed in linear or display-referred space;
- whether images are compared at native or upscaled/downsampled resolution;
- which reference image is used;
- whether channels are camera-native or colour-corrected RGB;
- whether the comparison is per-scene or aggregated across scenes.

In one four-scene evaluation recorded during development, the baseline linear comparison reported MAE `0.0042312084`, MSE `9.307202292e-05`, RMSE `0.0091374410`, PSNR `41.2814366 dB`, and SSIM `0.9814087384`. This is an experiment-specific result, not a universal performance guarantee. The associated SR comparison used display-like sRGB at native comparison resolution and should not be read as a linear HDR-radiance metric.

## 9. What is not stored in this repository

To keep the Git repository manageable and avoid redistributing large input/generated assets, the following are excluded:

- HDR+ source dataset and other RAW/TIFF image datasets.
- Generated images and previews (PNG/JPEG/TIFF/DNG).
- Model checkpoints and weights (`.pth`, `.pt`, `.ckpt`, `.onnx`).
- NumPy binary arrays and archives (`.npy`, `.npz`).
- Python virtual environments, bytecode, and cache directories.

CSV and JSON audit/evaluation outputs under the selected pipeline output directory are retained.

## 10. Reproducibility and limitations

- Use the same input dataset version, scene split, script version, and configuration when comparing experiments.
- Version suffixes are part of the experiment history. Do not silently substitute one version for another.
- Paths may need editing because the original development environment used local Windows directories.
- A complete reproduction may require external dataset files and model weights that are not distributed here.
- Treat all metrics as conditional on the evaluation script's reference, colour space, alignment, and resizing procedure.

## 11. References

- PyTorch installation selector: <https://pytorch.org/get-started/locally/>
- PyTorch previous-version installation commands: <https://pytorch.org/get-started/previous-versions/>
- Real-ESRGAN project: <https://github.com/xinntao/Real-ESRGAN>
- BasicSR project: <https://github.com/XPixelGroup/BasicSR>
