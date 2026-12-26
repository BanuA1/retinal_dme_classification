# Detecting Diabetic Macular Edema in Retinal OCT Images

**CSCI 5526 · Machine Learning for Healthcare · Group 8**

**University of Minnesota – Twin Cities**

## Project Team

- Banu Arunachalam
- Sam Ederington
- Cindy Hansel
- Jianxiang Qi

## Project Overview

This project compares a custom convolutional neural network (CNN) trained from scratch with ResNet-18 for detecting diabetic macular edema (DME) in optical coherence tomography (OCT) images. We study how the choice of negative examples, input resolution, network architecture and training dataset affect detection on Kermany and OCTDL.

This project compares a custom convolutional neural network (CNN) trained from scratch with ResNet-18 for detecting diabetic macular edema (DME) in optical coherence tomography (OCT) images. We study how the choice of negative examples, input resolution, network architecture and training dataset affect detection on Kermany and OCTDL.

| Goal | Start here |
| --- | --- |
| Train and evaluate the scratch CNN | [Scratch_CNN.py](Scratch_CNN.py) |
| Tune the scratch CNN with Optuna | [tune_CNN.py](tune_CNN.py) |
| Train a ResNet-18 baseline | [ResNet18_00_Baseline.ipynb](ResNet18_00_Baseline.ipynb) |
| Evaluate saved ResNet-18 checkpoints | [Kermany retention](ResNet18_Retention_Evaluation.ipynb) · [OCTDL external test](ResNet18_OCTDL_External_Evaluation.ipynb) |

**Appendix B file names.** Three files are listed under different names in the final report. Use the repository links below to locate them.

| Appendix B | Repository |
| --- | --- |
| `LightweightCNN.py` | [S_lighweight_CNN.ipynb](S_lighweight_CNN.ipynb) |
| `ResNet-18_00_Baseline.ipynb` | [ResNet18_00_Baseline.ipynb](ResNet18_00_Baseline.ipynb) |
| `ResNet18_01_MaxPoolingRemoval.ipynb` | [ResNet18_01_MaxPooling_Removal.ipynb](ResNet18_01_MaxPooling_Removal.ipynb) |

## Setup

For the Python scripts, run these commands from the repository root using Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -c "import Scratch_CNN, tune_CNN; print('CNN imports OK')"
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. The scripts use CUDA when available and otherwise run on CPU. For a platform-specific PyTorch build, use the [official installation instructions](https://pytorch.org/get-started/previous-versions/) for the torch and torchvision versions in [requirements.txt](requirements.txt).

The data preparation and ResNet-18 notebooks were written for **Google Colab**. Mount Google Drive and replace `/content/drive/MyDrive/ml-project` with your working directory throughout each notebook. For local use, skip the Colab import and mount cells, replace Drive and `/content` paths, and select the virtual environment as your notebook kernel.

## Data preparation

Download [Kermany OCT images from Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/1) and [OCTDL from Kaggle](https://www.kaggle.com/datasets/shakilrana/octdl-retinal-oct-images-dataset). The original inputs are named `OCT.zip` and `OCTDL_kaggle.zip` in the notebooks. Check the extracted folder structure and update the input paths for your copies. Datasets, trained weights and full experiment output directories are separate from this repository.

**Work on copies of the archives.** Notebook 03 contains cells that rename or delete files and folders. Review those cells individually before running them. The numbered notebooks record development steps, including optional analyses.

| Notebook | Purpose and output |
| --- | --- |
| [01](01_Kermany_Data_Exploration.ipynb) | Optional Kermany exploration. Remove the stray `+_+` before the first `from google.colab import drive` if present. |
| [02](02_Kermany_Dataset_Preparation.ipynb) | Split Kermany by patient and prepare original, cropped and padded images. |
| [03](03_OCTDL_Exploration_and_Kermany_Retention_Creation.ipynb) | Prepare OCTDL and the independent 360-image Kermany retention set. Check the paths to the archives from 02. |
| [04](04_Kermany_Binary_Dataset_Creation.ipynb) | Use `Kermany_Original.zip` to build DME vs. NORMAL and DME vs. NOT_DME datasets. |
| [05](05_Kermany_Matched_4Class_Creation.ipynb) | Preserve the four diagnoses for the same images and splits as the mixed-negative binary task. |
| [06](06_OCTDL_Dataset_Preparation.ipynb) | Split `OCTDL_Original.zip` into 282 training, 115 validation and 247 held-out test images. |
| [07](07_Kermany_OCTDL_Combined_Dataset_Creation.ipynb) | Combine 840 Kermany and 282 OCTDL training images. Use OCTDL validation and retain the Kermany internal test set. |

Keep the OCTDL test set separate from training and tuning. For the combined model, this set contains held-out patients from a dataset also used in training.

## Run the scratch CNN

Keep both Python scripts together. Use `tune_CNN.py` for tuning. The older `tune_CNN.ipynb` contains extra text that prevents execution.

For the default DME vs. NOT_DME experiment, extract `Kermany_DME_vs_NonDME_Original.zip` from 04. Prepare the following **working copies** relative to the repository root, or update `CONFIG` in `Scratch_CNN.py`.

| Configuration | Expected directories | How to prepare them |
| --- | --- | --- |
| `data_dir` | `Kermany_DME_vs_NonDME_Original/{train,val,test}/{DME,NOT_DME}/` | Rename `validation` to `val` in the CNN copy only. Keep the original split for ResNet-18. |
| `external_test_dir` | `OCTDL_Frozen_Test_Set/{DME,NOT_DME}/` | From 06's `OCTDL_test`, copy DME images into `DME`. Pool AMD, ERM, NO, RAO, RVO and VID images into `NOT_DME`, preserving unique filenames. |

Each brace lists separate folders. Place images directly inside each class folder. For the DME vs. NORMAL experiment, use only normal images as negatives and name their folder `NOT_DME` in the CNN copy. The loader uses that name for class 0 in both tasks.

Check the folder layout before starting a long run. For the mixed-negative dataset from 04, expect 840 training, 180 validation and 180 internal test images. The external set should contain 247 images.

```bash
python -c "import Scratch_CNN as m; m.build_dataloaders(m.CONFIG)"
python -c "import Scratch_CNN as m; print(len(m.build_external_loader(m.CONFIG['external_test_dir'], m.CONFIG).dataset))"
```

```bash
# Optional hyperparameter search, 25 trials by default
python tune_CNN.py

# Train and evaluate with the settings in CONFIG
python Scratch_CNN.py
```

Tuning writes `optuna_best_params.json`, `optuna_trials.csv` and `best_optuna_dme_octnet.pth` under `results/`. Training uses its own settings. Apply selected hyperparameters explicitly before retraining. The default run uses 224 × 224 inputs and 40 epochs. Set `img_size` to `(512, 496)` for the larger input.

Training saves `best_dme_octnet.pth`, metric reports, learning curves, confusion matrices, ROC curves and Grad-CAM examples. Use distinct `output_dir` and `save_path` values for each run to avoid overwriting results.

**Internal evaluation only:** If skipping the external set, set `external_test_dir` to `None` and initialize `ext_loader = None` immediately before the external evaluation block in `main()`. Otherwise the final ROC plotting step can reference an undefined variable.

## Run the ResNet-18 experiments

1. Choose the baseline or one of the six architecture variants (`ResNet18_01` through `ResNet18_06`). The saved baseline uses the combined archive from 07. For a Kermany-only run, match the archive, split name (`validation` vs. `val`), class order, model output size and resolution to the selected task. Give each run a unique model name and results directory.
2. Save `best_model.pth` and `training_history.csv`. In the two evaluation notebooks linked above, match the checkpoint path, model definition, preprocessing and label mapping to the training run. The saved evaluation settings target the dual-pooling DME vs. NORMAL model.
3. Use the [validation comparison](ResNet18_Architectural_Validation_Comparison.ipynb), [retention and CNV analysis](ResNet18_Architectural_Retention_and_CNV_Analysis.ipynb) and [multilevel Grad-CAM](ResNet18_Phase5_Multilevel_GradCAM.ipynb) notebooks for follow-up analyses. Run [results verification](ResNet18_Report_Results_Verification.ipynb) after generating the referenced experiment outputs.

Report ROC-AUC, sensitivity, specificity and accuracy separately for each test set. The Kermany internal test split, independent Kermany retention set and held-out OCTDL set answer different evaluation questions.
