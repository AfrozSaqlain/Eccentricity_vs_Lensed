# GWTorch CLI & Flags Reference

This guide lists every command-line tool in `gwtorch` across **Dataset Generation**, **Model Training**, and **Inference & Interpretability**.
For every command, **essential / frequently used flags are listed first**, and **minor / rarely changed flags are grouped at the end**.

---

## Quick End-to-End Workflow

```bash
# 1. Generate dataset locally (or use generate_data_dagman_gwtorch on HTCondor)
generate_match_dataset_gwtorch --num-samples 1000 --path-name data --snr-prior powerlaw

# 2. Train 3-class or binary models
cnn_train_gwtorch --model SimpleCNN --path-name data --epochs 30 --model-file-name simple_cnn
transformer_train_gwtorch --model ViTLinear --path-name data --epochs 30 --model-file-name vit_linear
binary_cnn_train_gwtorch --model SimpleCNN --path-name data --epochs 30 --model-file-name simple_cnn_bin
binary_transformer_train_gwtorch --model ViTLinear --path-name data --epochs 30 --model-file-name vit_linear_bin

# 3. Run inference (auto-evaluates strictly on held-out 15% test split if pointed at 'data',
#    or on 100% of files if pointed at a separate standalone test dataset folder)
cnn_inference_gwtorch --model SimpleCNN --model-path simple_cnn.pth --path-name data
transformer_inference_gwtorch --model ViTLinear --model-path vit_linear.pth --path-name data
```

---

## 1. Dataset Generation CLIs

### 1.1 `generate_match_dataset_gwtorch`
**What it is for:** Local sequential generator for paired 3-class (`eccentric/`, `lensed/`, `unlensed/`) multi-detector `float32` Q-transform `.npy` spectrograms and `results/<name>_parameters.csv`, computing Bayes factors (`ecc_lnB`, `lens_lnB`) via **waveform match** (fast, recommended for standard dataset generation). Uses fresh OS entropy (never seeds noise or GW parameters) and auto-resumes from existing `.npy` indices.

**Primary Flags:**
- `--num-samples INT` *(Required)*: Number of sample triplets to generate (`N` spectrograms per class = `3 × N` `.npy` files).
- `--path-name STR` *(default: `"data"`)*: Output dataset directory. Metadata CSV is saved to `<parent>/results/<name>_parameters.csv`.
- `--snr-prior {powerlaw,uniform}` *(default: `"powerlaw"`)*: Target SNR distribution (`powerlaw` $\alpha=-4$ on $[10, 500]$, or `uniform` on `[snr-min, snr-max]`).

**Minor / Rarely Changed Flags:**
- `--snr-min FLOAT` *(default: `8.0`)*: Minimum SNR (only active when `--snr-prior uniform`).
- `--snr-max FLOAT` *(default: `100.0`)*: Maximum SNR (only active when `--snr-prior uniform`).
- `--batch-size INT` *(default: `25`)*: Sequential samples processed per isolated worker subprocess before recycling the process to return all C/FFTW/`TEOBResumS` memory to the OS.

---

### 1.2 `generate_fitting_factor_dataset_gwtorch`
**What it is for:** Same sequential unseeded Q-transform generator as `generate_match_dataset_gwtorch`, except `ecc_lnB` and `lens_lnB` are computed via **fitting factor** (optimizing template parameters with `differential_evolution`; significantly slower per sample than match-based generation).

**Primary Flags:**
- `--num-samples INT` *(Required)*: Number of sample triplets to generate.
- `--path-name STR` *(default: `"data"`)*: Output dataset directory.
- `--snr-prior {powerlaw,uniform}` *(default: `"powerlaw"`)*: Target SNR prior distribution.

**Minor / Rarely Changed Flags:**
- `--snr-min FLOAT` *(default: `8.0`)*: Minimum SNR when `--snr-prior uniform`.
- `--snr-max FLOAT` *(default: `100.0`)*: Maximum SNR when `--snr-prior uniform`.
- `--batch-size INT` *(default: `25`)*: Sequential samples per recycled worker subprocess.

---

### 1.3 `generate_data_dagman_gwtorch`
**What it is for:** Generates an **HTCondor DAGMan workflow** (`submit/workflow.dag`, `submit/short_gen.sub`, and merge post-scripts) to distribute dataset generation across many independent 1-CPU sequential cluster jobs and automatically merge all `data_*/` folders and CSVs into `data/` and `results/data_parameters.csv`. Submit with `condor_submit_dag submit/workflow.dag`.

**Primary Flags:**
- `--jobs INT` *(Required)*: Number of HTCondor jobs in the DAG.
- `--samples INT` *(default: `100`)*: Sample triplets per job (total generated = `jobs × samples` per class).
- `--snr-dist {powerlaw,uniform}` *(default: `"powerlaw"`)*: SNR prior distribution (when `uniform`, `[snr-min, snr-max]` is partitioned evenly across jobs).
- `--memory STR` *(default: `"8G"`)*: RAM requested per job.
- `--disk STR` *(default: `"20G"`)*: Disk space requested per job.

**Minor / Rarely Changed Flags:**
- `--snr-min FLOAT` *(default: `8.0`)*: Global minimum SNR when `--snr-dist uniform`.
- `--snr-max FLOAT` *(default: `100.0`)*: Global maximum SNR when `--snr-dist uniform`.
- `--batch-size INT` *(default: `25`)*: Subprocess memory-recycle interval inside each Condor job.
- `--cpu INT` *(default: `1`)*: CPUs per job (`1` is recommended since jobs run sequentially).
- `--accounting-group STR` *(default: `$GWTORCH_ACCOUNTING_GROUP` or `"iucaa.gw_lens"`)*: HTCondor accounting group.
- `--accounting-group-user STR` *(default: `$GWTORCH_ACCOUNTING_GROUP_USER` or `"saqlain.afroz"`)*: HTCondor accounting user.

---

### 1.4 `generate_match_dataset_dag_gwtorch`
**What it is for:** Per-job slice worker invoked automatically by HTCondor jobs created via `generate_data_dagman_gwtorch` (rarely called directly by hand).

**Primary Flags:**
- `--num-samples INT` *(Required)*: Number of sample triplets for this job slice.
- `--job-id INT` *(default: `1`)*: 1-based job number used **only** for file index offset (`(job_id - 1) * num_samples`), never as an RNG seed.
- `--path-name STR` *(default: `"data"`)*: Slice output folder (e.g. `data_1`).
- `--snr-prior {powerlaw,uniform}` *(default: `"powerlaw"`)*: Target SNR prior distribution.

**Minor / Rarely Changed Flags:**
- `--snr-min FLOAT` *(default: `8.0`)*: Slice minimum SNR when `--snr-prior uniform`.
- `--snr-max FLOAT` *(default: `100.0`)*: Slice maximum SNR when `--snr-prior uniform`.
- `--batch-size INT` *(default: `25`)*: Subprocess memory-recycle interval.

---

## 2. Model Training CLIs

### 2.1 `cnn_train_gwtorch`
**What it is for:** Trains a **3-class** (`Lensed`, `Eccentric`, `Quasi-Circular Unlensed`) CNN (`CNN` or `SimpleCNN`) using sample-ID-grouped splits (zero paired-triplet leakage), restores the best validation-loss epoch, saves `models/<model-file-name>.pth` + `models/<model-file-name>_split.json`, and outputs ROC/confusion/loss plots to `results/<Model>_results/`.

**Primary Flags:**
- `--model {CNN,SimpleCNN}` *(default: `"CNN"`)*: CNN architecture.
- `--path-name STR` *(default: `"data"`)*: Dataset directory.
- `--epochs INT` *(default: `20`)*: Number of training epochs.
- `--batch-size INT` *(default: `512`)*: Mini-batch size.
- `--lr FLOAT` *(default: `3e-5`)*: AdamW learning rate.
- `--model-file-name STR` *(default: `"cnn_model"`)*: Output checkpoint stem under `models/`.

**Minor / Rarely Changed Flags:**
- `--use-kfold` *(flag, default: `False`)*: Run grouped K-fold cross-validation instead of a single 70/15/15 split.
- `--k-folds INT` *(default: `5`)*: Number of folds when `--use-kfold` is set.
- `--resume` *(flag, default: `False`)*: Warm-start from an existing `models/<model-file-name>.pth` checkpoint instead of training from scratch.
- `--dropout FLOAT` *(default: `0.2`)*: Dropout probability.
- `--gamma FLOAT` *(default: `0.7`)*: `StepLR` learning-rate decay factor applied every 5 epochs.
- `--seed INT` *(default: `42`)*: Random seed for reproducible grouped splits and weight initialization.

---

### 2.2 `transformer_train_gwtorch`
**What it is for:** Trains a **3-class** (`Lensed`, `Eccentric`, `Quasi-Circular Unlensed`) Vision Transformer (`ViT`, `ViTLinear` [Linformer], or `CvT`), restoring the best validation checkpoint and saving weights + `_split.json` to `models/` and plots/reports to `results/<Model>_results/`.

**Primary Flags:**
- `--model {ViT,ViTLinear,CvT}` *(default: `"ViT"`)*: Transformer architecture.
- `--path-name STR` *(default: `"data"`)*: Dataset directory.
- `--epochs INT` *(default: `20`)*: Number of training epochs.
- `--batch-size INT` *(default: `512`)*: Mini-batch size.
- `--lr FLOAT` *(default: `3e-5`)*: AdamW learning rate.
- `--model-file-name STR` *(default: `"vit_model"`)*: Output checkpoint stem under `models/`.

**Minor / Rarely Changed Flags:**
- `--use-kfold` *(flag, default: `False`)*: Run grouped K-fold cross-validation.
- `--k-folds INT` *(default: `5`)*: Number of folds when `--use-kfold` is set.
- `--resume` *(flag, default: `False`)*: Warm-start from existing checkpoint if present.
- `--dropout FLOAT` *(default: `0.2`)*: Dropout probability.
- `--gamma FLOAT` *(default: `0.7`)*: `StepLR` decay factor every 5 epochs.
- `--seed INT` *(default: `42`)*: Random seed for splits and model init.

---

### 2.3 `binary_cnn_train_gwtorch`
**What it is for:** Trains a **2-class binary** (`Lensed` vs `Eccentric`) CNN (`CNN` or `SimpleCNN`). Saves checkpoint as `models/Binary_<model-file-name>.pth` (+ `_split.json`) and evaluation artifacts under `results/Binary_<Model>_results/`.

**Primary Flags:**
- `--model {CNN,SimpleCNN}` *(default: `"CNN"`)*: CNN architecture.
- `--path-name STR` *(default: `"data"`)*: Dataset directory (automatically uses only `lensed/` and `eccentric/`).
- `--epochs INT` *(default: `20`)*: Number of training epochs.
- `--batch-size INT` *(default: `512`)*: Mini-batch size.
- `--lr FLOAT` *(default: `3e-5`)*: AdamW learning rate.
- `--model-file-name STR` *(default: `"cnn_model_binary"`)*: Checkpoint stem (`Binary_` is prepended automatically if not already present).

**Minor / Rarely Changed Flags:**
- `--resume` *(flag, default: `False`)*: Warm-start from existing checkpoint.
- `--dropout FLOAT` *(default: `0.2`)*: Dropout probability.
- `--gamma FLOAT` *(default: `0.7`)*: `StepLR` decay factor every 5 epochs.
- `--seed INT` *(default: `42`)*: Random seed for splits and model init.

---

### 2.4 `binary_transformer_train_gwtorch`
**What it is for:** Trains a **2-class binary** (`Lensed` vs `Eccentric`) Vision Transformer (`ViT`, `ViTLinear`, or `CvT`). Saves checkpoint as `models/Binary_<model-file-name>.pth` (+ `_split.json`) and evaluation artifacts under `results/Binary_<Model>_results/`.

**Primary Flags:**
- `--model {ViT,ViTLinear,CvT}` *(default: `"ViT"`)*: Transformer architecture.
- `--path-name STR` *(default: `"data"`)*: Dataset directory (uses `lensed/` and `eccentric/`).
- `--epochs INT` *(default: `20`)*: Number of training epochs.
- `--batch-size INT` *(default: `512`)*: Mini-batch size.
- `--lr FLOAT` *(default: `3e-5`)*: AdamW learning rate.
- `--model-file-name STR` *(default: `"transformer_model_binary"`)*: Checkpoint stem (`Binary_` prepended automatically).

**Minor / Rarely Changed Flags:**
- `--resume` *(flag, default: `False`)*: Warm-start from existing checkpoint.
- `--dropout FLOAT` *(default: `0.2`)*: Dropout probability.
- `--gamma FLOAT` *(default: `0.7`)*: `StepLR` decay factor every 5 epochs.
- `--seed INT` *(default: `42`)*: Random seed for splits and model init.

---

### 2.5 `generate_training_condor_gwtorch`
**What it is for:** Creates an **HTCondor submit file** (`submit/<model_subtype>_train.sub` or `submit/binary_<model_subtype>_train.sub`) to run any of the four training CLIs on an HTCondor cluster node.

**Primary Flags:**
- `--model {cnn,transformer}` *(Required)*: Model family.
- `--model-subtype {CNN,SimpleCNN,ViT,ViTLinear,CvT}` *(Required)*: Specific architecture matching `--model`.
- `--classification-scheme {binary,multi-class}` *(Required)*: `binary` or `multi-class`.
- `--data-file-path STR` *(default: `"data"`)*: Dataset directory path.
- `--epochs INT` *(default: `50`)*: Number of training epochs.
- `--batch-size INT` *(default: `512`)*: Training batch size.
- `--gpus INT` *(default: `1`)*: Number of GPUs to request (`0` for CPU-only).
- `--memory STR` *(default: `"20G"`)*: RAM request.

**Minor / Rarely Changed Flags:**
- `--cpu INT` *(default: `5`)*: CPU cores requested for DataLoader workers.
- `--disk STR` *(default: `"20G"`)*: Disk request.
- `--accounting-group STR` *(default: `$GWTORCH_ACCOUNTING_GROUP` or `"iucaa.gw_lens"`)*: HTCondor accounting group.
- `--accounting-group-user STR` *(default: `$GWTORCH_ACCOUNTING_GROUP_USER` or `"saqlain.afroz"`)*: HTCondor accounting user.

---

## 3. Inference & Interpretability CLIs

> **How `--eval-split` works across all inference tools:**
> - `auto` *(default)*: Checks `models/<checkpoint>_split.json`. If `--path-name` is the **same directory used for training**, it evaluates **only on the held-out 15% test split** (preventing train/val leakage). If `--path-name` is a **separate standalone test directory** (e.g. `--path-name test_data`), it automatically evaluates on **100% of files** in that directory.
> - `test` / `val` / `all`: Explicitly forces evaluation on the 15% test split, 15% validation split, or 100% of `--path-name`.

### 3.1 `cnn_inference_gwtorch`
**What it is for:** Evaluates a trained 3-class or binary `CNN` / `SimpleCNN` checkpoint, saving ROC curves, confusion matrix, classification report, and misclassified sample list to `<results-dir>/<Model>_results/` (or `Binary_<Model>_results/`). Auto-detects `CNN` vs `SimpleCNN` and `2` vs `3` classes directly from the checkpoint weights.

**Primary Flags:**
- `--model-path STR` *(default: `"cnn_model.pth"`)*: Checkpoint filename in `./models/` or direct path to `.pth`.
- `--model {CNN,SimpleCNN}` *(default: `"CNN"`)*: CNN architecture (auto-detected if mismatched).
- `--path-name STR` *(default: `"data"`)*: Dataset directory to evaluate.
- `--num-classes {2,3}` *(default: `3`)*: Output classes in checkpoint (auto-detected if mismatched).
- `--eval-split {auto,test,val,all}` *(default: `"auto"`)*: Evaluation subset selection.

**Minor / Rarely Changed Flags:**
- `--results-dir STR` *(default: `"inference_results"`)*: Root directory for inference outputs.
- `--batch-size INT` *(default: `512`)*: Inference batch size.
- `--seed INT` *(default: `42`)*: Fallback split seed if no `_split.json` manifest exists.

---

### 3.2 `transformer_inference_gwtorch`
**What it is for:** Evaluates a trained 3-class or binary `ViT`, `ViTLinear`, or `CvT` checkpoint, saving ROC curves, confusion matrix, classification report, misclassified file list, and optional **$\ln B$-filtered confusion matrices** to `<results-dir>/<Model>_results/` (or `Binary_<Model>_results/`).

**Primary Flags:**
- `--model {ViT,ViTLinear,CvT}` *(default: `"ViT"`)*: Transformer architecture matching the checkpoint.
- `--model-path STR` *(default: `"vit_model.pth"`)*: Checkpoint filename in `./models/` or direct path to `.pth`.
- `--path-name STR` *(default: `"data"`)*: Dataset directory to evaluate.
- `--num-classes {2,3}` *(default: `3`)*: `3` for multi-class, `2` for binary.
- `--eval-split {auto,test,val,all}` *(default: `"auto"`)*: Evaluation subset selection.
- `--lnB-min FLOAT` *(default: `None`)*: Optional minimum $\ln B$ cutoff for an extra filtered confusion matrix.
- `--lnB-max FLOAT` *(default: `None`)*: Optional maximum $\ln B$ cutoff for an extra filtered confusion matrix.

**Minor / Rarely Changed Flags:**
- `--meta-csv STR` *(default: `None`, auto-discovered from `--path-name`)*: Custom path to `*_parameters.csv` if stored in a non-standard location.
- `--results-dir STR` *(default: `"inference_results"`)*: Root directory for inference outputs.
- `--batch-size INT` *(default: `512`)*: Inference batch size.
- `--seed INT` *(default: `42`)*: Fallback split seed if no `_split.json` manifest exists.

---

### 3.3 `cnn_gradcam_gwtorch`
**What it is for:** Generates Grad-CAM spatial saliency overlays (`Input | Grad-CAM | Overlay`) for correctly classified samples from a trained `CNN` or `SimpleCNN` checkpoint (`<results-dir>/<Model>_results/GradCAM_Maps/`).

**Primary Flags:**
- `--model {CNN,SimpleCNN}` *(default: `"CNN"`)*: CNN architecture.
- `--model-path STR` *(default: `"cnn_model.pth"`)*: Checkpoint filename in `./models/` or direct path.
- `--path-name STR` *(default: `"data"`)*: Dataset directory.
- `--num-classes {2,3}` *(default: `3`)*: `3` for multi-class, `2` for binary.
- `--samples-per-class INT` *(default: `1`)*: Number of correctly classified samples per class to visualize.

**Minor / Rarely Changed Flags:**
- `--eval-split {auto,test,val,all}` *(default: `"auto"`)*: Dataset subset to search for samples.
- `--results-dir STR` *(default: `"inference_results"`)*: Output root directory.
- `--flip-x` / `--no-flip-x` *(default: `--no-flip-x`)*: Flip spectrogram vertically before Grad-CAM.
- `--batch-size INT` *(default: `128`)*: Batch size while scanning for correctly classified samples.
- `--seed INT` *(default: `42`)*: Random seed.

---

### 3.4 `transformer_gradcam_gwtorch`
**What it is for:** Prints an evaluation classification report and saves Grad-CAM heatmap overlays (up to 3 correctly classified samples per class) for `ViT`, `ViTLinear`, or `CvT` (`<results-dir>/<Model>_results/GradCAM_Maps/`).

**Primary Flags:**
- `--model {ViT,ViTLinear,CvT}` *(default: `"ViT"`)*: Transformer architecture.
- `--model-path STR` *(default: `"vit_model.pth"`)*: Checkpoint filename in `./models/` or direct path.
- `--path-name STR` *(default: `"data"`)*: Dataset directory.
- `--num-classes {2,3}` *(default: `3`)*: `3` for multi-class, `2` for binary.

**Minor / Rarely Changed Flags:**
- `--eval-split {auto,test,val,all}` *(default: `"auto"`)*: Dataset subset to evaluate/visualize.
- `--results-dir STR` *(default: `"inference_results"`)*: Output root directory.
- `--batch-size INT` *(default: `32`)*: Batch size.
- `--seed INT` *(default: `42`)*: Random seed.

---

### 3.5 `transformer_attention_gwtorch`
**What it is for:** Extracts last-layer `[CLS]`-to-patch self-attention maps (including exact low-rank projected attention for `ViTLinear` Linformer) and saves `Input GW | Transformer Attention | Overlay` figures for correctly classified samples (`<results-dir>/<Model>_results/Attention_Maps/`).

**Primary Flags:**
- `--model {ViT,ViTLinear}` *(default: `"ViT"`)*: Attention-compatible Transformer architecture.
- `--model-path STR` *(default: `"vit_model.pth"`)*: Checkpoint filename in `./models/` or direct path.
- `--path-name STR` *(default: `"data"`)*: Dataset directory.
- `--num-classes {2,3}` *(default: `3`)*: `3` for multi-class, `2` for binary.
- `--samples-per-class INT` *(default: `1`)*: Number of correctly classified samples per class to render.

**Minor / Rarely Changed Flags:**
- `--eval-split {auto,test,val,all}` *(default: `"auto"`)*: Dataset subset to search for samples.
- `--results-dir STR` *(default: `"inference_results"`)*: Output root directory.
- `--alpha FLOAT` *(default: `0.45`)*: Attention heatmap overlay opacity in `[0, 1]`.
- `--flip-x` / `--no-flip-x` *(default: `--no-flip-x`)*: Flip spectrogram vertically before plotting.
- `--batch-size INT` *(default: `128`)*: Batch size while scanning samples.
- `--seed INT` *(default: `42`)*: Random seed.
