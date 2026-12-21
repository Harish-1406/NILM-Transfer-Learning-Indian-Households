# Evaluating Transfer Learning for Non-Intrusive Load Disaggregation in Indian Households

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![NILMTK](https://img.shields.io/badge/Toolkit-NILMTK-green.svg)](https://github.com/nilmtk/nilmtk)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code repository for the research paper **"Evaluating Transfer Learning for Non-Intrusive Load Disaggregation in Indian Households"**, Saveetha Engineering College (Autonomous), Chennai, India.

## 📌 Overview

Non-Intrusive Load Monitoring (NILM) disaggregates total household electricity consumption into individual appliance-level power usage using a single smart meter. While deep learning models like **seq2point CNN** perform strongly on Western datasets (**REDD**, **UK-DALE**), their applicability to Indian households—which face severe labelled data scarcity (**iAWE** provides only 1 fully labelled day across 63 appliances out of 73 days), different grid conditions (220–240V), and unique appliance signatures (e.g., inverter air conditioners)—remains underexplored.

This repository evaluates **Cross-Domain Transfer Learning (CTL)** by:
1. **Pre-training** a seq2point CNN on the US **REDD** dataset (source domain).
2. **Transferring** the convolutional weights and **fine-tuning** on the limited labelled Indian **iAWE** dataset (target domain).
3. **Comparing** CTL against an identical **Baseline** seq2point model trained from scratch on iAWE across four target appliances:
   - **Air Conditioner**
   - **Refrigerator**
   - **Geyser (Water Heater)**
   - **Washing Machine**

---

## 🏗️ Repository Structure

```text
NILM-Transfer-Learning-Indian-Households/
├── data/
│   ├── redd/                  # Place REDD .h5 file here
│   └── iawe/                  # Place iAWE .h5 file here
├── models/
│   ├── pretrained/            # REDD pre-trained weights (.h5)
│   ├── finetuned/             # CTL fine-tuned weights on iAWE (.h5)
│   └── baseline/              # From-scratch baseline weights on iAWE (.h5)
├── results/
│   ├── figures/               # Loss curves, power traces, MAE comparisons
│   └── tables/                # Metrics CSV / summary tables
├── src/
│   ├── config.py              # Hyperparameters, seeds, appliance configs
│   ├── data_loader.py         # NILMTK loading, 6s resampling, 599-windowing
│   ├── model.py               # Seq2Point CNN architecture (TensorFlow/Keras)
│   ├── metrics.py             # MAE, SAE, and ON/OFF classification metrics
│   ├── train_pretrain.py      # Step 1: Pre-train on REDD (50 epochs, lr=1e-3)
│   ├── train_ctl.py           # Step 2: Fine-tune CTL on iAWE (10 epochs, lr=1e-4)
│   ├── train_baseline.py      # Step 3: Train baseline from scratch on iAWE
│   └── evaluate.py            # Step 4: Evaluate & plot comparisons
├── requirements.txt
├── LICENSE
└── README.md
```

---

## ⚙️ Methodology & Architecture

### 1. Preprocessing (`src/data_loader.py`)
- **Toolkit:** NILMTK
- **Resampling Rate:** `6 seconds` (aligned with standard seq2point literature)
- **Window Size:** `599` aggregate samples (~1 hour context around midpoint target)
- **Normalisation:** Max-power scaling per appliance computed from the training set

### 2. Seq2Point CNN (`src/model.py`)
- **Conv1D Stack:** 5 layers with filter counts `[30, 30, 40, 50, 50]` and kernel sizes `[10, 8, 6, 5, 5]` (ReLU activation)
- **Dense Layers:** Two fully connected layers of `1024` neurons each (ReLU)
- **Output:** Single linear neuron predicting midpoint appliance power (W)

### 3. Experimental Setup (`src/config.py`)
- **Pre-training (REDD):** 50 epochs, batch size `1000`, Adam optimiser, `lr = 1e-3`
- **Fine-tuning (CTL on iAWE):** Load pre-trained weights, fine-tune 10 epochs, `lr = 1e-4`
- **Baseline (iAWE only):** Random initialisation, identical architecture & training conditions (10 epochs)
- **Reproducibility:** Fixed random seed (`42`)

---

## 📊 Illustrative Results Summary

*(Measured experimental results will replace these illustrative values once full training runs complete.)*

| Appliance | CTL MAE (W) | Baseline MAE (W) | MAE Reduction (%) | CTL SAE | Baseline SAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Air Conditioner | 52.4 | 118.3 | 55.7% | 0.0612 | 0.1984 |
| Refrigerator | 18.7 | 41.2 | 54.6% | 0.0381 | 0.1023 |
| Geyser | 44.1 | 98.7 | 55.3% | 0.0523 | 0.1731 |
| Washing Machine | 63.8 | 142.6 | 55.3% | 0.0748 | 0.2214 |
| **Average** | **44.8** | **100.2** | **55.3%** | **0.0566** | **0.1738** |

---

## 🚀 Quick Start

### 1. Clone the repository & install dependencies
```bash
git clone https://github.com/<your-username>/NILM-Transfer-Learning-Indian-Households.git
cd NILM-Transfer-Learning-Indian-Households
pip install -r requirements.txt
```

### 2. Prepare Datasets
Download the **REDD** and **iAWE** datasets in HDF5 (`.h5`) format compatible with NILMTK and place them at:
- `data/redd/redd.h5`
- `data/iawe/iawe.h5`

### 3. Run the Pipeline
```bash
# Pre-train seq2point on REDD for all target appliances
python src/train_pretrain.py --appliance "air conditioner"

# Fine-tune CTL model on iAWE
python src/train_ctl.py --appliance "air conditioner"

# Train Baseline model from scratch on iAWE
python src/train_baseline.py --appliance "air conditioner"

# Evaluate and compare MAE, SAE, and ON/OFF metrics
python src/evaluate.py --appliance "air conditioner"
```

---

## 👥 Authors

- **Dhanalakshmi J** — Department of Information Technology, Saveetha Engineering College (Autonomous), Chennai
- **Harish P K** — Department of Computer Science and Engineering, Saveetha Engineering College (Autonomous), Chennai
- **Prathiksha R** — Department of Computer Science and Engineering, Saveetha Engineering College (Autonomous), Chennai
- **Jesila Mol J** — Department of Artificial Intelligence and Data Science, Saveetha Engineering College (Autonomous), Chennai
- **Bhuvanesh K** — Department of Artificial Intelligence and Data Science, Saveetha Engineering College (Autonomous), Chennai

## 📄 Citation

```bibtex
@inproceedings{dhanalakshmi2026nilm_ctl,
  title={Evaluating Transfer Learning for Non-Intrusive Load Disaggregation in Indian Households},
  author={Dhanalakshmi, J. and Harish, P. K. and Prathiksha, R. and Jesila Mol, J. and Bhuvanesh, K.},
  booktitle={Saveetha Engineering College Research Symposium / IEEE Conference Submission},
  year={2026}
}
```
