# Seaweed Condition Classification Dataset & Benchmark (*Kappaphycus alvarezii* and *Kappaphycus striatum*)

Reproducible preprocessing, specimen-level stratified data splitting, and baseline **YOLOv11n-cls** evaluation code accompanying the *Data in Brief* article:

> **Image Data of *Kappaphycus alvarezii* and *Kappaphycus striatum* for Automated Seaweed Health Monitoring in Aquaculture**

---

## 📌 Overview

This repository accompanies the public Zenodo dataset archive (`Seaweed_disease_classification_datasets.zip` and `data_raw.7z`), providing **3,412 curated `640 × 640` RGB JPG images** from **618 distinct physical thallus specimens** (curated from **4,347 raw captures** across **674 raw physical specimens**) across two commercially cultivated carrageenan-producing red seaweeds in East Nusa Tenggara, Indonesia (Timor Island and Rote Island):

- **`healthy`** — Intact, firm thallus with normal green or brown/yellowish-brown cultivar pigmentation and no visible bleaching, decay, or excessive epiphyte attachment.
- **`ice-ice`** — Macroscopic visual symptoms of the ice-ice syndrome (localized stark white depigmentation/bleaching, tissue softening, and loss of structural integrity; visually assessed without microbiological confirmation).
- **`algae_infection`** — Macroscopic infestation by fine, dark-brownish hair-like **filamentous epiphytes (*Neosiphonia*-like)** attached to the thallus and branches without ice-ice bleaching (visually assessed without microscopic taxonomic confirmation).

Three dataset configurations are provided:
1. **`Kappaphycus_alvarezii_datasets`** — 1,962 retained images from 351 physical specimens (curated from 2,621 raw captures across 398 raw specimens).
2. **`Kappaphycus_striatum_datasets`** — 1,450 retained images from 267 physical specimens (curated from 1,726 raw captures across 276 raw specimens).
3. **`mixed_datasets`** — Merged configuration combining the exact same 3,412 retained images (618 physical specimens) using species prefixes (`alvarezii_` and `striatum_`) to prevent filename collisions.

---

## 📋 Authoritative Metadata Manifest (`metadata.csv`) & Dictionary

**`metadata.csv`** (4,347 rows, one per original camera capture) is the **single authoritative manifest** used across the manuscript, Zenodo dataset record, and this repository.

### Metadata Dictionary

| Column | Type / Format | Permitted Values / Example | Description & Missing-Value Convention |
| :--- | :--- | :--- | :--- |
| `No` | Integer (`1–4347`) | `1`, `4`, `4347` | Sequential row index across all 4,347 raw captures. |
| `Specimen_ID` | String (`KA_NNN` / `KS_NNN`) | `KA_001`–`KA_398`, `KS_001`–`KS_276` | **Unambiguous physical specimen identifier** (674 raw specimens; 618 with >=1 retained image). Disambiguates every physical thallus by species, session date, collection island, and condition class. |
| `Legacy_Sample_ID` | Integer (`1–666`) | `1`–`403` (*K. alvarezii*), `404`–`666` (*K. striatum*) | Original sequential batch counter assigned during SD-card folder transfer (26 numbers discarded prior to cataloging; 33 numbers reused across separate SD-card batches/dates/islands and resolved via `Specimen_ID`). |
| `Species` | String | `Kappaphycus alvarezii`, `Kappaphycus striatum` | Seaweed species identified from macroscopic thallus morphology on species-segregated farm lines. |
| `Class` | String | `healthy`, `ice-ice`, `algae_infection` | Macroscopic single-label visual condition class agreed by two domain validators. |
| `Session` | Integer (`1–7`) | `1` to `7` | Studio photography session index (`1`=21 May, `2`=29 May, `3`=6 Jun, `4`=12 Jun, `5`=17 Jun, `6`=19 Jun, `7`=20 Jun 2026). |
| `Capture Date` | Datetime (`DD/MM/YYYY HH.MM`) | `21/05/2026 20.52` | Genuine camera EXIF `DateTimeOriginal` timestamp in local time (WITA, UTC+8). |
| `Collection_Island` | String | `Timor`, `Rote` | Island of origin where the specimen was harvested prior to transport to the centralized indoor tabletop studio. |
| `Village` | String | `Oenggaek`, `Nemberala`, `Oelolot`, or `Pooled (<Village A>, <Village B>)` | Exact village when only one village on that island was sampled in that session (Sessions 5–7 on Rote), or the two pooled villages sampled in that session-island batch (individual image-level village tags were not recorded separately within two-village island batches). |
| `File Name` | String | `IMG_0464.CR2`, `IMG_0462.JPG` | Original camera filename inside `data_raw.7z`. |
| `File Type` | String | `CR2`, `JPG` | Native camera capture format (`CR2` = 14-bit Canon RAW, 1,488 raw / 935 retained; `JPG` = 8-bit in-camera JPEG, 2,859 raw / 2,477 retained). |
| `Resolution` | String (`W x H`) | `6024 x 4022`, `6000 x 3368`, `6000 x 4000` | Native pixel dimensions prior to resizing (`6024 x 4022` for all 1,488 `CR2` files [3:2]; `6000 x 3368` for 2,854 `JPG` files [~16:9]; `6000 x 4000` for 5 `JPG` files captured in `A+` auto mode [3:2]). |
| `Train/Val/Test` | String | `train`, `val`, `test`, `Deleted` | Dataset partition assignment. **`Deleted`** indicates that the image was excluded during Stage 3 quality screening and is absent from the curated `640 × 640` folders (but preserved in `data_raw.7z`). |
| `Description` | String | `-`, `poor visual discriminability`, `duplicate`, `motion blur or out-of-focus blur` | Quality-control status. **`-`** indicates a retained image (`train`/`val`/`test`); excluded (`Deleted`) rows state the primary exclusion reason. |
| `Raw_Path` | Relative path | `Kappaphycus_alvarezii_raw/algae_infection/IMG_0464.CR2` | Exact relative path of the unprocessed capture inside `data_raw.7z` (present for all 4,347 rows). |
| `Processed_Path` | Relative path or `NA` | `Kappaphycus_alvarezii_datasets/test/algae_infection/IMG_0464.jpg` | Exact relative path of the `640 × 640` RGB JPG in the species-specific dataset (`NA` for `Deleted` rows; 3,412 unique paths). |
| `Mixed_Path` | Relative path or `NA` | `mixed_datasets/test/algae_infection/alvarezii_IMG_0464.jpg` | Exact relative path of the prefixed `640 × 640` RGB JPG in `mixed_datasets` (`NA` for `Deleted` rows; 3,412 unique paths). |

### End-to-End File Mapping Example

Row `No = 4` in `metadata.csv` links all archive levels unambiguously:
- **Raw full-resolution capture (`data_raw.7z`)**: `Kappaphycus_alvarezii_raw/algae_infection/IMG_0464.CR2` (`6024 x 4022`, captured `21/05/2026 20.52`, Session `1`, `Collection_Island = Timor`, `Specimen_ID = KA_001`, `Legacy_Sample_ID = 1`)
- **Species-specific processed file (`640 × 640` JPG)**: `Kappaphycus_alvarezii_datasets/test/algae_infection/IMG_0464.jpg`
- **Merged dataset file (`640 × 640` JPG)**: `mixed_datasets/test/algae_infection/alvarezii_IMG_0464.jpg`
- **Test set benchmark prediction (`results/test_predictions_all_configurations.csv`)**: linked directly via `Dataset_Path` and `Specimen_ID = KA_001`.

---

## 🔬 Dataset Distribution (Approximate 80 : 10 : 10 Specimen-Level Split)

Because all photographs of a physical specimen (`Specimen_ID`) are kept together as an indivisible group (`split_dataset_specimen.py`, `seed=56`, 3,000 random-permutation greedy optimization trials minimizing `img_loss + 0.1 * spec_loss`), class-level split proportions are **approximately** `80% : 10% : 10%` while guaranteeing strict zero specimen overlap across `train`, `val`, and `test`:

### 1. *Kappaphycus alvarezii* (`Kappaphycus_alvarezii_datasets`)
| Class | Train Images (Specimens) | Val Images (Specimens) | Test Images (Specimens) | Total Images (Specimens) |
| :--- | :---: | :---: | :---: | :---: |
| `healthy` | 648 (108; 80.0%) | 81 (14; 10.0%) | 81 (13; 10.0%) | **810 (135)** |
| `ice-ice` | 230 (52; 80.1%) | 29 (7; 10.1%) | 28 (6; 9.8%) | **287 (65)** |
| `algae_infection` | 692 (121; 80.0%) | 86 (15; 9.9%) | 87 (15; 10.1%) | **865 (151)** |
| **Total** | **1,570 (281; 80.0%)** | **196 (36; 10.0%)** | **196 (34; 10.0%)** | **1,962 (351)** |

### 2. *Kappaphycus striatum* (`Kappaphycus_striatum_datasets`)
| Class | Train Images (Specimens) | Val Images (Specimens) | Test Images (Specimens) | Total Images (Specimens) |
| :--- | :---: | :---: | :---: | :---: |
| `healthy` | 294 (63; 79.9%) | 37 (9; 10.1%) | 37 (8; 10.1%) | **368 (80)** |
| `ice-ice` | 405 (63; 80.0%) | 51 (8; 10.1%) | 50 (9; 9.9%) | **506 (80)** |
| `algae_infection` | 461 (86; 80.0%) | 58 (10; 10.1%) | 57 (11; 9.9%) | **576 (107)** |
| **Total** | **1,160 (212; 80.0%)** | **146 (27; 10.1%)** | **144 (28; 9.9%)** | **1,450 (267)** |

### 3. Merged Configuration (`mixed_datasets`)
| Class | Train Images (Specimens) | Val Images (Specimens) | Test Images (Specimens) | Total Images (Specimens) |
| :--- | :---: | :---: | :---: | :---: |
| `healthy` | 942 (171; 80.0%) | 118 (23; 10.0%) | 118 (21; 10.0%) | **1,178 (215)** |
| `ice-ice` | 635 (115; 80.1%) | 80 (15; 10.1%) | 78 (15; 9.8%) | **793 (145)** |
| `algae_infection` | 1,153 (207; 80.0%) | 144 (25; 10.0%) | 144 (26; 10.0%) | **1,441 (258)** |
| **Total** | **2,730 (493; 80.0%)** | **342 (63; 10.0%)** | **340 (62; 10.0%)** | **3,412 (618)** |

---

## 📊 Baseline YOLOv11n-cls Benchmark Details & Evaluation

- **Initialization**: Trained **from scratch (random weight initialization)** by loading the architecture YAML (`yolo11n-cls.yaml`) in Ultralytics `v8.4.123` (`seed=42`, `AdamW`, `lr0=0.01`, `lrf=0.01`, `batch=32`, `imgsz=224`, `epochs=300`, `patience=50`, `amp=True`).
- **Checkpoint selection**: `best.pt` saved at maximum validation fitness `(top1_acc + top5_acc) / 2` on `val` (equivalent to maximum validation top-1 accuracy for 3 classes: epoch 187 for `Mixed`, epoch 213 for *K. alvarezii*, epoch 188 for *K. striatum*).
- **Effective training augmentations (`ultralytics.data.augment.classify_augmentations`)**: `RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(3/4, 4/3), bilinear)`, `RandomHorizontalFlip(p=0.5)`, `RandAugment(num_ops=2, magnitude=9)` (`auto_augment='randaugment'`, which supersedes separate HSV `ColorJitter` and detection-only `degrees`/`translate` parameters), `[0, 1]` tensor scaling, and `RandomErasing(p=0.4)`.
- **Metric averaging**: Unweighted **macro-averaging** (`average='macro'`) across the three classes (`algae_infection`, `healthy`, `ice-ice`), accompanied by 95% stratified specimen-cluster bootstrap confidence intervals (5,000 resamples):

| Evaluation Setting | Test Images (Specimens) | Accuracy % (95% CI) | Macro Precision % | Macro Recall % | Macro F1 % (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mixed model (All test)** | 340 (62) | **91.76%** `[86.01, 96.35]` | 91.59% | 89.53% | **90.28%** `[82.39, 95.82]` |
| **Mixed model (*K. alvarezii* test subset)** | 196 (34) | **91.33%** `[82.83, 97.65]` | 88.33% | 86.02% | **87.02%** `[73.20, 96.50]` |
| **Single-species *K. alvarezii* model** | 196 (34) | **90.82%** `[81.82, 97.74]` | 87.88% | 84.89% | **86.08%** `[71.85, 96.99]` |
| **Mixed model (*K. striatum* test subset)** | 144 (28) | **92.36%** `[84.50, 97.78]` | 92.13% | 92.20% | **91.68%** `[81.64, 97.57]` |
| **Single-species *K. striatum* model** | 144 (28) | **88.19%** `[78.22, 96.55]` | 88.61% | 87.96% | **87.05%** `[74.36, 96.01]` |

Image-level test predictions (with specimen IDs, source file format, island, ground-truth class, predicted class, confidence, and per-class probabilities) are provided in `results/test_predictions_all_configurations.csv` and inside each `results/predict_test_*/per_image_predictions.csv`.

---

## 📂 Repository Contents

- `metadata.csv` — Master 4,347-row image-level manifest.
- `CR2_to_jpg_resize.py` — Stage 1–2 RAW conversion (`rawpy`) and `640 × 640` Lanczos resizing (`Pillow`) with manifest filtering and stem-collision protection.
- `content_features.py` & `dataset_matcher.py` — Pixel-signature (`32 × 32` and `96 × 96` z-normalized grayscale cross-correlation, similarity `>= 0.97`, tolerance `0.002–0.003`) and MD5 edge-block hashing utilities (`generate_dataset_csv.py`) used for duplicate screening and raw-to-processed provenance verification.
- `split_dataset_specimen.py` — Stage 4 stratified specimen-level 80:10:10 splitting script (`seed=56`, 3,000 trials) with automated zero-leakage set-intersection assertions.
- `create_mixed_dataset.py` — Species-prefixed (`alvarezii_`, `striatum_`) dataset merger with zero-leakage check.
- `train.py` & `predict.py` — YOLOv11n-cls training and evaluation scripts (saves `per_image_predictions.csv`, `per_class_report.csv`, `metrics_summary.txt`, and confusion matrices).
- `reproduce_manuscript_tables.py` & `tables_source_data/` — Script and machine-readable CSV source tables reproducing all quantitative tables in the article.
- `runs/classify/*/` — Training configurations (`args.yaml`), epoch logs (`results.csv`), curves, and `weights/best.pt` & `weights/last.pt` for all three models.
- `results/` — Complete test evaluation outputs and per-image prediction CSVs.
- `requirements.txt` & `LICENSE` — Exact package versions and CC BY 4.0 / MIT licensing terms.

---

## 🚀 Reproduction Commands

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Convert retained raw captures (CR2 & JPG) to 640x640 RGB JPG using metadata.csv
python CR2_to_jpg_resize.py --raw-dir data_raw --output-dir . --manifest metadata.csv

# 3. Run specimen-level stratified 80:10:10 split (seed=56) and merge mixed_datasets
python split_dataset_specimen.py --csv metadata.csv --seed 56 --num-trials 3000
python create_mixed_dataset.py --csv-metadata metadata.csv

# 4. Train YOLOv11n-cls baseline
python train.py

# 5. Evaluate trained checkpoints on test splits and export per-image predictions
python predict.py test --model runs/classify/Kappaphycus_alvarezii_datasets_yolov11_fix/weights/best.pt --data Kappaphycus_alvarezii_datasets --manifest metadata.csv
python predict.py test --model runs/classify/Kappaphycus_striatum_datasets_yolov11_fix/weights/best.pt --data Kappaphycus_striatum_datasets --manifest metadata.csv
python predict.py test --model runs/classify/mixed_datasets_yolov11_fix/weights/best.pt --data mixed_datasets --manifest metadata.csv

# 6. Regenerate all machine-readable quantitative manuscript tables
python reproduce_manuscript_tables.py
```

---

## 📄 License

Dataset images, metadata (`metadata.csv`), and quantitative tables are licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Source scripts are released under the **MIT License** (see `LICENSE`).
