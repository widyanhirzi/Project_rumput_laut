# Downloadable File Inventory & Reuse License

**License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) for all dataset images, metadata, and quantitative tables; **MIT License** for Python scripts.

## 1. Zenodo Dataset Record (`10.5281/zenodo.24237160` — Update to Version 3)

| File / Directory | Format | Records / Files | Uncompressed / Archive Size | Description |
| :--- | :--- | :---: | :---: | :--- |
| `metadata.csv` | CSV (UTF-8) | 4,347 rows × 17 cols | ~0.88 MB | Master image-level manifest covering all 3,412 retained and 935 excluded (`Deleted`) captures with unambiguous `Specimen_ID`, `Session`, `Collection_Island`, `Village`, `Raw_Path`, `Processed_Path`, and `Mixed_Path`. |
| `data_raw.7z` | 7-Zip archive (`.CR2`, `.JPG`) | 4,347 raw files (1,488 `.CR2` + 2,859 `.JPG`) | 44,897,989,859 bytes (~44.90 GB) | Complete unprocessed full-resolution camera captures organized under `Kappaphycus_alvarezii_raw/<class>/` (2,621 files) and `Kappaphycus_striatum_raw/<class>/` (1,726 files). |
| `Kappaphycus_alvarezii_datasets/` | Directory (`640×640` RGB `.jpg`) | 1,962 images (351 specimens) | ~188 MB | Curated *K. alvarezii* images partitioned into `train/` (1,570), `val/` (196), and `test/` (196) across `healthy/`, `ice-ice/`, and `algae_infection/`. |
| `Kappaphycus_striatum_datasets/` | Directory (`640×640` RGB `.jpg`) | 1,450 images (267 specimens) | ~139 MB | Curated *K. striatum* images partitioned into `train/` (1,160), `val/` (146), and `test/` (144) across `healthy/`, `ice-ice/`, and `algae_infection/`. |
| `mixed_datasets/` | Directory (`640×640` RGB `.jpg`) | 3,412 images (618 specimens) | ~327 MB | Merged configuration combining the exact same splits from both species with `alvarezii_` and `striatum_` filename prefixes (`train/`=2,730, `val/`=342, `test/`=340). |

> **Note before uploading Zenodo v3:** Replace the root `metadata.csv` inside `Seaweed_disease_classification_datasets.zip` with the upgraded 17-column `metadata.csv`, remove the stray duplicate `Kappaphycus_striatum_datasets/detail_dataset_english.csv`, and compute final SHA-256 checksums via `Get-FileHash -Algorithm SHA256 <file>`.

## 2. Companion Code & Benchmark Repository (Archive Fixed Release via GitHub–Zenodo DOI)

| Path | Description |
| :--- | :--- |
| `metadata.csv` | Identical 4,347-row authoritative manifest mirrored from Zenodo for direct script execution. |
| `CR2_to_jpg_resize.py` | Stage 1–2 `.CR2` RAW conversion (`rawpy`) and `640 × 640` Lanczos resizing (`Pillow`) with manifest filtering and collision guard. |
| `content_features.py`, `dataset_matcher.py`, `generate_dataset_csv.py` | Stage 3 MD5 edge-block duplicate hashing and `32×32`/`96×96` z-normalized grayscale cross-correlation (`>= 0.97`) provenance matcher. |
| `split_dataset_specimen.py` | Stage 4 stratified specimen-level 80:10:10 optimizer (`seed=56`, 3,000 greedy trials) with zero-leakage assertions. |
| `create_mixed_dataset.py` | Species-prefixed merger producing `mixed_datasets`. |
| `train.py`, `predict.py` | YOLOv11n-cls baseline training (`yolo11n-cls.yaml`, `seed=42`) and evaluation pipeline exporting `per_image_predictions.csv`. |
| `reproduce_manuscript_tables.py` | Script regenerating all machine-readable quantitative CSV tables under `tables_source_data/`. |
| `tables_source_data/*.csv` | Machine-readable CSVs underlying Tables 1, 2, 4, 6, 7, exclusion counts by species/class, confounder distributions, and stratified CR2/JPG & island test accuracies. |
| `runs/classify/*/` | Training configurations (`args.yaml`), epoch logs (`results.csv`), training curves, and `weights/best.pt` & `weights/last.pt` for all three configurations. |
| `results/` | Confusion matrices, `metrics_summary.txt`, `per_class_report.csv`, and image-level test predictions (`test_predictions_all_configurations.csv` and per-run `per_image_predictions.csv`). |
| `requirements.txt`, `LICENSE`, `README.md` | Pinned Python package versions, explicit CC BY 4.0 / MIT licenses, metadata dictionary, and CLI workflow commands. |
