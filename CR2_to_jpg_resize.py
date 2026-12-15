"""
Stage 1 & Stage 2 Preprocessing Pipeline: RAW (.CR2) Conversion and 640x640 Lanczos Resizing.

Converts Canon EOS 750D raw captures (.CR2) and in-camera JPEG captures (.JPG)
to standardized 640 x 640 RGB JPEG images (quality=95).

Notes on folder naming & manifest filtering:
- During initial Indonesian field logging, raw class folders were named:
    BULU_KUCING -> algae_infection
    SAKIT       -> ice-ice
    SEHAT       -> healthy
  In the released data_raw archive, directories already use the standardized English
  class names (algae_infection, healthy, ice-ice). Both naming schemes are supported.
- When --manifest metadata.csv is supplied (default), only the 3,412 retained rows
  (Train/Val/Test != 'Deleted') are converted to their unique Processed_Path targets,
  preventing any filename stem collision between retained and excluded (.CR2 vs .JPG)
  captures from different SD-card batches.
"""

import argparse
from pathlib import Path
import pandas as pd
import rawpy
from PIL import Image

FOLDER_MAP = {
    "bulu_kucing": "algae_infection",
    "sakit": "ice-ice",
    "sehat": "healthy",
    "algae_infection": "algae_infection",
    "ice-ice": "ice-ice",
    "healthy": "healthy",
}


def decode_and_resize(src_path: Path, target_size=(640, 640)) -> Image.Image:
    """Decode .CR2 via explicit rawpy default parameters or open .JPG in RGB, then resize via Lanczos."""
    ext = src_path.suffix.lower()
    if ext == ".cr2":
        with rawpy.imread(str(src_path)) as raw:
            # Explicit statement of standard rawpy/LibRaw default parameters:
            # 8-bit sRGB output, auto brightness enabled (1% clipping), BT.709 gamma (2.222, 4.5),
            # default LibRaw white balance coefficients (use_camera_wb=False, use_auto_wb=False).
            rgb_array = raw.postprocess(
                use_camera_wb=False,
                use_auto_wb=False,
                no_auto_bright=False,
                auto_bright_thr=0.01,
                output_color=rawpy.ColorSpace.sRGB,
                output_bps=8,
                gamma=(2.222, 4.5),
            )
        img = Image.fromarray(rgb_array)
    else:
        img = Image.open(str(src_path))
        if img.mode != "RGB":
            img = img.convert("RGB")

    return img.resize(target_size, Image.Resampling.LANCZOS)


def process_from_manifest(raw_root: Path, output_root: Path, manifest_csv: Path,
                          target_size=(640, 640), quality=95, include_deleted=False):
    df = pd.read_csv(manifest_csv)
    if not include_deleted:
        df = df[df["Train/Val/Test"] != "Deleted"].copy()

    print(f"Processing {len(df)} images listed in {manifest_csv.name} (include_deleted={include_deleted})...")
    ok, missing = 0, 0
    seen_targets = set()

    for _, row in df.iterrows():
        src = raw_root / row["Raw_Path"]
        if not src.exists():
            print(f"  [MISSING] {src}")
            missing += 1
            continue

        if row["Train/Val/Test"] != "Deleted" and str(row.get("Processed_Path", "NA")) != "NA":
            # Write into unsplit class folder (<species>_processed/<class>/<filename>.jpg)
            # or directly into split folder depending on workflow
            proc_rel = Path(row["Processed_Path"])
            out_path = output_root / proc_rel
        else:
            # Disambiguate excluded files if --include-deleted is explicitly requested
            ext_tag = row["File Type"].lower()
            stem = Path(row["File Name"]).stem
            sp_dir = "Kappaphycus_alvarezii_deleted" if "alvarezii" in row["Species"] else "Kappaphycus_striatum_deleted"
            out_path = output_root / sp_dir / row["Class"] / f"{stem}_{ext_tag}_no{row['No']}.jpg"

        if out_path in seen_targets:
            raise RuntimeError(f"Collision prevented on output path: {out_path}")
        seen_targets.add(out_path)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        img_resized = decode_and_resize(src, target_size=target_size)
        img_resized.save(out_path, "JPEG", quality=quality)
        ok += 1

    print(f"Completed: {ok} converted, {missing} missing.")


def process_directory(input_dir: Path, output_dir: Path, target_size=(640, 640), quality=95):
    """Fallback directory-mode conversion when no manifest CSV is provided."""
    written = {}
    for file_path in sorted(input_dir.rglob("*")):
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        if ext not in (".cr2", ".jpg", ".jpeg"):
            continue

        rel_parts = list(file_path.relative_to(input_dir).parts)
        rel_parts = [FOLDER_MAP.get(p.lower(), p) for p in rel_parts]
        rel_path = Path(*rel_parts).with_suffix(".jpg")
        out_path = output_dir / rel_path

        if out_path in written:
            # Disambiguate colliding .CR2 and .JPG stems instead of silently overwriting
            out_path = out_path.with_name(f"{file_path.stem}_{ext.lstrip('.')}.jpg")

        written[out_path] = file_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img_resized = decode_and_resize(file_path, target_size=target_size)
        img_resized.save(out_path, "JPEG", quality=quality)


def parse_args():
    parser = argparse.ArgumentParser(description="Convert Canon CR2/JPG captures to 640x640 RGB JPEG.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data_raw"),
                        help="Root directory of unpacked data_raw archive (or single raw species folder).")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                        help="Output root directory.")
    parser.add_argument("--manifest", type=Path, default=Path("metadata.csv"),
                        help="Path to metadata.csv manifest (pass '' to run in raw directory scan mode).")
    parser.add_argument("--size", type=int, nargs=2, default=[640, 640], metavar=("W", "H"),
                        help="Target resize dimensions (default: 640 640).")
    parser.add_argument("--quality", type=int, default=95, help="Output JPEG quality (default: 95).")
    parser.add_argument("--include-deleted", action="store_true", default=False,
                        help="Also convert rows marked Deleted into separate *_deleted folders.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    size_tuple = (args.size[0], args.size[1])
    if str(args.manifest) and args.manifest.exists():
        process_from_manifest(
            args.raw_dir, args.output_dir, args.manifest,
            target_size=size_tuple, quality=args.quality, include_deleted=args.include_deleted
        )
    else:
        process_directory(args.raw_dir, args.output_dir, target_size=size_tuple, quality=args.quality)
