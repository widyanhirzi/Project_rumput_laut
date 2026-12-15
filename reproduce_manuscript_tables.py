"""
Reproduce all quantitative manuscript tables directly from metadata.csv and
results/test_predictions_all_configurations.csv, exporting machine-readable CSVs
under tables_source_data/.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, precision_recall_fscore_support

BASE_DIR = Path(__file__).resolve().parent
META_CSV = BASE_DIR / "metadata.csv"
PRED_CSV = BASE_DIR / "results" / "test_predictions_all_configurations.csv"
OUT_DIR  = BASE_DIR / "tables_source_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def specimen_bootstrap_ci(sub: pd.DataFrame, n_boot: int = 5000, seed: int = 42):
    rng = np.random.RandomState(seed)
    classes = sorted(sub["True_Class"].unique())
    spec_groups = {}
    for c in classes:
        c_df = sub[sub["True_Class"] == c]
        specs = list(c_df["Specimen_ID"].unique())
        spec_to_pairs = {
            s: (
                c_df[c_df["Specimen_ID"] == s]["True_Class"].values,
                c_df[c_df["Specimen_ID"] == s]["Predicted_Class"].values,
            )
            for s in specs
        }
        spec_groups[c] = (specs, spec_to_pairs)

    accs = np.empty(n_boot)
    f1s = np.empty(n_boot)
    for b in range(n_boot):
        yt_list, yp_list = [], []
        for c in classes:
            specs, s_map = spec_groups[c]
            for s in rng.choice(specs, size=len(specs), replace=True):
                t_arr, p_arr = s_map[s]
                yt_list.append(t_arr)
                yp_list.append(p_arr)
        yt = np.concatenate(yt_list)
        yp = np.concatenate(yp_list)
        accs[b] = (yt == yp).mean() * 100
        f1s[b] = f1_score(yt, yp, labels=classes, average="macro", zero_division=0) * 100

    return np.percentile(accs, [2.5, 97.5]), np.percentile(f1s, [2.5, 97.5])


def main():
    meta = pd.read_csv(META_CSV)
    ret = meta[meta["Train/Val/Test"] != "Deleted"].copy()

    # 1. Table 1 & Table 2: Retained images & specimens per class and split
    t1_rows, t2_rows = [], []
    for cls in ["healthy", "ice-ice", "algae_infection", "Total"]:
        row1 = {"Class": cls}
        for sp_label, sp_key in [("Kappaphycus alvarezii", "Alvarezii"), ("Kappaphycus striatum", "Striatum")]:
            sub = ret[ret["Species"] == sp_label]
            if cls != "Total":
                sub = sub[sub["Class"] == cls]
            for sp_name in ["train", "val", "test"]:
                ss = sub[sub["Train/Val/Test"] == sp_name]
                row1[f"{sp_key}_{sp_name}_images"] = len(ss)
                row1[f"{sp_key}_{sp_name}_specimens"] = ss["Specimen_ID"].nunique()
                row1[f"{sp_key}_{sp_name}_pct"] = round(len(ss) / len(sub) * 100, 2)
            row1[f"{sp_key}_total_images"] = len(sub)
            row1[f"{sp_key}_total_specimens"] = sub["Specimen_ID"].nunique()
        t1_rows.append(row1)

        sub_m = ret if cls == "Total" else ret[ret["Class"] == cls]
        row2 = {"Class": cls}
        for sp_name in ["train", "val", "test"]:
            ss = sub_m[sub_m["Train/Val/Test"] == sp_name]
            row2[f"Mixed_{sp_name}_images"] = len(ss)
            row2[f"Mixed_{sp_name}_specimens"] = ss["Specimen_ID"].nunique()
            row2[f"Mixed_{sp_name}_pct"] = round(len(ss) / len(sub_m) * 100, 2)
        row2["Mixed_total_images"] = len(sub_m)
        row2["Mixed_total_specimens"] = sub_m["Specimen_ID"].nunique()
        t2_rows.append(row2)

    pd.DataFrame(t1_rows).to_csv(OUT_DIR / "table1_species_splits.csv", index=False)
    pd.DataFrame(t2_rows).to_csv(OUT_DIR / "table2_mixed_splits.csv", index=False)

    # 2. Table 4: Per-session acquisition log (Raw & Retained)
    t4_rows = []
    for ses in sorted(meta["Session"].unique()):
        s_df = meta[meta["Session"] == ses]
        dt = s_df["Capture Date"].str.split(" ").str[0].iloc[0]
        alv = s_df[s_df["Species"] == "Kappaphycus alvarezii"]
        stt = s_df[s_df["Species"] == "Kappaphycus striatum"]
        alv_r = alv[alv["Train/Val/Test"] != "Deleted"]
        stt_r = stt[stt["Train/Val/Test"] != "Deleted"]
        s_r = s_df[s_df["Train/Val/Test"] != "Deleted"]
        t4_rows.append({
            "Session": int(ses),
            "Capture_Date": dt,
            "Alvarezii_Raw_Images": len(alv),
            "Alvarezii_Raw_Specimens": alv["Specimen_ID"].nunique(),
            "Alvarezii_Retained_Images": len(alv_r),
            "Alvarezii_Retained_Specimens": alv_r["Specimen_ID"].nunique(),
            "Striatum_Raw_Images": len(stt),
            "Striatum_Raw_Specimens": stt["Specimen_ID"].nunique(),
            "Striatum_Retained_Images": len(stt_r),
            "Striatum_Retained_Specimens": stt_r["Specimen_ID"].nunique(),
            "Total_Raw_Images": len(s_df),
            "Total_Raw_Specimens": s_df["Specimen_ID"].nunique(),
            "Total_Retained_Images": len(s_r),
            "Total_Retained_Specimens": s_r["Specimen_ID"].nunique(),
        })
    pd.DataFrame(t4_rows).to_csv(OUT_DIR / "table4_session_acquisition_log.csv", index=False)

    # 3. Exclusion counts per species, class, and reason
    excl_rows = []
    for sp in ["Kappaphycus alvarezii", "Kappaphycus striatum"]:
        for cls in ["healthy", "ice-ice", "algae_infection"]:
            sub = meta[(meta["Species"] == sp) & (meta["Class"] == cls)]
            n_raw = len(sub)
            n_ret = (sub["Train/Val/Test"] != "Deleted").sum()
            n_dup = (sub["Description"] == "duplicate").sum()
            n_pvd = (sub["Description"] == "poor visual discriminability").sum()
            n_blr = (sub["Description"] == "motion blur or out-of-focus blur").sum()
            n_exc = n_raw - n_ret
            excl_rows.append({
                "Species": sp,
                "Class": cls,
                "Raw_Images": int(n_raw),
                "Raw_Specimens": int(sub["Specimen_ID"].nunique()),
                "Excluded_Duplicate": int(n_dup),
                "Excluded_Poor_Visual_Discriminability": int(n_pvd),
                "Excluded_Motion_or_Focus_Blur": int(n_blr),
                "Total_Excluded": int(n_exc),
                "Exclusion_Rate_Pct": round(n_exc / n_raw * 100, 2),
                "Retained_Images": int(n_ret),
                "Retained_Specimens": int(sub[sub["Train/Val/Test"] != "Deleted"]["Specimen_ID"].nunique()),
            })
    pd.DataFrame(excl_rows).to_csv(OUT_DIR / "table_exclusions_by_species_class.csv", index=False)

    # 4. Confounder distribution: File Type (CR2 vs JPG) and Island (Rote vs Timor) per species, class, and split
    conf_rows = []
    for sp in ["Kappaphycus alvarezii", "Kappaphycus striatum"]:
        for cls in ["healthy", "ice-ice", "algae_infection"]:
            sub = ret[(ret["Species"] == sp) & (ret["Class"] == cls)]
            row = {"Species": sp, "Class": cls, "Retained_Total": len(sub)}
            for sp_name in ["train", "val", "test", "All"]:
                ss = sub if sp_name == "All" else sub[sub["Train/Val/Test"] == sp_name]
                row[f"{sp_name}_CR2"] = int((ss["File Type"] == "CR2").sum())
                row[f"{sp_name}_JPG"] = int((ss["File Type"] == "JPG").sum())
                row[f"{sp_name}_Rote"] = int((ss["Collection_Island"] == "Rote").sum())
                row[f"{sp_name}_Timor"] = int((ss["Collection_Island"] == "Timor").sum())
            row["CR2_Pct"] = round(row["All_CR2"] / len(sub) * 100, 1)
            row["Timor_Pct"] = round(row["All_Timor"] / len(sub) * 100, 1)
            conf_rows.append(row)
    pd.DataFrame(conf_rows).to_csv(OUT_DIR / "table_confounders_filetype_island.csv", index=False)

    # 5. Benchmark Table 6 (with Mixed-by-species & bootstrap CIs), Table 7, and stratified CR2/JPG & Island test accuracy
    if PRED_CSV.exists():
        preds = pd.read_csv(PRED_CSV)
        slices = [
            ("Mixed (All test)", preds[preds["Configuration"] == "Mixed"]),
            ("Mixed (K. alvarezii test subset)", preds[(preds["Configuration"] == "Mixed") & (preds["Species"] == "Kappaphycus alvarezii")]),
            ("K. alvarezii single-species", preds[preds["Configuration"] == "Kappaphycus_alvarezii"]),
            ("Mixed (K. striatum test subset)", preds[(preds["Configuration"] == "Mixed") & (preds["Species"] == "Kappaphycus striatum")]),
            ("K. striatum single-species", preds[preds["Configuration"] == "Kappaphycus_striatum"]),
        ]
        t6_rows = []
        for name, sub in slices:
            yt, yp = sub["True_Class"], sub["Predicted_Class"]
            acc = accuracy_score(yt, yp) * 100
            prec = precision_score(yt, yp, average="macro", zero_division=0) * 100
            rec = recall_score(yt, yp, average="macro", zero_division=0) * 100
            f1 = f1_score(yt, yp, average="macro", zero_division=0) * 100
            acc_ci, f1_ci = specimen_bootstrap_ci(sub)
            t6_rows.append({
                "Evaluation_Setting": name,
                "Test_Images": len(sub),
                "Test_Specimens": sub["Specimen_ID"].nunique(),
                "Accuracy_Pct": round(acc, 2),
                "Accuracy_95CI": f"[{acc_ci[0]:.2f}, {acc_ci[1]:.2f}]",
                "Macro_Precision_Pct": round(prec, 2),
                "Macro_Recall_Pct": round(rec, 2),
                "Macro_F1_Pct": round(f1, 2),
                "Macro_F1_95CI": f"[{f1_ci[0]:.2f}, {f1_ci[1]:.2f}]",
            })
        pd.DataFrame(t6_rows).to_csv(OUT_DIR / "table6_benchmark_overall_and_species_subsets.csv", index=False)

        classes = ["algae_infection", "healthy", "ice-ice"]
        t7_rows = []
        for cfg in ["Mixed", "Kappaphycus_striatum", "Kappaphycus_alvarezii"]:
            sub = preds[preds["Configuration"] == cfg]
            p_arr, r_arr, f_arr, s_arr = precision_recall_fscore_support(
                sub["True_Class"], sub["Predicted_Class"], labels=classes, zero_division=0
            )
            for c, p_v, r_v, f_v, s_v in zip(classes, p_arr, r_arr, f_arr, s_arr):
                t7_rows.append({
                    "Configuration": cfg,
                    "Class": c,
                    "Precision": round(float(p_v), 4),
                    "Recall": round(float(r_v), 4),
                    "F1_Score": round(float(f_v), 4),
                    "Support_Images": int(s_v),
                    "Support_Specimens": int(sub[sub["True_Class"] == c]["Specimen_ID"].nunique()),
                })
        pd.DataFrame(t7_rows).to_csv(OUT_DIR / "table7_per_class_benchmark.csv", index=False)

        strat_rows = []
        for cfg in ["Kappaphycus_alvarezii", "Kappaphycus_striatum", "Mixed"]:
            sub = preds[preds["Configuration"] == cfg]
            for factor, col in [("Source_File_Type", "Source_File_Type"), ("Collection_Island", "Collection_Island")]:
                for val, gsub in sub.groupby(col):
                    strat_rows.append({
                        "Configuration": cfg,
                        "Stratification_Factor": factor,
                        "Subgroup": val,
                        "Test_Images": len(gsub),
                        "Test_Specimens": gsub["Specimen_ID"].nunique(),
                        "Correct_Images": int(gsub["Correct"].sum()),
                        "Accuracy_Pct": round(gsub["Correct"].mean() * 100, 2),
                    })
        pd.DataFrame(strat_rows).to_csv(OUT_DIR / "table_test_accuracy_by_filetype_and_island.csv", index=False)

    print(f"Successfully generated all machine-readable CSV tables in: {OUT_DIR}")


if __name__ == "__main__":
    main()
