"""Mri Preprocessing — source-derived research code (RC2).
Run a named stage on authorized local OAI data; see README.md.
Original statistical logic retained; this release candidate has not been run on OAI data.
"""
import os
import sys
from pathlib import Path

_STAGES = ['barcodes', 'convert', 'image_qc', 'n4', 'segment', 'shells', 'rescue', 'shell_qc']
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Stages: " + ", ".join(_STAGES))
        raise SystemExit(0)
    _stage = sys.argv.pop(1)
    if _stage not in _STAGES:
        raise SystemExit("Unknown stage: " + _stage)
    os.environ['KOA_STAGE_02'] = _stage
elif __name__ == "__mp_main__":
    _stage = os.environ.get('KOA_STAGE_02', "")
else:
    _stage = ""
if _stage:
    OAI_ROOT = str(Path(os.environ["OAI_ROOT"]).expanduser().resolve())
    OAI_WORK = str(Path(os.environ.get("OAI_WORK", OAI_ROOT)).expanduser().resolve())

# barcodes: source P03-B011
if _stage == 'barcodes':
    import re
    from pathlib import Path
    import pandas as pd
    import numpy as np

    DATA_DIR = Path(f"{OAI_ROOT}")
    MRI00_PATH = DATA_DIR / "MRI MetaAnalysis_ASCII" / "MRI00.txt"
    CLEAN_DIR = DATA_DIR / "cleaned_master_tables"
    TARGET_PQ = CLEAN_DIR / "09_oai_mri_master_target_list.parquet"

    df_raw = pd.read_csv(MRI00_PATH, sep="|", dtype=str, keep_default_na=False, low_memory=False)
    df = df_raw.rename(columns=lambda x: x.strip().upper())
    for c in df.columns:
        df[c] = df[c].str.strip()

    df_target = pd.read_parquet(TARGET_PQ)
    df_target["ID"] = df_target["ID"].astype(str).str.strip()

    DOT_PAT = re.compile(r"^\.(?:[A-Za-z0-9])?(?::.*)?$")
    def is_valid_str(s: pd.Series) -> pd.Series:
        return (s != "") & (~s.str.match(DOT_PAT))


    df["IS_COMP"] = df["V00MRCOMP"].str.startswith("1:")
    df["BARCD"] = df["V00MRBARCD"].where(is_valid_str(df["V00MRBARCD"]), pd.NA)
    df["QC_CODE"] = df["V00QCRESLT"].str.extract(r"'([A-Z]+)'", expand=False)
    df["MR_DATE_DT"] = pd.to_datetime(
        df["V00MRDATE"].where(is_valid_str(df["V00MRDATE"]), pd.NA),
        format="%m/%d/%Y", errors="coerce"
    )
    df["MR_DATE_ISO"] = df["MR_DATE_DT"].dt.strftime("%Y-%m-%d")


    assert (df["IS_COMP"] == df["BARCD"].notna()).all()
    assert df.loc[df["IS_COMP"], "BARCD"].is_unique


    surdy_rows = df[is_valid_str(df["V00MRSURDY"])]
    print("[1. Quick check of nonmissing V00MRSURDY records]")
    print(f"  Number of rows: {len(surdy_rows)} | Unique participants: {surdy_rows['ID'].nunique()} | IDs and values: {surdy_rows.groupby('ID')['V00MRSURDY'].first().to_dict()}")


    CORE_SEQ_MAP = {
        "R SAG 3D DESS WE": ("R", "DESS_3D"),
        "L SAG 3D DESS WE": ("L", "DESS_3D"),
        "R SAG IW TSE FS":  ("R", "SAG_IW_FS"),
        "L SAG IW TSE FS":  ("L", "SAG_IW_FS"),
        "R COR IW TSE":     ("R", "COR_IW"),
        "L COR IW TSE":     ("L", "COR_IW"),
    }

    core_all = df[df["V00MEXAMTP"].isin(CORE_SEQ_MAP.keys())].copy().reset_index(drop=True)
    core_all["SIDE"] = core_all["V00MEXAMTP"].map(lambda x: CORE_SEQ_MAP[x][0])
    core_all["SEQ_STD"] = core_all["V00MEXAMTP"].map(lambda x: CORE_SEQ_MAP[x][1])

    core_comp = core_all[core_all["IS_COMP"]].copy().reset_index(drop=True)


    print("\n[2. Audit of repeat acquisition barcodes and poor-quality 'NR' volumes in the six core sequences]")
    qc_dist = core_comp.groupby(["V00MEXAMTP", "QC_CODE"]).size().unstack(fill_value=0)
    print("QC status distribution of completed acquisitions (before deduplication):")
    print(qc_dist.to_string())

    dup_groups = core_comp.groupby(["ID", "V00MEXAMTP"]).size()
    dup_pairs = dup_groups[dup_groups > 1]
    print(f"\nNumber of (ID, sequence) combinations with multiple completed acquisitions: {len(dup_pairs)} (involving {dup_pairs.index.get_level_values(0).nunique()} participants)")


    QC_RANK = {"Y": 3, "YD": 2, "NR": 1}
    core_comp["QC_RANK"] = core_comp["QC_CODE"].map(QC_RANK).fillna(0).astype(int)
    core_comp["N_SCANS_FOR_KEY"] = core_comp.groupby(["ID", "V00MEXAMTP"])["BARCD"].transform("size")
    core_comp["HAS_RESCAN"] = (core_comp["N_SCANS_FOR_KEY"] > 1).astype(int)

    core_best = (
        core_comp
        .sort_values(["ID", "V00MEXAMTP", "QC_RANK", "MR_DATE_DT", "BARCD"], ascending=[True, True, False, False, False])
        .drop_duplicates(subset=["ID", "V00MEXAMTP"], keep="first")
        .copy()
        .reset_index(drop=True)
    )


    nr_before = int((core_comp["QC_CODE"] == "NR").sum())
    nr_after = int((core_best["QC_CODE"] == "NR").sum())
    print(f"Poor-quality 'NR' volumes in the six core sequences: before deduplication={nr_before} records -> remaining after best-acquisition selection={nr_after} records (recovered through acceptable repeat acquisitions of the same knee: {nr_before - nr_after} records)")


    core_best_m = core_best.merge(
        df_target[["ID", "MRI_PRIORITY_TIER", "IN_CORE_KL_EQUAL_POOL", "ARM1_STRUCT_COX_48M", "ARM1_STRUCT_SUST_48M", "ARM2_PAIN_COX_CLN_96M"]],
        on="ID", how="left", validate="many_to_one"
    )
    nr_resid = core_best_m[core_best_m["QC_CODE"] == "NR"]
    print("Remaining 'NR' volumes after deduplication by priority tier:")
    print(nr_resid.groupby(["MRI_PRIORITY_TIER", "V00MEXAMTP"]).size().to_string() if len(nr_resid) else "  No remaining NR volumes")


    print("\n[3. Participant-level audit of missing or poor-quality volumes across three sequences per knee in the Tier 1 core longitudinal pair pool (N=662)]")
    t1_ids = set(df_target.loc[df_target["MRI_PRIORITY_TIER"] == "Tier1_Longitudinal_Core_Pairs", "ID"])
    t1_best = core_best[core_best["ID"].isin(t1_ids)]


    seq_cnt_all = core_best.groupby("ID")["V00MEXAMTP"].nunique().rename("N_CORE_SEQ_ALL")
    seq_cnt_ok = core_best[core_best["QC_CODE"].isin(["Y", "YD"])].groupby("ID")["V00MEXAMTP"].nunique().rename("N_CORE_SEQ_QC_OK")
    dess_both_ok = (
        core_best[(core_best["SEQ_STD"] == "DESS_3D") & core_best["QC_CODE"].isin(["Y", "YD"])]
        .groupby("ID")["SIDE"].nunique().eq(2).rename("BILAT_DESS_QC_OK")
    )
    iwfs_both_ok = (
        core_best[(core_best["SEQ_STD"] == "SAG_IW_FS") & core_best["QC_CODE"].isin(["Y", "YD"])]
        .groupby("ID")["SIDE"].nunique().eq(2).rename("BILAT_SAG_IW_FS_QC_OK")
    )
    cor_both_ok = (
        core_best[(core_best["SEQ_STD"] == "COR_IW") & core_best["QC_CODE"].isin(["Y", "YD"])]
        .groupby("ID")["SIDE"].nunique().eq(2).rename("BILAT_COR_IW_QC_OK")
    )

    subj_mri = df_target[["ID", "MRI_PRIORITY_TIER", "IN_CORE_KL_EQUAL_POOL", "ARM1_STRUCT_COX_48M", "ARM1_STRUCT_SUST_48M", "ARM2_PAIN_COX_CLN_48M", "ARM2_PAIN_COX_CLN_96M", "ARM3_UNILAT_KR_16Y", "ARM4_CROSS_PAIN_0_VS_GE3"]].copy()
    for s in [seq_cnt_all, seq_cnt_ok, dess_both_ok, iwfs_both_ok, cor_both_ok]:
        subj_mri = subj_mri.merge(s.reset_index(), on="ID", how="left")

    subj_mri["N_CORE_SEQ_ALL"] = subj_mri["N_CORE_SEQ_ALL"].fillna(0).astype(int)
    subj_mri["N_CORE_SEQ_QC_OK"] = subj_mri["N_CORE_SEQ_QC_OK"].fillna(0).astype(int)
    for col in ["BILAT_DESS_QC_OK", "BILAT_SAG_IW_FS_QC_OK", "BILAT_COR_IW_QC_OK"]:
        subj_mri[col] = subj_mri[col].fillna(False).astype(bool)
    subj_mri["BILAT_ALL3_QC_OK"] = subj_mri["N_CORE_SEQ_QC_OK"].eq(6)

    t1_bad = subj_mri[(subj_mri["MRI_PRIORITY_TIER"] == "Tier1_Longitudinal_Core_Pairs") & (~subj_mri["BILAT_ALL3_QC_OK"])].copy()
    print(f"Tier 1 participants not meeting the criterion of all three sequences available and QC acceptable (Y/YD) in both knees: {len(t1_bad)} participants")
    if len(t1_bad) > 0:
        bad_details = []
        for _, row in t1_bad.iterrows():
            pid = row["ID"]
            sub_raw = core_all[core_all["ID"] == pid]
            miss_seqs = sub_raw[~sub_raw["IS_COMP"]][["V00MEXAMTP", "V00MNDREAS"]].values.tolist()
            nr_seqs = core_best[(core_best["ID"] == pid) & (core_best["QC_CODE"] == "NR")]["V00MEXAMTP"].tolist()
            bad_details.append({
                "ID": pid,
                "Structural Cox": int(row["ARM1_STRUCT_COX_48M"]),
                "Sustained structural progression": int(row["ARM1_STRUCT_SUST_48M"]),
                "Pain Cox 96m": int(row["ARM2_PAIN_COX_CLN_96M"]),
                "Completed acquisitions/6": row["N_CORE_SEQ_ALL"],
                "QC-passing acquisitions/6": row["N_CORE_SEQ_QC_OK"],
                "Missing sequences and reasons": "; ".join([f"{a}({b})" for a, b in miss_seqs]) if miss_seqs else "-",
                "Remaining NR sequences": ",".join(nr_seqs) if nr_seqs else "-",
            })
        print(pd.DataFrame(bad_details).to_string(index=False))


    print("\n[4. Participants with all three core sequences in both knees (six acquisitions) completed and QC acceptable, by priority tier and primary study arm]")
    pool_defs = [
        ("Tier 1 core longitudinal pair pool (original N=662)",      subj_mri["MRI_PRIORITY_TIER"] == "Tier1_Longitudinal_Core_Pairs"),
        ("  - Arm1: 0-48m structural stratified Cox (original N=388)", subj_mri["ARM1_STRUCT_COX_48M"] == 1),
        ("  - Arm1s: 0-48m sustained structural progression (original N=148)", subj_mri["ARM1_STRUCT_SUST_48M"] == 1),
        ("  - Arm2a: 0-48m injury/surgery-censored pain Cox (original N=218)", subj_mri["ARM2_PAIN_COX_CLN_48M"] == 1),
        ("  - Arm2b: 0-96m injury/surgery-censored pain Cox (original N=325)", subj_mri["ARM2_PAIN_COX_CLN_96M"] == 1),
        ("Tier 1 + Tier 2 full matched-pair pool (original N=979)",   subj_mri["MRI_PRIORITY_TIER"].isin(["Tier1_Longitudinal_Core_Pairs", "Tier2_Extended_KR_CrossPain_Pairs"])),
        ("  - Arm3: 16-year unilateral confirmed KR (original N=127)",    subj_mri["ARM3_UNILAT_KR_16Y"] == 1),
        ("  - Arm4: baseline pain discordance 0 vs >=3 (original N=322)", subj_mri["ARM4_CROSS_PAIN_0_VS_GE3"] == 1),
        ("Tiers 1-3 full KL-matched core pool (original N=2328)",     subj_mri["IN_CORE_KL_EQUAL_POOL"] == 1),
        ("Tier 4 independent external training pool (original N=2397)",     subj_mri["MRI_PRIORITY_TIER"] == "Tier4_External_NonEqual_TrainPool"),
    ]
    sum_rows = []
    for lbl, msk in pool_defs:
        s = subj_mri[msk]
        sum_rows.append({
            "Cohort / primary study arm": lbl,
            "Selected participants": len(s),
            "Bilateral DESS QC pass": int(s["BILAT_DESS_QC_OK"].sum()),
            "Bilateral IW_FS QC pass": int(s["BILAT_SAG_IW_FS_QC_OK"].sum()),
            "Bilateral COR_IW QC pass": int(s["BILAT_COR_IW_QC_OK"].sum()),
            "All three bilateral sequences QC pass (6/6)": int(s["BILAT_ALL3_QC_OK"].sum()),
            "All three sequences completion rate (%)": round(s["BILAT_ALL3_QC_OK"].mean() * 100, 2),
        })
    print(pd.DataFrame(sum_rows).to_string(index=False))


    export_cols = [
        "ID", "SIDE", "SEQ_STD", "V00MEXAMTP", "BARCD", "QC_CODE", "V00QCRESLT",
        "MR_DATE_ISO", "V00MRTECID", "N_SCANS_FOR_KEY", "HAS_RESCAN",
        "MRI_PRIORITY_TIER", "IN_CORE_KL_EQUAL_POOL"
    ]
    df_barcodes = core_best_m[export_cols].rename(columns={
        "V00MEXAMTP": "EXAM_TYPE_RAW",
        "BARCD": "V00MRBARCD",
        "MR_DATE_ISO": "V00MRDATE_ISO",
        "N_SCANS_FOR_KEY": "N_RAW_SCANS_SAME_KEY"
    }).copy()


    df_barcodes = df_barcodes.merge(subj_mri[["ID", "BILAT_ALL3_QC_OK"]], on="ID", how="left", validate="many_to_one")
    df_barcodes["BILAT_ALL3_QC_OK"] = df_barcodes["BILAT_ALL3_QC_OK"].astype("Int64")

    out_csv = CLEAN_DIR / "10_oai_v00_mri_core_barcodes_clean.csv"
    out_pq  = CLEAN_DIR / "10_oai_v00_mri_core_barcodes_clean.parquet"
    df_barcodes.to_csv(out_csv, index=False, encoding="utf-8-sig")
    df_barcodes.to_parquet(out_pq, index=False)

    t1_barcodes = int((df_barcodes["MRI_PRIORITY_TIER"] == "Tier1_Longitudinal_Core_Pairs").sum())
    t12_barcodes = int(df_barcodes["MRI_PRIORITY_TIER"].isin(["Tier1_Longitudinal_Core_Pairs", "Tier2_Extended_KR_CrossPain_Pairs"]).sum())
    print(f"\n[OK] Exported the locked list of preferred barcodes for the three core baseline sequences ({len(df_barcodes):,} unique best-acquisition barcodes):")
    print(f"  Tier 1 sequence barcodes to retrieve: {t1_barcodes:,} | Tier 1+2 sequence barcodes to retrieve: {t12_barcodes:,} records")
    print(f"  CSV    : {out_csv}")
    print(f"  Parquet: {out_pq}")

# convert: source P04-B010
if _stage == 'convert':
    import json, shutil, subprocess, sys, tarfile, tempfile, time
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from pathlib import Path
    import nibabel as nib
    import numpy as np
    import pandas as pd

    IDX_PATH = Path(f"{OAI_ROOT}/cleaned_master_tables/nda_download_manifests/13_oai_v00_tier1_2_local_index.csv")
    OUT_QC_CSV = Path(f"{OAI_ROOT}/cleaned_master_tables/14_oai_v00_tier1_2_nifti_qc_index.csv")
    NIFTI_ROOT = Path(f"{OAI_WORK}/oai_mri_nifti")
    DCM_BIN = shutil.which("dcm2niix") or str(Path(sys.executable).parent / "dcm2niix")
    MAX_WORKERS = 12


    def convert_one(task: dict) -> dict:
        sid = task["ID"]
        side = task["SIDE"]
        seq = task["SEQ_STD"]
        tar_path = task["LOCAL_PATH"]
        prefix = f"sub-{sid}_ses-V00_{side}_{seq}"
        out_dir = NIFTI_ROOT / f"sub-{sid}" / "ses-V00"
        out_dir.mkdir(parents=True, exist_ok=True)

        target_nii = out_dir / f"{prefix}.nii.gz"
        target_json = out_dir / f"{prefix}.json"

        res_info = {
            "BARCD_NORM": task["BARCD_NORM"],
            "CONVERT_STATUS": "ERROR",
            "RC": -1,
            "N_NII": 0,
            "NII_PATH": "",
            "JSON_PATH": "",
            "ALL_NII_NAMES": "",
            "NII_MB": np.nan,
            "N_DIMS": np.nan,
            "DIM_X": np.nan, "DIM_Y": np.nan, "DIM_Z": np.nan,
            "SP_X": np.nan, "SP_Y": np.nan, "SP_Z": np.nan,
            "AXCODES": "",
            "DTYPE": "",
            "MIN_VAL": np.nan, "MAX_VAL": np.nan,
            "FIELD_T": np.nan, "TR_S": np.nan, "TE_S": np.nan, "FLIP_DEG": np.nan,
            "SLICE_THICK": np.nan, "SLICE_SPACING": np.nan,
            "SERIAL_NUM": "", "STATION_NAME": "", "MODEL_NAME": "",
            "ERR_MSG": "",
        }

        try:
            existing_niis = sorted(out_dir.glob(f"{prefix}*.nii.gz"))
            if len(existing_niis) == 1 and existing_niis[0] == target_nii and target_json.exists():
                niis = [target_nii]
                jsons = [target_json]
                res_info["RC"] = 0
                status_ok = "SKIPPED_EXISTS"
            else:
            
                for old_f in out_dir.glob(f"{prefix}*"):
                    old_f.unlink(missing_ok=True)

                with tempfile.TemporaryDirectory(prefix="oai_dcm_") as tmp:
                    tmp_dcm = Path(tmp) / "dcm"
                    tmp_out = Path(tmp) / "out"
                    tmp_dcm.mkdir()
                    tmp_out.mkdir()

                    with tarfile.open(tar_path, "r:gz") as tf:
                        for member in tf.getmembers():
                            target = (tmp_dcm / member.name).resolve()
                            if not target.is_relative_to(tmp_dcm.resolve()) or not (member.isfile() or member.isdir()):
                                raise ValueError("Unsafe archive member")
                        tf.extractall(tmp_dcm)

                    cmd = [DCM_BIN, "-z", "i", "-b", "y", "-ba", "n", "-f", prefix, "-o", str(tmp_out), str(tmp_dcm)]
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    res_info["RC"] = proc.returncode

                    gen_files = sorted(tmp_out.iterdir())
                    moved_niis, moved_jsons = [], []
                    for f in gen_files:
                        dst = out_dir / f.name
                        shutil.move(str(f), str(dst))
                        if dst.name.endswith(".nii.gz"):
                            moved_niis.append(dst)
                        elif dst.name.endswith(".json"):
                            moved_jsons.append(dst)

                    niis = sorted(moved_niis)
                    jsons = sorted(moved_jsons)
                    if proc.returncode != 0:
                        res_info["ERR_MSG"] = (proc.stderr or proc.stdout).strip()[:300]
                    status_ok = "OK"

            res_info["N_NII"] = len(niis)
            res_info["ALL_NII_NAMES"] = ";".join(p.name for p in niis)

            if len(niis) == 0:
                res_info["CONVERT_STATUS"] = "NO_NII"
                return res_info

        
            main_nii = target_nii if target_nii in niis else niis[0]
            main_json = main_nii.with_name(main_nii.name[:-7] + ".json")
            if not main_json.exists() and jsons:
                main_json = jsons[0]

            res_info["NII_PATH"] = str(main_nii)
            res_info["JSON_PATH"] = str(main_json) if main_json.exists() else ""
            res_info["NII_MB"] = round(main_nii.stat().st_size / (1024**2), 3)

            img = nib.load(str(main_nii))
            shape = img.shape
            zooms = img.header.get_zooms()
            arr = np.asarray(img.dataobj)

            res_info["N_DIMS"] = len(shape)
            res_info["DIM_X"] = shape[0] if len(shape) > 0 else np.nan
            res_info["DIM_Y"] = shape[1] if len(shape) > 1 else np.nan
            res_info["DIM_Z"] = shape[2] if len(shape) > 2 else np.nan
            res_info["SP_X"] = round(float(zooms[0]), 4) if len(zooms) > 0 else np.nan
            res_info["SP_Y"] = round(float(zooms[1]), 4) if len(zooms) > 1 else np.nan
            res_info["SP_Z"] = round(float(zooms[2]), 4) if len(zooms) > 2 else np.nan
            res_info["AXCODES"] = "".join(nib.aff2axcodes(img.affine))
            res_info["DTYPE"] = str(img.get_data_dtype())
            res_info["MIN_VAL"] = float(np.nanmin(arr))
            res_info["MAX_VAL"] = float(np.nanmax(arr))

            if main_json.exists():
                meta = json.loads(main_json.read_text(encoding="utf-8", errors="ignore"))
                res_info["FIELD_T"] = meta.get("MagneticFieldStrength", np.nan)
                res_info["TR_S"] = meta.get("RepetitionTime", np.nan)
                res_info["TE_S"] = meta.get("EchoTime", np.nan)
                res_info["FLIP_DEG"] = meta.get("FlipAngle", np.nan)
                res_info["SLICE_THICK"] = meta.get("SliceThickness", np.nan)
                res_info["SLICE_SPACING"] = meta.get("SpacingBetweenSlices", np.nan)
                res_info["SERIAL_NUM"] = str(meta.get("DeviceSerialNumber", ""))
                res_info["STATION_NAME"] = str(meta.get("StationName", ""))
                res_info["MODEL_NAME"] = str(meta.get("ManufacturersModelName", ""))

            if len(niis) > 1:
                res_info["CONVERT_STATUS"] = "MULTI_NII"
            elif res_info["RC"] != 0:
                res_info["CONVERT_STATUS"] = "RC_NONZERO"
            else:
                res_info["CONVERT_STATUS"] = status_ok

        except Exception as e:
            res_info["CONVERT_STATUS"] = "EXCEPTION"
            res_info["ERR_MSG"] = f"{type(e).__name__}: {e}"[:300]

        return res_info


    if __name__ == "__main__":
        df_idx = pd.read_csv(IDX_PATH, dtype=str)
        tasks = df_idx[["ID", "SIDE", "SEQ_STD", "BARCD_NORM", "LOCAL_PATH"]].to_dict("records")
        total = len(tasks)
        print(f"Starting parallel Tier 1+2 conversion | Total sequences: {total:,} | Participants: {df_idx['ID'].nunique():,} | Processes: {MAX_WORKERS}")

        results = []
        n_warn = 0
        t0 = time.time()

        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = [ex.submit(convert_one, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                if r["CONVERT_STATUS"] not in ("OK", "SKIPPED_EXISTS"):
                    n_warn += 1
                if i % 500 == 0 or i == total:
                    dt = time.time() - t0
                    rate = i / dt
                    eta = (total - i) / rate if rate > 0 else 0
                    print(f"  Progress: {i:4d}/{total} ({i/total*100:5.1f}%) | Rate: {rate:5.1f} seq/s | "
                          f"Elapsed: {dt/60:4.1f}m | ETA: {eta/60:4.1f}m | Warnings: {n_warn}")

        df_res = pd.DataFrame(results)
        df_qc = df_idx.merge(df_res, on="BARCD_NORM", how="left")
        df_qc.to_csv(OUT_QC_CSV, index=False, encoding="utf-8-sig")

        print(f"\nAll conversions complete! Total elapsed time: {(time.time()-t0)/60:.2f} minutes")
        print(f"Exported NIfTI QC master table: {OUT_QC_CSV}")
        print(f"Total NIfTI storage: {df_qc['NII_MB'].sum()/1024:.2f} GB\n")
        print("[Conversion status distribution]")
        print(df_qc["CONVERT_STATUS"].value_counts(dropna=False))
        print("\n[Number of dimensions (N_DIMS) distribution]")
        print(df_qc["N_DIMS"].value_counts(dropna=False))

# image_qc: source P04-B019
if _stage == 'image_qc':
    from pathlib import Path
    import pandas as pd

    qc_in = Path(f"{OAI_ROOT}/cleaned_master_tables/14_oai_v00_tier1_2_nifti_qc_index.csv")
    qc_out = qc_in.parent / "15_oai_v00_tier1_2_nifti_qc_locked.csv"

    df = pd.read_csv(qc_in, dtype={"ID": str, "BARCD_NORM": str, "SERIAL_NUM": str})


    df["QC_IMG_STATUS"] = "PASS"
    df["QC_IMG_REASON"] = "OK"


    rules = list(pd.read_csv(Path(OAI_ROOT) / "private_image_qc_rules.csv", dtype=str)[["ID", "SIDE", "SEQ_STD", "STATUS", "REASON"]].itertuples(index=False, name=None))
    assert len(rules) == 4, "Provide the four locally adjudicated image QC records."

    for sid, side, seq, status, reason in rules:
        mask = (df["ID"] == sid) & (df["SIDE"] == side) & (df["SEQ_STD"] == seq)
        assert mask.sum() == 1, f"Could not identify a unique record: {sid} {side} {seq}"
        df.loc[mask, "QC_IMG_STATUS"] = status
        df.loc[mask, "QC_IMG_REASON"] = reason


    df["USE_STRICT"] = (df["QC_IMG_STATUS"] == "PASS").astype(int)
    df["USE_RELAXED"] = df["QC_IMG_STATUS"].isin(["PASS", "WARN_EDGE_TRUNCATED"]).astype(int)


    df.to_csv(qc_out, index=False, encoding="utf-8-sig")
    print(f"Exported locked QC master table: {qc_out.name} (Total rows: {len(df):,})\n")


    print("[1. Sequence-level QC status distribution by tier]")
    display(pd.crosstab(df["MRI_PRIORITY_TIER"], df["QC_IMG_STATUS"], margins=True))


    df_pass = df[df["USE_STRICT"] == 1]
    subj_tier = df[["ID", "MRI_PRIORITY_TIER"]].drop_duplicates()

    rows = []
    for tier, g_all in subj_tier.groupby("MRI_PRIORITY_TIER"):
        ids = set(g_all["ID"])
        gp = df_pass[df_pass["ID"].isin(ids)]
        bilat_dess = (gp[gp["SEQ_STD"] == "DESS_3D"].groupby("ID")["SIDE"].nunique() == 2).sum()
        bilat_cor  = (gp[gp["SEQ_STD"] == "COR_IW"].groupby("ID")["SIDE"].nunique() == 2).sum()
        bilat_sag  = (gp[gp["SEQ_STD"] == "SAG_IW_FS"].groupby("ID")["SIDE"].nunique() == 2).sum()
        bilat_all6 = (gp.groupby("ID").size() == 6).sum()
        rows.append({
            "MRI_PRIORITY_TIER": tier,
            "N_SUBJ_TOTAL": len(ids),
            "BILAT_DESS_PASS": int(bilat_dess),
            "BILAT_COR_PASS": int(bilat_cor),
            "BILAT_SAG_PASS": int(bilat_sag),
            "BILAT_ALL6_PASS": int(bilat_all6),
        })

    print("\n[2. Participants with usable bilateral knee pairs (strict PASS criterion)]")
    summary_df = pd.DataFrame(rows)
    summary_df.loc[len(summary_df)] = ["TOTAL_TIER1_2"] + summary_df.iloc[:, 1:].sum().tolist()
    display(summary_df)

# n4: source P04-B034
# Cross-checked against standalone phase4_batch_ras_n4_v2.py (path-normalized AST identical).
if _stage == 'n4':
    #!/usr/bin/env python3
    import json
    import multiprocessing as mp
    import os
    import shutil
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from pathlib import Path

    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    import nibabel as nib
    import numpy as np
    import pandas as pd
    from scipy.ndimage import binary_fill_holes
    import SimpleITK as sitk

    QC_LOCKED_CSV = Path(f"{OAI_ROOT}/cleaned_master_tables/15_oai_v00_tier1_2_nifti_qc_locked.csv")
    OUT_MASTER_CSV = Path(f"{OAI_ROOT}/cleaned_master_tables/16_oai_v00_tier1_2_preproc_qc_master.csv")
    PREPROC_ROOT = Path(f"{OAI_WORK}/oai_mri_preproc")
    PROGRESS_JSONL = PREPROC_ROOT / "_preproc_v2_progress.jsonl"
    MAX_WORKERS = 12


    def init_worker():
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)


    def process_one(task: dict) -> dict:
        t0 = time.time()
        barcd = task["BARCD_NORM"]
        sid = task["ID"]
        side = task["SIDE"]
        seq = task["SEQ_STD"]
        in_nii = Path(task["NII_PATH"])
        in_json = str(task.get("JSON_PATH", "") or "")

        out_dir = PREPROC_ROOT / f"sub-{sid}" / "ses-V00"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_prefix = f"sub-{sid}_ses-V00_{side}_{seq}_RAS_N4"
        out_nii = out_dir / f"{out_prefix}.nii.gz"
        out_json = out_dir / f"{out_prefix}.json"
        tmp_nii = out_dir / f".{out_prefix}.tmp.{os.getpid()}.nii.gz"

        rec = {
            "BARCD_NORM": barcd,
            "PREPROC_STATUS": "ERROR",
            "PREPROC_NII_PATH": "",
            "PREPROC_JSON_PATH": "",
            "PREPROC_AXCODES": "",
            "PREPROC_DIM_X": np.nan, "PREPROC_DIM_Y": np.nan, "PREPROC_DIM_Z": np.nan,
            "PREPROC_SP_X": np.nan, "PREPROC_SP_Y": np.nan, "PREPROC_SP_Z": np.nan,
            "N4_SHRINK": "",
            "N4_MASK_PCT": np.nan,
            "BIAS_P01": np.nan, "BIAS_P50": np.nan, "BIAS_P99": np.nan,
            "CV_ORIG": np.nan, "CV_N4": np.nan,
            "Q_ERR_PCT": np.nan,
            "N4_MAX_VAL": np.nan,
            "PREPROC_MB": np.nan,
            "PREPROC_TIME_S": np.nan,
            "PREPROC_ERR": "",
        }

        try:
        
            img_raw = sitk.ReadImage(str(in_nii))
            img_ras = sitk.DICOMOrient(img_raw, "RAS")
            img_f32 = sitk.Cast(img_ras, sitk.sitkFloat32)

        
            sp = img_f32.GetSpacing()
            shrink = [max(1, min(6, int(round(2.5 / s)))) for s in sp]
            img_shrunk = sitk.Shrink(img_f32, shrink)

        
            arr_s = sitk.GetArrayFromImage(img_shrunk)
            pos_vals = arr_s[arr_s > 0]
            p95 = float(np.percentile(pos_vals, 95)) if pos_vals.size > 0 else 1.0
            img_clip = sitk.Clamp(img_shrunk, sitk.sitkFloat32, 0.0, p95)

            otsu3 = sitk.OtsuMultipleThresholds(img_clip, 2, 0, 128)
            mask_init = sitk.Cast(otsu3 > 0, sitk.sitkUInt8)
            cc = sitk.RelabelComponent(sitk.ConnectedComponent(mask_init), sortByObjectSize=True)
            mask_lcc = sitk.Cast(cc == 1, sitk.sitkUInt8)
            mask_lcc = sitk.BinaryMorphologicalClosing(mask_lcc, [1, 1, 1])

            arr_m = sitk.GetArrayFromImage(mask_lcc) > 0
            for z in range(arr_m.shape[0]):
                arr_m[z] = binary_fill_holes(arr_m[z])
            arr_m = arr_m & (arr_s > 0)
            if int(arr_m.sum()) < 100:
                arr_m = arr_s > 0

            mask_shrunk = sitk.GetImageFromArray(arr_m.astype(np.uint8))
            mask_shrunk.CopyInformation(img_shrunk)

        
            n4 = sitk.N4BiasFieldCorrectionImageFilter()
            n4.SetMaximumNumberOfIterations([50, 40, 30])
            n4.SetNumberOfControlPoints([4, 4, 4])
            n4.SetBiasFieldFullWidthAtHalfMaximum(0.15)
            n4.SetConvergenceThreshold(1e-4)
            _ = n4.Execute(img_shrunk, mask_shrunk)

        
            log_bias = n4.GetLogBiasFieldAsImage(img_f32)
            mask_full = sitk.Resample(mask_shrunk, img_f32, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
            arr_m_full = sitk.GetArrayFromImage(mask_full) > 0
            if int(arr_m_full.sum()) < 100:
                arr_m_full = sitk.GetArrayFromImage(img_f32) > 0

            arr_lb = sitk.GetArrayFromImage(log_bias)
            med_lb = float(np.median(arr_lb[arr_m_full]))
            bias_field = sitk.Exp(log_bias - med_lb)

        
            img_n4_f32 = sitk.Clamp(img_f32 / bias_field, sitk.sitkFloat32, 0.0, 32767.0)
            img_n4_i16 = sitk.Cast(img_n4_f32 + 0.5, sitk.sitkInt16)
            sitk.WriteImage(img_n4_i16, str(tmp_nii))
            os.replace(tmp_nii, out_nii)

            if in_json and Path(in_json).exists():
                shutil.copy2(in_json, out_json)

        
            new_ax = "".join(nib.aff2axcodes(nib.load(str(out_nii)).affine))
            new_sz = img_n4_i16.GetSize()
            new_sp = img_n4_i16.GetSpacing()

            arr_orig = sitk.GetArrayFromImage(img_f32)
            arr_n4_f = sitk.GetArrayFromImage(img_n4_f32)
            arr_n4_i = sitk.GetArrayFromImage(img_n4_i16).astype(np.float32)
            arr_bias = sitk.GetArrayFromImage(bias_field)

            fg_orig = arr_orig[arr_m_full]
            fg_n4_f = arr_n4_f[arr_m_full]
            fg_n4_i = arr_n4_i[arr_m_full]
            b_fg = arr_bias[arr_m_full]

            cv_orig = float(fg_orig.std() / (fg_orig.mean() + 1e-6))
            cv_n4 = float(fg_n4_i.std() / (fg_n4_i.mean() + 1e-6))
            q_err_pct = float(np.mean(np.abs(fg_n4_f - fg_n4_i)) / (np.mean(fg_n4_f) + 1e-6) * 100.0)
            b_p01, b_p50, b_p99 = np.percentile(b_fg, [1, 50, 99])

            rec.update({
                "PREPROC_STATUS": "OK" if new_ax == "RAS" else "WARN_NON_RAS",
                "PREPROC_NII_PATH": str(out_nii),
                "PREPROC_JSON_PATH": str(out_json) if out_json.exists() else "",
                "PREPROC_AXCODES": new_ax,
                "PREPROC_DIM_X": int(new_sz[0]), "PREPROC_DIM_Y": int(new_sz[1]), "PREPROC_DIM_Z": int(new_sz[2]),
                "PREPROC_SP_X": round(float(new_sp[0]), 4),
                "PREPROC_SP_Y": round(float(new_sp[1]), 4),
                "PREPROC_SP_Z": round(float(new_sp[2]), 4),
                "N4_SHRINK": f"{shrink[0]}x{shrink[1]}x{shrink[2]}",
                "N4_MASK_PCT": round(float(arr_m_full.mean() * 100.0), 2),
                "BIAS_P01": round(float(b_p01), 4),
                "BIAS_P50": round(float(b_p50), 4),
                "BIAS_P99": round(float(b_p99), 4),
                "CV_ORIG": round(cv_orig, 4),
                "CV_N4": round(cv_n4, 4),
                "Q_ERR_PCT": round(q_err_pct, 4),
                "N4_MAX_VAL": float(arr_n4_i.max()),
                "PREPROC_MB": round(out_nii.stat().st_size / (1024 ** 2), 3),
                "PREPROC_TIME_S": round(time.time() - t0, 2),
            })
        except Exception as e:
            tmp_nii.unlink(missing_ok=True)
            rec["PREPROC_STATUS"] = "EXCEPTION"
            rec["PREPROC_TIME_S"] = round(time.time() - t0, 2)
            rec["PREPROC_ERR"] = f"{type(e).__name__}: {e}"[:300]

        return rec


    def export_master(df_locked: pd.DataFrame, done_map: dict):
        df_res = pd.DataFrame(list(done_map.values())) if done_map else pd.DataFrame(columns=["BARCD_NORM", "PREPROC_STATUS"])
        df_out = df_locked.merge(df_res, on="BARCD_NORM", how="left")
        df_out.loc[df_out["USE_RELAXED"] == 0, "PREPROC_STATUS"] = "SKIPPED_QC_FAIL"
        tmp_csv = OUT_MASTER_CSV.with_suffix(".csv.tmp")
        df_out.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
        os.replace(tmp_csv, OUT_MASTER_CSV)
        return df_out


    def main():
        PREPROC_ROOT.mkdir(parents=True, exist_ok=True)
        df_locked = pd.read_csv(QC_LOCKED_CSV, dtype={"ID": str, "BARCD_NORM": str, "SERIAL_NUM": str})
        df_todo = df_locked[df_locked["USE_RELAXED"] == 1].copy()

    
        done_map = {}
        if PROGRESS_JSONL.exists():
            with PROGRESS_JSONL.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        p = rec.get("PREPROC_NII_PATH", "")
                        if rec.get("PREPROC_STATUS") == "OK" and p and Path(p).exists() and Path(p).stat().st_size > 1024:
                            done_map[rec["BARCD_NORM"]] = rec
                    except json.JSONDecodeError:
                        continue

        all_tasks = df_todo[["BARCD_NORM", "ID", "SIDE", "SEQ_STD", "NII_PATH", "JSON_PATH"]].to_dict("records")
        pending = [t for t in all_tasks if t["BARCD_NORM"] not in done_map]

        print(f"============================================================", flush=True)
        print(f"Starting full Phase 4 parallel RAS + N4(v2) preprocessing", flush=True)
        print(f"  Total eligible targets: {len(all_tasks):,} | Already completed (checkpoint): {len(done_map):,} | Pending in this run: {len(pending):,}", flush=True)
        print(f"  Parallel processes: {MAX_WORKERS} (spawn, 1 ITK thread/worker)", flush=True)
        print(f"  Output root directory: {PREPROC_ROOT}", flush=True)
        print(f"============================================================", flush=True)

        t_start = time.time()
        n_err = 0

        if pending:
            ctx = mp.get_context("spawn")
            with PROGRESS_JSONL.open("a", encoding="utf-8") as log_f:
                with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx, initializer=init_worker) as ex:
                    futs = [ex.submit(process_one, t) for t in pending]
                    for i, fut in enumerate(as_completed(futs), 1):
                        rec = fut.result()
                        done_map[rec["BARCD_NORM"]] = rec
                        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        log_f.flush()
                        if rec["PREPROC_STATUS"] != "OK":
                            n_err += 1
                        if i % 200 == 0 or i == len(pending):
                            dt = time.time() - t_start
                            rate = i / dt
                            eta_min = (len(pending) - i) / rate / 60.0 if rate > 0 else 0.0
                            total_done = len(done_map)
                            print(
                                f"  Progress: {total_done:4d}/{len(all_tasks)} ({total_done/len(all_tasks)*100:5.1f}%) | "
                                f"Current batch {i}/{len(pending)} | Rate: {rate*60:5.1f} seq/min | "
                                f"Elapsed: {dt/60:5.1f}m | ETA: {eta_min:5.1f}m | Errors: {n_err}",
                                flush=True,
                            )
                        if i % 500 == 0:
                            export_master(df_locked, done_map)

        df_out = export_master(df_locked, done_map)
        total_min = (time.time() - t_start) / 60.0
        print(f"\nAll processing complete! Elapsed time: {total_min:.2f} minutes", flush=True)
        print(f"Exported full preprocessing QC master table: {OUT_MASTER_CSV}", flush=True)
        print(f"Total preprocessed NIfTI storage: {df_out['PREPROC_MB'].sum()/1024:.2f} GB", flush=True)
        print("\n[PREPROC_STATUS distribution]", flush=True)
        print(df_out["PREPROC_STATUS"].value_counts(dropna=False).to_string(), flush=True)


    if __name__ == "__main__":
        main()

# segment: source P05-B020
# Cross-checked against standalone phase5a_full_nnunet_seg.py (path-normalized AST identical).
if _stage == 'segment':
    #!/usr/bin/env python3
    """
    Phase 5A (Option 1): High-throughput, resumable multi-tissue segmentation pipeline for all 1,944 OAI V00 DESS_3D knees
    - Engine: OpenMSK nnunet_knee (Dataset500_KneeMRI / nnUNetResEncUNetMPlans / 3d_fullres / fold 1)
    - Strategy: GPU-resident batch inference in chunks of 30 knees, parallel CPU pre/postprocessing, live progress every 5 knees, and atomic checkpoint writes for resumption.
    - Outputs: Two compressed uint8 masks per knee (.nrrd with lossless native geometry + _RAS.nii.gz), plus a comprehensive nine-tissue morphology/QC master table.
    """

    import argparse
    import concurrent.futures
    import datetime
    import json
    import multiprocessing as mp
    import os
    import shutil
    import subprocess
    import sys
    import time
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import SimpleITK as sitk
    from scipy import ndimage


    OPENMSK_DIR = Path(f"{OAI_WORK}/OpenMSK")
    NNUNET_REPO = OPENMSK_DIR / "DEPENDENCIES" / "nnunet_knee_inference"
    MASTER_IN_CSV = Path(
        f"{OAI_ROOT}/cleaned_master_tables/16_oai_v00_tier1_2_preproc_qc_master.csv"
    )
    OUT_ROOT = Path(f"{OAI_WORK}/oai_mri_seg_nnunet")
    TMP_ROOT = OUT_ROOT / "_tmp_chunks"
    JSONL_PATH = OUT_ROOT / "phase5a_seg_qc_checkpoint.jsonl"
    LINUX_MASTER_CSV = OUT_ROOT / "18_oai_v00_tier1_2_dess_seg_qc_master.csv"
    WIN_MASTER_CSV = MASTER_IN_CSV.parent / "18_oai_v00_tier1_2_dess_seg_qc_master.csv"

    FULL_REMAP = {1: 7, 2: 4, 3: 5, 4: 6, 5: 8, 6: 9, 7: 1, 8: 2, 9: 3}
    CANONICAL_NAMES = {
        1: "Femur",
        2: "Tibia",
        3: "Patella",
        4: "FemCart",
        5: "MedTibCart",
        6: "LatTibCart",
        7: "PatCart",
        8: "MedMenisc",
        9: "LatMenisc",
    }

    for _p in (str(OPENMSK_DIR), str(NNUNET_REPO)):
        if _p not in sys.path:
            sys.path.insert(0, _p)


    def log(msg: str):
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts}] {msg}", flush=True)


    def fmt_eta(seconds: float) -> str:
        if not np.isfinite(seconds) or seconds < 0:
            return "--"
        m, s = divmod(int(seconds), 60)
        h, m = divmod(m, 60)
        return f"{h}h{m:02d}m" if h > 0 else f"{m}m{s:02d}s"


    class _CapturedSubprocess(Exception):
        def __init__(self, cmd, kwargs):
            self.cmd = cmd
            self.kwargs = kwargs


    def capture_official_nnunet_cmd(sample_sag_nii: Path):
        import scripts.inference as nnunet_inf_mod

        inf = nnunet_inf_mod.KneeSegmentationInference(config="fullres")
        orig_run = nnunet_inf_mod.subprocess.run

        def _spy_run(cmd, *args, **kwargs):
            raise _CapturedSubprocess(list(cmd), dict(kwargs))

        nnunet_inf_mod.subprocess.run = _spy_run
        try:
            inf.predict(str(sample_sag_nii))
            raise RuntimeError("Could not intercept the official nnUNetv2_predict command.")
        except _CapturedSubprocess as cap:
            return cap.cmd, cap.kwargs
        finally:
            nnunet_inf_mod.subprocess.run = orig_run


    _DOSMA_LOAD_IMAGE = None
    _DOSMA_CONN_SEG = None
    _DOSMA_FILL_HOLES = None
    _REMAP_LUT = None


    def _init_prep_worker():
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        for _p in (str(OPENMSK_DIR), str(NNUNET_REPO)):
            if _p not in sys.path:
                sys.path.insert(0, _p)
        global _DOSMA_LOAD_IMAGE
        from steps.segment import _load_image

        _DOSMA_LOAD_IMAGE = _load_image


    def _prep_one_knee(task: dict) -> dict:
        """Reorient the RAS N4 image losslessly to the DOSMA sagittal orientation and write the *_0000.nii.gz file required by nnU-Net."""
        tag = task["tag"]
        src_path = Path(task["src_path"])
        out_path = Path(task["sag_in_path"])
        try:
            try:
                vol, _, _ = _DOSMA_LOAD_IMAGE(str(src_path))
            except AttributeError:
                vol, _, _ = _DOSMA_LOAD_IMAGE(src_path)
            sitk_sag = vol.to_sitk(image_orientation="sagittal")
            sitk.WriteImage(sitk_sag, str(out_path))
            return {"tag": tag, "ok": True, "error": ""}
        except Exception as e:
            return {"tag": tag, "ok": False, "error": f"PREP_ERR: {type(e).__name__}: {e}"}


    def _init_post_worker():
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        for _p in (str(OPENMSK_DIR), str(NNUNET_REPO)):
            if _p not in sys.path:
                sys.path.insert(0, _p)
        global _DOSMA_CONN_SEG, _DOSMA_FILL_HOLES, _REMAP_LUT
        from dosma.models.seg_model import fill_holes, get_connected_segments

        _DOSMA_CONN_SEG = get_connected_segments
        _DOSMA_FILL_HOLES = fill_holes
        lut = np.zeros(256, dtype=np.uint8)
        for k, v in FULL_REMAP.items():
            lut[int(k)] = int(v)
        _REMAP_LUT = lut


    def _post_one_knee(task: dict) -> dict:
        """Reproduce the official OpenMSK postprocessing exactly, write masks atomically in both formats, and perform online morphology and topology QC."""
        rec = {
            "ID": task["ID"],
            "SIDE": task["SIDE"],
            "TAG": task["tag"],
            "SERIAL_NUM": task["SERIAL_NUM"],
            "USE_STRICT": task["USE_STRICT"],
            "PREPROC_NII_PATH": task["src_path"],
            "SEG_NRRD_PATH": task["nrrd_out_path"],
            "SEG_RAS_NII_PATH": task["ras_out_path"],
            "SEG_STATUS": "FAIL",
            "ERROR_MSG": "",
        }
        pred_path = Path(task["pred_path"])
        nrrd_out = Path(task["nrrd_out_path"])
        ras_out = Path(task["ras_out_path"])
        src_path = Path(task["src_path"])

        try:
            if not pred_path.exists():
                raise FileNotFoundError(f"Missing nnU-Net prediction file: {pred_path}")

            sitk_seg = sitk.ReadImage(str(pred_path))
            seg_arr = sitk.GetArrayFromImage(sitk_seg)

        
            seg_arr = _DOSMA_CONN_SEG(seg_arr)
            for bone_idx in (7, 8, 9):
                if bone_idx in seg_arr:
                    mask_ = _DOSMA_FILL_HOLES(seg_arr, label_idx=bone_idx)
                    seg_arr[mask_ == 1] = bone_idx
            seg_canonical = _REMAP_LUT[seg_arr.astype(np.uint8)]

            sitk_canonical = sitk.GetImageFromArray(seg_canonical)
            sitk_canonical.CopyInformation(sitk_seg)

        
            nrrd_out.parent.mkdir(parents=True, exist_ok=True)
            tmp_nrrd = nrrd_out.with_name(nrrd_out.stem + ".__tmp__.nrrd")
            sitk.WriteImage(sitk_canonical, str(tmp_nrrd), useCompression=True)
            os.replace(tmp_nrrd, nrrd_out)

        
            ref_img = sitk.ReadImage(str(src_path))
            aligned_img = sitk.Resample(
                sitk_canonical,
                ref_img,
                sitk.Transform(),
                sitk.sitkNearestNeighbor,
                0,
                sitk.sitkUInt8,
            )
            tmp_ras = ras_out.with_name(ras_out.name.replace(".nii.gz", ".__tmp__.nii.gz"))
            sitk.WriteImage(aligned_img, str(tmp_ras), useCompression=True)
            os.replace(tmp_ras, ras_out)

        
            ras_arr = sitk.GetArrayFromImage(aligned_img)  # (Z, Y, X) in RAS
            vox_ml = float(np.prod(ref_img.GetSpacing())) / 1000.0
            struct26 = np.ones((3, 3, 3), dtype=np.int8)

            present = 0
            vox_counts = {}
            cc_counts = {}
            for lb, name in CANONICAL_NAMES.items():
                mask = ras_arr == lb
                cnt = int(mask.sum())
                vox_counts[lb] = cnt
                rec[f"VOL_{name}_mL"] = round(cnt * vox_ml, 3)
                if cnt > 0:
                    present += 1
                    _, n_cc = ndimage.label(mask, structure=struct26)
                    cc_counts[lb] = int(n_cc)
                else:
                    cc_counts[lb] = 0
                rec[f"CC_{name}"] = cc_counts[lb]

            rec["LABELS_FOUND"] = present

        
            def _mean_x(lb):
                xs = np.where(ras_arr == lb)[2]
                return float(xs.mean()) if xs.size > 0 else np.nan

            mt_x, lt_x = _mean_x(5), _mean_x(6)
            mm_x, lm_x = _mean_x(8), _mean_x(9)
            rec["MED_TIB_X"] = round(mt_x, 1) if np.isfinite(mt_x) else np.nan
            rec["LAT_TIB_X"] = round(lt_x, 1) if np.isfinite(lt_x) else np.nan
            rec["MED_MEN_X"] = round(mm_x, 1) if np.isfinite(mm_x) else np.nan
            rec["LAT_MEN_X"] = round(lm_x, 1) if np.isfinite(lm_x) else np.nan

            side = task["SIDE"]

            def _check_pair(med_lb, lat_lb, med_x, lat_x):
                if vox_counts[med_lb] < 50 or vox_counts[lat_lb] < 50:
                    return "LOW_OR_ZERO_VOXEL"
                ok = (med_x > lat_x) if side == "L" else (med_x < lat_x)
                return "PASS" if ok else "FAIL"

            tib_lat = _check_pair(5, 6, mt_x, lt_x)
            men_lat = _check_pair(8, 9, mm_x, lm_x)
            rec["TIB_CART_LAT_CHECK"] = tib_lat
            rec["MENISC_LAT_CHECK"] = men_lat

        
            cm_mask = ras_arr >= 4
            border_cm = (
                int(cm_mask[0, :, :].sum())
                + int(cm_mask[-1, :, :].sum())
                + int(cm_mask[:, 0, :].sum())
                + int(cm_mask[:, -1, :].sum())
                + int(cm_mask[:, :, 0].sum())
                + int(cm_mask[:, :, -1].sum())
            )
            cm_total = int(cm_mask.sum())
            rec["CART_MEN_BORDER_VOX"] = border_cm
            rec["CART_MEN_BORDER_PCT"] = round(border_cm / cm_total * 100.0, 4) if cm_total > 0 else 0.0

            severe_loss = int(any(vox_counts[lb] < 100 for lb in (4, 5, 6, 7)))
            rec["SEVERE_CART_LOSS_FLAG"] = severe_loss

            flags = []
            if present < 9:
                flags.append(f"LABELS_{present}")
            if tib_lat == "FAIL":
                flags.append("TIB_LAT_FAIL")
            if men_lat == "FAIL":
                flags.append("MEN_LAT_FAIL")
            if any(cc_counts[lb] != 1 for lb in (1, 2, 3)):
                flags.append("BONE_CC_ANOMALY")
            if border_cm > 200:
                flags.append("CART_BORDER_TRUNC")
            if severe_loss:
                flags.append("SEVERE_CART_LOSS")

            rec["QC_FLAG"] = "OK" if not flags else ";".join(flags)
            rec["SEG_STATUS"] = "OK"
            rec["FINISHED_AT"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return rec

        except Exception as e:
            rec["ERROR_MSG"] = f"POST_ERR: {type(e).__name__}: {e}"
            rec["QC_FLAG"] = "ERROR"
            rec["FINISHED_AT"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return rec


    def load_completed_records(jsonl_path: Path) -> dict:
        done = {}
        if not jsonl_path.exists():
            return done
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tag = rec.get("TAG")
                if not tag:
                    continue
                if rec.get("SEG_STATUS") == "OK":
                    p1 = Path(rec.get("SEG_NRRD_PATH", ""))
                    p2 = Path(rec.get("SEG_RAS_NII_PATH", ""))
                    if p1.exists() and p1.stat().st_size > 1024 and p2.exists() and p2.stat().st_size > 1024:
                        done[tag] = rec
        return done


    def append_jsonl(jsonl_path: Path, records: list):
        with jsonl_path.open("a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


    def export_master_csv(jsonl_path: Path, total_order_df: pd.DataFrame):
        latest = {}
        if jsonl_path.exists():
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if "TAG" in rec:
                            latest[rec["TAG"]] = rec
                    except json.JSONDecodeError:
                        continue
        if not latest:
            return
        qc_df = pd.DataFrame(list(latest.values()))
        order_tags = total_order_df["TAG"].tolist()
        qc_df["_ord"] = qc_df["TAG"].map({t: i for i, t in enumerate(order_tags)})
        qc_df = qc_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    
        tmp_linux = LINUX_MASTER_CSV.with_suffix(".csv.__tmp__")
        qc_df.to_csv(tmp_linux, index=False, encoding="utf-8-sig")
        os.replace(tmp_linux, LINUX_MASTER_CSV)

    
        try:
            qc_df.to_csv(WIN_MASTER_CSV, index=False, encoding="utf-8-sig")
        except Exception as e:
            log(f"WARNING: Desktop master table synchronization skipped (possibly open in Excel; Linux master table saved): {e}")


    def main():
        parser = argparse.ArgumentParser(description="Phase 5A high-throughput, resumable nnU-Net segmentation of all DESS_3D knees")
        parser.add_argument("--chunk-size", type=int, default=30, help="Number of GPU-resident knees per chunk (default 30)")
        parser.add_argument("--workers", type=int, default=8, help="Number of parallel CPU processes for pre/postprocessing (default 8)")
        parser.add_argument("--report-every", type=int, default=5, help="Print live progress after every N completed cases (default 5)")
        parser.add_argument("--limit", type=int, default=0, help="Process only the first N pending knees for a small-scale test (0=all)")
        args = parser.parse_args()

        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        TMP_ROOT.mkdir(parents=True, exist_ok=True)

    
        df = pd.read_csv(MASTER_IN_CSV, dtype={"ID": str, "SERIAL_NUM": str})
        dess = df[(df["PREPROC_STATUS"] == "OK") & (df["SEQ_STD"] == "DESS_3D")].copy()
        dess["TAG"] = "sub-" + dess["ID"] + "_ses-V00_" + dess["SIDE"]
        dess = dess.drop_duplicates(subset=["TAG"]).sort_values(["ID", "SIDE"]).reset_index(drop=True)

        total_knees = len(dess)
        done_map = load_completed_records(JSONL_PATH)
        pending_df = dess[~dess["TAG"].isin(done_map.keys())].copy().reset_index(drop=True)
        if args.limit > 0:
            pending_df = pending_df.head(args.limit).copy()

        log("=" * 78)
        log("Starting Phase 5A (Option 1): full DESS_3D automated nine-tissue segmentation")
        log(
            f"Total eligible DESS_3D knees: {total_knees} | Already validated and skipped: {len(done_map)} | "
            f"Pending in this run: {len(pending_df)} | Chunk size: {args.chunk_size} knees/chunk | Parallel CPU processes: {args.workers}"
        )
        log("=" * 78)

        if pending_df.empty:
            log("All knees completed and validated; refresh the final master table and exit.")
            export_master_csv(JSONL_PATH, dess)
            return

        mp_ctx = mp.get_context("spawn")
        official_cmd_template = None
        official_env = None

        global_done = len(done_map)
        session_done = 0
        session_ok = 0
        session_fail = 0
        t_session0 = time.perf_counter()

        n_chunks = (len(pending_df) + args.chunk_size - 1) // args.chunk_size

        for c_idx in range(n_chunks):
            sub_df = pending_df.iloc[c_idx * args.chunk_size : (c_idx + 1) * args.chunk_size]
            chunk_n = len(sub_df)
            chunk_dir = TMP_ROOT / f"chunk_{c_idx + 1:03d}_{int(time.time())}"
            in_dir = chunk_dir / "input"
            out_dir = chunk_dir / "output"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            t_chunk0 = time.perf_counter()
            log(f"\n--- [Chunk {c_idx + 1}/{n_chunks}] Starting chunk with {chunk_n} knees (global starting count {global_done}/{total_knees}) ---")

            try:
                tasks = []
                for _, r in sub_df.iterrows():
                    tag = r["TAG"]
                    knee_dir = OUT_ROOT / f"sub-{r['ID']}" / "ses-V00"
                    tasks.append(
                        {
                            "ID": r["ID"],
                            "SIDE": r["SIDE"],
                            "TAG": tag,
                            "tag": tag,
                            "SERIAL_NUM": str(r.get("SERIAL_NUM", "")),
                            "USE_STRICT": int(r.get("USE_STRICT", 0)) if pd.notna(r.get("USE_STRICT", 0)) else 0,
                            "src_path": str(r["PREPROC_NII_PATH"]),
                            "sag_in_path": str(in_dir / f"{tag}_0000.nii.gz"),
                            "pred_path": str(out_dir / f"{tag}.nii.gz"),
                            "nrrd_out_path": str(knee_dir / f"{tag}_DESS_3D_seg_canonical.nrrd"),
                            "ras_out_path": str(knee_dir / f"{tag}_DESS_3D_seg_RAS.nii.gz"),
                        }
                    )

            
                t_p0 = time.perf_counter()
                valid_tasks = []
                prep_fail_recs = []
                prep_finished = 0

                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=min(args.workers, chunk_n),
                    mp_context=mp_ctx,
                    initializer=_init_prep_worker,
                ) as ex:
                    fut_map = {ex.submit(_prep_one_knee, t): t for t in tasks}
                    for fut in concurrent.futures.as_completed(fut_map):
                        t = fut_map[fut]
                        res = fut.result()
                        prep_finished += 1
                        if res["ok"]:
                            valid_tasks.append(t)
                        else:
                            prep_fail_recs.append(
                                {
                                    "ID": t["ID"],
                                    "SIDE": t["SIDE"],
                                    "TAG": t["tag"],
                                    "SERIAL_NUM": t["SERIAL_NUM"],
                                    "USE_STRICT": t["USE_STRICT"],
                                    "PREPROC_NII_PATH": t["src_path"],
                                    "SEG_NRRD_PATH": t["nrrd_out_path"],
                                    "SEG_RAS_NII_PATH": t["ras_out_path"],
                                    "SEG_STATUS": "FAIL",
                                    "ERROR_MSG": res["error"],
                                    "QC_FLAG": "PREP_ERROR",
                                    "FINISHED_AT": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                }
                            )
                        if prep_finished % args.report_every == 0 or prep_finished == chunk_n:
                            log(
                                f"  [Preprocessing 1/3] Chunk {prep_finished}/{chunk_n} | "
                                f"Elapsed {time.perf_counter() - t_p0:.1f}s"
                            )

                if prep_fail_recs:
                    append_jsonl(JSONL_PATH, prep_fail_recs)
                    session_fail += len(prep_fail_recs)

                if not valid_tasks:
                    log(f"⚠️ [Chunk {c_idx + 1}] No valid preprocessed cases; skipping GPU inference.")
                    continue

            
                if official_cmd_template is None:
                    official_cmd_template, raw_kwargs = capture_official_nnunet_cmd(Path(valid_tasks[0]["sag_in_path"]))
                    official_env = raw_kwargs.get("env") or os.environ.copy()
                    log("Official nnU-Net inference command template captured:")
                    log("   " + " ".join(official_cmd_template))

                batch_cmd = list(official_cmd_template)
                batch_cmd[batch_cmd.index("-i") + 1] = str(in_dir)
                batch_cmd[batch_cmd.index("-o") + 1] = str(out_dir)

                nnunet_log_path = chunk_dir / "nnunet_predict.log"
                t_g0 = time.perf_counter()
                n_gpu_target = len(valid_tasks)
                last_reported = 0

                with nnunet_log_path.open("w", encoding="utf-8") as lf:
                    proc = subprocess.Popen(
                        batch_cmd,
                        env=official_env,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                    )
                    while proc.poll() is None:
                        time.sleep(2.0)
                    
                        curr = sum(1 for _ in out_dir.glob("*.nii.gz"))
                        if curr >= last_reported + args.report_every or (curr == n_gpu_target and curr > last_reported):
                            last_reported = curr
                            dt_g = time.perf_counter() - t_g0
                            avg_g = dt_g / max(curr, 1)
                            log(
                                f"  [GPU inference 2/3] Chunk {curr}/{n_gpu_target} | "
                                f"Estimated global progress {global_done + curr}/{total_knees} | "
                                f"Chunk elapsed {dt_g:.1f}s (mean {avg_g:.1f}s/knee)"
                            )

                ret = proc.returncode
                t_g = time.perf_counter() - t_g0
                if ret != 0:
                    tail = nnunet_log_path.read_text(encoding="utf-8", errors="ignore")[-1500:]
                    raise RuntimeError(f"Chunk {c_idx + 1} nnUNetv2_predict exit code {ret}:\n{tail}")
                log(f"  [GPU inference 2/3] Completed {n_gpu_target}/{n_gpu_target} | Elapsed {t_g:.1f}s (mean {t_g / n_gpu_target:.1f}s/knee)")

            
                t_q0 = time.perf_counter()
                post_finished = 0
                chunk_ok = 0
                chunk_warn = 0
                chunk_fail = 0

                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=min(args.workers, n_gpu_target),
                    mp_context=mp_ctx,
                    initializer=_init_post_worker,
                ) as ex:
                    fut_map = {ex.submit(_post_one_knee, t): t for t in valid_tasks}
                    for fut in concurrent.futures.as_completed(fut_map):
                        rec = fut.result()
                        append_jsonl(JSONL_PATH, [rec])
                        post_finished += 1
                        session_done += 1
                        if rec["SEG_STATUS"] == "OK":
                            global_done += 1
                            session_ok += 1
                            chunk_ok += 1
                            if rec.get("QC_FLAG") != "OK":
                                chunk_warn += 1
                        else:
                            session_fail += 1
                            chunk_fail += 1
                            log(f"  Failed case {rec['TAG']}: {rec['ERROR_MSG']}")

                        if post_finished % args.report_every == 0 or post_finished == n_gpu_target:
                            elapsed_all = time.perf_counter() - t_session0
                            rate = elapsed_all / max(session_done, 1)
                            rem = max(len(pending_df) - session_done, 0)
                            log(
                                f"  [Postprocessing 3/3] Chunk {post_finished}/{n_gpu_target} | "
                                f"Global completed count {global_done}/{total_knees} ({global_done / total_knees * 100:.1f}%) | "
                                f"Mean time {rate:.1f}s/knee | ETA {fmt_eta(rem * rate)}"
                            )

                t_chunk = time.perf_counter() - t_chunk0
                log(
                    f"✅ [Chunk {c_idx + 1}/{n_chunks}] Completed: OK={chunk_ok} (including QC flags={chunk_warn}), "
                    f"FAIL={chunk_fail} | Total chunk elapsed {t_chunk:.1f}s ({t_chunk / chunk_n:.1f}s/knee)"
                )

            
                export_master_csv(JSONL_PATH, dess)

            finally:
                shutil.rmtree(chunk_dir, ignore_errors=True)

    
        export_master_csv(JSONL_PATH, dess)
        total_sec = time.perf_counter() - t_session0
        log("=" * 78)
        log(
            f"Phase 5A run complete | Successful in this run: {session_ok} | Failed in this run: {session_fail} | "
            f"Global cumulative completion: {global_done}/{total_knees}"
        )
        log(f"Total elapsed: {fmt_eta(total_sec)} | Overall mean time: {total_sec / max(session_done, 1):.1f}s/knee")
        log(f"Linux master table: {LINUX_MASTER_CSV}")
        log(f"Desktop master table: {WIN_MASTER_CSV}")
        log("=" * 78)


    if __name__ == "__main__":
        main()

# shells: source P05B-B030
# Cross-checked against standalone phase5b_build_shells_and_align.py (path-normalized AST identical).
if _stage == 'shells':
    #!/usr/bin/env python3
    """
    Phase 5B production script:
    1. Construct 6 compartments × (0-5mm, 5-10mm) = 12 nonoverlapping subchondral bone shells from Phase 5A DESS nine-tissue masks (v3.1 bone-surface anchoring);
    2. Perform bone-mask-constrained 3D rigid registration (Mattes MI) for DESS -> SAG_IW_FS and DESS -> COR_IW,
       and resample shell masks to the target sequence physical space using nearest-neighbor interpolation;
    3. Automatically output cross-sequence registration translation/rotation/NMI metrics and QC flags for metal artifacts/registration abnormalities, with resumable JSONL checkpoints.
    """

    import argparse
    import json
    import os
    import time
    import traceback
    from datetime import datetime
    from multiprocessing import Pool
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import scipy.ndimage as ndi
    import SimpleITK as sitk

    CLEAN_DIR = Path(f"{OAI_ROOT}/cleaned_master_tables")
    CSV_16 = CLEAN_DIR / "16_oai_v00_tier1_2_preproc_qc_master.csv"
    CSV_18 = Path(f"{OAI_WORK}/oai_mri_seg_nnunet/18_oai_v00_tier1_2_dess_seg_qc_master.csv")

    OUT_ROOT = Path(f"{OAI_WORK}/oai_mri_shells_multiseq")
    JSONL_PATH = OUT_ROOT / "phase5b_shells_qc_checkpoint.jsonl"
    LOG_PATH = OUT_ROOT / "phase5b_run.log"
    LINUX_CSV_19 = OUT_ROOT / "19_oai_v00_tier1_2_shells_multiseq_qc_master.csv"
    WIN_CSV_19 = CLEAN_DIR / "19_oai_v00_tier1_2_shells_multiseq_qc_master.csv"

    SHELL_NAMES = {
        1: "MedFem_0_5",
        2: "MedFem_5_10",
        3: "LatFem_0_5",
        4: "LatFem_5_10",
        5: "Trochlea_0_5",
        6: "Trochlea_5_10",
        7: "MedTib_0_5",
        8: "MedTib_5_10",
        9: "LatTib_0_5",
        10: "LatTib_5_10",
        11: "Patella_0_5",
        12: "Patella_5_10",
    }


    def log_msg(msg: str):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


    def to_xyz(img_sitk: sitk.Image):
        return sitk.GetArrayFromImage(img_sitk).transpose(2, 1, 0), img_sitk.GetSpacing()


    def atomic_write_sitk(img_sitk: sitk.Image, out_path: Path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.parent / f".tmp_{os.getpid()}_{int(time.time() * 1000)}_{out_path.name}"
        sitk.WriteImage(img_sitk, str(tmp_path), useCompression=True)
        os.replace(tmp_path, out_path)


    def crop_slice(mask: np.ndarray, margin_vox: np.ndarray):
        coords = np.argwhere(mask)
        mins = np.maximum(coords.min(axis=0) - margin_vox, 0)
        maxs = np.minimum(coords.max(axis=0) + margin_vox + 1, mask.shape)
        return tuple(slice(int(a), int(b)) for a, b in zip(mins, maxs))


    def compute_outward_normals(mask: np.ndarray, sp):
        sm = ndi.gaussian_filter(
            mask.astype(np.float32),
            sigma=(1.2 / sp[0], 1.2 / sp[1], 1.2 / sp[2]),
        )
        gx, gy, gz = np.gradient(sm, sp[0], sp[1], sp[2])
        gnorm = np.sqrt(gx**2 + gy**2 + gz**2) + 1e-8
        return -gx / gnorm, -gy / gnorm, -gz / gnorm


    def build_subchondral_shells_v31(seg_xyz: np.ndarray, sp):
        """v3.1: Six-compartment × (0-5mm, 5-10mm) shells with dual anchoring by bone-surface normals and opposing anatomy."""
        mc5 = np.argwhere(seg_xyz == 5)
        mc6 = np.argwhere(seg_xyz == 6)
        x_med_c = mc5[:, 0].mean() if len(mc5) >= 50 else np.argwhere(np.isin(seg_xyz, [5, 8]))[:, 0].mean()
        x_lat_c = mc6[:, 0].mean() if len(mc6) >= 50 else np.argwhere(np.isin(seg_xyz, [6, 9]))[:, 0].mean()
        x_mid = 0.5 * (x_med_c + x_lat_c)
        med_sign = 1.0 if (x_med_c > x_lat_c) else -1.0

        med_inner_mm = (
            float(np.clip(np.percentile((mc5[:, 0] - x_mid) * sp[0] * med_sign, 2), 3.0, 11.0))
            if len(mc5) >= 100
            else 5.5
        )
        lat_inner_mm = (
            float(np.clip(np.percentile((mc6[:, 0] - x_mid) * sp[0] * med_sign, 98), -11.0, -3.0))
            if len(mc6) >= 100
            else -5.5
        )
        y_ant_tf = float(np.percentile(np.argwhere(np.isin(seg_xyz, [5, 6, 8, 9]))[:, 1], 95))

        pat_x = np.argwhere(seg_xyz == 3)[:, 0]
        x_pat_min, x_pat_max = float(np.percentile(pat_x, 5)), float(np.percentile(pat_x, 95))
        fc_z = np.argwhere(seg_xyz == 4)[:, 2]
        z_troch_ceil = float(np.percentile(fc_z, 99.0)) if len(fc_z) > 0 else seg_xyz.shape[2]

        struct6 = ndi.generate_binary_structure(3, 1)
        shells_full = np.zeros(seg_xyz.shape, dtype=np.uint8)
        plate_stats = {}
        pad_vox = np.ceil(12.0 / np.array(sp)).astype(int)

    
        sl_f = crop_slice(seg_xyz == 1, pad_vox)
        sf = seg_xyz[sl_f]
        Xf = np.arange(sl_f[0].start, sl_f[0].stop)[:, None, None]
        Yf = np.arange(sl_f[1].start, sl_f[1].stop)[None, :, None]
        Zf = np.arange(sl_f[2].start, sl_f[2].stop)[None, None, :]
        is_med_f = ((Xf - x_mid) * med_sign) > 0

        fem = sf == 1
        fem_surf = fem & (~ndi.binary_erosion(fem, structure=struct6))
        _, fny, fnz = compute_outward_normals(fem, sp)

        d_femcart = ndi.distance_transform_edt(~(sf == 4), sampling=sp)
        d_opp_tib = ndi.distance_transform_edt(~np.isin(sf, [2, 5, 6]), sampling=sp)
        d_opp_pat = ndi.distance_transform_edt(~np.isin(sf, [3, 7]), sampling=sp)

        fem_cart_anch = fem_surf & (d_femcart <= 1.6)
        fem_denud_tf = fem_surf & (d_opp_tib <= 5.0) & (fnz < -0.40)
        in_pat_x = (Xf >= x_pat_min) & (Xf <= x_pat_max)
        fem_denud_pf = fem_surf & in_pat_x & (d_opp_pat <= 10.0) & (fny > 0.65) & (Yf > y_ant_tf) & (Zf <= z_troch_ceil)
        fem_plate = fem_cart_anch | fem_denud_tf | fem_denud_pf

        is_troch = fem_plate & ((Yf > y_ant_tf) | ((fny > 0.60) & (d_opp_pat <= 14.0)))
        fem_plate_comp = np.zeros(sf.shape, dtype=np.uint8)
        fem_plate_comp[fem_plate & (~is_troch) & is_med_f] = 1
        fem_plate_comp[fem_plate & (~is_troch) & (~is_med_f)] = 2
        fem_plate_comp[is_troch] = 3

        dist_f, idx_f = ndi.distance_transform_edt(~(fem_plate_comp > 0), sampling=sp, return_indices=True)
        comp_f = fem_plate_comp[idx_f[0], idx_f[1], idx_f[2]]
        sh_f = np.zeros(sf.shape, dtype=np.uint8)
        for cid, base_lbl, cname in [(1, 1, "MedFem"), (2, 3, "LatFem"), (3, 5, "Trochlea")]:
            sh_f[fem & (comp_f == cid) & (dist_f <= 5.0)] = base_lbl
            sh_f[fem & (comp_f == cid) & (dist_f > 5.0) & (dist_f <= 10.0)] = base_lbl + 1
            pm = fem_plate_comp == cid
            plate_stats[f"{cname}_denud_pct"] = round(100.0 * np.sum(pm & (~fem_cart_anch)) / max(1, np.sum(pm)), 1)
        shells_full[sl_f] = np.where(sh_f > 0, sh_f, shells_full[sl_f])

    
        sl_t = crop_slice(seg_xyz == 2, pad_vox)
        st = seg_xyz[sl_t]
        Xt = np.arange(sl_t[0].start, sl_t[0].stop)[:, None, None]
        x_ml_t = (Xt - x_mid) * sp[0] * med_sign
        is_med_t = x_ml_t > 0
        in_tib_spine = (x_ml_t < med_inner_mm) & (x_ml_t > lat_inner_mm)

        tib = st == 2
        tib_surf = tib & (~ndi.binary_erosion(tib, structure=struct6))
        _, _, tnz = compute_outward_normals(tib, sp)

        d_tibcart = ndi.distance_transform_edt(~np.isin(st, [5, 6]), sampling=sp)
        d_opp_fem = ndi.distance_transform_edt(~np.isin(st, [1, 4]), sampling=sp)

        tib_cart_anch = tib_surf & (d_tibcart <= 1.6) & (tnz > 0.25)
        tib_denud_tf = tib_surf & (~in_tib_spine) & (d_opp_fem <= 5.0) & (tnz > 0.50)
        tib_plate = tib_cart_anch | tib_denud_tf

        tib_plate_comp = np.zeros(st.shape, dtype=np.uint8)
        tib_plate_comp[tib_plate & is_med_t] = 1
        tib_plate_comp[tib_plate & (~is_med_t)] = 2

        dist_t, idx_t = ndi.distance_transform_edt(~(tib_plate_comp > 0), sampling=sp, return_indices=True)
        comp_t = tib_plate_comp[idx_t[0], idx_t[1], idx_t[2]]
        tib_valid = tib & (~in_tib_spine)
        sh_t = np.zeros(st.shape, dtype=np.uint8)
        for cid, base_lbl, cname in [(1, 7, "MedTib"), (2, 9, "LatTib")]:
            sh_t[tib_valid & (comp_t == cid) & (dist_t <= 5.0)] = base_lbl
            sh_t[tib_valid & (comp_t == cid) & (dist_t > 5.0) & (dist_t <= 10.0)] = base_lbl + 1
            pm = tib_plate_comp == cid
            plate_stats[f"{cname}_denud_pct"] = round(100.0 * np.sum(pm & (~tib_cart_anch)) / max(1, np.sum(pm)), 1)
        shells_full[sl_t] = np.where(sh_t > 0, sh_t, shells_full[sl_t])

    
        pad_pat = np.ceil(20.0 / np.array(sp)).astype(int)
        sl_p = crop_slice(seg_xyz == 3, pad_pat)
        sp_seg = seg_xyz[sl_p]
        pat = sp_seg == 3
        pat_surf = pat & (~ndi.binary_erosion(pat, structure=struct6))
        _, pny, pnz = compute_outward_normals(pat, sp)

        pat_z_coords = np.argwhere(pat)[:, 2]
        z_pmin, z_pmax = pat_z_coords.min(), pat_z_coords.max()
        z_apex_cut = z_pmin + 0.15 * (z_pmax - z_pmin)
        Zp = np.arange(sp_seg.shape[2])[None, None, :]

        d_patcart = ndi.distance_transform_edt(~(sp_seg == 7), sampling=sp)
        d_opp_pf = ndi.distance_transform_edt(~np.isin(sp_seg, [1, 4]), sampling=sp)

        pat_cart_anch = pat_surf & (d_patcart <= 1.6) & (pny < -0.15)
        pat_denud_pf = pat_surf & (d_opp_pf <= 15.0) & (pny < -0.50) & (pnz > -0.35) & (pnz < 0.45) & (Zp >= z_apex_cut)
        pat_plate = pat_cart_anch | pat_denud_pf

        dist_p = ndi.distance_transform_edt(~pat_plate, sampling=sp)
        sh_p = np.zeros(sp_seg.shape, dtype=np.uint8)
        sh_p[pat & (dist_p <= 5.0)] = 11
        sh_p[pat & (dist_p > 5.0) & (dist_p <= 10.0)] = 12
        plate_stats["Patella_denud_pct"] = round(100.0 * np.sum(pat_plate & (~pat_cart_anch)) / max(1, np.sum(pat_plate)), 1)
        shells_full[sl_p] = np.where(sh_p > 0, sh_p, shells_full[sl_p])

        return shells_full, plate_stats


    def calc_nmi(arr_a: np.ndarray, arr_b: np.ndarray, mask: np.ndarray, bins: int = 32) -> float:
        a = arr_a[mask]
        b = arr_b[mask]
        if a.size < 100:
            return np.nan
        a = np.clip(a, np.percentile(a, 0.5), np.percentile(a, 99.5))
        b = np.clip(b, np.percentile(b, 0.5), np.percentile(b, 99.5))
        h2d, _, _ = np.histogram2d(a, b, bins=bins)
        pxy = h2d / np.sum(h2d)
        px = np.sum(pxy, axis=1)
        py = np.sum(pxy, axis=0)
        hx = -np.sum(px[px > 0] * np.log(px[px > 0]))
        hy = -np.sum(py[py > 0] * np.log(py[py > 0]))
        hxy = -np.sum(pxy[pxy > 0] * np.log(pxy[pxy > 0]))
        return float((hx + hy) / hxy) if hxy > 0 else np.nan


    def register_and_project_shells(dess_img: sitk.Image, seg_dess: sitk.Image, shells_sitk: sitk.Image, tgt_img: sitk.Image, prefix: str):
        bone_dess = sitk.Cast((seg_dess == 1) | (seg_dess == 2), sitk.sitkUInt8)
        lss = sitk.LabelShapeStatisticsImageFilter()
        lss.Execute(bone_dess)
        center = lss.GetCentroid(1)

        bone_on_tgt_id = sitk.Resample(bone_dess, tgt_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        rad = [max(1, int(round(6.0 / s))) for s in tgt_img.GetSpacing()]
        fixed_mask = sitk.BinaryDilate(bone_on_tgt_id, rad)

        tgt_np = sitk.GetArrayFromImage(tgt_img)
        mask_np = sitk.GetArrayFromImage(fixed_mask) > 0
        dess_id_np = sitk.GetArrayFromImage(
            sitk.Resample(dess_img, tgt_img, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        )
        nmi_id = calc_nmi(tgt_np, dess_id_np, mask_np)

        tx = sitk.Euler3DTransform()
        tx.SetCenter(center)

        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(32)
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(0.25)
        reg.SetMetricFixedMask(fixed_mask)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 150, 0.5)
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetShrinkFactorsPerLevel([2, 1])
        reg.SetSmoothingSigmasPerLevel([1.0, 0.0])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        reg.SetInitialTransform(tx, True)
        reg.Execute(tgt_img, dess_img)

        t_vec = tx.GetTranslation()
        shift_3d = float(np.linalg.norm(t_vec))
        max_rot_deg = float(max(abs(np.degrees(tx.GetAngleX())), abs(np.degrees(tx.GetAngleY())), abs(np.degrees(tx.GetAngleZ()))))

        dess_reg_np = sitk.GetArrayFromImage(
            sitk.Resample(dess_img, tgt_img, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        )
        nmi_rigid = calc_nmi(tgt_np, dess_reg_np, mask_np)

    
        used_rigid = True
        if np.isnan(nmi_rigid) or (nmi_rigid < nmi_id - 1e-4) or (shift_3d > 10.0) or (max_rot_deg > 8.0):
            final_tx = sitk.Transform()
            used_rigid = False
        else:
            final_tx = tx

        shells_on_tgt = sitk.Resample(shells_sitk, tgt_img, final_tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        tgt_v, _ = to_xyz(tgt_img)
        tgt_sh, _ = to_xyz(shells_on_tgt)

        all_bone = tgt_v[tgt_sh > 0]
        med_ref = float(np.median(all_bone)) + 1e-6 if all_bone.size > 0 else 1.0

        stats = {
            f"{prefix}_TX_MM": round(float(t_vec[0]), 3),
            f"{prefix}_TY_MM": round(float(t_vec[1]), 3),
            f"{prefix}_TZ_MM": round(float(t_vec[2]), 3),
            f"{prefix}_SHIFT_3D_MM": round(shift_3d, 3),
            f"{prefix}_MAX_ROT_DEG": round(max_rot_deg, 3),
            f"{prefix}_NMI_ID": round(nmi_id, 4) if not np.isnan(nmi_id) else np.nan,
            f"{prefix}_NMI_RIGID": round(nmi_rigid, 4) if not np.isnan(nmi_rigid) else np.nan,
            f"{prefix}_USED_RIGID": int(used_rigid),
        }

        max_p95 = 0.0
        max_comp = "NONE"
        for k, sname in SHELL_NAMES.items():
            vals = tgt_v[tgt_sh == k]
            if vals.size > 0:
                p50_r = float(np.percentile(vals, 50) / med_ref)
                p95_r = float(np.percentile(vals, 95) / med_ref)
                stats[f"{prefix}_P50R_{sname}"] = round(p50_r, 3)
                stats[f"{prefix}_P95R_{sname}"] = round(p95_r, 3)
                if k % 2 == 1 and p95_r > max_p95:  
                    max_p95 = p95_r
                    max_comp = sname
            else:
                stats[f"{prefix}_P50R_{sname}"] = np.nan
                stats[f"{prefix}_P95R_{sname}"] = np.nan

        stats[f"{prefix}_MAX_0_5_P95R"] = round(max_p95, 3)
        stats[f"{prefix}_MAX_0_5_COMP"] = max_comp
        return shells_on_tgt, stats


    def _init_worker():
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"


    def process_one_knee(task: dict) -> dict:
        t0 = time.perf_counter()
        tag = task["TAG"]
        sub_dir = OUT_ROOT / f"sub-{task['ID']}" / "ses-V00"
        dess_shell_path = sub_dir / f"{tag}_DESS_3D_shells_RAS.nii.gz"
        sag_shell_path = sub_dir / f"{tag}_SAG_IW_FS_shells.nii.gz"
        cor_shell_path = sub_dir / f"{tag}_COR_IW_shells.nii.gz"

        base_rec = {
            "ID": task["ID"],
            "SIDE": task["SIDE"],
            "TAG": tag,
            "SERIAL_NUM": task["SERIAL_NUM"],
            "DESS_STRICT": int(task["DESS_STRICT"]),
            "HAS_SAG": bool(task["HAS_SAG"]),
            "HAS_COR": bool(task["HAS_COR"]),
            "TRIAD_STRICT": bool(task["TRIAD_STRICT"]),
            "SHELL_DESS_PATH": str(dess_shell_path),
            "SHELL_SAG_PATH": str(sag_shell_path) if task["HAS_SAG"] else "",
            "SHELL_COR_PATH": str(cor_shell_path) if task["HAS_COR"] else "",
            "STATUS": "FAIL",
            "QC_ALERT": "",
            "ERROR_MSG": "",
            "PROC_TIME_S": 0.0,
            "FINISHED_AT": "",
        }

        try:
            dess_img = sitk.ReadImage(task["DESS_NII_PATH"], sitk.sitkFloat32)
            seg_dess = sitk.ReadImage(task["SEG_RAS_NII_PATH"], sitk.sitkUInt8)
            _, sp = to_xyz(dess_img)
            seg_xyz, _ = to_xyz(seg_dess)

            shells_xyz, pstats = build_subchondral_shells_v31(seg_xyz, sp)
            vox_ml = (sp[0] * sp[1] * sp[2]) / 1000.0
            for k, sname in SHELL_NAMES.items():
                base_rec[f"VOL_{sname}_mL"] = round(float(np.sum(shells_xyz == k) * vox_ml), 4)
            base_rec.update(pstats)

            shells_sitk = sitk.GetImageFromArray(shells_xyz.transpose(2, 1, 0))
            shells_sitk.CopyInformation(seg_dess)
            atomic_write_sitk(shells_sitk, dess_shell_path)

            alerts = []
            if task["HAS_SAG"]:
                sag_img = sitk.ReadImage(task["SAG_NII_PATH"], sitk.sitkFloat32)
                sh_sag, sag_stats = register_and_project_shells(dess_img, seg_dess, shells_sitk, sag_img, "SAG")
                atomic_write_sitk(sh_sag, sag_shell_path)
                base_rec.update(sag_stats)
                if sag_stats["SAG_SHIFT_3D_MM"] > 2.0:
                    alerts.append(f"SAG_SHIFT>{sag_stats['SAG_SHIFT_3D_MM']:.1f}mm")
                if sag_stats["SAG_MAX_0_5_P95R"] > 4.5:
                    alerts.append(f"SAG_HIGH_SIG({sag_stats['SAG_MAX_0_5_COMP']}={sag_stats['SAG_MAX_0_5_P95R']:.1f})")
                if not sag_stats["SAG_USED_RIGID"]:
                    alerts.append("SAG_RIGID_FALLBACK")

            if task["HAS_COR"]:
                cor_img = sitk.ReadImage(task["COR_NII_PATH"], sitk.sitkFloat32)
                sh_cor, cor_stats = register_and_project_shells(dess_img, seg_dess, shells_sitk, cor_img, "COR")
                atomic_write_sitk(sh_cor, cor_shell_path)
                base_rec.update(cor_stats)
                if cor_stats["COR_SHIFT_3D_MM"] > 4.0:
                    alerts.append(f"COR_SHIFT>{cor_stats['COR_SHIFT_3D_MM']:.1f}mm")
                if not cor_stats["COR_USED_RIGID"]:
                    alerts.append("COR_RIGID_FALLBACK")

            if task["DESS_STRICT"] != 1:
                alerts.append("DESS_NON_STRICT")

            base_rec["STATUS"] = "OK"
            base_rec["QC_ALERT"] = "; ".join(alerts) if alerts else "PASS"
        except Exception as exc:
            base_rec["STATUS"] = "FAIL"
            base_rec["QC_ALERT"] = "EXCEPTION"
            base_rec["ERROR_MSG"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

        base_rec["PROC_TIME_S"] = round(time.perf_counter() - t0, 2)
        base_rec["FINISHED_AT"] = datetime.now().isoformat(timespec="seconds")
        return base_rec


    def load_done_tags(jsonl_path: Path, tasks_by_tag: dict) -> set:
        done = set()
        if not jsonl_path.exists():
            return done
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tag = rec.get("TAG")
                if rec.get("STATUS") != "OK" or tag not in tasks_by_tag:
                    continue
                t = tasks_by_tag[tag]
                p_dess = Path(rec.get("SHELL_DESS_PATH", ""))
                ok_dess = p_dess.exists() and p_dess.stat().st_size > 1024
                p_sag = Path(rec.get("SHELL_SAG_PATH", ""))
                ok_sag = (not t["HAS_SAG"]) or (p_sag.exists() and p_sag.stat().st_size > 1024)
                p_cor = Path(rec.get("SHELL_COR_PATH", ""))
                ok_cor = (not t["HAS_COR"]) or (p_cor.exists() and p_cor.stat().st_size > 1024)
                if ok_dess and ok_sag and ok_cor:
                    done.add(tag)
                else:
                    done.discard(tag)
        return done


    def append_jsonl(jsonl_path: Path, rec: dict):
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


    def export_master_csv(jsonl_path: Path, base_df: pd.DataFrame):
        if not jsonl_path.exists():
            return
        latest_by_tag = {}
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "TAG" in rec:
                    latest_by_tag[rec["TAG"]] = rec

        if not latest_by_tag:
            return
        qc_df = pd.DataFrame(list(latest_by_tag.values()))
        keep_cols = [c for c in qc_df.columns if c not in {"ID", "SIDE", "SERIAL_NUM", "DESS_STRICT", "HAS_SAG", "HAS_COR", "TRIAD_STRICT"}]
        out_df = base_df[["ID", "SIDE", "TAG", "SERIAL_NUM", "KL", "WOMKP", "MCMJSW", "DESS_STRICT", "HAS_SAG", "HAS_COR", "TRIAD_STRICT"]].merge(
            qc_df[keep_cols], on="TAG", how="left"
        )
        for dst in [LINUX_CSV_19, WIN_CSV_19]:
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
                out_df.to_csv(tmp, index=False, encoding="utf-8-sig")
                os.replace(tmp, dst)
            except Exception as exc:
                log_msg(f"Warning: writing {dst} failed ({exc}); the main workflow is unaffected.")


    def build_tasks() -> pd.DataFrame:
        df16 = pd.read_csv(CSV_16, dtype={"ID": str, "SERIAL_NUM": str})
        df18 = pd.read_csv(CSV_18, dtype={"ID": str, "SERIAL_NUM": str})
        df02 = pd.read_csv(CLEAN_DIR / "02_oai_baseline_bilateral_wide.csv", dtype={"ID": str})

        ok16 = df16[df16["PREPROC_STATUS"] == "OK"].copy()
        ok16["TAG"] = "sub-" + ok16["ID"] + "_ses-V00_" + ok16["SIDE"]
        ok16 = ok16.drop_duplicates(["TAG", "SEQ_STD"])

        base = df18[["ID", "SIDE", "TAG", "SERIAL_NUM", "USE_STRICT", "PREPROC_NII_PATH", "SEG_RAS_NII_PATH"]].rename(
            columns={"PREPROC_NII_PATH": "DESS_NII_PATH", "USE_STRICT": "DESS_STRICT"}
        )
        for seq, prefix in [("SAG_IW_FS", "SAG"), ("COR_IW", "COR")]:
            sub = ok16[ok16["SEQ_STD"] == seq][["TAG", "PREPROC_NII_PATH", "USE_STRICT"]].rename(
                columns={"PREPROC_NII_PATH": f"{prefix}_NII_PATH", "USE_STRICT": f"{prefix}_STRICT"}
            )
            base = base.merge(sub, on="TAG", how="left")

        base["HAS_SAG"] = base["SAG_NII_PATH"].notna() & base["SAG_NII_PATH"].apply(lambda p: pd.notna(p) and Path(str(p)).exists())
        base["HAS_COR"] = base["COR_NII_PATH"].notna() & base["COR_NII_PATH"].apply(lambda p: pd.notna(p) and Path(str(p)).exists())
        base["TRIAD_STRICT"] = (
            base["HAS_SAG"] & base["HAS_COR"]
            & (base["DESS_STRICT"] == 1) & (base["SAG_STRICT"] == 1) & (base["COR_STRICT"] == 1)
        )

        clin = df02[["ID", "V00XRKL_L", "V00XRKL_R", "V00_WOMKP_L", "V00_WOMKP_R", "V00_MCMJSW_L", "V00_MCMJSW_R"]]
        base = base.merge(clin, on="ID", how="left")
        base["KL"] = np.where(base["SIDE"] == "L", base["V00XRKL_L"], base["V00XRKL_R"])
        base["WOMKP"] = np.where(base["SIDE"] == "L", base["V00_WOMKP_L"], base["V00_WOMKP_R"])
        base["MCMJSW"] = np.where(base["SIDE"] == "L", base["V00_MCMJSW_L"], base["V00_MCMJSW_R"])
        return base.sort_values(["ID", "SIDE"]).reset_index(drop=True)


    def main():
        parser = argparse.ArgumentParser(description="Phase 5B 12-shell construction and rigid multi-sequence alignment")
        parser.add_argument("--workers", type=int, default=8)
        parser.add_argument("--chunk-size", type=int, default=30)
        parser.add_argument("--max-knees", type=int, default=0, help="0 processes all 1944 knees; >0 processes only the first N knees for a quick smoke test")
        args = parser.parse_args()

        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        base_df = build_tasks()
        if args.max_knees > 0:
            base_df = base_df.iloc[: args.max_knees].copy()

        tasks = base_df.to_dict(orient="records")
        tasks_by_tag = {t["TAG"]: t for t in tasks}
        done_tags = load_done_tags(JSONL_PATH, tasks_by_tag)
        pending = [t for t in tasks if t["TAG"] not in done_tags]

        log_msg(f"Starting Phase 5B | Total targets={len(tasks)} | Already completed and skipped={len(done_tags)} | Pending={len(pending)} | workers={args.workers}")
        if not pending:
            export_master_csv(JSONL_PATH, base_df)
            log_msg("All tasks completed; master table synchronized.")
            return

        t_start = time.perf_counter()
        ok_cnt = 0
        alert_cnt = 0
        fail_cnt = 0

        with Pool(processes=args.workers, initializer=_init_worker) as pool:
            for i in range(0, len(pending), args.chunk_size):
                chunk = pending[i : i + args.chunk_size]
                c_idx = i // args.chunk_size + 1
                n_chunks = (len(pending) + args.chunk_size - 1) // args.chunk_size
                c_t0 = time.perf_counter()
                c_ok = 0
                c_fail = 0
                c_alert = 0

                for rec in pool.imap_unordered(process_one_knee, chunk, chunksize=1):
                    append_jsonl(JSONL_PATH, rec)
                    if rec["STATUS"] == "OK":
                        ok_cnt += 1
                        c_ok += 1
                        if rec["QC_ALERT"] != "PASS":
                            alert_cnt += 1
                            c_alert += 1
                    else:
                        fail_cnt += 1
                        c_fail += 1

                export_master_csv(JSONL_PATH, base_df)
                total_done = len(done_tags) + ok_cnt
                elapsed = time.perf_counter() - t_start
                speed = ok_cnt / max(elapsed, 1e-3)
                eta_s = (len(pending) - ok_cnt - fail_cnt) / max(speed, 1e-4)
                log_msg(
                    f"[Chunk {c_idx}/{n_chunks}] OK={c_ok}, Alert={c_alert}, FAIL={c_fail}, "
                    f"ChunkTime={time.perf_counter() - c_t0:.1f}s | "
                    f"TotalOK={total_done}/{len(tasks)} | Speed={speed:.2f} knee/s | ETA={eta_s/60:.1f} min"
                )

        log_msg(f"Phase 5B run complete | OK in this run={ok_cnt}, Alert={alert_cnt}, FAIL={fail_cnt} | Total elapsed={(time.perf_counter()-t_start)/60:.1f} min")


    if __name__ == "__main__":
        main()

# rescue: source P05B-B048
# Cross-checked against standalone phase5b_rescue_alerts_v2.py (path-normalized AST identical).
if _stage == 'rescue':
    #!/usr/bin/env python3
    """
    Phase 5B targeted registration rescue script (v2 Coarse-to-Fine Multi-Peak 3D Rigid Rescue):
    Apply joint-focused, true 3D full-space multi-peak coarse search and top-3 fine rigid registration only to sequences with registration/high-signal alerts in master table 19.
    Automatically back up the pre-rescue master table and shell files, atomically update the shell files, and synchronize master table 19 to both locations.
    """

    import argparse
    import os
    import shutil
    import time
    import traceback
    from datetime import datetime
    from multiprocessing import Pool
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import SimpleITK as sitk

    CLEAN_DIR = Path(f"{OAI_ROOT}/cleaned_master_tables")
    CSV_16 = CLEAN_DIR / "16_oai_v00_tier1_2_preproc_qc_master.csv"
    CSV_18 = Path(f"{OAI_WORK}/oai_mri_seg_nnunet/18_oai_v00_tier1_2_dess_seg_qc_master.csv")

    SHELL_ROOT = Path(f"{OAI_WORK}/oai_mri_shells_multiseq")
    LINUX_CSV_19 = SHELL_ROOT / "19_oai_v00_tier1_2_shells_multiseq_qc_master.csv"
    WIN_CSV_19 = CLEAN_DIR / "19_oai_v00_tier1_2_shells_multiseq_qc_master.csv"
    BACKUP_CSV_19 = SHELL_ROOT / "19_oai_v00_tier1_2_shells_multiseq_qc_master_pre_rescue.csv"
    BACKUP_NII_DIR = SHELL_ROOT / "_pre_rescue_backup"
    LOG_PATH = SHELL_ROOT / "phase5b_rescue_v2.log"

    SHELL_NAMES = {
        1: "MedFem_0_5",   2: "MedFem_5_10",
        3: "LatFem_0_5",   4: "LatFem_5_10",
        5: "Trochlea_0_5", 6: "Trochlea_5_10",
        7: "MedTib_0_5",   8: "MedTib_5_10",
        9: "LatTib_0_5",   10: "LatTib_5_10",
        11: "Patella_0_5", 12: "Patella_5_10",
    }


    def log_msg(msg: str):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


    def to_xyz(img: sitk.Image):
        return sitk.GetArrayFromImage(img).transpose(2, 1, 0), img.GetSpacing()


    def atomic_write_sitk(img_sitk: sitk.Image, out_path: Path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.parent / f".tmp_{os.getpid()}_{int(time.time() * 1000)}_{out_path.name}"
        sitk.WriteImage(img_sitk, str(tmp), useCompression=True)
        os.replace(tmp, out_path)


    def calc_nmi_bins(a: np.ndarray, b: np.ndarray, bins: int = 32) -> float:
        if a.size < 200:
            return -1.0
        a = np.clip(a, np.percentile(a, 1.0), np.percentile(a, 99.0))
        b = np.clip(b, np.percentile(b, 1.0), np.percentile(b, 99.0))
        h2d, _, _ = np.histogram2d(a, b, bins=bins)
        s = h2d.sum()
        if s <= 0:
            return -1.0
        pxy = h2d / s
        px, py = pxy.sum(axis=1), pxy.sum(axis=0)
        hx = -np.sum(px[px > 0] * np.log(px[px > 0]))
        hy = -np.sum(py[py > 0] * np.log(py[py > 0]))
        hxy = -np.sum(pxy[pxy > 0] * np.log(pxy[pxy > 0]))
        return float((hx + hy) / hxy) if hxy > 0 else -1.0


    def quantize_array(arr: np.ndarray, nbins: int = 24) -> np.ndarray:
        pos = arr[arr > 0]
        if pos.size < 10:
            return np.zeros(arr.shape, dtype=np.int32)
        lo, hi = np.percentile(pos, [1.0, 99.0])
        if hi <= lo:
            hi = lo + 1.0
        q = np.floor((np.clip(arr, lo, hi) - lo) / (hi - lo) * (nbins - 1e-4)).astype(np.int32)
        return np.clip(q, 0, nbins - 1)


    def make_joint_bone_mask(seg_dess: sitk.Image, half_z_mm: float = 35.0) -> sitk.Image:
        seg_xyz, sp = to_xyz(seg_dess)
        art = np.isin(seg_xyz, [4, 5, 6, 7, 8, 9])
        z_c = np.argwhere(art)[:, 2].mean() if np.any(art) else seg_xyz.shape[2] / 2.0
        half_z_vox = half_z_mm / sp[2]
        z_idx = np.arange(seg_xyz.shape[2])[None, None, :]
        jb = np.isin(seg_xyz, [1, 2, 3]) & (np.abs(z_idx - z_c) <= half_z_vox)
        img = sitk.GetImageFromArray(jb.astype(np.uint8).transpose(2, 1, 0))
        img.CopyInformation(seg_dess)
        return img


    def rescue_rigid_v2(dess_img: sitk.Image, seg_dess: sitk.Image, shells_sitk: sitk.Image, tgt_img: sitk.Image, prefix: str):
        bone_dess = sitk.Cast((seg_dess == 1) | (seg_dess == 2), sitk.sitkUInt8)
        joint_bone = make_joint_bone_mask(seg_dess, half_z_mm=35.0)
        lss = sitk.LabelShapeStatisticsImageFilter()
        lss.Execute(bone_dess)
        center = lss.GetCentroid(1)

    
        iso_sp = 4.0
        pad_vox = 11  # ±44 mm
        sz_t = tgt_img.GetSize()
        corners = np.array([
            tgt_img.TransformIndexToPhysicalPoint((ix, iy, iz))
            for ix in (0, sz_t[0] - 1) for iy in (0, sz_t[1] - 1) for iz in (0, sz_t[2] - 1)
        ])
        p_min, p_max = corners.min(axis=0), corners.max(axis=0)
        n_xyz = (np.ceil((p_max - p_min) / iso_sp).astype(int) + 1).tolist()

        tgt_grid = sitk.Image(n_xyz, sitk.sitkFloat32)
        tgt_grid.SetOrigin(p_min.tolist())
        tgt_grid.SetSpacing([iso_sp] * 3)
        tgt_grid.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

        pad_origin = (p_min - pad_vox * iso_sp).tolist()
        pad_size = [n + 2 * pad_vox for n in n_xyz]
        dess_grid = sitk.Image(pad_size, sitk.sitkFloat32)
        dess_grid.SetOrigin(pad_origin)
        dess_grid.SetSpacing([iso_sp] * 3)
        dess_grid.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

        T_arr, _ = to_xyz(sitk.Resample(tgt_img, tgt_grid, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32))
        T_fg = T_arr > 0
        T_q = quantize_array(T_arr, 24)

        dess_sm = sitk.SmoothingRecursiveGaussian(dess_img, 1.8)
        D_pad, _ = to_xyz(sitk.Resample(dess_sm, dess_grid, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32))
        D_q = quantize_array(D_pad, 24)

        jb_pad_img = sitk.BinaryDilate(
            sitk.Resample(joint_bone, dess_grid, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8),
            [1, 1, 1],
        )
        B_pad = sitk.GetArrayFromImage(jb_pad_img).transpose(2, 1, 0) > 0
        min_valid = max(120, int(0.50 * B_pad.sum()))
        Nx, Ny, Nz = n_xyz

        def score_idx(di, dj, dk):
            b_sub = B_pad[pad_vox + di : pad_vox + di + Nx, pad_vox + dj : pad_vox + dj + Ny, pad_vox + dk : pad_vox + dk + Nz]
            valid = b_sub & T_fg
            nv = int(valid.sum())
            if nv < min_valid:
                return -1.0
            d_sub = D_q[pad_vox + di : pad_vox + di + Nx, pad_vox + dj : pad_vox + dj + Ny, pad_vox + dk : pad_vox + dk + Nz]
            h = np.bincount(T_q[valid] * 24 + d_sub[valid], minlength=576).reshape(24, 24)
            pxy = h / nv
            px, py = pxy.sum(axis=1), pxy.sum(axis=0)
            hx = -np.sum(px[px > 0] * np.log(px[px > 0]))
            hy = -np.sum(py[py > 0] * np.log(py[py > 0]))
            hxy = -np.sum(pxy[pxy > 0] * np.log(pxy[pxy > 0]))
            return float((hx + hy) / hxy) if hxy > 0 else -1.0

        grid_scores = []
        for di in range(-8, 9, 2):
            for dj in range(-8, 9, 2):
                for dk in range(-10, 11, 2):
                    sc = score_idx(di, dj, dk)
                    if sc > 0:
                        grid_scores.append((sc, di, dj, dk))
        grid_scores.sort(key=lambda x: x[0], reverse=True)

        peaks_mm = []
        for sc, di, dj, dk in grid_scores:
            cand = np.array([di, dj, dk]) * iso_sp
            if all(np.linalg.norm(cand - p) >= 14.0 for p in peaks_mm):
                best_loc, best_ijk = sc, (di, dj, dk)
                for oi in (-1, 0, 1):
                    for oj in (-1, 0, 1):
                        for ok in (-1, 0, 1):
                            ni, nj, nk = di + oi, dj + oj, dk + ok
                            if abs(ni) <= pad_vox and abs(nj) <= pad_vox and abs(nk) <= pad_vox:
                                s2 = score_idx(ni, nj, nk)
                                if s2 > best_loc:
                                    best_loc, best_ijk = s2, (ni, nj, nk)
                peaks_mm.append(np.array(best_ijk) * iso_sp)
                if len(peaks_mm) >= 3:
                    break
        if all(np.linalg.norm(p) >= 10.0 for p in peaks_mm):
            peaks_mm.append(np.array([0.0, 0.0, 0.0]))

    
        tgt_np = sitk.GetArrayFromImage(tgt_img)
        tgt_fg_fine = tgt_np > 0
        rad8 = [max(1, int(round(8.0 / s))) for s in tgt_img.GetSpacing()]
        rad6 = [max(1, int(round(6.0 / s))) for s in tgt_img.GetSpacing()]
        expected_jb_vox = int(
            np.sum(sitk.GetArrayFromImage(joint_bone) > 0)
            * np.prod(dess_img.GetSpacing())
            / np.prod(tgt_img.GetSpacing())
        )
        dess_id_np = sitk.GetArrayFromImage(
            sitk.Resample(dess_img, tgt_img, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        )

        best_tx, best_score, best_info = None, -1.0, None
        for init_t in peaks_mm:
            tx = sitk.Euler3DTransform()
            tx.SetCenter(center)
            tx.SetTranslation(tuple(float(v) for v in init_t))

            jb_c = sitk.Resample(joint_bone, tgt_img, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
            fixed_mask = sitk.BinaryDilate(jb_c, rad8)
            if np.sum(sitk.GetArrayFromImage(fixed_mask) > 0) < 300:
                continue

            reg = sitk.ImageRegistrationMethod()
            reg.SetMetricAsMattesMutualInformation(32)
            reg.SetMetricSamplingStrategy(reg.RANDOM)
            reg.SetMetricSamplingPercentage(0.30)
            reg.SetMetricFixedMask(fixed_mask)
            reg.SetInterpolator(sitk.sitkLinear)
            reg.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 200, 0.5)
            reg.SetOptimizerScalesFromPhysicalShift()
            reg.SetShrinkFactorsPerLevel([2, 1])
            reg.SetSmoothingSigmasPerLevel([1.5, 0.0])
            reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
            reg.SetInitialTransform(tx, True)
            try:
                reg.Execute(tgt_img, dess_img)
            except Exception:
                continue

            t_vec = tx.GetTranslation()
            sh = float(np.linalg.norm(t_vec))
            rot = float(max(abs(np.degrees(tx.GetAngleX())), abs(np.degrees(tx.GetAngleY())), abs(np.degrees(tx.GetAngleZ()))))
            if sh > 45.0 or rot > 15.0:
                continue

            jb_fin = sitk.Resample(joint_bone, tgt_img, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
            jb_fin_arr = sitk.GetArrayFromImage(jb_fin) > 0
            if expected_jb_vox > 0 and np.sum(jb_fin_arr & tgt_fg_fine) < 0.45 * expected_jb_vox:
                continue

            eval_mask = (sitk.GetArrayFromImage(sitk.BinaryDilate(jb_fin, rad6)) > 0) & tgt_fg_fine
            dess_reg_np = sitk.GetArrayFromImage(
                sitk.Resample(dess_img, tgt_img, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            )
            nmi_res = calc_nmi_bins(tgt_np[eval_mask], dess_reg_np[eval_mask], bins=32)
            nmi_id = calc_nmi_bins(tgt_np[eval_mask], dess_id_np[eval_mask], bins=32)

            if nmi_res > best_score:
                best_score = nmi_res
                best_tx = tx
                best_info = {
                    "tx": float(t_vec[0]), "ty": float(t_vec[1]), "tz": float(t_vec[2]),
                    "shift_3d": sh, "max_rot_deg": rot,
                    "nmi_id": nmi_id, "nmi_rigid": nmi_res,
                }

        if best_tx is not None and best_info["nmi_rigid"] >= best_info["nmi_id"] - 1e-4:
            final_tx = best_tx
            used_rigid = 1
        else:
            final_tx = sitk.Transform()
            used_rigid = 0
            best_info = {"tx": 0.0, "ty": 0.0, "tz": 0.0, "shift_3d": 0.0, "max_rot_deg": 0.0, "nmi_id": np.nan, "nmi_rigid": np.nan}

        shells_on_tgt = sitk.Resample(shells_sitk, tgt_img, final_tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        tgt_v, _ = to_xyz(tgt_img)
        tgt_sh, _ = to_xyz(shells_on_tgt)

        all_bone = tgt_v[tgt_sh > 0]
        med_ref = float(np.median(all_bone)) + 1e-6 if all_bone.size > 0 else 1.0

        stats = {
            f"{prefix}_TX_MM": round(best_info["tx"], 3),
            f"{prefix}_TY_MM": round(best_info["ty"], 3),
            f"{prefix}_TZ_MM": round(best_info["tz"], 3),
            f"{prefix}_SHIFT_3D_MM": round(best_info["shift_3d"], 3),
            f"{prefix}_MAX_ROT_DEG": round(best_info["max_rot_deg"], 3),
            f"{prefix}_NMI_ID": round(best_info["nmi_id"], 4) if not np.isnan(best_info["nmi_id"]) else np.nan,
            f"{prefix}_NMI_RIGID": round(best_info["nmi_rigid"], 4) if not np.isnan(best_info["nmi_rigid"]) else np.nan,
            f"{prefix}_USED_RIGID": int(used_rigid),
            f"{prefix}_RESCUED_V2": 1,
        }

        max_p95, max_comp = 0.0, "NONE"
        for k, sname in SHELL_NAMES.items():
            vals = tgt_v[tgt_sh == k]
            if vals.size > 0:
                p50_r = float(np.percentile(vals, 50) / med_ref)
                p95_r = float(np.percentile(vals, 95) / med_ref)
                stats[f"{prefix}_P50R_{sname}"] = round(p50_r, 3)
                stats[f"{prefix}_P95R_{sname}"] = round(p95_r, 3)
                if k % 2 == 1 and p95_r > max_p95:
                    max_p95, max_comp = p95_r, sname
            else:
                stats[f"{prefix}_P50R_{sname}"] = np.nan
                stats[f"{prefix}_P95R_{sname}"] = np.nan

        stats[f"{prefix}_MAX_0_5_P95R"] = round(max_p95, 3)
        stats[f"{prefix}_MAX_0_5_COMP"] = max_comp
        return shells_on_tgt, stats


    def _init_worker():
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"


    def run_one_task(task: dict) -> dict:
        t0 = time.perf_counter()
        tag = task["TAG"]
        updates = {"TAG": tag, "RESCUE_ERR": ""}
        try:
            dess_img = sitk.ReadImage(task["DESS_NII_PATH"], sitk.sitkFloat32)
            seg_dess = sitk.ReadImage(task["SEG_RAS_NII_PATH"], sitk.sitkUInt8)
            shells_sitk = sitk.ReadImage(task["SHELL_DESS_PATH"], sitk.sitkUInt8)

            if task["DO_SAG"]:
                sag_out = Path(task["SHELL_SAG_PATH"])
                bak = BACKUP_NII_DIR / sag_out.name
                if sag_out.exists() and not bak.exists():
                    shutil.copy2(sag_out, bak)
                sag_img = sitk.ReadImage(task["SAG_NII_PATH"], sitk.sitkFloat32)
                sh_sag, sag_st = rescue_rigid_v2(dess_img, seg_dess, shells_sitk, sag_img, "SAG")
                atomic_write_sitk(sh_sag, sag_out)
                updates.update(sag_st)

            if task["DO_COR"]:
                cor_out = Path(task["SHELL_COR_PATH"])
                bak = BACKUP_NII_DIR / cor_out.name
                if cor_out.exists() and not bak.exists():
                    shutil.copy2(cor_out, bak)
                cor_img = sitk.ReadImage(task["COR_NII_PATH"], sitk.sitkFloat32)
                sh_cor, cor_st = rescue_rigid_v2(dess_img, seg_dess, shells_sitk, cor_img, "COR")
                atomic_write_sitk(sh_cor, cor_out)
                updates.update(cor_st)
        except Exception as exc:
            updates["RESCUE_ERR"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

        updates["RESCUE_TIME_S"] = round(time.perf_counter() - t0, 2)
        return updates


    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("--workers", type=int, default=8)
        args = parser.parse_args()

        BACKUP_NII_DIR.mkdir(parents=True, exist_ok=True)
        if not BACKUP_CSV_19.exists():
            shutil.copy2(LINUX_CSV_19, BACKUP_CSV_19)
            log_msg(f"Backed up pre-rescue master table 19: {BACKUP_CSV_19}")

        df19 = pd.read_csv(BACKUP_CSV_19, dtype={"ID": str, "SERIAL_NUM": str})
        df16 = pd.read_csv(CSV_16, dtype={"ID": str, "SERIAL_NUM": str})
        df18 = pd.read_csv(CSV_18, dtype={"ID": str, "SERIAL_NUM": str})

        ok16 = df16[df16["PREPROC_STATUS"] == "OK"].copy()
        ok16["TAG"] = "sub-" + ok16["ID"] + "_ses-V00_" + ok16["SIDE"]
        ok16 = ok16.drop_duplicates(["TAG", "SEQ_STD"])

        path_df = df19[["TAG", "HAS_SAG", "HAS_COR", "SHELL_DESS_PATH", "SHELL_SAG_PATH", "SHELL_COR_PATH",
                        "SAG_USED_RIGID", "SAG_SHIFT_3D_MM", "SAG_MAX_0_5_P95R",
                        "COR_USED_RIGID", "COR_SHIFT_3D_MM"]].merge(
            df18[["TAG", "PREPROC_NII_PATH", "SEG_RAS_NII_PATH"]].rename(columns={"PREPROC_NII_PATH": "DESS_NII_PATH"}),
            on="TAG", how="left",
        ).merge(
            ok16[ok16["SEQ_STD"] == "SAG_IW_FS"][["TAG", "PREPROC_NII_PATH"]].rename(columns={"PREPROC_NII_PATH": "SAG_NII_PATH"}),
            on="TAG", how="left",
        ).merge(
            ok16[ok16["SEQ_STD"] == "COR_IW"][["TAG", "PREPROC_NII_PATH"]].rename(columns={"PREPROC_NII_PATH": "COR_NII_PATH"}),
            on="TAG", how="left",
        )

        path_df["DO_SAG"] = (
            (path_df["HAS_SAG"] == True)
            & ((path_df["SAG_USED_RIGID"] == 0) | (path_df["SAG_SHIFT_3D_MM"] > 2.0) | (path_df["SAG_MAX_0_5_P95R"] > 4.5))
        )
        path_df["DO_COR"] = (
            (path_df["HAS_COR"] == True)
            & ((path_df["COR_USED_RIGID"] == 0) | (path_df["COR_SHIFT_3D_MM"] > 4.0))
        )

        todo = path_df[path_df["DO_SAG"] | path_df["DO_COR"]].copy()
        log_msg(
            f"Starting Phase 5B v2 targeted rescue | Target knees={len(todo)} "
            f"(SAG sequences={int(todo['DO_SAG'].sum())}, COR sequences={int(todo['DO_COR'].sum())}) | workers={args.workers}"
        )

    
        df19["SAG_RESCUED_V2"] = 0
        df19["COR_RESCUED_V2"] = 0

        t0 = time.perf_counter()
        results = []
        with Pool(processes=args.workers, initializer=_init_worker) as pool:
            for i, res in enumerate(pool.imap_unordered(run_one_task, todo.to_dict(orient="records"), chunksize=1), 1):
                results.append(res)
                if i % 15 == 0 or i == len(todo):
                    log_msg(f"Rescue progress: {i}/{len(todo)} knees | Elapsed={time.perf_counter() - t0:.1f}s")

        err_cnt = 0
        df19_idx = df19.set_index("TAG")
        for res in results:
            tag = res["TAG"]
            if res["RESCUE_ERR"]:
                err_cnt += 1
                log_msg(f"ERROR [{tag}]: {res['RESCUE_ERR']}")
                continue
            for col, val in res.items():
                if col in ("TAG", "RESCUE_ERR", "RESCUE_TIME_S"):
                    continue
                df19_idx.at[tag, col] = val

        df19 = df19_idx.reset_index()

    
        new_alerts = []
        for _, r in df19.iterrows():
            al = []
            if r["HAS_SAG"]:
                if r["SAG_USED_RIGID"] == 0:
                    al.append("SAG_RIGID_FAIL")
                if pd.notna(r["SAG_MAX_0_5_P95R"]) and r["SAG_MAX_0_5_P95R"] > 4.5:
                    al.append(f"SAG_HIGH_SIG({r['SAG_MAX_0_5_COMP']}={r['SAG_MAX_0_5_P95R']:.1f})")
                if r["SAG_RESCUED_V2"] == 1:
                    al.append(f"SAG_RESCUED_V2(sh={r['SAG_SHIFT_3D_MM']:.1f}mm)")
            if r["HAS_COR"]:
                if r["COR_USED_RIGID"] == 0:
                    al.append("COR_RIGID_FAIL")
                if r["COR_RESCUED_V2"] == 1:
                    al.append(f"COR_RESCUED_V2(sh={r['COR_SHIFT_3D_MM']:.1f}mm)")
            if r["DESS_STRICT"] != 1:
                al.append("DESS_NON_STRICT")
            new_alerts.append("; ".join(al) if al else "PASS")
        df19["QC_ALERT"] = new_alerts

        for dst in [LINUX_CSV_19, WIN_CSV_19]:
            tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
            df19.to_csv(tmp, index=False, encoding="utf-8-sig")
            os.replace(tmp, dst)

        log_msg(f"Phase 5B v2 targeted rescue complete | Errors={err_cnt} | Total elapsed={time.perf_counter() - t0:.1f}s")
        print("\n=== Core QC metrics before and after rescue (full cohort N=1944) ===")
        pre = pd.read_csv(BACKUP_CSV_19, dtype={"ID": str, "SERIAL_NUM": str})
        print(f"SAG_USED_RIGID == 0 : {int((pre['SAG_USED_RIGID'] == 0).sum())} -> {int((df19['SAG_USED_RIGID'] == 0).sum())} knees")
        print(f"COR_USED_RIGID == 0 : {int((pre['COR_USED_RIGID'] == 0).sum())} -> {int((df19['COR_USED_RIGID'] == 0).sum())} knees")
        print(f"SAG_HIGH_SIG (>4.5) : {int((pre['SAG_MAX_0_5_P95R'] > 4.5).sum())} -> {int((df19['SAG_MAX_0_5_P95R'] > 4.5).sum())} knees")
        print(f"Total knees covered by v2 rescue: {int(((df19['SAG_RESCUED_V2'] == 1) | (df19['COR_RESCUED_V2'] == 1)).sum())} knees "
              f"(SAG={int(df19['SAG_RESCUED_V2'].sum())}, COR={int(df19['COR_RESCUED_V2'].sum())})")

        rem_hi = df19[df19["SAG_MAX_0_5_P95R"] > 4.5][["TAG", "KL", "WOMKP", "SAG_SHIFT_3D_MM", "SAG_MAX_0_5_COMP", "SAG_MAX_0_5_P95R", "QC_ALERT"]]
        print(f"\n=== Knees with persistent SAG_HIGH_SIG (>4.5) after rescue ({len(rem_hi)} knees; manual review required to distinguish metal artifacts from true severe BMLs) ===")
        print(rem_hi.to_string(index=False))


    if __name__ == "__main__":
        main()

# shell_qc: source P05B-B054
if _stage == 'shell_qc':
    import hashlib
    import json
    import os
    import shutil
    from datetime import datetime
    from pathlib import Path
    import pandas as pd


    SHELL_ROOT = Path(f"{OAI_WORK}/oai_mri_shells_multiseq")
    WIN_CLEAN = Path(f"{OAI_ROOT}/cleaned_master_tables")
    sheet_path = SHELL_ROOT / "qc_visual_audit" / "phase5b_post_rescue_visual_qc_sheet.csv"
    qdf = pd.read_csv(sheet_path, dtype={"ID": str, "SERIAL_NUM": str})
    valid_tags = set(qdf["TAG"])
    qdf["VISUAL_GRADE"] = "PASS"
    qdf["CLINICAL_NOTE"] = ""
    private = pd.read_csv(Path(OAI_ROOT) / "private_shell_qc_rules.csv", dtype=str).fillna("")
    assert private["TAG"].is_unique and len(private) == 10
    EXCLUDE_ARTIFACT, EXCLUDE_SAG_ALIGN, EXCLUDE_COR_ALIGN, EXCLUDE_BOTH_ALIGN, PASS_NOTES = [dict(zip(g.TAG, g.CLINICAL_NOTE)) for g in [private[private.VISUAL_GRADE == grade] for grade in ["EXCLUDE_ARTIFACT", "EXCLUDE_SAG_ALIGN", "EXCLUDE_COR_ALIGN", "EXCLUDE_BOTH_ALIGN", "PASS"]]]
    grade_maps = [
        ("EXCLUDE_ARTIFACT", EXCLUDE_ARTIFACT),
        ("EXCLUDE_SAG_ALIGN", EXCLUDE_SAG_ALIGN),
        ("EXCLUDE_COR_ALIGN", EXCLUDE_COR_ALIGN),
        ("EXCLUDE_BOTH_ALIGN", EXCLUDE_BOTH_ALIGN),
        ("PASS", PASS_NOTES),
    ]

    seen_excl = {}
    for grade, note_dict in grade_maps:
        for tag, note in note_dict.items():
            assert tag in valid_tags, f"TAG not in the 83-knee list; check spelling: {tag}"
            if grade != "PASS":
                assert tag not in seen_excl, f"TAG appears in multiple exclusion dictionaries: {tag} ({seen_excl[tag]} vs {grade})"
                seen_excl[tag] = grade
            qdf.loc[qdf["TAG"] == tag, ["VISUAL_GRADE", "CLINICAL_NOTE"]] = [grade, note]

    now_str = datetime.now().isoformat(timespec="seconds")
    qdf["REVIEWED_AT"] = now_str
    qdf.to_csv(sheet_path, index=False, encoding="utf-8-sig")


    csv19_l = SHELL_ROOT / "19_oai_v00_tier1_2_shells_multiseq_qc_master.csv"
    csv19_w = WIN_CLEAN / "19_oai_v00_tier1_2_shells_multiseq_qc_master.csv"
    df19 = pd.read_csv(csv19_l, dtype={"ID": str, "SERIAL_NUM": str})

    drop_old = [c for c in ["PHASE5B_VISUAL_GRADE", "PHASE5B_CLINICAL_NOTE", "PHASE5B_USE_STRICT"] if c in df19.columns]
    if drop_old:
        df19 = df19.drop(columns=drop_old)

    grade_merge = qdf[["TAG", "VISUAL_GRADE", "CLINICAL_NOTE"]].rename(
        columns={"VISUAL_GRADE": "PHASE5B_VISUAL_GRADE", "CLINICAL_NOTE": "PHASE5B_CLINICAL_NOTE"}
    )
    df19 = df19.merge(grade_merge, on="TAG", how="left")
    df19["PHASE5B_VISUAL_GRADE"] = df19["PHASE5B_VISUAL_GRADE"].fillna("PASS_AUTO")
    df19["PHASE5B_CLINICAL_NOTE"] = df19["PHASE5B_CLINICAL_NOTE"].fillna("")
    df19["PHASE5B_USE_STRICT"] = (
        (df19["STATUS"] == "OK")
        & (df19["TRIAD_STRICT"].astype(bool))
        & (df19["PHASE5B_VISUAL_GRADE"].isin(["PASS", "PASS_AUTO"]))
    ).astype(int)

    for dst in [csv19_l, csv19_w]:
        tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
        df19.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, dst)

