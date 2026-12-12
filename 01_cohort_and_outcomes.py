"""Cohort And Outcomes — source-derived research code (RC2).
Run a named stage on authorized local OAI data; see README.md.
Original statistical logic retained; this release candidate has not been run on OAI data.
"""
import os
import sys
from pathlib import Path

_STAGES = ['baseline', 'structural', 'longitudinal', 'pain_targets', 'lock']
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Stages: " + ", ".join(_STAGES))
        raise SystemExit(0)
    _stage = sys.argv.pop(1)
    if _stage not in _STAGES:
        raise SystemExit("Unknown stage: " + _stage)
    os.environ['KOA_STAGE_01'] = _stage
elif __name__ == "__mp_main__":
    _stage = os.environ.get('KOA_STAGE_01', "")
else:
    _stage = ""
if _stage:
    OAI_ROOT = str(Path(os.environ["OAI_ROOT"]).expanduser().resolve())
    OAI_WORK = str(Path(os.environ.get("OAI_WORK", OAI_ROOT)).expanduser().resolve())

# baseline: source P01-B036
if _stage == 'baseline':
    import re
    import json
    from datetime import datetime
    from pathlib import Path
    import pandas as pd
    import numpy as np

    # OAI 11-File Reproducible ETL Pipeline (Strict QC Edition - Fixed)
    DATA_DIR = Path(f"{OAI_ROOT}")
    OUT_DIR = DATA_DIR / "cleaned_master_tables"
    OUT_DIR.mkdir(parents=True, exist_ok=True)


    DOT_MISSING_PAT = re.compile(r"^\s*\.(?:[A-Za-z0-9])?(?::.*)?$")

    def read_oai_raw(path: Path) -> pd.DataFrame:
        assert path.exists(), f"Missing raw file: {path}"
        df = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False, low_memory=False)
        df.columns = df.columns.str.strip().str.upper()
        return df

    def clean_str_series(series: pd.Series) -> pd.Series:
        s = series.str.strip()
        is_miss = (s == "") | s.str.match(DOT_MISSING_PAT)
        return s.where(~is_miss, pd.NA)

    def parse_num(series: pd.Series) -> pd.Series:
        """Extract the numeric prefix and cast to standard NumPy float64 (replace pd.NA with np.nan to avoid ambiguous NAType boolean evaluation)."""
        s = clean_str_series(series)
        extracted = s.astype("string").str.extract(r"^(-?\d+(?:\.\d+)?)", expand=False)
        return pd.to_numeric(extracted, errors="coerce").astype("float64")

    def parse_label(series: pd.Series) -> pd.Series:
        """Extract the clean text label from '1: Male' and collapse consecutive spaces."""
        s = clean_str_series(series).astype("string")
        cleaned = s.str.replace(r"^-?\d+\s*:\s*", "", regex=True)
        cleaned = cleaned.str.replace(r"\s+", " ", regex=True).str.strip()
        return cleaned

    def nullable_flag(cond: pd.Series, valid_mask: pd.Series) -> pd.Series:
        """Create a nullable integer (0/1/<NA>) flag that preserves missing values and prevents silent conversion of NaN to 0."""
        cond_b = cond.fillna(False).astype(bool)
        valid_b = valid_mask.fillna(False).astype(bool)
        out = pd.Series(pd.NA, index=cond.index, dtype="Int64")
        out.loc[valid_b] = cond_b.loc[valid_b].astype("int64")
        return out

    def export_table(df: pd.DataFrame, stem: str) -> dict:
        csv_path = OUT_DIR / f"{stem}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        info = {
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "csv_path": str(csv_path),
            "csv_size_kb": round(csv_path.stat().st_size / 1024, 2),
            "parquet_saved": False,
        }
        try:
            pq_path = OUT_DIR / f"{stem}.parquet"
            df.to_parquet(pq_path, index=False)
            info["parquet_saved"] = True
            info["parquet_size_kb"] = round(pq_path.stat().st_size / 1024, 2)
        except Exception as e:
            info["parquet_note"] = f"Skipped parquet ({type(e).__name__}: {e})"
        return info

    enrol_raw = read_oai_raw(DATA_DIR / "Enrollees.txt")
    enrol_raw["ID"] = enrol_raw["ID"].str.strip()
    assert len(enrol_raw) == 4796 and enrol_raw["ID"].nunique() == 4796, "Unexpected Enrollees ID count or uniqueness!"
    assert enrol_raw["ID"].str.match(r"^\d{7}$").all(), "Found IDs that are not seven-digit numbers!"

    subj_enrol = pd.DataFrame({"ID": enrol_raw["ID"]})
    subj_enrol["ENROL_VERSION"] = enrol_raw["VERSION"].str.strip()
    subj_enrol["V00SITE"] = clean_str_series(enrol_raw["V00SITE"])
    subj_enrol["V00COHORT_CODE"] = parse_num(enrol_raw["V00COHORT"]).astype("Int64")
    subj_enrol["V00COHORT_LABEL"] = parse_label(enrol_raw["V00COHORT"])
    subj_enrol["V00CHRTHLF_CODE"] = parse_num(enrol_raw["V00CHRTHLF"]).astype("Int64")
    subj_enrol["P02SEX_CODE"] = parse_num(enrol_raw["P02SEX"]).astype("Int64")
    subj_enrol["P02SEX_LABEL"] = parse_label(enrol_raw["P02SEX"])
    subj_enrol["P02RACE_CODE"] = parse_num(enrol_raw["P02RACE"]).astype("Int64")
    subj_enrol["P02RACE_LABEL"] = parse_label(enrol_raw["P02RACE"])
    subj_enrol["P02HISP_CODE"] = parse_num(enrol_raw["P02HISP"]).astype("Int64")


    img_cols = [c for c in enrol_raw.columns if re.match(r"^V\d{2}IMAGES[A-Z]$", c)]
    visits_img = sorted(set(re.match(r"^(V\d{2})IMAGES", c).group(1) for c in img_cols))
    for v in visits_img:
        v_cols = [c for c in img_cols if c.startswith(v + "IMAGES")]
        sub = enrol_raw[v_cols].apply(lambda col: col.str.strip())
        subj_enrol[f"HAS_{v}_MR"] = sub.apply(lambda col: col.str.contains("MR", case=False, na=False)).any(axis=1).astype("Int64")
        if v in {"V00", "V01", "V03", "V05"}:
            subj_enrol[f"HAS_{v}_XR"] = sub.apply(lambda col: col.str.contains("xray", case=False, na=False)).any(axis=1).astype("Int64")

    assert int(subj_enrol["HAS_V00_MR"].sum()) == 4791, "Baseline V00 MR participant coverage check failed!"

    clin_raw = read_oai_raw(DATA_DIR / "AllClinical00.txt")
    clin_raw["ID"] = clin_raw["ID"].str.strip()
    assert set(clin_raw["ID"]) == set(subj_enrol["ID"]) and len(clin_raw) == 4796, "AllClinical00 and Enrollees IDs do not match!"

    subj_clin_cols = [
        "V00AGE", "P01BMI", "V00PASE", "V00CESD", "V00KOOSQOL",
        "P01KPMED", "P01KPMEDCV", "V00NSAIDS", "V00NSAIDRX", "V00COXIBS", "V00RA"
    ]
    subj_clin = pd.DataFrame({"ID": clin_raw["ID"]})
    for c in subj_clin_cols:
        assert c in clin_raw.columns, f"Missing AllClinical00 field: {c}"
        subj_clin[c] = parse_num(clin_raw[c])


    subj_clin["IS_RA_CONFIRMED"] = (subj_clin["V00RA"] == 1).astype("Int64")
    assert int(subj_clin["IS_RA_CONFIRMED"].sum()) == 66, "Expected 66 participants with confirmed RA!"

    df_subject_master = subj_enrol.merge(subj_clin, on="ID", how="inner", validate="one_to_one")
    assert len(df_subject_master) == 4796

    bilat_clin_pairs = [
        ("WOMKP",   "V00WOMKPR",  "V00WOMKPL"),
        ("WOMSTF",  "V00WOMSTFR", "V00WOMSTFL"),
        ("WOMADL",  "V00WOMADLR", "V00WOMADLL"),
        ("WOMTS",   "V00WOMTSR",  "V00WOMTSL"),
        ("KOOSKP",  "V00KOOSKPR", "V00KOOSKPL"),
        ("KOOSYM",  "V00KOOSYMR", "V00KOOSYML"),
        ("FKP30",   "P01KPR30CV", "P01KPL30CV"),
        ("FKP12",   "P01KPR12CV", "P01KPL12CV"),
        ("KPN_EV",  "P01KPNREV",  "P01KPNLEV"),
        ("P7_NRS",  "V00P7RKRCV", "V00P7LKRCV"),
        ("INJ",     "P01INJR",    "P01INJL"),
        ("KSURG",   "P01KSURGR",  "P01KSURGL"),
        ("HYAINJ",  "V00HYAINJR", "V00HYAINJL"),
        ("STRINJ",  "V00STRINJR", "V00STRINJL"),
    ]

    bilat_clin = pd.DataFrame({"ID": clin_raw["ID"]})
    for base_name, col_r, col_l in bilat_clin_pairs:
        assert col_r in clin_raw.columns and col_l in clin_raw.columns, f"Missing bilateral fields: {col_r}/{col_l}"
        bilat_clin[f"V00_{base_name}_R"] = parse_num(clin_raw[col_r])
        bilat_clin[f"V00_{base_name}_L"] = parse_num(clin_raw[col_l])

    r_corr = bilat_clin["V00_WOMKP_R"].corr(bilat_clin["V00_KOOSKP_R"])
    l_corr = bilat_clin["V00_WOMKP_L"].corr(bilat_clin["V00_KOOSKP_L"])
    assert r_corr < -0.90 and l_corr < -0.90, f"Unexpected WOMAC/KOOS correlation: R={r_corr:.3f}, L={l_corr:.3f}"

    xray_raw = read_oai_raw(DATA_DIR / "kxr_sq_bu00.txt")
    xray_raw["ID"] = xray_raw["ID"].str.strip()
    xray_raw["READPRJ_N"] = parse_num(xray_raw["READPRJ"])
    xray_raw["SIDE_N"] = parse_num(xray_raw["SIDE"])

    xray15 = xray_raw[xray_raw["READPRJ_N"] == 15].copy()
    assert len(xray15) == 8982 and xray15.duplicated(["ID", "SIDE_N"]).sum() == 0, "Unexpected READPRJ 15 size or uniqueness!"

    xray_keep_vars = [
        "V00XRKL", "V00XRJSM", "V00XRJSL",
        "V00XROSFM", "V00XRSCFM", "V00XRCYFM",
        "V00XROSTM", "V00XRSCTM", "V00XRCYTM",
        "V00XROSFL", "V00XRSCFL", "V00XRCYFL",
        "V00XROSTL", "V00XRSCTL", "V00XRCYTL"
    ]
    for v in xray_keep_vars:
        xray15[v] = parse_num(xray15[v])

    xr_r = xray15[xray15["SIDE_N"] == 1][["ID"] + xray_keep_vars].rename(
        columns={v: f"{v}_R" for v in xray_keep_vars}
    )
    xr_l = xray15[xray15["SIDE_N"] == 2][["ID"] + xray_keep_vars].rename(
        columns={v: f"{v}_L" for v in xray_keep_vars}
    )
    xray_wide = df_subject_master[["ID"]].merge(xr_r, on="ID", how="left", validate="one_to_one").merge(
        xr_l, on="ID", how="left", validate="one_to_one"
    )

    VISITS_META = [
        ("00", 0), ("01", 12), ("03", 24), ("05", 36),
        ("06", 48), ("08", 72), ("10", 96)
    ]

    NUM_JSW_COLS = [
        "CFWDTH", "MCMJSW",
        "JSW150", "JSW175", "JSW200", "JSW225", "JSW250", "JSW275", "JSW300",
        "LJSW700", "LJSW725", "LJSW750", "LJSW775", "LJSW800", "LJSW825", "LJSW850", "LJSW875", "LJSW900",
        "TPCFDS", "BMANG", "XMJSW", "IMPIXSZ",
        "INCPLL", "INCPLM", "NOMMJSW", "NOLJSWX", "MJSWBB", "INCSTPS", "LTPMEBE", "NOMJSWX", "NOLMIN"
    ]

    long_parts = []
    visit_row_counts = {}
    for v, months in VISITS_META:
        raw_v = read_oai_raw(DATA_DIR / f"kxr_qjsw_duryea{v}.txt")
        rename_map = {c: re.sub(rf"^V{v}", "", c) for c in raw_v.columns}
        dv = raw_v.rename(columns=rename_map)

        dv["ID"] = dv["ID"].str.strip()
        dv["SIDE"] = parse_num(dv["SIDE"]).astype("Int64")
        dv["READPRJ"] = parse_num(dv["READPRJ"]).astype("Int64")
        dv["VERSION"] = dv["VERSION"].str.strip()
        dv["BARCDJD"] = clean_str_series(dv["BARCDJD"])
        dv["VISIT"] = f"V{v}"
        dv["MONTHS"] = int(months)

        assert dv.duplicated(["ID", "SIDE"]).sum() == 0, f"V{v} contains duplicate ID+SIDE combinations!"
        assert (dv["READPRJ"] == 16).all(), f"V{v} READPRJ values are not all 16!"

        for col in NUM_JSW_COLS:
            assert col in dv.columns, f"V{v} missing column: {col}"
            dv[col] = parse_num(dv[col])

        assert ((dv["MCMJSW"] == 0) == (dv["MJSWBB"] == 1)).all(), f"V{v} bone-on-bone consistency check failed!"

        ordered_cols = ["ID", "SIDE", "VISIT", "MONTHS", "READPRJ", "VERSION", "BARCDJD"] + NUM_JSW_COLS
        long_parts.append(dv[ordered_cols])
        visit_row_counts[f"V{v}"] = len(dv)

    df_jsw_long = pd.concat(long_parts, ignore_index=True)
    assert len(df_jsw_long) == 35392, f"Unexpected total row count across seven visits: {len(df_jsw_long)}"

    base_ref_cols = ["MCMJSW", "JSW225", "JSW250", "LJSW800", "CFWDTH", "TPCFDS", "BMANG", "IMPIXSZ"]
    base_v00 = df_jsw_long[df_jsw_long["VISIT"] == "V00"][["ID", "SIDE"] + base_ref_cols].rename(
        columns={c: f"{c}_V00" for c in base_ref_cols}
    )

    df_jsw_long = df_jsw_long.merge(base_v00, on=["ID", "SIDE"], how="left", validate="many_to_one")
    keys_v00 = set(zip(base_v00["ID"], base_v00["SIDE"]))
    keys_all = set(zip(df_jsw_long["ID"], df_jsw_long["SIDE"]))
    assert keys_all.issubset(keys_v00), "Found follow-up knees that cannot be linked to baseline V00!"

    df_jsw_long = df_jsw_long.merge(
        df_subject_master[["ID", "V00SITE", "V00COHORT_CODE"]], on="ID", how="left", validate="many_to_one"
    )


    valid_scale = ((df_jsw_long["CFWDTH"] > 0) & (df_jsw_long["CFWDTH_V00"] > 0)).to_numpy(dtype=bool)
    safe_cfw = df_jsw_long["CFWDTH"].where(valid_scale, np.nan)
    df_jsw_long["CFWDTH_SCALE_FACTOR"] = np.where(
        valid_scale, df_jsw_long["CFWDTH_V00"] / safe_cfw, np.nan
    )
    df_jsw_long["DELTA_CFWDTH"] = df_jsw_long["CFWDTH"] - df_jsw_long["CFWDTH_V00"]
    df_jsw_long["ABS_DELTA_TPCFDS"] = (df_jsw_long["TPCFDS"] - df_jsw_long["TPCFDS_V00"]).abs()
    df_jsw_long["ABS_DELTA_BMANG"] = (df_jsw_long["BMANG"] - df_jsw_long["BMANG_V00"]).abs()

    valid_pix = df_jsw_long["IMPIXSZ"].notna() & df_jsw_long["IMPIXSZ_V00"].notna()
    df_jsw_long["PIX_CHANGED"] = nullable_flag(
        (df_jsw_long["IMPIXSZ"] - df_jsw_long["IMPIXSZ_V00"]).abs() > 1e-4, valid_pix
    )

    for var in ["MCMJSW", "JSW225", "JSW250", "LJSW800"]:
        df_jsw_long[f"{var}_CORR"] = df_jsw_long[var] * df_jsw_long["CFWDTH_SCALE_FACTOR"]
        df_jsw_long[f"DELTA_{var}_RAW"] = df_jsw_long[var] - df_jsw_long[f"{var}_V00"]
        df_jsw_long[f"DELTA_{var}_CORR"] = df_jsw_long[f"{var}_CORR"] - df_jsw_long[f"{var}_V00"]

    df_jsw_long["QC_POS_SHIFT_GT2MM"] = nullable_flag(
        df_jsw_long["ABS_DELTA_TPCFDS"] > 2.0, df_jsw_long["ABS_DELTA_TPCFDS"].notna()
    )
    df_jsw_long["QC_CFW_SHIFT_GT5MM"] = nullable_flag(
        df_jsw_long["DELTA_CFWDTH"].abs() > 5.0, df_jsw_long["DELTA_CFWDTH"].notna()
    )
    df_jsw_long["QC_LATE_ATTRITION_VISIT"] = (df_jsw_long["MONTHS"] >= 72).astype("Int64")

    df_jsw_long["PROG_MCMJSW_RAW_07"] = nullable_flag(
        df_jsw_long["DELTA_MCMJSW_RAW"] <= -0.7, df_jsw_long["DELTA_MCMJSW_RAW"].notna()
    )
    df_jsw_long["PROG_MCMJSW_CORR_07"] = nullable_flag(
        df_jsw_long["DELTA_MCMJSW_CORR"] <= -0.7, df_jsw_long["DELTA_MCMJSW_CORR"].notna()
    )
    df_jsw_long["PROG_JSW225_CORR_07"] = nullable_flag(
        df_jsw_long["DELTA_JSW225_CORR"] <= -0.7, df_jsw_long["DELTA_JSW225_CORR"].notna()
    )

    jsw00_sub = df_jsw_long[df_jsw_long["VISIT"] == "V00"][
        ["ID", "SIDE", "MCMJSW", "JSW225", "JSW250", "LJSW800", "CFWDTH", "MJSWBB"]
    ].copy()
    jsw00_r = jsw00_sub[jsw00_sub["SIDE"] == 1].drop(columns=["SIDE"]).rename(
        columns={c: f"V00_{c}_R" for c in ["MCMJSW", "JSW225", "JSW250", "LJSW800", "CFWDTH", "MJSWBB"]}
    )
    jsw00_l = jsw00_sub[jsw00_sub["SIDE"] == 2].drop(columns=["SIDE"]).rename(
        columns={c: f"V00_{c}_L" for c in ["MCMJSW", "JSW225", "JSW250", "LJSW800", "CFWDTH", "MJSWBB"]}
    )

    df_bilat_wide = (
        df_subject_master[["ID", "V00SITE", "V00COHORT_CODE", "P02SEX_CODE", "V00AGE", "P01BMI", "HAS_V00_MR", "IS_RA_CONFIRMED"]]
        .merge(bilat_clin, on="ID", how="inner", validate="one_to_one")
        .merge(xray_wide, on="ID", how="inner", validate="one_to_one")
        .merge(jsw00_r, on="ID", how="left", validate="one_to_one")
        .merge(jsw00_l, on="ID", how="left", validate="one_to_one")
    )

    valid_kl = df_bilat_wide["V00XRKL_R"].notna() & df_bilat_wide["V00XRKL_L"].notna()
    valid_jsn = (
        df_bilat_wide["V00XRJSM_R"].notna() & df_bilat_wide["V00XRJSM_L"].notna()
        & df_bilat_wide["V00XRJSL_R"].notna() & df_bilat_wide["V00XRJSL_L"].notna()
    )
    valid_wom = df_bilat_wide["V00_WOMKP_R"].notna() & df_bilat_wide["V00_WOMKP_L"].notna()

    df_bilat_wide["BILAT_KL_VALID"] = valid_kl.astype("Int64")
    df_bilat_wide["BILAT_KL_EQUAL"] = nullable_flag(
        df_bilat_wide["V00XRKL_R"] == df_bilat_wide["V00XRKL_L"], valid_kl
    )
    df_bilat_wide["BILAT_KL_AND_JSN_EQUAL"] = nullable_flag(
        (df_bilat_wide["V00XRKL_R"] == df_bilat_wide["V00XRKL_L"])
        & (df_bilat_wide["V00XRJSM_R"] == df_bilat_wide["V00XRJSM_L"])
        & (df_bilat_wide["V00XRJSL_R"] == df_bilat_wide["V00XRJSL_L"]),
        valid_kl & valid_jsn
    )

    df_bilat_wide["V00_WOMKP_DIFF_R_MINUS_L"] = df_bilat_wide["V00_WOMKP_R"] - df_bilat_wide["V00_WOMKP_L"]
    df_bilat_wide["V00_WOMKP_ABS_DIFF"] = df_bilat_wide["V00_WOMKP_DIFF_R_MINUS_L"].abs()

    df_bilat_wide["POOL_BOTH_PAIN_ZERO"] = nullable_flag(
        (df_bilat_wide["V00_WOMKP_R"] == 0) & (df_bilat_wide["V00_WOMKP_L"] == 0), valid_wom
    )
    df_bilat_wide["POOL_SYM_PAIN_LE1"] = nullable_flag(
        df_bilat_wide["V00_WOMKP_ABS_DIFF"] <= 1, valid_wom
    )
    df_bilat_wide["POOL_DISC_0_VS_GE3"] = nullable_flag(
        ((df_bilat_wide["V00_WOMKP_R"] == 0) & (df_bilat_wide["V00_WOMKP_L"] >= 3))
        | ((df_bilat_wide["V00_WOMKP_L"] == 0) & (df_bilat_wide["V00_WOMKP_R"] >= 3)),
        valid_wom
    )
    df_bilat_wide["POOL_DISC_0_VS_GE4"] = nullable_flag(
        ((df_bilat_wide["V00_WOMKP_R"] == 0) & (df_bilat_wide["V00_WOMKP_L"] >= 4))
        | ((df_bilat_wide["V00_WOMKP_L"] == 0) & (df_bilat_wide["V00_WOMKP_R"] >= 4)),
        valid_wom
    )

    asym_inj = (df_bilat_wide["V00_INJ_R"].notna() & df_bilat_wide["V00_INJ_L"].notna() & (df_bilat_wide["V00_INJ_R"] != df_bilat_wide["V00_INJ_L"]))
    asym_surg = (df_bilat_wide["V00_KSURG_R"].notna() & df_bilat_wide["V00_KSURG_L"].notna() & (df_bilat_wide["V00_KSURG_R"] != df_bilat_wide["V00_KSURG_L"]))
    asym_str = (df_bilat_wide["V00_STRINJ_R"].notna() & df_bilat_wide["V00_STRINJ_L"].notna() & (df_bilat_wide["V00_STRINJ_R"] != df_bilat_wide["V00_STRINJ_L"]))
    asym_hya = (df_bilat_wide["V00_HYAINJ_R"].notna() & df_bilat_wide["V00_HYAINJ_L"].notna() & (df_bilat_wide["V00_HYAINJ_R"] != df_bilat_wide["V00_HYAINJ_L"]))
    df_bilat_wide["HAS_UNILAT_LOCAL_CONF_ASYM"] = (asym_inj | asym_surg | asym_str | asym_hya).astype("Int64")


    core_elig = (
        (df_bilat_wide["BILAT_KL_EQUAL"] == 1).fillna(False)
        & (df_bilat_wide["HAS_V00_MR"] == 1).fillna(False)
        & (df_bilat_wide["IS_RA_CONFIRMED"] == 0).fillna(False)
        & df_bilat_wide["V00_WOMKP_R"].notna()
        & df_bilat_wide["V00_WOMKP_L"].notna()
    ).astype(bool)
    assert int(core_elig.sum()) == 2328, f"Expected 2328 participants in the baseline pool (equal KL, MR available, no RA, valid bilateral WOMAC); observed={int(core_elig.sum())}"

    fnih_raw = read_oai_raw(DATA_DIR / "Clinical_FNIH.txt")
    fnih_raw["ID"] = fnih_raw["ID"].str.strip()
    assert len(fnih_raw) == 600 and fnih_raw["ID"].nunique() == 600

    df_fnih_clean = pd.DataFrame({"ID": fnih_raw["ID"]})
    df_fnih_clean["SIDE"] = parse_num(fnih_raw["SIDE"]).astype("Int64")
    df_fnih_clean["VERSION"] = fnih_raw["VERSION"].str.strip()
    df_fnih_clean["CASE"] = parse_num(fnih_raw["CASE"]).astype("Int64")
    df_fnih_clean["GROUPTYPE"] = parse_label(fnih_raw["GROUPTYPE"])

    for c in fnih_raw.columns:
        if c in {"ID", "SIDE", "VERSION", "CASE", "GROUPTYPE"}:
            continue
        df_fnih_clean[c] = parse_num(fnih_raw[c])

    assert int(df_fnih_clean["GROUPTYPE"].str.contains("  ", na=False).sum()) == 0, "FNIH GROUPTYPE still contains double spaces!"
    assert (df_fnih_clean[["JSPAINPRG", "JSONLYPRG", "PAINONLYPRG", "NONPRG"]].sum(axis=1) == 1).all()

    manifest = {
        "etl_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_dir": str(DATA_DIR),
        "output_dir": str(OUT_DIR),
        "qc_rules_enforced": [
            "All 11 raw files read as string; column names stripped & uppercased.",
            "Both empty strings and OAI '.: ...' codes converted to explicit missing values; numeric columns standardized to float64.",
            "Enrollees V06/V08/V10 X-ray flags excluded due to 200-subject truncation.",
            "AllClinical00 RA exclusion restricted strictly to confirmed positive (V00RA==1, N=66).",
            "kxr_sq_bu00 restricted strictly to READPRJ==15 (8,982 knees); KL0-1 systematic NaN preserved without zero-imputation.",
            "Duryea V00-V10 stacked (35,392 knee-visits); 100% baseline linkage & bone-on-bone (MCMJSW==0 <-> MJSWBB==1) asserted.",
            "CFWDTH magnification ratio correction applied (JSW_CORR = JSW * CFWDTH_V00 / CFWDTH).",
            "Clinical_FNIH double-space typo in GROUPTYPE fixed; all 4 mutually exclusive labels verified."
        ],
        "jsw_visit_counts": visit_row_counts,
        "tables": {
            "01_oai_baseline_subject": export_table(df_subject_master, "01_oai_baseline_subject"),
            "02_oai_baseline_bilateral_wide": export_table(df_bilat_wide, "02_oai_baseline_bilateral_wide"),
            "03_oai_longitudinal_jsw_long": export_table(df_jsw_long, "03_oai_longitudinal_jsw_long"),
            "04_oai_fnih_clean": export_table(df_fnih_clean, "04_oai_fnih_clean"),
        }
    }

    manifest_path = OUT_DIR / "00_etl_audit_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


    print("================ All ETL cleaning and assertion checks passed ================")
    print(f"Output directory: {OUT_DIR}\n")
    for name, meta in manifest["tables"].items():
        pq_str = f" | Parquet: {meta['parquet_size_kb']} KB" if meta["parquet_saved"] else f" | Parquet: not exported ({meta.get('parquet_note', '')})"
        print(f"  [OK] {name:<32} -> {meta['rows']:>6} rows × {meta['cols']:>3} columns | CSV: {meta['csv_size_kb']:>7.2f} KB{pq_str}")

    print("\n[Key eligibility pools for bilateral matched-knee analyses (equal KL, baseline V00 MR available, no confirmed RA, valid bilateral WOMAC)]")
    sub_elig = df_bilat_wide[core_elig]
    print(f"  Total participants in core baseline pool                    : {len(sub_elig)}")
    print(f"  Identical KL and medial/lateral JSN grades                   : {int((sub_elig['BILAT_KL_AND_JSN_EQUAL'] == 1).fillna(False).sum())}")
    print(f"  No bilateral asymmetry in local injury/surgery/injection     : {int((sub_elig['HAS_UNILAT_LOCAL_CONF_ASYM'] == 0).fillna(False).sum())}")
    print(f"  Baseline pain score 0 in both knees (strict longitudinal pool): {int((sub_elig['POOL_BOTH_PAIN_ZERO'] == 1).fillna(False).sum())}")
    print(f"  Symmetric baseline pain |R-L|<=1 (expanded longitudinal pool): {int((sub_elig['POOL_SYM_PAIN_LE1'] == 1).fillna(False).sum())}")
    print(f"  Cross-sectional 0 vs >=3 / 0 vs >=4                         : {int((sub_elig['POOL_DISC_0_VS_GE3'] == 1).fillna(False).sum())} / {int((sub_elig['POOL_DISC_0_VS_GE4'] == 1).fillna(False).sum())}")

    print("\n[Longitudinal JSW table: 24m / 48m progression rates before and after bone-width correction]")
    for v in ["V03", "V06"]:
        dv = df_jsw_long[df_jsw_long["VISIT"] == v]
        r_n = int((dv["PROG_MCMJSW_RAW_07"] == 1).fillna(False).sum())
        r_tot = int(dv["PROG_MCMJSW_RAW_07"].notna().sum())
        c_n = int((dv["PROG_MCMJSW_CORR_07"] == 1).fillna(False).sum())
        c_tot = int(dv["PROG_MCMJSW_CORR_07"].notna().sum())
        print(f"  {v}: Uncorrected ΔMCMJSW<=-0.7mm = {r_n}/{r_tot} ({r_n/r_tot*100:.2f}%) | After bone-width correction = {c_n}/{c_tot} ({c_n/c_tot*100:.2f}%)")
    print(f"\nAudit manifest saved to: {manifest_path}")

# structural: source P01-B044
if _stage == 'structural':
    from pathlib import Path
    import pandas as pd
    import numpy as np
    from scipy import stats

    CLEAN_DIR = Path(f"{OAI_ROOT}/cleaned_master_tables")

    df_bilat = pd.read_parquet(CLEAN_DIR / "02_oai_baseline_bilateral_wide.parquet")
    df_jsw = pd.read_parquet(CLEAN_DIR / "03_oai_longitudinal_jsw_long.parquet")

    elig_mask = (
        (df_bilat["BILAT_KL_EQUAL"] == 1).fillna(False)
        & (df_bilat["HAS_V00_MR"] == 1).fillna(False)
        & (df_bilat["IS_RA_CONFIRMED"] == 0).fillna(False)
    ).astype(bool)

    base_cols = [
        "ID", "V00SITE", "V00COHORT_CODE", "P02SEX_CODE", "V00AGE", "P01BMI",
        "V00XRKL_R", "BILAT_KL_AND_JSN_EQUAL", "HAS_UNILAT_LOCAL_CONF_ASYM",
        "V00_WOMKP_R", "V00_WOMKP_L", "V00_MCMJSW_R", "V00_MCMJSW_L",
        "V00_JSW225_R", "V00_JSW225_L", "V00_INJ_R", "V00_INJ_L",
        "V00_KSURG_R", "V00_KSURG_L", "V00_STRINJ_R", "V00_STRINJ_L",
        "V00_HYAINJ_R", "V00_HYAINJ_L"
    ]
    base_pool = df_bilat.loc[elig_mask, base_cols].copy()

    v00_tp = df_jsw[df_jsw["VISIT"] == "V00"].pivot(index="ID", columns="SIDE", values="TPCFDS")
    v00_tp.columns = ["V00_TPCFDS_R", "V00_TPCFDS_L"]
    base_pool = base_pool.merge(v00_tp.reset_index(), on="ID", how="left")


    jsw_48 = df_jsw[df_jsw["VISIT"].isin(["V01", "V03", "V05", "V06"])].copy()
    jsw_48 = jsw_48[jsw_48["ID"].isin(base_pool["ID"])].copy()
    jsw_48["SIDE_INT"] = jsw_48["SIDE"].astype(int)
    valid_obs = jsw_48[jsw_48["DELTA_MCMJSW_CORR"].notna()].copy()
    valid_obs["EV07"] = (valid_obs["DELTA_MCMJSW_CORR"] <= -0.7)


    agg_all = valid_obs.groupby(["ID", "SIDE_INT"]).agg(
        N_VISITS_48M=("MONTHS", "size"),
        LAST_MONTH_48M=("MONTHS", "max"),
        N_EV07_VISITS=("EV07", "sum"),
        MIN_DELTA_MCMJSW_CORR=("DELTA_MCMJSW_CORR", "min"),
    ).reset_index()

    first_ev = (
        valid_obs[valid_obs["EV07"]]
        .groupby(["ID", "SIDE_INT"])["MONTHS"]
        .min()
        .rename("FIRST_EV07_MONTH")
        .reset_index()
    )

    knee_surv = agg_all.merge(first_ev, on=["ID", "SIDE_INT"], how="left")
    knee_surv["EVER_EV07"] = knee_surv["FIRST_EV07_MONTH"].notna().astype(int)
    knee_surv["SUSTAINED_EV07"] = (knee_surv["N_EV07_VISITS"] >= 2).astype(int)
    knee_surv["TIME_TO_EV07"] = np.where(
        knee_surv["EVER_EV07"] == 1, knee_surv["FIRST_EV07_MONTH"], knee_surv["LAST_MONTH_48M"]
    )


    pivot_cols = [
        "N_VISITS_48M", "LAST_MONTH_48M", "N_EV07_VISITS",
        "EVER_EV07", "SUSTAINED_EV07", "TIME_TO_EV07", "MIN_DELTA_MCMJSW_CORR"
    ]
    kw = knee_surv.pivot(index="ID", columns="SIDE_INT", values=pivot_cols)
    kw.columns = [f"{c}_{'R' if s == 1 else 'L'}" for c, s in kw.columns]

    cohort_df = base_pool.merge(kw.reset_index(), on="ID", how="inner")
    cohort_df = cohort_df[cohort_df["N_VISITS_48M_R"].notna() & cohort_df["N_VISITS_48M_L"].notna()].copy()


    r_cox_win = (cohort_df["EVER_EV07_R"] == 1) & (
        (cohort_df["TIME_TO_EV07_R"] < cohort_df["TIME_TO_EV07_L"])
        | ((cohort_df["EVER_EV07_L"] == 0) & (cohort_df["TIME_TO_EV07_R"] == cohort_df["TIME_TO_EV07_L"]))
    )
    l_cox_win = (cohort_df["EVER_EV07_L"] == 1) & (
        (cohort_df["TIME_TO_EV07_L"] < cohort_df["TIME_TO_EV07_R"])
        | ((cohort_df["EVER_EV07_R"] == 0) & (cohort_df["TIME_TO_EV07_L"] == cohort_df["TIME_TO_EV07_R"]))
    )
    assert (r_cox_win & l_cox_win).sum() == 0, "Conflicting first-event sides in Cox analysis!"

    cohort_df["IS_COX_INFORMATIVE_PAIR"] = (r_cox_win | l_cox_win).astype("Int64")
    cohort_df["COX_FIRST_PROG_SIDE"] = np.where(r_cox_win, "R", np.where(l_cox_win, "L", pd.NA))


    r_sust_win = (cohort_df["SUSTAINED_EV07_R"] == 1) & (cohort_df["EVER_EV07_L"] == 0)
    l_sust_win = (cohort_df["SUSTAINED_EV07_L"] == 1) & (cohort_df["EVER_EV07_R"] == 0)
    assert (r_sust_win & l_sust_win).sum() == 0

    cohort_df["IS_SUSTAINED_UNILAT_PAIR"] = (r_sust_win | l_sust_win).astype("Int64")
    cohort_df["SUSTAINED_PROG_SIDE"] = np.where(r_sust_win, "R", np.where(l_sust_win, "L", pd.NA))

    assert len(cohort_df) == 1253
    assert int(cohort_df["IS_COX_INFORMATIVE_PAIR"].sum()) == 388
    assert int(cohort_df["IS_SUSTAINED_UNILAT_PAIR"].sum()) == 148


    def audit_paired_baseline(sub_df: pd.DataFrame, side_col: str, title: str):
        prog_is_r = (sub_df[side_col] == "R")
        print(f"\n================ {title} (N={len(sub_df)} pairs) Baseline balance and RTM checks ================")
        for label, cr, cl in [
            ("Baseline MCMJSW (mm) [RTM monitoring]", "V00_MCMJSW_R", "V00_MCMJSW_L"),
            ("Baseline JSW225 (mm) [RTM monitoring]", "V00_JSW225_R", "V00_JSW225_L"),
            ("Baseline WOMAC pain (0-20)",      "V00_WOMKP_R",  "V00_WOMKP_L"),
            ("Baseline radiographic positioning distance TPCFDS (mm)",      "V00_TPCFDS_R", "V00_TPCFDS_L"),
        ]:
            xp = np.where(prog_is_r, sub_df[cr], sub_df[cl]).astype(float)
            xs = np.where(prog_is_r, sub_df[cl], sub_df[cr]).astype(float)
            ok = (~np.isnan(xp)) & (~np.isnan(xs))
            diff = xp[ok] - xs[ok]
            _, p_val = stats.wilcoxon(diff) if np.any(diff != 0) else (np.nan, 1.0)
            print(f"  {label:<28}: First-progressing knee={xp[ok].mean():.3f} vs contralateral knee={xs[ok].mean():.3f} | Mean difference={diff.mean():+.3f} (median={np.median(diff):+.3f}) | Wilcoxon P={p_val:.4f}")

        for label, cr, cl in [("History of knee injury (INJ=1)", "V00_INJ_R", "V00_INJ_L"), ("History of knee surgery (KSURG=1)", "V00_KSURG_R", "V00_KSURG_L")]:
            ip = np.where(prog_is_r, sub_df[cr], sub_df[cl]) == 1
            is_ = np.where(prog_is_r, sub_df[cl], sub_df[cr]) == 1
            b = int((ip & (~is_)).sum())
            c = int(((~ip) & is_).sum())
            p_mcn = stats.binomtest(b, b + c, 0.5).pvalue if (b + c) > 0 else 1.0
            print(f"  {label:<28}: Progressing knee only={b} pairs vs contralateral knee only={c} pairs | Exact McNemar P={p_mcn:.4f}")

        print("  Study site V00SITE distribution:", sub_df["V00SITE"].value_counts().sort_index().to_dict())
        print("  Laterality of first-progressing knee:", sub_df[side_col].value_counts().to_dict())
        print(f"  Proportion with identical KL and JSN grades: {(sub_df['BILAT_KL_AND_JSN_EQUAL'] == 1).mean()*100:.1f}% ({int((sub_df['BILAT_KL_AND_JSN_EQUAL'] == 1).sum())}/{len(sub_df)})")

    audit_paired_baseline(cohort_df[cohort_df["IS_SUSTAINED_UNILAT_PAIR"] == 1], "SUSTAINED_PROG_SIDE", "0-48m strict sustained unilateral progression pool")
    audit_paired_baseline(cohort_df[cohort_df["IS_COX_INFORMATIVE_PAIR"] == 1], "COX_FIRST_PROG_SIDE", "0-48m participant-stratified Cox informative pair pool")


    out_csv = CLEAN_DIR / "05_oai_structural_discordant_pairs_0_48m.csv"
    out_pq = CLEAN_DIR / "05_oai_structural_discordant_pairs_0_48m.parquet"
    cohort_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    cohort_df.to_parquet(out_pq, index=False)
    print(f"\n[OK] Exported the locked 0-48m bilateral structural progression pair table ({cohort_df.shape[0]} rows × {cohort_df.shape[1]} columns):")
    print(f"  CSV    : {out_csv}")
    print(f"  Parquet: {out_pq}")

# longitudinal: source P02-B028
if _stage == 'longitudinal':
    import re
    import json
    from datetime import datetime
    from pathlib import Path
    import pandas as pd
    import numpy as np

    # Phase 2 - Step 8: Reproducible ETL Pipeline for Outcomes99 & AllClinical (0-108m)
    DATA_DIR = Path(f"{OAI_ROOT}")
    CLIN_DIR = DATA_DIR / "AllClinical_ASCII"
    OUTCOME_PATH = DATA_DIR / "Outcomes_ASCII" / "OUTCOMES99.txt"
    ENROL_PATH = DATA_DIR / "Enrollees.txt"
    OUT_DIR = DATA_DIR / "cleaned_master_tables"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    DOT_MISSING_PAT = re.compile(r"^\s*\.(?:[A-Za-z0-9])?(?::.*)?$")

    def read_oai_raw(path: Path) -> pd.DataFrame:
        assert path.exists(), f"Missing raw file: {path}"
        df = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False, low_memory=False)
        df.columns = df.columns.str.strip().str.upper()
        return df

    def clean_str_series(series: pd.Series) -> pd.Series:
        s = series.str.strip()
        is_miss = (s == "") | s.str.match(DOT_MISSING_PAT)
        return s.where(~is_miss, pd.NA)

    def parse_num(series: pd.Series) -> pd.Series:
        """Extract the numeric prefix and cast to standard float64 (avoid ambiguous pd.NA boolean evaluation)."""
        s = clean_str_series(series)
        extracted = s.astype("string").str.extract(r"^(-?\d+(?:\.\d+)?)", expand=False)
        return pd.to_numeric(extracted, errors="coerce").astype("float64")

    def parse_iso_date(series: pd.Series) -> pd.Series:
        """Standardize dates to ISO strings YYYY-MM-DD (retain pd.NA for missing values)."""
        s = clean_str_series(series)
        dt = pd.to_datetime(s, errors="coerce")
        iso = dt.dt.strftime("%Y-%m-%d").astype("string")
        return iso.where(dt.notna(), pd.NA)

    def nullable_flag(cond: pd.Series, valid_mask: pd.Series) -> pd.Series:
        """Create a nullable integer (0/1/<NA>) flag that preserves missing values."""
        cond_b = cond.fillna(False).astype(bool)
        valid_b = valid_mask.fillna(False).astype(bool)
        out = pd.Series(pd.NA, index=cond.index, dtype="Int64")
        out.loc[valid_b] = cond_b.loc[valid_b].astype("int64")
        return out

    def export_table(df: pd.DataFrame, stem: str) -> dict:
        csv_path = OUT_DIR / f"{stem}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        info = {
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "csv_path": str(csv_path),
            "csv_size_kb": round(csv_path.stat().st_size / 1024, 2),
            "parquet_saved": False,
        }
        try:
            pq_path = OUT_DIR / f"{stem}.parquet"
            df.to_parquet(pq_path, index=False)
            info["parquet_saved"] = True
            info["parquet_size_kb"] = round(pq_path.stat().st_size / 1024, 2)
        except Exception as e:
            info["parquet_note"] = f"Skipped parquet ({type(e).__name__}: {e})"
        return info


    enrol_ids = pd.read_csv(ENROL_PATH, sep="|", dtype=str, keep_default_na=False, usecols=["ID"])["ID"].str.strip().tolist()
    enrol_set = set(enrol_ids)
    assert len(enrol_ids) == 4796 and len(enrol_set) == 4796

    out_raw = read_oai_raw(OUTCOME_PATH)
    out_raw["ID"] = out_raw["ID"].str.strip()
    assert len(out_raw) == 4796 and out_raw["ID"].tolist() == enrol_ids, "OUTCOMES99 primary key alignment failed!"

    df_out = pd.DataFrame({
        "ID": out_raw["ID"],
        "OUTCOMES_VERSION": out_raw["VERSION"].str.strip(),
    })


    for side in ["R", "L"]:
        p = f"V99E{side}K"
        blrp = parse_num(out_raw[p + "BLRP"])
        rpcf = parse_num(out_raw[p + "RPCF"])
        tlpr = parse_num(out_raw[p + "TLPR"])
        podx = parse_num(out_raw[p + "PODX"])
        days = parse_num(out_raw[p + "DAYS"])
        vspr = parse_num(out_raw[p + "VSPR"])
        vsaf = parse_num(out_raw[p + "VSAF"])

        df_out[f"BL_KR_{side}"] = (blrp == 1).astype("Int64")
        df_out[f"KR_RPCF_{side}"] = rpcf.astype("Int64")
        df_out[f"KR_CONFIRMED_{side}"] = (rpcf == 3).astype("Int64")
        df_out[f"KR_SELF_REPORT_{side}"] = (rpcf == 1).astype("Int64")
        df_out[f"KR_TYPE_{side}"] = tlpr.astype("Int64")       # 1=Total, 2=Partial
        df_out[f"KR_PODX_{side}"] = podx.astype("Int64")       # 1=OA, 2=RA, 4=Post-traumatic...
        df_out[f"KR_DAYS_RAW_{side}"] = days
        df_out[f"KR_DAYS_CONF_{side}"] = days.where(rpcf == 3, np.nan)
        df_out[f"KR_VSPR_{side}"] = vspr.astype("Int64")       
        df_out[f"KR_VSAF_{side}"] = vsaf.astype("Int64")       
        df_out[f"KR_DATE_{side}"] = parse_iso_date(out_raw[p + "DATE"])

    
        ph = f"V99E{side}H"
        hr_rpcf = parse_num(out_raw[ph + "RPCF"])
        df_out[f"BL_HR_{side}"] = (parse_num(out_raw[ph + "BLRP"]) == 1).astype("Int64")
        df_out[f"HR_CONFIRMED_{side}"] = (hr_rpcf == 3).astype("Int64")
        df_out[f"HR_VSPR_{side}"] = parse_num(out_raw[ph + "VSPR"]).astype("Int64")


    eddcf = parse_num(out_raw["V99EDDCF"])
    df_out["DEATH_STATUS"] = eddcf.astype("Int64")
    df_out["DEATH_CONFIRMED"] = (eddcf == 2).astype("Int64")
    df_out["DEATH_REPORTED_UNCONF"] = (eddcf == 0).astype("Int64")
    df_out["DEATH_YEAR"] = parse_num(out_raw["V99EDDYEAR"]).astype("Int64")
    df_out["DEATH_VSPR"] = parse_num(out_raw["V99EDDVSPR"]).astype("Int64")
    df_out["DEATH_DATE"] = parse_iso_date(out_raw["V99EDDDATE"])


    for col in ["V99ERKLOA", "V99ELKLOA", "V99ERXJSNM", "V99ELXJSNM", "V99ERXJSNL", "V99ELXJSNL", "V99ERJSFP", "V99ELJSFP"]:
        if col in out_raw.columns:
            df_out[col] = parse_num(out_raw[col]).astype("Int64")


    assert int(df_out["BL_KR_R"].sum()) == 38 and int(df_out["BL_KR_L"].sum()) == 25
    assert int(df_out["KR_CONFIRMED_R"].sum()) == 454 and int(df_out["KR_CONFIRMED_L"].sum()) == 449
    assert int(df_out["KR_SELF_REPORT_R"].sum()) == 16 and int(df_out["KR_SELF_REPORT_L"].sum()) == 18
    assert int(((df_out["KR_CONFIRMED_R"] == 1) & df_out["KR_VSPR_R"].isna()).sum()) == 0
    assert int(((df_out["KR_CONFIRMED_L"] == 1) & df_out["KR_VSPR_L"].isna()).sum()) == 0
    assert int(df_out["DEATH_CONFIRMED"].sum()) == 689

    CORE_VISITS = [
        ("00",  0,   0, "Baseline in-person visit"),
        ("01",  1,  12, "In-person examination"),
        ("03",  3,  24, "In-person examination"),
        ("05",  5,  36, "In-person examination"),
        ("06",  6,  48, "In-person examination"),
        ("07",  7,  60, "Telephone/mail"),
        ("08",  8,  72, "In-person examination"),
        ("09",  9,  84, "Telephone/mail"),
        ("10", 10,  96, "In-person examination"),
        ("11", 11, 108, "Telephone/mail"),
    ]


    FLOAT_VARS = [
        "WOMKPR", "WOMKPL", "WOMSTFR", "WOMSTFL", "WOMADLR", "WOMADLL", "WOMTSR", "WOMTSL",
        "KOOSKPR", "KOOSKPL", "KOOSQOL", "P7RKRCV", "P7LKRCV",
        "BMI", "PASE", "CESD"
    ]
    INT_VARS = [
        "KPR30CV", "KPL30CV", "KPR12CV", "KPL12CV", "RKSX", "LKSX",
        "INJR12", "INJL12", "ARTR12", "ARTL12", "MENR12", "MENL12",
        "HYAINJR", "HYAINJL", "STRINJR", "STRINJL",
        "KPMEDCV", "NSAIDS"
    ]


    V00_SPECIAL_MAP = {
        "KPR30CV": "P01KPR30CV",
        "KPL30CV": "P01KPL30CV",
        "KPR12CV": "P01KPR12CV",
        "KPL12CV": "P01KPL12CV",
        "KPMEDCV": "P01KPMEDCV",
        "BMI":     "P01BMI",
    }

    long_parts = []
    visit_audit_log = {}

    for v_str, v_num, months, v_type in CORE_VISITS:
        fpath = CLIN_DIR / f"AllClinical{v_str}.txt"
        raw = read_oai_raw(fpath)
        raw["ID"] = raw["ID"].str.strip()
        assert len(raw) == 4796 and raw["ID"].tolist() == enrol_ids, f"AllClinical{v_str} ID alignment failed!"

        ver_str = raw["VERSION"].str.strip().iloc[0]
        part = pd.DataFrame({
            "ID": raw["ID"],
            "VISIT": f"V{v_str}",
            "VISIT_NUM": np.int64(v_num),
            "MONTHS": np.int64(months),
            "VISIT_TYPE": v_type,
            "VERSION": ver_str,
        })

    
        date_col = next((c for c in [f"V{v_str}FVDATE", f"V{v_str}EVDATE", f"V{v_str}EXMDT"] if c in raw.columns), None)
        part["FVDATE"] = parse_iso_date(raw[date_col]) if date_col else pd.Series(pd.NA, index=raw.index, dtype="string")

    
        for var in FLOAT_VARS:
            src_col = V00_SPECIAL_MAP.get(var, f"V{v_str}{var}") if v_str == "00" else f"V{v_str}{var}"
            if src_col in raw.columns:
                part[var] = parse_num(raw[src_col])
            else:
                part[var] = np.nan

    
        for var in INT_VARS:
            src_col = V00_SPECIAL_MAP.get(var, f"V{v_str}{var}") if v_str == "00" else f"V{v_str}{var}"
            if src_col in raw.columns:
                part[var] = parse_num(raw[src_col]).astype("Int64")
            else:
                part[var] = pd.Series(pd.NA, index=raw.index, dtype="Int64")

    
        r_corr = part["WOMKPR"].corr(part["KOOSKPR"])
        l_corr = part["WOMKPL"].corr(part["KOOSKPL"])
        assert r_corr < -0.95 and l_corr < -0.95, f"V{v_str} Unexpected WOMKP vs KOOSKP correlation: R={r_corr:.4f}, L={l_corr:.4f}"
        assert int(((part["WOMKPR"] < 0) | (part["WOMKPR"] > 20) | (part["WOMKPL"] < 0) | (part["WOMKPL"] > 20)).sum()) == 0

        visit_audit_log[f"V{v_str}"] = {
            "months": months,
            "version": ver_str,
            "date_source_col": date_col,
            "valid_womkp_bilat": int((part["WOMKPR"].notna() & part["WOMKPL"].notna()).sum()),
            "r_corr_wom_koos": round(float(r_corr), 4),
            "l_corr_wom_koos": round(float(l_corr), 4),
        }
        long_parts.append(part)

    df_clin_long = pd.concat(long_parts, ignore_index=True)
    assert len(df_clin_long) == 47960, f"Unexpected total row count across ten visits: {len(df_clin_long)}"


    v00_ref = df_clin_long[df_clin_long["VISIT"] == "V00"][
        ["ID", "WOMKPR", "WOMKPL", "KOOSKPR", "KOOSKPL", "FVDATE"]
    ].rename(columns={
        "WOMKPR": "WOMKPR_V00", "WOMKPL": "WOMKPL_V00",
        "KOOSKPR": "KOOSKPR_V00", "KOOSKPL": "KOOSKPL_V00",
        "FVDATE": "FVDATE_V00"
    })
    df_clin_long = df_clin_long.merge(v00_ref, on="ID", how="left", validate="many_to_one")

    df_clin_long["WOMKP_DIFF_R_MINUS_L"] = df_clin_long["WOMKPR"] - df_clin_long["WOMKPL"]
    df_clin_long["WOMKP_ABS_DIFF"] = df_clin_long["WOMKP_DIFF_R_MINUS_L"].abs()
    df_clin_long["DELTA_WOMKP_R"] = df_clin_long["WOMKPR"] - df_clin_long["WOMKPR_V00"]
    df_clin_long["DELTA_WOMKP_L"] = df_clin_long["WOMKPL"] - df_clin_long["WOMKPL_V00"]
    df_clin_long["DELTA_KOOSKP_R"] = df_clin_long["KOOSKPR"] - df_clin_long["KOOSKPR_V00"]
    df_clin_long["DELTA_KOOSKP_L"] = df_clin_long["KOOSKPL"] - df_clin_long["KOOSKPL_V00"]

    dt_cur = pd.to_datetime(df_clin_long["FVDATE"], errors="coerce")
    dt_v00 = pd.to_datetime(df_clin_long["FVDATE_V00"], errors="coerce")
    df_clin_long["DAYS_FROM_V00"] = (dt_cur - dt_v00).dt.days.astype("float64")


    out_link_cols = [
        "ID", "BL_KR_R", "BL_KR_L", "KR_CONFIRMED_R", "KR_CONFIRMED_L",
        "KR_SELF_REPORT_R", "KR_SELF_REPORT_L", "KR_VSPR_R", "KR_VSPR_L", "KR_VSAF_R", "KR_VSAF_L",
        "DEATH_CONFIRMED", "DEATH_VSPR"
    ]
    df_clin_long = df_clin_long.merge(df_out[out_link_cols], on="ID", how="left", validate="many_to_one")

    for side in ["R", "L"]:
    
        inc_post_conf = (
            (df_clin_long[f"KR_CONFIRMED_{side}"] == 1).fillna(False)
            & (df_clin_long["VISIT_NUM"] > df_clin_long[f"KR_VSPR_{side}"]).fillna(False)
        )
    
        inc_post_self = (
            (df_clin_long[f"KR_SELF_REPORT_{side}"] == 1).fillna(False)
            & (
                (df_clin_long["VISIT_NUM"] > df_clin_long[f"KR_VSPR_{side}"]).fillna(False)
                | (df_clin_long[f"KR_VSPR_{side}"].isna() & (df_clin_long["VISIT_NUM"] >= df_clin_long[f"KR_VSAF_{side}"]).fillna(False))
            )
        )
        bl_kr = (df_clin_long[f"BL_KR_{side}"] == 1).fillna(False)

        df_clin_long[f"IS_INC_POST_KR_CONF_{side}"] = inc_post_conf.astype("Int64")
        df_clin_long[f"IS_POST_KR_CONF_{side}"] = (bl_kr | inc_post_conf).astype("Int64")
        df_clin_long[f"IS_POST_KR_ANY_{side}"] = (bl_kr | inc_post_conf | inc_post_self).astype("Int64")

    
        inj_col = df_clin_long[f"INJ{side}12"]
        df_clin_long[f"HAS_INC_INJ_{side}"] = nullable_flag(inj_col == 1, inj_col.notna())

    
        visit_obs = (df_clin_long["VISIT_NUM"] > 0) & (inj_col.notna() | df_clin_long[f"WOMKP{side}"].notna())
        surg_pos = (df_clin_long[f"ART{side}12"] == 1).fillna(False) | (df_clin_long[f"MEN{side}12"] == 1).fillna(False)
        df_clin_long[f"HAS_INC_SURG_{side}"] = nullable_flag(surg_pos, visit_obs)

        tx_valid = df_clin_long[f"STRINJ{side}"].notna() | df_clin_long[f"HYAINJ{side}"].notna()
        tx_pos = (df_clin_long[f"STRINJ{side}"] == 1).fillna(False) | (df_clin_long[f"HYAINJ{side}"] == 1).fillna(False)
        df_clin_long[f"HAS_LOCAL_INJ_TX_{side}"] = nullable_flag(tx_pos, tx_valid)


    df_clin_long["IS_POST_DEATH"] = (
        (df_clin_long["DEATH_CONFIRMED"] == 1).fillna(False)
        & (df_clin_long["VISIT_NUM"] > df_clin_long["DEATH_VSPR"]).fillna(False)
    ).astype("Int64")


    drop_temp = [
        "BL_KR_R", "BL_KR_L", "KR_CONFIRMED_R", "KR_CONFIRMED_L",
        "KR_SELF_REPORT_R", "KR_SELF_REPORT_L", "KR_VSPR_R", "KR_VSPR_L", "KR_VSAF_R", "KR_VSAF_L",
        "DEATH_CONFIRMED", "DEATH_VSPR", "FVDATE_V00"
    ]
    df_clin_long = df_clin_long.drop(columns=drop_temp)


    expected_inc_kr = {"V01": (17, 13), "V03": (40, 32), "V05": (66, 70), "V06": (93, 104), "V10": (237, 242)}
    for v_key, (exp_r, exp_l) in expected_inc_kr.items():
        sub_v = df_clin_long[df_clin_long["VISIT"] == v_key]
        act_r = int((sub_v["IS_INC_POST_KR_CONF_R"] == 1).sum())
        act_l = int((sub_v["IS_INC_POST_KR_CONF_L"] == 1).sum())
        assert (act_r, act_l) == (exp_r, exp_l), f"{v_key} post-KR follow-up knee assertion failed: expected ({exp_r},{exp_l}) vs observed ({act_r},{act_l})"

    assert int((df_clin_long.loc[df_clin_long["VISIT"] == "V10", "IS_POST_DEATH"] == 1).sum()) == 304
    assert int((df_clin_long.loc[df_clin_long["VISIT"] == "V11", "IS_POST_DEATH"] == 1).sum()) == 378

    manifest_p2 = {
        "etl_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "phase": "Phase 2 (NIH NDA AllClinical 0-108m + Outcomes99 V14)",
        "source_dirs": [str(CLIN_DIR), str(OUTCOME_PATH.parent)],
        "output_dir": str(OUT_DIR),
        "qc_rules_enforced": [
            "OUTCOMES99 column names uppercased (handles lowercase 'id'); V14 confirmed.",
            "Gold-standard post-KR censoring: (BL_KR==1) | ((KR_CONFIRMED==1) & (VISIT_NUM > KR_VSPR)).",
            "Sensitivity post-KR censoring (IS_POST_KR_ANY) additionally includes self-reported KR (RPCF==1).",
            "Confirmed mortality strictly mapped to V99EDDCF == 2 (N=689); post-death flag uses VISIT_NUM > DEATH_VSPR.",
            "10 full-cohort annual clinical visits stacked (V00, V01, V03, V05-V11; 47,960 subject-visits); non-full sub-cohort visits V02/V04/V12/V13/V14 excluded from core panel.",
            "V00 P01-prefixed variables harmonized to standard column names; incident surgery skip-patterns safely coded with visit-completion mask.",
            "All numeric variables cast to float64 / Int64; exact cross-checks against Step 2-7 audited counts asserted."
        ],
        "visits_audit": visit_audit_log,
        "tables": {
            "06_oai_outcomes_clean": export_table(df_out, "06_oai_outcomes_clean"),
            "07_oai_longitudinal_clinical_long": export_table(df_clin_long, "07_oai_longitudinal_clinical_long"),
        }
    }

    manifest_path = OUT_DIR / "00_etl_phase2_audit_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_p2, f, ensure_ascii=False, indent=2)


    print("================ All Phase 2 ETL cleaning and assertion checks passed ================")
    print(f"Output directory: {OUT_DIR}\n")
    for name, meta in manifest_p2["tables"].items():
        pq_str = f" | Parquet: {meta['parquet_size_kb']} KB" if meta["parquet_saved"] else f" | Parquet: not exported"
        print(f"  [OK] {name:<36} -> {meta['rows']:>6} rows × {meta['cols']:>3} columns | CSV: {meta['csv_size_kb']:>8.2f} KB{pq_str}")

    print("\n[Longitudinal clinical master table: visit-level coverage and censoring across ten visits (0-108m)]")
    overview = df_clin_long.groupby(["VISIT_NUM", "VISIT", "MONTHS", "VISIT_TYPE"], as_index=False).agg(
        bilateral_WOMKP_valid=("WOMKP_ABS_DIFF", lambda s: int(s.notna().sum())),
        right_post_KR_at_visit=("IS_INC_POST_KR_CONF_R", lambda s: int((s == 1).sum())),
        left_post_KR_at_visit=("IS_INC_POST_KR_CONF_L", lambda s: int((s == 1).sum())),
        right_injury_past_12m=("HAS_INC_INJ_R", lambda s: int((s == 1).sum())),
        left_injury_past_12m=("HAS_INC_INJ_L", lambda s: int((s == 1).sum())),
        confirmed_death_before_visit=("IS_POST_DEATH", lambda s: int((s == 1).sum())),
    )
    print(overview.drop(columns=["VISIT_NUM"]).to_string(index=False))
    print(f"\nPhase 2 audit manifest saved to: {manifest_path}")

# pain_targets: source P02-B034
if _stage == 'pain_targets':
    from pathlib import Path
    import pandas as pd
    import numpy as np
    from scipy import stats

    CLEAN_DIR = Path(f"{OAI_ROOT}/cleaned_master_tables")

    df_bilat  = pd.read_parquet(CLEAN_DIR / "02_oai_baseline_bilateral_wide.parquet")
    df_struct = pd.read_parquet(CLEAN_DIR / "05_oai_structural_discordant_pairs_0_48m.parquet")
    df_out    = pd.read_parquet(CLEAN_DIR / "06_oai_outcomes_clean.parquet")
    df_clin   = pd.read_parquet(CLEAN_DIR / "07_oai_longitudinal_clinical_long.parquet")


    core_mask = (
        df_bilat["BILAT_KL_EQUAL"].eq(1).fillna(False)
        & df_bilat["HAS_V00_MR"].eq(1).fillna(False)
        & df_bilat["IS_RA_CONFIRMED"].eq(0).fillna(False)
        & df_bilat["V00_WOMKP_R"].notna()
        & df_bilat["V00_WOMKP_L"].notna()
    ).to_numpy(dtype=bool)

    core_df = df_bilat.loc[core_mask].copy()
    assert len(core_df) == 2328

    pool_b = core_df[
        (core_df["V00_WOMKP_R"] <= 1) & (core_df["V00_WOMKP_L"] <= 1)
    ][
        [
            "ID", "V00SITE", "V00COHORT_CODE", "P02SEX_CODE", "V00AGE", "P01BMI",
            "V00XRKL_R", "BILAT_KL_AND_JSN_EQUAL", "HAS_UNILAT_LOCAL_CONF_ASYM",
            "V00_WOMKP_R", "V00_WOMKP_L", "V00_MCMJSW_R", "V00_MCMJSW_L"
        ]
    ].copy()
    pool_b["IS_POOL_A_ZERO"] = ((pool_b["V00_WOMKP_R"] == 0) & (pool_b["V00_WOMKP_L"] == 0)).astype("Int64")
    assert len(pool_b) == 1057 and int(pool_b["IS_POOL_A_ZERO"].sum()) == 720


    def build_timevarying_pain_window(pool_ids: set, max_visit_num: int, win_tag: str, tau: int = 3) -> pd.DataFrame:
        sub_c = df_clin[
            df_clin["ID"].isin(pool_ids)
            & (df_clin["VISIT_NUM"] >= 1)
            & (df_clin["VISIT_NUM"] <= max_visit_num)
        ].copy().reset_index(drop=True)

        alive = sub_c["IS_POST_DEATH"].eq(0).fillna(False).to_numpy(dtype=bool)
        months_arr = sub_c["MONTHS"].to_numpy(dtype=float)
        res_parts = []

        for side in ["R", "L"]:
            pre_kr = sub_c[f"IS_POST_KR_CONF_{side}"].eq(0).fillna(False).to_numpy(dtype=bool)
            wom_arr = sub_c[f"WOMKP{side}"].to_numpy(dtype=float)
            dwom_arr = sub_c[f"DELTA_WOMKP_{side}"].to_numpy(dtype=float)

            valid_obs = alive & pre_kr & (~np.isnan(wom_arr))
            raw_ev = valid_obs & (wom_arr >= tau) & (dwom_arr >= tau)

        
            trauma_flag = alive & pre_kr & (
                sub_c[f"HAS_INC_INJ_{side}"].eq(1).fillna(False).to_numpy(dtype=bool)
                | sub_c[f"HAS_INC_SURG_{side}"].eq(1).fillna(False).to_numpy(dtype=bool)
            )

        
            first_trauma = (
                sub_c.loc[trauma_flag]
                .groupby("ID")["MONTHS"]
                .min()
                .rename(f"FIRST_TRAUMA_M_{side}")
            )
            ft_arr = sub_c["ID"].map(first_trauma).to_numpy(dtype=float)

        
            clean_obs = valid_obs & (np.isnan(ft_arr) | (months_arr < ft_arr))
            clean_ev = raw_ev & clean_obs

        
            last_raw = sub_c.loc[valid_obs].groupby("ID")["MONTHS"].max().rename(f"RAW_LAST_M_{side}")
            fev_raw = sub_c.loc[raw_ev].groupby("ID")["MONTHS"].min().rename(f"RAW_FEV_M_{side}")

        
            last_cln = sub_c.loc[clean_obs].groupby("ID")["MONTHS"].max().rename(f"CLN_LAST_M_{side}")
            fev_cln = sub_c.loc[clean_ev].groupby("ID")["MONTHS"].min().rename(f"CLN_FEV_M_{side}")
            n_cln_ev = sub_c.assign(_ev=clean_ev.astype(int)).groupby("ID")["_ev"].sum().rename(f"CLN_NEV_{side}")

            both_ev_tr = pd.concat([fev_raw, first_trauma], axis=1)
            tr_before_or_at = (
                both_ev_tr[f"RAW_FEV_M_{side}"].notna() & both_ev_tr[f"FIRST_TRAUMA_M_{side}"].notna()
                & (both_ev_tr[f"FIRST_TRAUMA_M_{side}"] <= both_ev_tr[f"RAW_FEV_M_{side}"])
            ).rename(f"TR_BEFORE_EV_{side}")
            tr_after_ev = (
                both_ev_tr[f"RAW_FEV_M_{side}"].notna() & both_ev_tr[f"FIRST_TRAUMA_M_{side}"].notna()
                & (both_ev_tr[f"FIRST_TRAUMA_M_{side}"] > both_ev_tr[f"RAW_FEV_M_{side}"])
            ).rename(f"TR_AFTER_EV_{side}")

            s_df = pd.concat([last_raw, fev_raw, last_cln, fev_cln, n_cln_ev, first_trauma, tr_before_or_at, tr_after_ev], axis=1)
            s_df.index.name = "ID"
            s_df[f"RAW_EV_{side}"] = s_df[f"RAW_FEV_M_{side}"].notna().astype(int)
            s_df[f"RAW_T_{side}"] = np.where(s_df[f"RAW_EV_{side}"] == 1, s_df[f"RAW_FEV_M_{side}"], s_df[f"RAW_LAST_M_{side}"])

            s_df[f"CLN_EV_{side}"] = s_df[f"CLN_FEV_M_{side}"].notna().astype(int)
            s_df[f"CLN_T_{side}"] = np.where(
                s_df[f"CLN_EV_{side}"] == 1,
                s_df[f"CLN_FEV_M_{side}"],
                s_df[f"CLN_LAST_M_{side}"].fillna(0.0)
            )
            res_parts.append(s_df.reset_index())

        out = pd.DataFrame({"ID": sorted(pool_ids)}).merge(
            res_parts[0], on="ID", how="left"
        ).merge(
            res_parts[1], on="ID", how="left"
        )

        for col in ["CLN_EV_R", "CLN_EV_L", "CLN_NEV_R", "CLN_NEV_L"]:
            out[col] = out[col].fillna(0).astype(int)
        for col in ["CLN_T_R", "CLN_T_L"]:
            out[col] = out[col].fillna(0.0).astype(float)

    
        r_win = (out["CLN_EV_R"] == 1) & (out["CLN_T_L"] > 0) & (
            (out["CLN_T_R"] < out["CLN_T_L"])
            | ((out["CLN_EV_L"] == 0) & (out["CLN_T_R"] == out["CLN_T_L"]))
        )
        l_win = (out["CLN_EV_L"] == 1) & (out["CLN_T_R"] > 0) & (
            (out["CLN_T_L"] < out["CLN_T_R"])
            | ((out["CLN_EV_R"] == 0) & (out["CLN_T_L"] == out["CLN_T_R"]))
        )
        assert int((r_win & l_win).sum()) == 0

    
        sust_r = (out["CLN_NEV_R"] >= 2) & (out["CLN_EV_L"] == 0) & (out["CLN_T_L"] > 0)
        sust_l = (out["CLN_NEV_L"] >= 2) & (out["CLN_EV_R"] == 0) & (out["CLN_T_R"] > 0)

        out[f"PAIN_COX_CLN_{win_tag}"] = (r_win | l_win).astype("Int64")
        out[f"PAIN_COX_CLN_SIDE_{win_tag}"] = pd.Series(
            np.where(r_win, "R", np.where(l_win, "L", None)), index=out.index, dtype="string"
        )
        out[f"PAIN_SUST_CLN_{win_tag}"] = (sust_r | sust_l).astype("Int64")
        out[f"PAIN_SUST_CLN_SIDE_{win_tag}"] = pd.Series(
            np.where(sust_r, "R", np.where(sust_l, "L", None)), index=out.index, dtype="string"
        )

        n_intercept = int(out["TR_BEFORE_EV_R"].fillna(False).sum() + out["TR_BEFORE_EV_L"].fillna(False).sum())
        n_rescued = int(out["TR_AFTER_EV_R"].fillna(False).sum() + out["TR_AFTER_EV_L"].fillna(False).sum())
        print(f"\n================ Time-varying injury/surgery censoring diagnostics ({win_tag}, Pool B N={len(out)}, τ={tau}) ================")
        print(f"  Excluded [injury/surgery before or concurrent with pain onset], knees: {n_intercept} knees (exclude trauma-related pain mimicking OA pain)")
        print(f"  Retained [spontaneous pain onset before injury/arthroscopy], knees: {n_rescued} knees (avoid erroneous exclusion due to reverse causation)")
        print(f"  Injury/surgery-censored informative stratified Cox pairs: {int((r_win | l_win).sum())} pairs (right first={int(r_win.sum())}, left first={int(l_win.sum())})")
        print(f"  Injury/surgery-censored sustained unilateral incident pain (>=2 visits): {int((sust_r | sust_l).sum())} pairs (right={int(sust_r.sum())}, left={int(sust_l.sum())})")

        keep_cols = [
            "ID",
            f"PAIN_COX_CLN_{win_tag}", f"PAIN_COX_CLN_SIDE_{win_tag}",
            f"PAIN_SUST_CLN_{win_tag}", f"PAIN_SUST_CLN_SIDE_{win_tag}",
            "CLN_EV_R", "CLN_T_R", "CLN_EV_L", "CLN_T_L", "FIRST_TRAUMA_M_R", "FIRST_TRAUMA_M_L"
        ]
        rename_map = {
            c: f"{c}_{win_tag}" for c in ["CLN_EV_R", "CLN_T_R", "CLN_EV_L", "CLN_T_L", "FIRST_TRAUMA_M_R", "FIRST_TRAUMA_M_L"]
        }
        return out[keep_cols].rename(columns=rename_map)

    p48 = build_timevarying_pain_window(set(pool_b["ID"]), 6, "48M", tau=3)
    p96 = build_timevarying_pain_window(set(pool_b["ID"]), 10, "96M", tau=3)

    df_pain_locked = pool_b.merge(p48, on="ID", how="left", validate="one_to_one").merge(
        p96, on="ID", how="left", validate="one_to_one"
    )


    for tag in ["48M", "96M"]:
        sub = df_pain_locked[df_pain_locked[f"PAIN_COX_CLN_{tag}"] == 1]
        prog_r = (sub[f"PAIN_COX_CLN_SIDE_{tag}"] == "R").to_numpy(dtype=bool)
        jp = np.where(prog_r, sub["V00_MCMJSW_R"], sub["V00_MCMJSW_L"]).astype(float)
        js = np.where(prog_r, sub["V00_MCMJSW_L"], sub["V00_MCMJSW_R"]).astype(float)
        ok = (~np.isnan(jp)) & (~np.isnan(js))
        _, pw = stats.wilcoxon(jp[ok] - js[ok])
        kl_dist = sub["V00XRKL_R"].value_counts().sort_index().to_dict()
        print(f"  [{tag} injury/surgery-censored Cox N={len(sub)}] KL distribution={kl_dist} | Identical KL and JSN grades={int((sub['BILAT_KL_AND_JSN_EQUAL']==1).sum())} | Baseline MCMJSW difference={(jp[ok]-js[ok]).mean():+.3f}mm (P={pw:.4f})")


    p8_csv = CLEAN_DIR / "08_oai_pain_discordant_pairs_0_96m.csv"
    p8_pq  = CLEAN_DIR / "08_oai_pain_discordant_pairs_0_96m.parquet"
    df_pain_locked.to_csv(p8_csv, index=False, encoding="utf-8-sig")
    df_pain_locked.to_parquet(p8_pq, index=False)

    mri_master = df_bilat[
        [
            "ID", "V00SITE", "V00COHORT_CODE", "P02SEX_CODE", "V00AGE", "P01BMI",
            "HAS_V00_MR", "IS_RA_CONFIRMED", "V00XRKL_R", "V00XRKL_L",
            "BILAT_KL_EQUAL", "BILAT_KL_AND_JSN_EQUAL",
            "POOL_DISC_0_VS_GE3", "POOL_DISC_0_VS_GE4"
        ]
    ].copy()

    mri_master = mri_master.merge(
        df_struct[["ID", "IS_COX_INFORMATIVE_PAIR", "COX_FIRST_PROG_SIDE", "IS_SUSTAINED_UNILAT_PAIR", "SUSTAINED_PROG_SIDE"]].rename(
            columns={
                "IS_COX_INFORMATIVE_PAIR": "ARM1_STRUCT_COX_48M",
                "COX_FIRST_PROG_SIDE": "ARM1_STRUCT_COX_SIDE",
                "IS_SUSTAINED_UNILAT_PAIR": "ARM1_STRUCT_SUST_48M",
                "SUSTAINED_PROG_SIDE": "ARM1_STRUCT_SUST_SIDE",
            }
        ),
        on="ID", how="left", validate="one_to_one"
    ).merge(
        df_pain_locked[[
            "ID", "PAIN_COX_CLN_48M", "PAIN_COX_CLN_SIDE_48M",
            "PAIN_COX_CLN_96M", "PAIN_COX_CLN_SIDE_96M",
            "PAIN_SUST_CLN_96M", "PAIN_SUST_CLN_SIDE_96M"
        ]].rename(columns={
            "PAIN_COX_CLN_48M": "ARM2_PAIN_COX_CLN_48M",
            "PAIN_COX_CLN_SIDE_48M": "ARM2_PAIN_COX_48M_SIDE",
            "PAIN_COX_CLN_96M": "ARM2_PAIN_COX_CLN_96M",
            "PAIN_COX_CLN_SIDE_96M": "ARM2_PAIN_COX_96M_SIDE",
            "PAIN_SUST_CLN_96M": "ARM2_PAIN_SUST_CLN_96M",
            "PAIN_SUST_CLN_SIDE_96M": "ARM2_PAIN_SUST_96M_SIDE",
        }),
        on="ID", how="left", validate="one_to_one"
    ).merge(
        df_out[["ID", "BL_KR_R", "BL_KR_L", "KR_CONFIRMED_R", "KR_CONFIRMED_L", "KR_DAYS_CONF_R", "KR_DAYS_CONF_L"]],
        on="ID", how="left", validate="one_to_one"
    )

    for c in ["ARM1_STRUCT_COX_48M", "ARM1_STRUCT_SUST_48M", "ARM2_PAIN_COX_CLN_48M", "ARM2_PAIN_COX_CLN_96M", "ARM2_PAIN_SUST_CLN_96M"]:
        mri_master[c] = mri_master[c].fillna(0).astype("Int64")

    in_core_kl = (
        mri_master["BILAT_KL_EQUAL"].eq(1).fillna(False)
        & mri_master["HAS_V00_MR"].eq(1).fillna(False)
        & mri_master["IS_RA_CONFIRMED"].eq(0).fillna(False)
    ).to_numpy(dtype=bool)

    mri_master["IN_CORE_KL_EQUAL_POOL"] = in_core_kl.astype("Int64")
    mri_master["ARM3_UNILAT_KR_16Y"] = (
        in_core_kl & (mri_master["KR_CONFIRMED_R"].eq(1).fillna(False).to_numpy(dtype=bool) ^ mri_master["KR_CONFIRMED_L"].eq(1).fillna(False).to_numpy(dtype=bool))
    ).astype("Int64")
    mri_master["ARM4_CROSS_PAIN_0_VS_GE3"] = (
        in_core_kl & mri_master["POOL_DISC_0_VS_GE3"].eq(1).fillna(False).to_numpy(dtype=bool)
    ).astype("Int64")

    tier1 = (mri_master["ARM1_STRUCT_COX_48M"].eq(1).fillna(False) | mri_master["ARM2_PAIN_COX_CLN_96M"].eq(1).fillna(False)).to_numpy(dtype=bool)
    tier2 = (tier1 | mri_master["ARM3_UNILAT_KR_16Y"].eq(1).fillna(False).to_numpy(dtype=bool) | mri_master["ARM4_CROSS_PAIN_0_VS_GE3"].eq(1).fillna(False).to_numpy(dtype=bool))
    ext_train = (mri_master["HAS_V00_MR"].eq(1).fillna(False) & mri_master["IS_RA_CONFIRMED"].eq(0).fillna(False)).to_numpy(dtype=bool)

    mri_master["MRI_PRIORITY_TIER"] = np.select(
        [tier1, tier2, in_core_kl, ext_train],
        ["Tier1_Longitudinal_Core_Pairs", "Tier2_Extended_KR_CrossPain_Pairs", "Tier3_Other_KLEqual_Pool", "Tier4_External_NonEqual_TrainPool"],
        default="Excluded_RA_or_NoV00MR"
    )

    p9_csv = CLEAN_DIR / "09_oai_mri_master_target_list.csv"
    p9_pq  = CLEAN_DIR / "09_oai_mri_master_target_list.parquet"
    mri_master.to_csv(p9_csv, index=False, encoding="utf-8-sig")
    mri_master.to_parquet(p9_pq, index=False)

    print("\n================ Master MRI target list for the entire study (unique participants and corresponding bilateral knee MRI counts) ================")
    tier_tbl = mri_master.groupby("MRI_PRIORITY_TIER").agg(
        unique_participants=("ID", "size"),
        bilateral_knee_MRI_count=("ID", lambda s: len(s) * 2),
    ).reindex([
        "Tier1_Longitudinal_Core_Pairs",
        "Tier2_Extended_KR_CrossPain_Pairs",
        "Tier3_Other_KLEqual_Pool",
        "Tier4_External_NonEqual_TrainPool",
        "Excluded_RA_or_NoV00MR"
    ])
    print(tier_tbl.to_string())

    print(f"\nCumulative unique participant counts by priority tier (for storage and download planning):")
    print(f"  Tier 1 only (union of 388 longitudinal structural cases and injury/surgery-censored 96m pain cases): {int(tier1.sum()):>4} participants ({int(tier1.sum())*2:>4} knees)")
    print(f"  Tier 1 + Tier 2 (union of all primary matched analyses, KR and cross-sectional pain): {int(tier2.sum()):>4} participants ({int(tier2.sum())*2:>4} knees)")
    print(f"  Tiers 1-3 (entire core baseline pool with equal KL, V00 MR available and no RA): {int(in_core_kl.sum()):>4} participants ({int(in_core_kl.sum())*2:>4} knees)")
    print(f"  Tier 4 (independent KL-discordant external pretraining/representation learning pool): {int((mri_master['MRI_PRIORITY_TIER']=='Tier4_External_NonEqual_TrainPool').sum()):>4} participants")
    print(f"\n[OK] Exported:\n  08: {p8_pq}\n  09: {p9_pq}")

# lock: source P07-B016
if _stage == 'lock':
    import os
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from IPython.display import display

    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 200)

    ROOT = Path(f"{OAI_ROOT}")
    CLEAN_DIR = ROOT / "cleaned_master_tables"
    P6_DIR = Path(f"{OAI_WORK}/oai_mri_radiomics_phase6")
    P7_DIR = Path(f"{OAI_WORK}/oai_mri_phase7_modeling")
    P7_DIR.mkdir(parents=True, exist_ok=True)

    def read_norm(path: Path):
        df = pd.read_parquet(path)
        df["ID"] = df["ID"].astype(str).str.strip()
        return df

    def atomic_save(df: pd.DataFrame, dst: Path, fmt: str):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
        if fmt == "parquet":
            df.to_parquet(tmp, index=False, engine="pyarrow", compression="snappy")
        else:
            df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, dst)


    c_t1_cols = [
        "C__DESS__morph__MedFem__cart__ThCtAB_mm", "C__DESS__morph__MedTib__cart__ThCtAB_mm",
        "C__DESS__morph__LatTib__cart__ThCtAB_mm", "C__DESS__morph__Patella__cart__ThCtAB_mm",
        "C__DESS__morph__MedMen__men__extrusion_mm", "C__DESS__morph__MedMen__men__tib_coverage_pct",
        "B__SAG__native__MedTib_0_5__bml__vol_z2_mL",
    ]
    df21_sub = read_norm(P6_DIR / "21_oai_v00_tier1_2_radiomics_5808_combat8b.parquet")[
        ["TAG", "ID", "SIDE", "SERIAL_NUM", "KL", "WOMKP"] + c_t1_cols
    ]
    cohort_ids = set(df21_sub["ID"].unique())
    bilat_ids = sorted(df21_sub.groupby("ID")["SIDE"].nunique().pipe(lambda s: s[s == 2].index.tolist()))


    df01 = read_norm(CLEAN_DIR / "01_oai_baseline_subject.parquet")[["ID", "V00COHORT_LABEL", "P02SEX_LABEL"]]
    df02 = read_norm(CLEAN_DIR / "02_oai_baseline_bilateral_wide.parquet")
    df05 = read_norm(CLEAN_DIR / "05_oai_structural_discordant_pairs_0_48m.parquet")
    df06 = read_norm(CLEAN_DIR / "06_oai_outcomes_clean.parquet")
    df08 = read_norm(CLEAN_DIR / "08_oai_pain_discordant_pairs_0_96m.parquet")
    df09 = read_norm(CLEAN_DIR / "09_oai_mri_master_target_list.parquet")


    print("=== Coding checks (Tables 01 + 02, N=978 participants) ===")
    chk = df02[df02["ID"].isin(cohort_ids)][["ID", "V00SITE", "V00COHORT_CODE", "P02SEX_CODE"]].merge(df01, on="ID", how="left")
    print("Sex coding:", chk.groupby(["P02SEX_CODE", "P02SEX_LABEL"], dropna=False).size().to_dict())
    print("Cohort coding:", chk.groupby(["V00COHORT_CODE", "V00COHORT_LABEL"], dropna=False).size().to_dict())
    print("Study site:", chk["V00SITE"].value_counts(dropna=False).to_dict())


    sub_cols = ["ID", "V00SITE", "V00COHORT_CODE", "P02SEX_CODE", "V00AGE", "P01BMI",
                "BILAT_KL_EQUAL", "BILAT_KL_AND_JSN_EQUAL", "HAS_UNILAT_LOCAL_CONF_ASYM",
                "POOL_BOTH_PAIN_ZERO", "POOL_SYM_PAIN_LE1", "POOL_DISC_0_VS_GE3", "POOL_DISC_0_VS_GE4"]
    kdf = df21_sub.merge(df02[sub_cols], on="ID", how="left").merge(df01, on="ID", how="left")
    kdf = kdf.merge(df09[["ID", "MRI_PRIORITY_TIER"]], on="ID", how="left")


    side_pairs_02 = [
        ("V00_WOMTS", "V00_WOMTS_L", "V00_WOMTS_R"),
        ("V00_KOOSKP", "V00_KOOSKP_L", "V00_KOOSKP_R"),
        ("V00_MCMJSW", "V00_MCMJSW_L", "V00_MCMJSW_R"),
        ("V00XRJSM", "V00XRJSM_L", "V00XRJSM_R"),
        ("V00XRJSL", "V00XRJSL_L", "V00XRJSL_R"),
        ("V00_INJ", "V00_INJ_L", "V00_INJ_R"),
        ("V00_KSURG", "V00_KSURG_L", "V00_KSURG_R"),
        ("V00_HYAINJ", "V00_HYAINJ_L", "V00_HYAINJ_R"),
        ("V00_STRINJ", "V00_STRINJ_L", "V00_STRINJ_R"),
    ]
    tmp02 = df02[["ID"] + [c for _, l, r in side_pairs_02 for c in (l, r)]]
    kdf = kdf.merge(tmp02, on="ID", how="left")
    is_L = kdf["SIDE"] == "L"
    for new_c, lc, rc in side_pairs_02:
        kdf[new_c] = np.where(is_L, kdf[lc], kdf[rc])
        kdf.drop(columns=[lc, rc], inplace=True)


    side_pairs_05 = [
        ("A1_EVER_EV07", "EVER_EV07_L", "EVER_EV07_R"),
        ("A1_SUST_EV07", "SUSTAINED_EV07_L", "SUSTAINED_EV07_R"),
        ("A1_TIME_EV07_M", "TIME_TO_EV07_L", "TIME_TO_EV07_R"),
        ("A1_LAST_M_48M", "LAST_MONTH_48M_L", "LAST_MONTH_48M_R"),
        ("A1_MIN_DELTA_JSW", "MIN_DELTA_MCMJSW_CORR_L", "MIN_DELTA_MCMJSW_CORR_R"),
    ]
    tmp05 = df05[["ID"] + [c for _, l, r in side_pairs_05 for c in (l, r)]]
    kdf = kdf.merge(tmp05, on="ID", how="left")
    for new_c, lc, rc in side_pairs_05:
        kdf[new_c] = np.where(is_L, kdf[lc], kdf[rc])
        kdf.drop(columns=[lc, rc], inplace=True)


    side_pairs_08 = [
        ("A2_EV_48M", "CLN_EV_L_48M", "CLN_EV_R_48M"),
        ("A2_T_48M", "CLN_T_L_48M", "CLN_T_R_48M"),
        ("A2_EV_96M", "CLN_EV_L_96M", "CLN_EV_R_96M"),
        ("A2_T_96M", "CLN_T_L_96M", "CLN_T_R_96M"),
    ]
    tmp08 = df08[["ID", "IS_POOL_A_ZERO"] + [c for _, l, r in side_pairs_08 for c in (l, r)]]
    kdf = kdf.merge(tmp08, on="ID", how="left")
    for new_c, lc, rc in side_pairs_08:
        kdf[new_c] = np.where(is_L, kdf[lc], kdf[rc])
        kdf.drop(columns=[lc, rc], inplace=True)


    kdf = kdf.merge(
        df06[["ID", "KR_CONFIRMED_L", "KR_CONFIRMED_R", "KR_DAYS_CONF_L", "KR_DAYS_CONF_R",
              "KR_TYPE_L", "KR_TYPE_R", "DEATH_CONFIRMED", "V99ELXJSNM", "V99ERXJSNM", "V99ELXJSNL", "V99ERXJSNL"]],
        on="ID", how="left"
    )
    kdf["A3_KR_CONFIRMED"] = np.where(is_L, kdf["KR_CONFIRMED_L"], kdf["KR_CONFIRMED_R"]).astype(int)
    kdf["A3_KR_DAYS"] = pd.to_numeric(np.where(is_L, kdf["KR_DAYS_CONF_L"], kdf["KR_DAYS_CONF_R"]), errors="coerce")
    kdf["A3_KR_8YR"] = ((kdf["A3_KR_CONFIRMED"] == 1) & (kdf["A3_KR_DAYS"] <= 2922)).astype(int)

    def parse_code_arr(s):
        return pd.to_numeric(pd.Series(s).astype(str).str.extract(r"^\s*(\d+)\s*:")[0], errors="coerce").to_numpy()

    jsnm_c = parse_code_arr(np.where(is_L, kdf["V99ELXJSNM"], kdf["V99ERXJSNM"]))
    jsnl_c = parse_code_arr(np.where(is_L, kdf["V99ELXJSNL"], kdf["V99ERXJSNL"]))
    kdf["OARSI_JSNM_FULL_PROG"] = (jsnm_c == 4).astype(int)
    kdf["OARSI_JSNL_FULL_PROG"] = (jsnl_c == 4).astype(int)
    kdf["OARSI_JSN_ANY_FULL_PROG"] = ((jsnm_c == 4) | (jsnl_c == 4)).astype(int)
    kdf.drop(columns=["KR_CONFIRMED_L", "KR_CONFIRMED_R", "KR_DAYS_CONF_L", "KR_DAYS_CONF_R",
                      "KR_TYPE_L", "KR_TYPE_R", "V99ELXJSNM", "V99ERXJSNM", "V99ELXJSNL", "V99ERXJSNL"], inplace=True)


    kdf["IS_BILAT_960"] = kdf["ID"].isin(bilat_ids).astype(int)
    kdf["IS_FEMALE"] = kdf["P02SEX_LABEL"].astype(str).str.lower().str.contains("female").astype(int)


    p25 = df02[df02["ID"].isin(bilat_ids)][
        ["ID", "V00SITE", "V00COHORT_CODE", "P02SEX_CODE", "V00AGE", "P01BMI",
         "V00XRKL_L", "V00XRKL_R", "V00_WOMKP_L", "V00_WOMKP_R", "V00_MCMJSW_L", "V00_MCMJSW_R",
         "V00_INJ_L", "V00_INJ_R", "V00_KSURG_L", "V00_KSURG_R",
         "BILAT_KL_EQUAL", "BILAT_KL_AND_JSN_EQUAL", "HAS_UNILAT_LOCAL_CONF_ASYM",
         "POOL_BOTH_PAIN_ZERO", "POOL_SYM_PAIN_LE1", "POOL_DISC_0_VS_GE3", "POOL_DISC_0_VS_GE4"]
    ].copy()
    p25 = p25.merge(df01, on="ID", how="left")
    p25["IS_FEMALE"] = p25["P02SEX_LABEL"].astype(str).str.lower().str.contains("female").astype(int)

    sn_map = df21_sub.drop_duplicates("ID").set_index("ID")["SERIAL_NUM"]
    p25["SERIAL_NUM"] = p25["ID"].map(sn_map)


    p25["ARM4_CROSS_PAIN_0_VS_GE3"] = (p25["POOL_DISC_0_VS_GE3"] == 1).astype(int)
    p25["ARM4_PAIN_SIDE"] = np.where(
        p25["ARM4_CROSS_PAIN_0_VS_GE3"] == 1,
        np.where(p25["V00_WOMKP_R"] > p25["V00_WOMKP_L"], "R", "L"),
        None
    )
    p25["ARM4_CROSS_PAIN_0_VS_GE4"] = (p25["POOL_DISC_0_VS_GE4"] == 1).astype(int)


    p25 = p25.merge(
        df05[["ID", "EVER_EV07_L", "EVER_EV07_R", "TIME_TO_EV07_L", "TIME_TO_EV07_R",
              "LAST_MONTH_48M_L", "LAST_MONTH_48M_R", "MIN_DELTA_MCMJSW_CORR_L", "MIN_DELTA_MCMJSW_CORR_R",
              "IS_COX_INFORMATIVE_PAIR", "COX_FIRST_PROG_SIDE", "IS_SUSTAINED_UNILAT_PAIR", "SUSTAINED_PROG_SIDE"]],
        on="ID", how="left"
    ).rename(columns={
        "IS_COX_INFORMATIVE_PAIR": "ARM1_STRUCT_COX_48M",
        "COX_FIRST_PROG_SIDE": "ARM1_STRUCT_COX_SIDE",
        "IS_SUSTAINED_UNILAT_PAIR": "ARM1_STRUCT_SUST_48M",
        "SUSTAINED_PROG_SIDE": "ARM1_STRUCT_SUST_SIDE",
    })
    p25["ARM1_STRUCT_COX_48M"] = p25["ARM1_STRUCT_COX_48M"].fillna(0).astype(int)
    p25["ARM1_STRUCT_SUST_48M"] = p25["ARM1_STRUCT_SUST_48M"].fillna(0).astype(int)


    p25 = p25.merge(
        df08[["ID", "IS_POOL_A_ZERO", "PAIN_COX_CLN_48M", "PAIN_COX_CLN_SIDE_48M",
              "PAIN_COX_CLN_96M", "PAIN_COX_CLN_SIDE_96M", "PAIN_SUST_CLN_96M", "PAIN_SUST_CLN_SIDE_96M",
              "CLN_EV_L_96M", "CLN_T_L_96M", "CLN_EV_R_96M", "CLN_T_R_96M"]],
        on="ID", how="left"
    ).rename(columns={
        "PAIN_COX_CLN_48M": "ARM2_PAIN_COX_48M",
        "PAIN_COX_CLN_SIDE_48M": "ARM2_PAIN_COX_48M_SIDE",
        "PAIN_COX_CLN_96M": "ARM2_PAIN_COX_96M",
        "PAIN_COX_CLN_SIDE_96M": "ARM2_PAIN_COX_96M_SIDE",
        "PAIN_SUST_CLN_96M": "ARM2_PAIN_SUST_96M",
        "PAIN_SUST_CLN_SIDE_96M": "ARM2_PAIN_SUST_96M_SIDE",
    })
    for c in ["ARM2_PAIN_COX_48M", "ARM2_PAIN_COX_96M", "ARM2_PAIN_SUST_96M"]:
        p25[c] = p25[c].fillna(0).astype(int)


    p25 = p25.merge(
        df06[["ID", "KR_CONFIRMED_L", "KR_CONFIRMED_R", "KR_DAYS_CONF_L", "KR_DAYS_CONF_R",
              "V99ELXJSNM", "V99ERXJSNM", "V99ELXJSNL", "V99ERXJSNL"]],
        on="ID", how="left"
    )
    kr_l = (p25["KR_CONFIRMED_L"] == 1).astype(int)
    kr_r = (p25["KR_CONFIRMED_R"] == 1).astype(int)
    dl = pd.to_numeric(p25["KR_DAYS_CONF_L"], errors="coerce")
    dr = pd.to_numeric(p25["KR_DAYS_CONF_R"], errors="coerce")
    # Historical full-follow-up pair flags: legacy names contain 16Y, but no 5844-day cutoff is applied here.
    # Strict first-event risk-set sensitivity is implemented in module 07, stage strict.
    kr_uni = (kr_l != kr_r)
    kr_both_diff = (kr_l == 1) & (kr_r == 1) & (dl != dr) & dl.notna() & dr.notna()
    p25["ARM3_KR_UNILAT_16Y"] = kr_uni.astype(int)
    p25["ARM3_KR_STRAT_COX_16Y"] = (kr_uni | kr_both_diff).astype(int)
    p25["ARM3_KR_FIRST_SIDE"] = np.where(kr_uni, np.where(kr_r == 1, "R", "L"),
                                         np.where(kr_both_diff, np.where(dr < dl, "R", "L"), None))

    jsn_l = ((parse_code_arr(p25["V99ELXJSNM"]) == 4) | (parse_code_arr(p25["V99ELXJSNL"]) == 4)).astype(int)
    jsn_r = ((parse_code_arr(p25["V99ERXJSNM"]) == 4) | (parse_code_arr(p25["V99ERXJSNL"]) == 4)).astype(int)
    p25["OARSI_JSN_DISCORDANT"] = (jsn_l != jsn_r).astype(int)
    p25["OARSI_JSN_PROG_SIDE"] = np.where(jsn_l != jsn_r, np.where(jsn_r == 1, "R", "L"), None)
    p25.drop(columns=["V99ELXJSNM", "V99ERXJSNM", "V99ELXJSNL", "V99ERXJSNL"], inplace=True)
    p25 = p25.sort_values("ID").reset_index(drop=True)


    for base in [P7_DIR, CLEAN_DIR]:
        atomic_save(kdf, base / "24_phase7_knee_clinical_endpoints_1938.parquet", "parquet")
        atomic_save(kdf, base / "24_phase7_knee_clinical_endpoints_1938.csv", "csv")
        atomic_save(p25, base / "25_phase7_pair_clinical_endpoints_960.parquet", "parquet")
        atomic_save(p25, base / "25_phase7_pair_clinical_endpoints_960.csv", "csv")


    def fmt_mean_sd(s):
        s = pd.to_numeric(s, errors="coerce").dropna()
        return f"{s.mean():.1f} ± {s.std():.1f}"

    def fmt_med_iqr(s, dec=2):
        s = pd.to_numeric(s, errors="coerce").dropna()
        return f"{s.median():.{dec}f} ({s.quantile(0.25):.{dec}f}–{s.quantile(0.75):.{dec}f})"

    def fmt_n_pct(cnt, tot):
        return f"{int(cnt)} ({cnt/max(1,tot)*100:.1f}%)"

    groups = [
        ("Full Bilateral Cohort", p25["ID"]),
        ("Arm 4: Cross-Sec Pain (0 vs ≥3)", p25.loc[p25["ARM4_CROSS_PAIN_0_VS_GE3"] == 1, "ID"]),
        ("Arm 1: 48M Structural Prog", p25.loc[p25["ARM1_STRUCT_COX_48M"] == 1, "ID"]),
        ("Arm 2: 96M Pain Prog", p25.loc[p25["ARM2_PAIN_COX_96M"] == 1, "ID"]),
        ("Arm 3: 16Y Knee Replacement", p25.loc[p25["ARM3_KR_STRAT_COX_16Y"] == 1, "ID"]),
    ]

    t1_rows = []
    metrics_spec = [
        ("Subjects (Pairs), n", lambda sub_p, sub_k: f"{len(sub_p)} ({len(sub_k)} knees)"),
        ("Age, years (mean ± SD)", lambda sub_p, sub_k: fmt_mean_sd(sub_p["V00AGE"])),
        ("Female sex, n (%)", lambda sub_p, sub_k: fmt_n_pct(sub_p["IS_FEMALE"].sum(), len(sub_p))),
        ("BMI, kg/m² (mean ± SD)", lambda sub_p, sub_k: fmt_mean_sd(sub_p["P01BMI"])),
        ("Bilateral KL & JSN Equal, n (%)", lambda sub_p, sub_k: fmt_n_pct((sub_p["BILAT_KL_AND_JSN_EQUAL"] == 1).sum(), len(sub_p))),
        ("Baseline KL 0, n (%)", lambda sub_p, sub_k: fmt_n_pct((sub_p["V00XRKL_R"] == 0).sum(), len(sub_p))),
        ("Baseline KL 1, n (%)", lambda sub_p, sub_k: fmt_n_pct((sub_p["V00XRKL_R"] == 1).sum(), len(sub_p))),
        ("Baseline KL 2, n (%)", lambda sub_p, sub_k: fmt_n_pct((sub_p["V00XRKL_R"] == 2).sum(), len(sub_p))),
        ("Baseline KL 3, n (%)", lambda sub_p, sub_k: fmt_n_pct((sub_p["V00XRKL_R"] == 3).sum(), len(sub_p))),
        ("Baseline WOMAC Pain (0–20), med (IQR)", lambda sub_p, sub_k: fmt_med_iqr(sub_k["WOMKP"], 1)),
        ("Baseline MCMJSW (mm), mean ± SD", lambda sub_p, sub_k: fmt_mean_sd(sub_k["V00_MCMJSW"])),
        ("MedFem Cart ThCtAB (mm), med (IQR)", lambda sub_p, sub_k: fmt_med_iqr(sub_k["C__DESS__morph__MedFem__cart__ThCtAB_mm"], 2)),
        ("MedTib Cart ThCtAB (mm), med (IQR)", lambda sub_p, sub_k: fmt_med_iqr(sub_k["C__DESS__morph__MedTib__cart__ThCtAB_mm"], 2)),
        ("Patella Cart ThCtAB (mm), med (IQR)", lambda sub_p, sub_k: fmt_med_iqr(sub_k["C__DESS__morph__Patella__cart__ThCtAB_mm"], 2)),
        ("MedMen Extrusion (mm), med (IQR)", lambda sub_p, sub_k: fmt_med_iqr(sub_k["C__DESS__morph__MedMen__men__extrusion_mm"], 2)),
        ("MedTib 0-5mm BML Vol Z>2 (mL), med (IQR)", lambda sub_p, sub_k: fmt_med_iqr(sub_k["B__SAG__native__MedTib_0_5__bml__vol_z2_mL"], 2)),
        ("Unilateral Injury/Surgery Asym, n (%)", lambda sub_p, sub_k: fmt_n_pct((sub_p["HAS_UNILAT_LOCAL_CONF_ASYM"] == 1).sum(), len(sub_p))),
        ("Right-Knee Case/First Side, n (%)", lambda sub_p, sub_k: "—"),
    ]

    side_col_map = {
        "Arm 4: Cross-Sec Pain (0 vs ≥3)": "ARM4_PAIN_SIDE",
        "Arm 1: 48M Structural Prog": "ARM1_STRUCT_COX_SIDE",
        "Arm 2: 96M Pain Prog": "ARM2_PAIN_COX_96M_SIDE",
        "Arm 3: 16Y Knee Replacement": "ARM3_KR_FIRST_SIDE",
    }

    for label, fn in metrics_spec:
        row = {"Characteristic": label}
        for gname, gids in groups:
            sub_p = p25[p25["ID"].isin(gids)]
            sub_k = kdf[kdf["ID"].isin(gids)]
            if label == "Right-Knee Case/First Side, n (%)" and gname in side_col_map:
                sc = side_col_map[gname]
                row[gname] = fmt_n_pct((sub_p[sc] == "R").sum(), len(sub_p))
            else:
                row[gname] = fn(sub_p, sub_k)
        t1_rows.append(row)

    t1_df = pd.DataFrame(t1_rows)
    for base in [P7_DIR, CLEAN_DIR]:
        atomic_save(t1_df, base / "table1_phase7_baseline_cohort.csv", "csv")

    print(f"\n=== Data lock complete: Table 24 ({kdf.shape}) & Table 25 ({p25.shape}) synchronized to both locations ===")
    print("\n=== Table 1. Baseline characteristics of the full cohort and four primary study arms ===")
    display(t1_df)

