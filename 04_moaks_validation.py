"""Moaks Validation — source-derived research code (RC2).
Run a named stage on authorized local OAI data; see README.md.
Original statistical logic retained; this release candidate has not been run on OAI data.
"""
import os
import sys
from pathlib import Path

_STAGES = ['validate']
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Stages: " + ", ".join(_STAGES))
        raise SystemExit(0)
    _stage = sys.argv.pop(1)
    if _stage not in _STAGES:
        raise SystemExit("Unknown stage: " + _stage)
    os.environ['KOA_STAGE_04'] = _stage
elif __name__ == "__mp_main__":
    _stage = os.environ.get('KOA_STAGE_04', "")
else:
    _stage = ""
if _stage:
    OAI_ROOT = str(Path(os.environ["OAI_ROOT"]).expanduser().resolve())
    OAI_WORK = str(Path(os.environ.get("OAI_WORK", OAI_ROOT)).expanduser().resolve())

# validate: source P07B-B018
if _stage == 'validate':
    import os
    import re
    import time
    import warnings
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from scipy import stats
    import statsmodels.api as sm
    from statsmodels.duration.hazard_regression import PHReg
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import TwoSlopeNorm
    from IPython.display import display

    pd.set_option("display.max_columns", 22)
    pd.set_option("display.width", 220)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    t0 = time.perf_counter()
    ROOT = Path(f"{OAI_ROOT}")
    CLEAN_DIR = ROOT / "cleaned_master_tables"
    OUTC_DIR = ROOT / "Outcomes_ASCII"
    CLIN_DIR = ROOT / "AllClinical_ASCII"
    MOAKS_FILE = ROOT / "OAIMOAKS2026" / "oai_kmrisemiquant01.txt"
    P6_DIR = Path(f"{OAI_WORK}/oai_mri_radiomics_phase6")
    P7_DIR = Path(f"{OAI_WORK}/oai_mri_phase7_modeling")
    TAU_MAX = 16.0 * 365.25  

    def atomic_save(df: pd.DataFrame, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, dst)

    def holm_adjust(pvals):
        p = np.asarray(pvals, dtype=float)
        m = len(p)
        order = np.argsort(p)
        adj = np.empty(m, dtype=float)
        rmax = 0.0
        for rank, idx in enumerate(order):
            rmax = max(rmax, min(1.0, (m - rank) * p[idx]))
            adj[idx] = rmax
        return adj

    def parse_moaks_cm(val):
        if pd.isna(val):
            return np.nan, np.nan
        s = str(val).strip()
        if not s or s.lower() == "nan":
            return np.nan, np.nan
        if "." in s:
            a, b = s.split(".", 1)
            return float(int(a)), float(int(b[0])) if (b and b[0].isdigit()) else 0.0
        return float(int(float(s))), 0.0

    def fast_spearman(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        n = int(m.sum())
        if n < 10:
            return np.nan, n
        xm, ym = x[m], y[m]
        if np.std(xm) < 1e-12 or np.std(ym) < 1e-12:
            return np.nan, n
        return float(stats.spearmanr(xm, ym).statistic), n

    def make_cluster_boot_indices(ids, B=2000, seed=2026):
        rng = np.random.default_rng(seed)
        uniq_ids, inv = np.unique(ids, return_inverse=True)
        id_rows = [np.where(inv == k)[0] for k in range(len(uniq_ids))]
        n_u = len(uniq_ids)
        return [np.concatenate([id_rows[k] for k in rng.integers(0, n_u, size=n_u)]) for _ in range(B)]

    def cluster_boot_spearman(x, y, boot_rows):
        """Unified clustered inference: return the point estimate, valid sample size, cluster bootstrap 95% CI, and two-sided clustered P value."""
        r_obs, n_eff = fast_spearman(x, y)
        rb = np.array([fast_spearman(x[idx], y[idx])[0] for idx in boot_rows], dtype=float)
        rb = rb[np.isfinite(rb)]
        lo, hi = np.percentile(rb, [2.5, 97.5])
        p_cl = max(float(2.0 * min(np.mean(rb <= 0.0), np.mean(rb >= 0.0))), 1.0 / len(rb))
        return r_obs, n_eff, float(lo), float(hi), p_cl

    def cluster_boot_diff_spearman(x_sh, x_dp, y, boot_rows):
        """Ensure that the shallow and deep layers use exactly the same set of jointly valid samples."""
        valid = np.isfinite(x_sh) & np.isfinite(x_dp) & np.isfinite(y)
        xs, xd, ym = np.where(valid, x_sh, np.nan), np.where(valid, x_dp, np.nan), np.where(valid, y, np.nan)
        r_sh, n_sh = fast_spearman(xs, ym)
        r_dp, n_dp = fast_spearman(xd, ym)
        assert n_sh == n_dp, f"Shallow and deep valid sample sizes differ: {n_sh} vs {n_dp}"
        d_obs = r_sh - r_dp
        db = np.empty(len(boot_rows), dtype=float)
        r_sh_b = np.empty(len(boot_rows), dtype=float)
        r_dp_b = np.empty(len(boot_rows), dtype=float)
        for i, idx in enumerate(boot_rows):
            rs, _ = fast_spearman(xs[idx], ym[idx])
            rd, _ = fast_spearman(xd[idx], ym[idx])
            r_sh_b[i], r_dp_b[i], db[i] = rs, rd, rs - rd
        lo_s, hi_s = np.percentile(r_sh_b[np.isfinite(r_sh_b)], [2.5, 97.5])
        lo_d, hi_d = np.percentile(r_dp_b[np.isfinite(r_dp_b)], [2.5, 97.5])
        db_ok = db[np.isfinite(db)]
        d_lo, d_hi = np.percentile(db_ok, [2.5, 97.5])
        p_diff = max(float(2.0 * min(np.mean(db_ok <= 0.0), np.mean(db_ok >= 0.0))), 1.0 / len(db_ok))
        return n_sh, r_sh, float(lo_s), float(hi_s), r_dp, float(lo_d), float(hi_d), d_obs, float(d_lo), float(d_hi), p_diff, db_ok

    df24 = pd.read_parquet(P7_DIR / "24_phase7_knee_clinical_endpoints_1938.parquet")
    df21 = pd.read_parquet(P6_DIR / "21_oai_v00_tier1_2_radiomics_5808_combat8b.parquet")
    df24["ID"] = df24["ID"].astype(str).str.strip()
    df24["_KEY"] = df24["ID"] + "_" + df24["SIDE"].astype(str).str.strip().str.upper()
    df21 = df21.set_index("TAG").loc[df24["TAG"]].reset_index()
    cohort_ids = set(df24["ID"].unique())

    def parse_rntcnt_days(label: str) -> float:
        if pd.isna(label): return np.nan
        s = str(label).strip()
        m_yr = re.search(r"(?i)year\s*(\d+(?:\.\d+)?)", s)
        if m_yr: return float(m_yr.group(1)) * 365.25
        m_mo = re.search(r"(?i)(\d+(?:\.\d+)?)\s*[- ]*month", s)
        if m_mo: return float(m_mo.group(1)) * 30.4375
        return 0.0 if re.search(r"(?i)baseline|enrol|no\s*follow", s) else np.nan

    o99 = pd.read_csv(OUTC_DIR / "OUTCOMES99.txt", sep="|", usecols=["id", "V99RNTCNT"], dtype=str, low_memory=False)
    o99["ID"] = o99["id"].str.strip().str.strip('"')
    o99_coh = o99[o99["ID"].isin(cohort_ids)].drop_duplicates("ID").set_index("ID")

    ac00 = pd.read_csv(ROOT / "AllClinical00.txt", sep="|", usecols=["ID", "V00EVDATE", "P01SVDATE"], dtype=str, low_memory=False)
    ac00.columns = [c.strip().strip('"') for c in ac00.columns]
    ac00["ID"] = ac00["ID"].str.strip().str.strip('"')
    ac00 = ac00[ac00["ID"].isin(cohort_ids)].drop_duplicates("ID").set_index("ID")
    v00_dt = pd.to_datetime(ac00["V00EVDATE"], errors="coerce").fillna(pd.to_datetime(ac00["P01SVDATE"], errors="coerce"))

    df06 = pd.read_parquet(CLEAN_DIR / "06_oai_outcomes_clean.parquet")
    df06["ID"] = df06["ID"].astype(str).str.strip()
    s06 = df06[df06["ID"].isin(cohort_ids)].drop_duplicates("ID").set_index("ID")

    df07 = pd.read_parquet(CLEAN_DIR / "07_oai_longitudinal_clinical_long.parquet")
    df07["ID"] = df07["ID"].astype(str).str.strip()
    s07_c = df07[df07["ID"].isin(cohort_ids)].copy()
    max_d07 = s07_c[s07_c["DAYS_FROM_V00"].notna()].groupby("ID")["DAYS_FROM_V00"].max()

    def read_fv_days(fname, dcol):
        p = CLIN_DIR / fname
        if not p.exists(): return pd.Series(dtype=float)
        t = pd.read_csv(p, sep="|", usecols=["ID", dcol], dtype=str, low_memory=False)
        t.columns = [c.strip().strip('"') for c in t.columns]
        t["ID"] = t["ID"].str.strip().str.strip('"')
        t = t[t["ID"].isin(cohort_ids)].drop_duplicates("ID").set_index("ID")
        return (pd.to_datetime(t[dcol], errors="coerce") - v00_dt.reindex(t.index)).dt.days

    subj_ids = sorted(cohort_ids)
    fu_df = pd.DataFrame(index=subj_ids)
    fu_df["D07"] = max_d07.reindex(subj_ids)
    fu_df["D13"] = read_fv_days("ALLCLINICAL13.txt", "V13FVDATE").reindex(subj_ids)
    fu_df["D14"] = read_fv_days("ALLCLINICAL14.txt", "V14FVDATE").reindex(subj_ids)
    fu_df["DRNT"] = o99_coh["V99RNTCNT"].map(parse_rntcnt_days).reindex(subj_ids)
    fu_df["KR_R"] = pd.to_numeric(s06["KR_DAYS_CONF_R"], errors="coerce").reindex(subj_ids)
    fu_df["KR_L"] = pd.to_numeric(s06["KR_DAYS_CONF_L"], errors="coerce").reindex(subj_ids)
    fu_df["DEATH_D"] = (pd.to_datetime(s06["DEATH_DATE"], errors="coerce") - v00_dt.reindex(s06.index)).dt.days.reindex(subj_ids)
    fu_df["DEATH_ANY"] = ((s06["DEATH_CONFIRMED"] == 1) | (s06["DEATH_REPORTED_UNCONF"] == 1)).astype(int).reindex(subj_ids).fillna(0).astype(int)
    max_contact = fu_df[["D07", "D13", "D14", "DRNT", "KR_R", "KR_L"]].max(axis=1).fillna(365.25)
    fu_df["CENSOR_RAW"] = np.maximum(np.where((fu_df["DEATH_ANY"] == 1) & fu_df["DEATH_D"].notna(), fu_df["DEATH_D"], max_contact), 30.0)

    kr_ev_raw = pd.to_numeric(df24["A3_KR_CONFIRMED"], errors="coerce").to_numpy(float)
    assert np.all(np.isin(kr_ev_raw, [0.0, 1.0])), "A3_KR_CONFIRMED contains values other than 0/1 or missing values!"
    kr_days_raw = pd.to_numeric(df24["A3_KR_DAYS"], errors="coerce").to_numpy(float)
    censor_k = df24["ID"].map(fu_df["CENSOR_RAW"]).to_numpy(float)
    dead_k = df24["ID"].map(fu_df["DEATH_ANY"]).to_numpy(int)
    t_raw = np.where((kr_ev_raw == 1) & np.isfinite(kr_days_raw), kr_days_raw, censor_k)
    st_raw = np.where(kr_ev_raw == 1, 1, np.where(dead_k == 1, 2, 0))
    df24["TIME_16Y"] = np.minimum(np.maximum(t_raw, 1.0), TAU_MAX)
    df24["STATUS_16Y"] = np.where(t_raw > TAU_MAX, 0, st_raw)
    df24["KR_16Y_BIN"] = (df24["STATUS_16Y"] == 1).astype(int)


    df_m = pd.read_csv(MOAKS_FILE, sep="\t", skiprows=[1], dtype=str, low_memory=False)
    df_m["_ID"] = df_m["src_subject_id"].astype(str).str.strip()
    df_m["_VISIT"] = df_m["visit"].astype(str).str.strip().str.upper()
    df_m["_PRJ"] = df_m["readprj"].astype(str).str.strip()
    df_m["_SIDE"] = df_m["side"].astype(str).str.strip().map({"1": "R", "2": "L"})
    df_m["_KEY"] = df_m["_ID"] + "_" + df_m["_SIDE"].astype(str)
    moaks_cols = [c for c in df_m.columns if c.lower().startswith("m_")]

    v00_m = df_m[(df_m["_VISIT"] == "V00") & (df_m["_KEY"].isin(set(df24["_KEY"])))].copy()
    v00_m = v00_m[v00_m[moaks_cols].notna().any(axis=1)].copy()
    v00_m["HAS_EFF_SYN"] = (v00_m["m_eff_wk"].notna() & v00_m["m_syic"].notna()).astype(int)
    v00_m["N_MOAKS_NN"] = v00_m[moaks_cols].notna().sum(axis=1)
    m_dedup = v00_m.sort_values(["HAS_EFF_SYN", "N_MOAKS_NN", "_PRJ"], ascending=[False, False, True]).drop_duplicates("_KEY").copy()

    COMPS = ["MedFem", "LatFem", "Trochlea", "MedTib", "LatTib", "Patella"]
    BML_MAP = {
        "MedFem":   ["m_bmls_cmf", "m_bmls_pmf"],
        "LatFem":   ["m_bmls_clf", "m_bmls_plf"],
        "Trochlea": ["m_bmls_mtr", "m_bmls_ltr"],
        "MedTib":   ["m_bmls_amt", "m_bmls_tmc", "m_bmls_pmt"],
        "LatTib":   ["m_bmls_alt", "m_bmls_clt", "m_bmls_lpt"],
        "Patella":  ["m_bmls_mp",  "m_bmls_lp"],
    }
    CM_MAP = {
        "MedFem":   ["m_cm_cmf", "m_cm_pmf"],
        "LatFem":   ["m_cm_clf", "m_cm_plf"],
        "Trochlea": ["m_cm_amf", "m_cm_alf"],
        "MedTib":   ["m_cm_amt", "m_cm_cmt", "m_cm_pmt"],
        "LatTib":   ["m_cm_alt", "m_cm_clt", "m_cm_plt"],
        "Patella":  ["m_cm_mp",  "m_cm_lp"],
    }

    print("=== [CHECK 1 / P0-3] MOAKS subregion completeness, valid ranges, and composite cartilage code audit in 440 knees ===")
    bml_all_cols = sum(BML_MAP.values(), []) + ["m_bmls_sst"]
    cm_all_cols = sum(CM_MAP.values(), [])
    bml_na_dict, bad_bml_vals = {}, []
    for c in bml_all_cols + ["b_mmm_extrusion", "b_lml_extrusion", "m_eff_wk", "m_syic"]:
        num_s = pd.to_numeric(m_dedup[c], errors="coerce")
        m_dedup[c] = num_s
        if c in bml_all_cols:
            bml_na_dict[c] = int(num_s.isna().sum())
        uniq_v = sorted(set(num_s.dropna().unique()))
        if not set(uniq_v).issubset({0.0, 1.0, 2.0, 3.0}):
            bad_bml_vals.append((c, uniq_v))

    cm_na_dict, bad_cm_vals = {}, []
    for c in cm_all_cols:
        cm_na_dict[c] = int(m_dedup[c].isna().sum())
        parsed = m_dedup[c].map(parse_moaks_cm)
        m_dedup[f"{c}_AREA"] = [x[0] for x in parsed]
        m_dedup[f"{c}_FT"]   = [x[1] for x in parsed]
        a_set = set(pd.Series(m_dedup[f"{c}_AREA"]).dropna().unique())
        f_set = set(pd.Series(m_dedup[f"{c}_FT"]).dropna().unique())
        if not (a_set.issubset({0.0, 1.0, 2.0, 3.0}) and f_set.issubset({0.0, 1.0, 2.0, 3.0})):
            bad_cm_vals.append((c, a_set, f_set))

    print(f"  Total missing values across 15 BML subregions = {sum(bml_na_dict.values())} (Columns with missing values: { {k:v for k,v in bml_na_dict.items() if v>0} })")
    print(f"  Total missing values across 14 cartilage subregions = {sum(cm_na_dict.values())} (Columns with missing values: { {k:v for k,v in cm_na_dict.items() if v>0} })")
    print(f"  Columns with invalid BML/meniscal/inflammation values = {bad_bml_vals} | Columns with invalid composite cartilage codes = {bad_cm_vals}")


    for comp in COMPS:
        m_dedup[f"MOAKS_BML_SUM_{comp}"] = m_dedup[BML_MAP[comp]].sum(axis=1, skipna=False)
        m_dedup[f"MOAKS_CM_AREA_SUM_{comp}"] = m_dedup[[f"{c}_AREA" for c in CM_MAP[comp]]].sum(axis=1, skipna=False)
        m_dedup[f"MOAKS_CM_FT_SUM_{comp}"]   = m_dedup[[f"{c}_FT" for c in CM_MAP[comp]]].sum(axis=1, skipna=False)
        m_dedup[f"MOAKS_CM_FT_MAX_{comp}"]   = m_dedup[[f"{c}_FT" for c in CM_MAP[comp]]].max(axis=1, skipna=False)

    base_df = pd.concat([df24.reset_index(drop=True), df21.drop(columns=[c for c in df21.columns if c in df24.columns]).reset_index(drop=True)], axis=1)
    mdf = base_df.merge(m_dedup, on="_KEY", how="inner", suffixes=("", "_MOAKS")).reset_index(drop=True)


    PROBES_EXACT = [
        ("SAG BML Vol (z>2, mL)",  "bml__vol_z2_mL"),
        ("SAG BML Frac (z>2, %)",  "bml__frac_z2"),
        ("SAG Intensity P95 (Z)",  "bml__p95_z"),
    ]
    COR_EXACT_05   = "A__COR__original__Trochlea_0_5__firstorder__90Percentile"
    COR_EXACT_510  = "A__COR__original__Trochlea_5_10__firstorder__90Percentile"
    MED_EXT_COL    = "C__DESS__morph__MedMen__men__extrusion_mm"
    MED_THC_P10    = "C__DESS__morph__MedTib__cart__ThC_P10_mm"

    for _, suf in PROBES_EXACT:
        for comp in COMPS:
            for dp in ("0_5", "5_10"):
                col = f"B__SAG__native__{comp}_{dp}__{suf}"
                assert col in mdf.columns, f"Missing exact feature column: {col}"
    assert COR_EXACT_05 in mdf.columns and COR_EXACT_510 in mdf.columns, "Missing exact COR Trochlea 90Percentile column!"
    mdf["COR_TR_GRAD_EXACT"] = mdf[COR_EXACT_05].to_numpy(float) - mdf[COR_EXACT_510].to_numpy(float)
    print(f"  Exact column name check passed | COR gradient: {COR_EXACT_05} minus 5_10")

    boot_440 = make_cluster_boot_indices(mdf["ID"].to_numpy(), B=2000, seed=2026)


    mat_6x6 = np.zeros((6, 6))
    for i, c_our in enumerate(COMPS):
        x = mdf[f"B__SAG__native__{c_our}_0_5__bml__vol_z2_mL"].to_numpy(float)
        for j, c_mks in enumerate(COMPS):
            mat_6x6[i, j], _ = fast_spearman(x, mdf[f"MOAKS_BML_SUM_{c_mks}"].to_numpy(float))
    diag_mean = float(np.mean(np.diag(mat_6x6)))
    offdiag_mean = float(np.mean(mat_6x6[~np.eye(6, dtype=bool)]))

    b_rows_raw, mean_rows = [], []
    primary_plot_data = []
    for plbl, suf in PROBES_EXACT:
        r05_l, r510_l, db_l = [], [], []
        for comp in COMPS:
            x05  = mdf[f"B__SAG__native__{comp}_0_5__{suf}"].to_numpy(float)
            x510 = mdf[f"B__SAG__native__{comp}_5_10__{suf}"].to_numpy(float)
            ym   = mdf[f"MOAKS_BML_SUM_{comp}"].to_numpy(float)
            n_eff, r05, lo05, hi05, r510, lo510, hi510, d_obs, d_lo, d_hi, p_d, d_boot = cluster_boot_diff_spearman(x05, x510, ym, boot_440)
            r05_l.append(r05); r510_l.append(r510); db_l.append(d_boot)
            b_rows_raw.append({
                "PROBE": plbl, "COMPARTMENT": comp, "N_EFF": n_eff,
                "R_0_5mm (95% Cluster CI)":  f"{r05:.3f} ({lo05:.3f} to {hi05:.3f})",
                "R_5_10mm (95% Cluster CI)": f"{r510:.3f} ({lo510:.3f} to {hi510:.3f})",
                "ΔR_Depth (95% Cluster CI)": f"{d_obs:+.3f} ({d_lo:+.3f} to {d_hi:+.3f})",
                "RAW_P_CL": p_d, "_raw_tuple": (comp, r05, lo05, hi05, r510, lo510, hi510, d_obs, d_lo, d_hi, p_d),
            })
        md_boot = np.mean(np.vstack(db_l), axis=0)
        md_obs = float(np.mean(r05_l) - np.mean(r510_l))
        md_lo, md_hi = np.percentile(md_boot, [2.5, 97.5])
        md_p = max(float(2.0 * min(np.mean(md_boot <= 0.0), np.mean(md_boot >= 0.0))), 1.0 / len(md_boot))
        mean_rows.append({
            "PROBE": plbl, "COMPARTMENT": "6-Comp Mean", "N_EFF": int(np.min([r["N_EFF"] for r in b_rows_raw[-6:]])),
            "R_0_5mm (95% Cluster CI)": f"{np.mean(r05_l):.3f}", "R_5_10mm (95% Cluster CI)": f"{np.mean(r510_l):.3f}",
            "ΔR_Depth (95% Cluster CI)": f"{md_obs:+.3f} ({md_lo:+.3f} to {md_hi:+.3f})",
            "P_CL_BOOT": f"{md_p:.4f}", "HOLM_P_6": "—", "HOLM_P_18": "—",
        })


    all_p18 = holm_adjust([r["RAW_P_CL"] for r in b_rows_raw])
    for idx_g in range(3):
        sub_p6 = holm_adjust([b_rows_raw[idx_g * 6 + k]["RAW_P_CL"] for k in range(6)])
        for k in range(6):
            b_rows_raw[idx_g * 6 + k]["HOLM_P_6"] = round(float(sub_p6[k]), 4)
            b_rows_raw[idx_g * 6 + k]["HOLM_P_18"] = round(float(all_p18[idx_g * 6 + k]), 4)
            b_rows_raw[idx_g * 6 + k]["P_CL_BOOT"] = f"{b_rows_raw[idx_g * 6 + k]['RAW_P_CL']:.4f}"
            if idx_g == 0:
                t = b_rows_raw[k]["_raw_tuple"]
                primary_plot_data.append(t + (float(sub_p6[k]), float(all_p18[k])))

    final_b_rows = []
    for idx_g in range(3):
        for k in range(6):
            r = {kk: vv for kk, vv in b_rows_raw[idx_g * 6 + k].items() if kk not in {"RAW_P_CL", "_raw_tuple"}}
            final_b_rows.append(r)
        final_b_rows.append(mean_rows[idx_g])
    df_b_locked = pd.DataFrame(final_b_rows)
    print("\n=== [CHECK 2 / P1-1] Block B shallow vs deep cluster bootstrap (B=2,000) + Holm-Bonferroni correction ===")
    display(df_b_locked)

    sdf = mdf[mdf["m_eff_wk"].notna() & mdf["m_syic"].notna()].copy().reset_index(drop=True)
    womkp_col = next((c for c in sdf.columns if c.upper() in {"WOMKP", "V00_WOMKP"}), next(c for c in sdf.columns if "WOMKP" in c.upper()))
    womkp_num = pd.to_numeric(sdf[womkp_col], errors="coerce")
    print(f"\n=== [CHECK 3 / P0-1 & P0-2] Outcome completeness check in the 298-knee synovitis subcohort ===")
    print(f"  WOMKP ({womkp_col}) Missing values = {int(womkp_num.isna().sum())} | STATUS_16Y distribution (0 censored/1 KR/2 death) = {sdf['STATUS_16Y'].value_counts().sort_index().to_dict()}")
    sdf["Y_PAIN3"] = np.where(womkp_num.notna(), (womkp_num >= 3).astype(float), np.nan)

    bml05_cols = [f"B__SAG__native__{c}_0_5__bml__vol_z2_mL" for c in COMPS]
    sdf["WK_BML_0_5_VOL"] = sdf[bml05_cols].sum(axis=1)
    sdf["PF_BML_0_5_VOL"] = sdf["B__SAG__native__Patella_0_5__bml__vol_z2_mL"] + sdf["B__SAG__native__Trochlea_0_5__bml__vol_z2_mL"]
    sdf["MT_BML_0_5_VOL"] = sdf["B__SAG__native__MedTib_0_5__bml__vol_z2_mL"]
    sdf["MT_THC_P10"]     = sdf[MED_THC_P10]
    sdf["MM_EXTRUSION"]   = sdf[MED_EXT_COL]

    def fit_cluster_logit(df_in, y_col, x_col, covs):
        sub = df_in[[y_col, x_col, "ID"] + covs].dropna().copy()
        X = pd.DataFrame(index=sub.index)
        X["TARGET"] = (sub[x_col] - sub[x_col].mean()) / (sub[x_col].std(ddof=1) + 1e-12)
        for c in covs:
            X[c] = (sub[c] - sub[c].mean()) / (sub[c].std(ddof=1) + 1e-12) if sub[c].nunique() > 2 else sub[c].astype(float)
        X = sm.add_constant(X)
        res = sm.GLM(sub[y_col].to_numpy(float), X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": sub["ID"].to_numpy()}
        )
        b, se, p = float(res.params["TARGET"]), float(res.bse["TARGET"]), float(res.pvalues["TARGET"])
        return len(sub), int(sub[y_col].sum()), np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), p

    def fit_cluster_cs_cox(df_in, x_col, covs):
        """Strict 16.0-year cause-specific Cox PH with Lin-Wei participant-clustered robust sandwich variance."""
        sub = df_in[["TIME_16Y", "STATUS_16Y", x_col, "ID"] + covs].dropna().copy()
        ev1 = (sub["STATUS_16Y"] == 1).astype(int).to_numpy()
        X_cols = [x_col] + covs
        X_mat = np.column_stack([
            ((sub[c] - sub[c].mean()) / (sub[c].std(ddof=1) + 1e-12)).to_numpy(float) if sub[c].nunique() > 2 else sub[c].to_numpy(float)
            for c in X_cols
        ])
        res = PHReg(sub["TIME_16Y"].to_numpy(float), X_mat, status=ev1, ties="breslow").fit()
        sr = res.score_residuals
        _, inv = np.unique(sub["ID"].to_numpy(), return_inverse=True)
        U_c = np.zeros((int(inv.max()) + 1, X_mat.shape[1]))
        np.add.at(U_c, inv, sr)
        bread = res.cov_params()
        cov_lw = bread @ (U_c.T @ U_c) @ bread
        b = float(res.params[0])
        se = float(np.sqrt(max(cov_lw[0, 0], 1e-16)))
        p = float(2.0 * stats.norm.sf(abs(b / se)))
        return len(sub), int(ev1.sum()), np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), p

    cov_base = ["V00AGE", "IS_FEMALE", "P01BMI", "KL"]
    cov_syn  = cov_base + ["m_eff_wk", "m_syic"]
    syn_rows = []


    for xcol, flbl in [
        ("WK_BML_0_5_VOL",    "Block B: Whole-Knee 0–5 mm BML Vol"),
        ("PF_BML_0_5_VOL",    "Block B: Patellofemoral 0–5 mm BML Vol"),
        ("MT_BML_0_5_VOL",    "Block B: MedTib 0–5 mm BML Vol"),
        ("COR_TR_GRAD_EXACT", "Block A/Grad: COR Trochlea 90P (0–5 vs 5–10)"),
    ]:
        n1, ev1, o1, lo1, hi1, p1 = fit_cluster_logit(sdf, "Y_PAIN3", xcol, cov_base)
        n2, ev2, o2, lo2, hi2, p2 = fit_cluster_logit(sdf, "Y_PAIN3", xcol, cov_syn)
        syn_rows.append({
            "OUTCOME (MODEL)": "Baseline Pain WOMKP≥3 (Cluster Logistic OR)", "N (Events)": f"{n2} ({ev2})", "BIOMARKER": flbl,
            "Adj Clin+KL Est (95% CI)": f"{o1:.2f} ({lo1:.2f}–{hi1:.2f})", "P_Base": round(p1, 4),
            "Adj +Eff+Syn Est (95% CI)": f"{o2:.2f} ({lo2:.2f}–{hi2:.2f})", "P_Adj_Syn": round(p2, 4),
        })


    for xcol, flbl in [
        ("MT_THC_P10",     "Block C: MedTib Cartilage ThC_P10"),
        ("MM_EXTRUSION",   "Block C: Medial Meniscal Extrusion"),
        ("WK_BML_0_5_VOL", "Block B: Whole-Knee 0–5 mm BML Vol"),
        ("MT_BML_0_5_VOL", "Block B: MedTib 0–5 mm BML Vol"),
    ]:
        n1, ev1, h1, lo1, hi1, p1 = fit_cluster_cs_cox(sdf, xcol, cov_base)
        n2, ev2, h2, lo2, hi2, p2 = fit_cluster_cs_cox(sdf, xcol, cov_syn)
        syn_rows.append({
            "OUTCOME (MODEL)": "16.0-Year KR (Cause-Specific Cox HR, Lin-Wei)", "N (Events)": f"{n2} ({ev2})", "BIOMARKER": flbl,
            "Adj Clin+KL Est (95% CI)": f"{h1:.2f} ({lo1:.2f}–{hi1:.2f})", "P_Base": round(p1, 4),
            "Adj +Eff+Syn Est (95% CI)": f"{h2:.2f} ({lo2:.2f}–{hi2:.2f})", "P_Adj_Syn": round(p2, 4),
        })

    df_syn_locked = pd.DataFrame(syn_rows)
    display(df_syn_locked)

    prj_sens_rows = []
    for prj in ["65", "22", "30"]:
        sub_p = mdf[mdf["_PRJ"] == prj]
        diag_p, off_p, d_p_list = [], [], []
        for i, c1 in enumerate(COMPS):
            x05 = sub_p[f"B__SAG__native__{c1}_0_5__bml__vol_z2_mL"].to_numpy(float)
            x510 = sub_p[f"B__SAG__native__{c1}_5_10__bml__vol_z2_mL"].to_numpy(float)
            for j, c2 in enumerate(COMPS):
                y = sub_p[f"MOAKS_BML_SUM_{c2}"].to_numpy(float)
                r, _ = fast_spearman(x05, y)
                if i == j:
                    diag_p.append(r)
                    r_dp, _ = fast_spearman(x510, y)
                    d_p_list.append(r - r_dp)
                else:
                    off_p.append(r)
        prj_sens_rows.append({
            "READPRJ": f"Project {prj}", "N_KNEES": len(sub_p), "N_SUBJ": sub_p["ID"].nunique(),
            "ON_TARGET_MEAN_ρ (0-5)": round(float(np.nanmean(diag_p)), 3),
            "OFF_TARGET_MEAN_ρ (0-5)": round(float(np.nanmean(off_p)), 3),
            "DEEP_MEAN_ρ (5-10)": round(float(np.nanmean(diag_p) - np.nanmean(d_p_list)), 3),
            "MEAN_Δρ (0-5 minus 5-10)": f"{float(np.nanmean(d_p_list)):+.3f}",
        })
    df_prj_sens = pd.DataFrame(prj_sens_rows)


    moaks_keys = set(mdf["_KEY"])
    eff_keys = set(sdf["_KEY"])
    wom_full = pd.to_numeric(df24[womkp_col], errors="coerce")
    sel_rows = []
    for grp_lbl, mask in [
        ("MOAKS Available (N=440)",         df24["_KEY"].isin(moaks_keys)),
        ("MOAKS Unavailable (N=1,498)",    ~df24["_KEY"].isin(moaks_keys)),
        ("Effusion/Synovitis Sub (N=298)",  df24["_KEY"].isin(eff_keys)),
        ("Full Locked Cohort (N=1,938)",    pd.Series(True, index=df24.index)),
    ]:
        g = df24[mask]
        wg = wom_full[mask]
        sel_rows.append({
            "SUBGROUP": grp_lbl, "KNEES (SUBJ)": f"{len(g)} ({g['ID'].nunique()})",
            "AGE (MEAN±SD)": f"{g['V00AGE'].mean():.1f} ± {g['V00AGE'].std():.1f}",
            "FEMALE (%)": f"{g['IS_FEMALE'].mean()*100:.1f}%",
            "BMI (MEAN±SD)": f"{g['P01BMI'].mean():.1f} ± {g['P01BMI'].std():.1f}",
            "KL 2–3 (%)": f"{(g['KL'] >= 2).mean()*100:.1f}%",
            "WOMKP MED (IQR)": f"{wg.median():.0f} ({wg.quantile(0.25):.0f}–{wg.quantile(0.75):.0f})",
            "16.0Y KR (%)": f"{g['KR_16Y_BIN'].sum()} ({g['KR_16Y_BIN'].mean()*100:.1f}%)",
        })
    df_sel_bias = pd.DataFrame(sel_rows)

    print("\n=== [CHECK 4A / P1-2] Sensitivity analysis stratified by major MOAKS reading projects (Projects 65 / 22 / 30) ===")
    display(df_prj_sens)
    print("\n=== [CHECK 4B / P1-2] Baseline and outcome composition of knees with vs without MOAKS coverage (transparent reporting of enrichment) ===")
    display(df_sel_bias)

    for base in [P7_DIR, CLEAN_DIR]:
        atomic_save(df_b_locked,   base / "table_supp_moaks_1a_blockb_depth_validity.csv")
        atomic_save(df_syn_locked, base / "table_supp_moaks_2_effusion_synovitis_sens.csv")
        atomic_save(df_prj_sens,   base / "table_supp_moaks_3_readprj_heterogeneity.csv")
        atomic_save(df_sel_bias,   base / "table_supp_moaks_4_cohort_selection_audit.csv")


    fig = plt.figure(figsize=(15.8, 12.2), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 2, hspace=0.36, wspace=0.28, left=0.07, right=0.97, top=0.87, bottom=0.06)


    axA = fig.add_subplot(gs[0, 0])
    norm_div = TwoSlopeNorm(vmin=-0.18, vcenter=0.0, vmax=0.72)
    im = axA.imshow(mat_6x6, cmap="RdBu_r", norm=norm_div)
    axA.set_xticks(range(6)); axA.set_yticks(range(6))
    axA.set_xticklabels(COMPS, rotation=28, ha="right", fontsize=9.5, fontweight="bold")
    axA.set_yticklabels([f"{c}\n(0–5 mm)" for c in COMPS], fontsize=9.5, fontweight="bold")
    axA.set_xlabel("Expert-Assessed MOAKS BML Score (by Compartment)", fontsize=10, fontweight="bold")
    axA.set_ylabel("Quantitative Block B SAG BML Vol", fontsize=10, fontweight="bold")
    axA.set_title(f"A. 6×6 Anatomical Specificity Matrix (N=440 Knees)\nOn-Target Mean ρ = {diag_mean:.3f} vs Off-Target Mean ρ = {offdiag_mean:.3f}",
                  fontsize=10.5, fontweight="bold", pad=10)
    for i in range(6):
        for j in range(6):
            val = mat_6x6[i, j]
            axA.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9.5,
                     fontweight="bold" if i == j else "normal",
                     color="white" if val > 0.45 else "#111827")
            if i == j:
                axA.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#111827", lw=2.0))
    cbar = fig.colorbar(im, ax=axA, fraction=0.046, pad=0.03)
    cbar.set_label("Spearman ρ (Zero-Centered)", fontsize=9.5)


    axB = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(len(primary_plot_data))
    r05_a  = [x[1] for x in primary_plot_data]
    e05_l  = [x[1] - x[2] for x in primary_plot_data]
    e05_h  = [x[3] - x[1] for x in primary_plot_data]
    r510_a = [x[4] for x in primary_plot_data]
    e510_l = [x[4] - x[5] for x in primary_plot_data]
    e510_h = [x[6] - x[4] for x in primary_plot_data]
    h = 0.34
    axB.axvline(0.0, color="#6B7280", lw=1.0, ls="--", zorder=1)
    axB.barh(y_pos - h/2, r05_a, height=h, color="#C83E37", alpha=0.90, label="Shallow 0–5 mm Shell",
             xerr=[e05_l, e05_h], capsize=3, error_kw={"lw": 1.1, "ecolor": "#450A0A"}, zorder=2)
    axB.barh(y_pos + h/2, r510_a, height=h, color="#3B82F6", alpha=0.82, label="Deep 5–10 mm Shell",
             xerr=[e510_l, e510_h], capsize=3, error_kw={"lw": 1.1, "ecolor": "#1E3A8A"}, zorder=2)
    for i, tup in enumerate(primary_plot_data):
        ph18 = tup[12]
        star = "***" if ph18 <= 0.01 else ("**" if ph18 < 0.05 else "ns")
        xmax = max(tup[3], tup[6]) + 0.018
        axB.text(xmax, i, f"Δ={tup[7]:+.2f} ({star})", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#111827")
    axB.set_yticks(y_pos); axB.set_yticklabels([x[0] for x in primary_plot_data], fontsize=9.5, fontweight="bold")
    axB.set_ylim(5.65, -1.25)
    axB.set_xlim(-0.08, 0.96)
    axB.set_xlabel("Spearman ρ with Same-Compartment MOAKS BML (95% Cluster-Boot CI)", fontsize=9.5, fontweight="bold", labelpad=5)
    axB.set_title("B. Depth Construct Validity: 0–5 mm vs 5–10 mm\n(Cluster Boot B=2,000; Holm-18 *** P≤0.01, ** P<0.05)", fontsize=10.5, fontweight="bold", pad=10)
    axB.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=9.2, columnspacing=1.4)
    axB.grid(axis="x", linestyle="--", alpha=0.35)
    axB.spines[["top", "right"]].set_visible(False)


    axC = fig.add_subplot(gs[1, 0])
    grades_ext = sorted(mdf["b_mmm_extrusion"].dropna().unique())
    data_ext = [mdf.loc[mdf["b_mmm_extrusion"] == g, MED_EXT_COL].dropna().to_numpy() for g in grades_ext]
    bp = axC.boxplot(data_ext, positions=range(len(grades_ext)), widths=0.50, patch_artist=True,
                     medianprops={"color": "#111827", "lw": 2.0}, showfliers=False)
    for patch, col in zip(bp["boxes"], ["#DBEAFE", "#93C5FD", "#3B82F6", "#1D4ED8"][:len(grades_ext)]):
        patch.set_facecolor(col); patch.set_alpha(0.85)
    for idx_g, arr in enumerate(data_ext):
        jit = np.random.default_rng(idx_g).normal(0, 0.06, size=len(arr))
        axC.scatter(np.full(len(arr), idx_g) + jit, arr, s=11, alpha=0.35, color="#1E293B", zorder=3)
    r_ext_v, n_ext, lo_e, hi_e, p_ext_cl = cluster_boot_spearman(mdf[MED_EXT_COL].to_numpy(float), mdf["b_mmm_extrusion"].to_numpy(float), boot_440)
    axC.set_xticks(range(len(grades_ext)))
    axC.set_xticklabels([f"Grade {int(g)}\n(n={len(d)})" for g, d in zip(grades_ext, data_ext)], fontsize=9.5, fontweight="bold")
    axC.set_ylabel("Quantitative Block C Medial Meniscal Extrusion (mm)", fontsize=9.5, fontweight="bold")
    axC.set_xlabel("Expert-Assessed MOAKS Medial Meniscal Extrusion Grade", fontsize=9.5, fontweight="bold")
    axC.set_title(f"C. Block C Meniscal Extrusion vs MOAKS Grade (N={n_ext})\nSpearman ρ = {r_ext_v:+.3f} (95% Cluster CI {lo_e:+.3f} to {hi_e:+.3f})",
                  fontsize=10.5, fontweight="bold", pad=10)
    axC.grid(axis="y", linestyle="--", alpha=0.35)
    axC.spines[["top", "right"]].set_visible(False)


    axD = fig.add_subplot(gs[1, 1])
    grades_ft = sorted(mdf["MOAKS_CM_FT_MAX_MedTib"].dropna().unique())
    data_ft = [mdf.loc[mdf["MOAKS_CM_FT_MAX_MedTib"] == g, MED_THC_P10].dropna().to_numpy() for g in grades_ft]
    bp2 = axD.boxplot(data_ft, positions=range(len(grades_ft)), widths=0.50, patch_artist=True,
                      medianprops={"color": "#111827", "lw": 2.0}, showfliers=False)
    for patch, col in zip(bp2["boxes"], ["#DCFCE7", "#86EFAC", "#FDBA74", "#EF4444"][:len(grades_ft)]):
        patch.set_facecolor(col); patch.set_alpha(0.85)
    for idx_g, arr in enumerate(data_ft):
        jit = np.random.default_rng(idx_g + 10).normal(0, 0.06, size=len(arr))
        axD.scatter(np.full(len(arr), idx_g) + jit, arr, s=11, alpha=0.35, color="#1E293B", zorder=3)
    r_ft_v, n_ft, lo_ft, hi_ft, p_ft_cl = cluster_boot_spearman(mdf[MED_THC_P10].to_numpy(float), mdf["MOAKS_CM_FT_MAX_MedTib"].to_numpy(float), boot_440)
    axD.set_xticks(range(len(grades_ft)))
    axD.set_xticklabels([f"FT Grade {int(g)}\n(n={len(d)})" for g, d in zip(grades_ft, data_ft)], fontsize=9.5, fontweight="bold")
    axD.set_ylabel("Quantitative Block C MedTib Cartilage ThC_P10 (mm)", fontsize=9.5, fontweight="bold")
    axD.set_xlabel("Expert-Assessed MOAKS MedTib Max Full-Thickness Cartilage Grade", fontsize=9.5, fontweight="bold")
    axD.set_title(f"D. Block C Focal Cartilage Thinning vs MOAKS FT Grade (N={n_ft})\nSpearman ρ = {r_ft_v:+.3f} (95% Cluster CI {lo_ft:+.3f} to {hi_ft:+.3f})",
                  fontsize=10.5, fontweight="bold", pad=10)
    axD.grid(axis="y", linestyle="--", alpha=0.35)
    axD.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Supplementary Figure S4. Convergent Validity of Quantitative 3T MRI Biomarkers Against Expert-Assessed MOAKS (V00, N=440 Knees)",
                 fontsize=13, fontweight="bold", y=0.96)
    for base in [P7_DIR, CLEAN_DIR]:
        for ext in ("png", "pdf", "svg"):
            fig.savefig(base / f"fig_supp_s4_moaks_validation.{ext}", dpi=300, facecolor="white")
    plt.show()
    plt.close(fig)
    print(f"\n=== [MOAKS FINAL LOCK] All 6/6 finalization items completed and final PNG/PDF/SVG figures exported (elapsed {time.perf_counter()-t0:.1f}s) ===")

