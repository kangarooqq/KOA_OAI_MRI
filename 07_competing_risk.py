"""Competing Risk — source-derived research code (RC2).
Run a named stage on authorized local OAI data; see README.md.
Original statistical logic retained; this release candidate has not been run on OAI data.
"""
import os
import sys
from pathlib import Path

_STAGES = ['archived_cv', 'strict', 'figure6']
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Stages: " + ", ".join(_STAGES))
        raise SystemExit(0)
    _stage = sys.argv.pop(1)
    if _stage not in _STAGES:
        raise SystemExit("Unknown stage: " + _stage)
    os.environ['KOA_STAGE_07'] = _stage
elif __name__ == "__mp_main__":
    _stage = os.environ.get('KOA_STAGE_07', "")
else:
    _stage = ""
if _stage:
    OAI_ROOT = str(Path(os.environ["OAI_ROOT"]).expanduser().resolve())
    OAI_WORK = str(Path(os.environ.get("OAI_WORK", OAI_ROOT)).expanduser().resolve())

# archived_cv: source P08-B015
# Archived strict-window CV and incremental bootstrap; Wolbers uses CIF15 at 16 years.
if _stage == 'archived_cv':
    import os
    import re
    import json
    import time
    import hashlib
    import warnings
    from pathlib import Path
    from datetime import datetime
    import numpy as np
    import pandas as pd
    from scipy.optimize import minimize
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler
    import matplotlib.pyplot as plt
    from IPython.display import display

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 220)

    t_all = time.perf_counter()
    ROOT = Path(f"{OAI_ROOT}")
    CLEAN_DIR = ROOT / "cleaned_master_tables"
    OUTC_DIR = ROOT / "Outcomes_ASCII"
    CLIN_DIR = ROOT / "AllClinical_ASCII"
    P6_DIR = Path(f"{OAI_WORK}/oai_mri_radiomics_phase6")
    P7_DIR = Path(f"{OAI_WORK}/oai_mri_phase7_modeling")

    def atomic_save(df: pd.DataFrame, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, dst)

    def sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()


    fdict = pd.read_csv(P6_DIR / "20_oai_v00_tier1_2_radiomics_5808_feature_dict.csv")
    feat_cols = list(fdict["FEATURE_NAME"])
    col_idx = {c: i for i, c in enumerate(feat_cols)}
    idx_C = np.array([col_idx[c] for c in fdict.loc[fdict["BLOCK"] == "C", "FEATURE_NAME"]])
    idx_B = np.array([col_idx[c] for c in fdict.loc[(fdict["BLOCK"] == "B") & (fdict["IMAGE_TYPE"] != "qc"), "FEATURE_NAME"]])

    df20 = pd.read_parquet(P6_DIR / "20_oai_v00_tier1_2_radiomics_5808_raw.parquet")
    df21 = pd.read_parquet(P6_DIR / "21_oai_v00_tier1_2_radiomics_5808_combat8b.parquet")
    df24 = pd.read_parquet(P7_DIR / "24_phase7_knee_clinical_endpoints_1938.parquet")
    df25 = pd.read_parquet(P7_DIR / "25_phase7_pair_clinical_endpoints_960.parquet").sort_values("ID").reset_index(drop=True)
    for d in [df20, df21, df24, df25]:
        d["ID"] = d["ID"].astype(str).str.strip()
    df20 = df20.set_index("TAG").loc[df24["TAG"]].reset_index()
    df21 = df21.set_index("TAG").loc[df24["TAG"]].reset_index()
    cohort_ids = set(df24["ID"].unique())

    print("=== PART 1. OUTCOMES99 V99RNTCNT raw coding audit and construction of a common 16.0-year truncated timeline ===")
    o99 = pd.read_csv(
        OUTC_DIR / "OUTCOMES99.txt", sep="|",
        usecols=["id", "V99RNTCNT", "V99ERKDATE", "V99ERKDAYS", "V99ELKDATE", "V99ELKDAYS", "V99EDDCF", "V99EDDDATE"],
        dtype=str, low_memory=False
    )
    o99["ID"] = o99["id"].str.strip().str.strip('"')
    o99_coh = o99[o99["ID"].isin(cohort_ids)].drop_duplicates("ID").set_index("ID")

    def parse_rntcnt_days(label: str) -> float:
        if pd.isna(label):
            return np.nan
        s = str(label).strip()
        m_yr = re.search(r"(?i)year\s*(\d+(?:\.\d+)?)", s)
        if m_yr:
            return float(m_yr.group(1)) * 365.25
        m_mo = re.search(r"(?i)(\d+(?:\.\d+)?)\s*[- ]*month", s)
        if m_mo:
            return float(m_mo.group(1)) * 30.4375
        if re.search(r"(?i)baseline|enrol|no\s*follow", s):
            return 0.0
        return np.nan

    rnt_vc = o99_coh["V99RNTCNT"].value_counts(dropna=False)
    rnt_audit = pd.DataFrame({
        "RAW_V99RNTCNT_LABEL": rnt_vc.index.astype(str),
        "N_SUBJECTS": rnt_vc.values,
        "PARSED_DAYS": [parse_rntcnt_days(x) for x in rnt_vc.index],
        "PARSED_YEARS": [round(parse_rntcnt_days(x) / 365.25, 2) if pd.notna(parse_rntcnt_days(x)) else np.nan for x in rnt_vc.index],
    })
    display(rnt_audit)


    ac00 = pd.read_csv(ROOT / "AllClinical00.txt", sep="|", usecols=["ID", "V00EVDATE", "P01SVDATE"], dtype=str, low_memory=False)
    ac00.columns = [c.strip().strip('"') for c in ac00.columns]
    ac00["ID"] = ac00["ID"].str.strip().str.strip('"')
    ac00 = ac00[ac00["ID"].isin(cohort_ids)].drop_duplicates("ID").set_index("ID")
    v00_dt = pd.to_datetime(ac00["V00EVDATE"], errors="coerce").fillna(pd.to_datetime(ac00["P01SVDATE"], errors="coerce"))


    date_diffs = []
    for sc in [("V99ERKDATE", "V99ERKDAYS"), ("V99ELKDATE", "V99ELKDAYS")]:
        kdt = pd.to_datetime(o99_coh[sc[0]], errors="coerce")
        kdy = pd.to_numeric(o99_coh[sc[1]], errors="coerce")
        valid_m = kdt.notna() & kdy.notna() & v00_dt.reindex(o99_coh.index).notna()
        if valid_m.any():
            diff_d = ((kdt[valid_m] - v00_dt.reindex(o99_coh.index)[valid_m]).dt.days - kdy[valid_m]).abs()
            date_diffs.extend(diff_d.tolist())
    print(f"  Date reference check (|KR_DATE - V00_DT - KR_DAYS|, n={len(date_diffs)} knees): Median difference={np.median(date_diffs):.1f} days, P95={np.percentile(date_diffs, 95):.1f} days")


    df06 = pd.read_parquet(CLEAN_DIR / "06_oai_outcomes_clean.parquet")
    df06["ID"] = df06["ID"].astype(str).str.strip()
    s06 = df06[df06["ID"].isin(cohort_ids)].drop_duplicates("ID").set_index("ID")

    df07 = pd.read_parquet(CLEAN_DIR / "07_oai_longitudinal_clinical_long.parquet")
    df07["ID"] = df07["ID"].astype(str).str.strip()
    s07_c = df07[df07["ID"].isin(cohort_ids)].copy()
    max_d07 = s07_c[s07_c["DAYS_FROM_V00"].notna()].groupby("ID")["DAYS_FROM_V00"].max()

    def read_fv_days(fname, dcol):
        p = CLIN_DIR / fname
        if not p.exists():
            return pd.Series(dtype=float)
        t = pd.read_csv(p, sep="|", usecols=["ID", dcol], dtype=str, low_memory=False)
        t.columns = [c.strip().strip('"') for c in t.columns]
        t["ID"] = t["ID"].str.strip().str.strip('"')
        t = t[t["ID"].isin(cohort_ids)].drop_duplicates("ID").set_index("ID")
        dt = pd.to_datetime(t[dcol], errors="coerce")
        return (dt - v00_dt.reindex(t.index)).dt.days

    d_v13 = read_fv_days("ALLCLINICAL13.txt", "V13FVDATE")
    d_v14 = read_fv_days("ALLCLINICAL14.txt", "V14FVDATE")
    d_rnt = o99_coh["V99RNTCNT"].map(parse_rntcnt_days)
    death_dt = pd.to_datetime(s06["DEATH_DATE"], errors="coerce")
    death_days = (death_dt - v00_dt.reindex(s06.index)).dt.days
    death_any = ((s06["DEATH_CONFIRMED"] == 1) | (s06["DEATH_REPORTED_UNCONF"] == 1)).astype(int)

    subj_ids = sorted(cohort_ids)
    fu_df = pd.DataFrame(index=subj_ids)
    fu_df["D07"] = max_d07.reindex(subj_ids)
    fu_df["D13"] = d_v13.reindex(subj_ids)
    fu_df["D14"] = d_v14.reindex(subj_ids)
    fu_df["DRNT"] = d_rnt.reindex(subj_ids)
    fu_df["KR_R"] = pd.to_numeric(s06["KR_DAYS_CONF_R"], errors="coerce").reindex(subj_ids)
    fu_df["KR_L"] = pd.to_numeric(s06["KR_DAYS_CONF_L"], errors="coerce").reindex(subj_ids)
    fu_df["DEATH_D"] = death_days.reindex(subj_ids)
    fu_df["DEATH_ANY"] = death_any.reindex(subj_ids).fillna(0).astype(int)

    max_contact = fu_df[["D07", "D13", "D14", "DRNT", "KR_R", "KR_L"]].max(axis=1).fillna(365.25)
    censor_subj = np.where((fu_df["DEATH_ANY"] == 1) & fu_df["DEATH_D"].notna(), fu_df["DEATH_D"], max_contact)
    fu_df["CENSOR_RAW"] = np.maximum(censor_subj, 30.0)


    TAU_MAX = 16.0 * 365.25   # 5,844.0 days
    TAU_10Y = 10.0 * 365.25   # 3,652.5 days
    TAU_15Y = 15.0 * 365.25   # 5,478.75 days

    kr_ev_raw = df24["A3_KR_CONFIRMED"].to_numpy(dtype=int)
    kr_days_raw = pd.to_numeric(df24["A3_KR_DAYS"], errors="coerce").to_numpy(dtype=np.float64)
    censor_k = df24["ID"].map(fu_df["CENSOR_RAW"]).to_numpy(dtype=np.float64)
    dead_k = df24["ID"].map(fu_df["DEATH_ANY"]).to_numpy(dtype=int)
    death_d_k = df24["ID"].map(fu_df["DEATH_D"]).to_numpy(dtype=np.float64)


    n_kr_after_16y = int(np.sum((kr_ev_raw == 1) & (kr_days_raw > TAU_MAX)))
    n_dead_before_kr = int(np.sum((kr_ev_raw == 1) & (dead_k == 1) & np.isfinite(death_d_k) & (death_d_k < kr_days_raw)))

    t_raw_knee = np.where((kr_ev_raw == 1) & np.isfinite(kr_days_raw), kr_days_raw, censor_k)
    st_raw_knee = np.where(kr_ev_raw == 1, 1, np.where(dead_k == 1, 2, 0))


    time_16y = np.minimum(np.maximum(t_raw_knee, 1.0), TAU_MAX)
    status_16y = np.where(t_raw_knee > TAU_MAX, 0, st_raw_knee)

    print(f"  Anomaly check: KR > 16.0 years={n_kr_after_16y} knees (administratively censored at 16 years) | Death before KR={n_dead_before_kr} knees")
    print(f"  Frozen outcomes with a 16.0-year cap (N=1,938 knees): KR(status=1)={int((status_16y==1).sum())} | Competing death(status=2)={int((status_16y==2).sum())} | Censored alive(status=0)={int((status_16y==0).sum())}")
    print(f"  Landmark event counts: ≤10 years KR={int(((status_16y==1)&(time_16y<=TAU_10Y)).sum())}, Death={int(((status_16y==2)&(time_16y<=TAU_10Y)).sum())} | ≤15 years KR={int(((status_16y==1)&(time_16y<=TAU_15Y)).sum())}, Death={int(((status_16y==2)&(time_16y<=TAU_15Y)).sum())}")

    t2_start = time.perf_counter()


    v00_07 = s07_c[s07_c["MONTHS"] == 0].drop_duplicates("ID").set_index("ID")
    womkp_vec = np.array([
        float(v00_07.loc[r["ID"], f"WOMKP{r['SIDE']}"]) if (r["ID"] in v00_07.index and pd.notna(v00_07.loc[r["ID"], f"WOMKP{r['SIDE']}"])) else np.nan
        for _, r in df24[["ID", "SIDE"]].iterrows()
    ], dtype=np.float64)
    womts_vec = np.array([
        float(v00_07.loc[r["ID"], f"WOMTS{r['SIDE']}"]) if (r["ID"] in v00_07.index and pd.notna(v00_07.loc[r["ID"], f"WOMTS{r['SIDE']}"])) else np.nan
        for _, r in df24[["ID", "SIDE"]].iterrows()
    ], dtype=np.float64)


    if "V00_MCMJSW" in df24.columns:
        jsw_vec = pd.to_numeric(df24["V00_MCMJSW"], errors="coerce").to_numpy(np.float64)
    else:
        p25_idx = df25.set_index("ID")
        jsw_vec = np.array([
            float(p25_idx.loc[r["ID"], f"V00_MCMJSW_{r['SIDE']}"]) if (r["ID"] in p25_idx.index and pd.notna(p25_idx.loc[r["ID"], f"V00_MCMJSW_{r['SIDE']}"])) else np.nan
            for _, r in df24[["ID", "SIDE"]].iterrows()
        ], dtype=np.float64)

    print(f"\n=== PART 2. Coverage of enhanced clinical baseline variables: WOMKP={np.isfinite(womkp_vec).sum()}/1938 | WOMTS={np.isfinite(womts_vec).sum()}/1938 | MCMJSW={np.isfinite(jsw_vec).sum()}/1938 ===")

    age_k = pd.to_numeric(df24["V00AGE"], errors="coerce").fillna(df24["V00AGE"].median()).to_numpy(float)
    sex_k = df24["IS_FEMALE"].to_numpy(float)
    bmi_k = pd.to_numeric(df24["P01BMI"], errors="coerce").fillna(df24["P01BMI"].median()).to_numpy(float)
    inj_k = pd.to_numeric(df24["V00_INJ"], errors="coerce").fillna(0.0).to_numpy(float)
    srg_k = pd.to_numeric(df24["V00_KSURG"], errors="coerce").fillna(0.0).to_numpy(float)
    side_k = (df24["SIDE"] == "R").to_numpy(float)
    kl_k = pd.get_dummies(df24["KL"].astype(int), prefix="KL", drop_first=True, dtype=float).to_numpy()

    womkp_imp = np.where(np.isfinite(womkp_vec), womkp_vec, np.nanmedian(womkp_vec))
    womts_imp = np.where(np.isfinite(womts_vec), womts_vec, np.nanmedian(womts_vec))

    X_M1      = np.column_stack([age_k, sex_k, bmi_k, side_k, inj_k, srg_k, kl_k])
    X_M1_PLUS = np.column_stack([X_M1, womkp_imp, womts_imp])
    X_RAW     = df20[feat_cols].to_numpy(np.float64)
    ID_ALL    = df24["ID"].to_numpy()


    def fit_ridge_cox(X, t_arr, ev_arr, l2=10.0):
        order = np.argsort(t_arr, kind="mergesort")
        Xs, ts, es = np.asarray(X[order], np.float64), np.asarray(t_arr[order], np.float64), np.asarray(ev_arr[order], int)
        uniq_t, first_idx, inv_idx = np.unique(ts, return_index=True, return_inverse=True)
        d_k = np.bincount(inv_idx, weights=es, minlength=len(uniq_t))
        ev_m = d_k > 0
        ev_f, ev_d = first_idx[ev_m], d_k[ev_m]
        sum_X_ev = Xs[es == 1].sum(axis=0)

        def obj(beta):
            eta = np.clip(Xs @ beta, -20.0, 20.0)
            ex = np.exp(eta)
            S0_rev = np.cumsum(ex[::-1])[::-1]
            S1_rev = np.cumsum((ex[:, None] * Xs)[::-1], axis=0)[::-1]
            S0_e = np.maximum(S0_rev[ev_f], 1e-12)
            ll = float(np.dot(beta, sum_X_ev) - np.dot(ev_d, np.log(S0_e)))
            grad = sum_X_ev - (ev_d[:, None] * (S1_rev[ev_f] / S0_e[:, None])).sum(axis=0)
            return -ll + 0.5 * l2 * float(np.dot(beta, beta)), -grad + l2 * beta

        beta = minimize(obj, np.zeros(Xs.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 100}).x
        ex = np.exp(np.clip(Xs @ beta, -20.0, 20.0))
        S0_rev = np.cumsum(ex[::-1])[::-1]
        return beta, uniq_t[ev_m], ev_d / np.maximum(S0_rev[ev_f], 1e-12)

    def predict_cs_cox_cif(b1, t1, h01, b2, t2, h02, X_new, horizons):
        e1 = np.exp(np.clip(X_new @ b1, -15.0, 15.0))
        e2 = np.exp(np.clip(X_new @ b2, -15.0, 15.0))
        all_t = np.union1d(t1, t2)
        h1_a = np.zeros_like(all_t); h2_a = np.zeros_like(all_t)
        h1_a[np.searchsorted(all_t, t1)] = h01
        h2_a[np.searchsorted(all_t, t2)] = h02
        H1_prev = np.concatenate([[0.0], np.cumsum(h1_a)[:-1]])
        H2_prev = np.concatenate([[0.0], np.cumsum(h2_a)[:-1]])
        out = {}
        for tau in horizons:
            m = (all_t <= tau) & (h1_a > 0)
            if not np.any(m):
                out[tau] = np.zeros(len(X_new), np.float64)
            else:
                S_prev = np.exp(-(e1[:, None] * H1_prev[None, m] + e2[:, None] * H2_prev[None, m]))
                out[tau] = np.clip(np.sum(S_prev * (e1[:, None] * h1_a[None, m]), axis=1), 0.0, 1.0)
        return out

    def harrell_c_cs(t_arr, st_arr, risk):
        t, st, r = np.asarray(t_arr, np.float64), np.asarray(st_arr, int), np.asarray(risk, np.float64)
        ev_i = np.where(st == 1)[0]
        conc, perm = 0.0, 0.0
        for i in ev_i:
            comp = t > t[i]
            if np.any(comp):
                rc = r[comp]; perm += rc.size
                conc += np.sum(r[i] > rc) + 0.5 * np.sum(r[i] == rc)
        return float(conc / perm) if perm > 0 else np.nan

    def km_censoring_surv(t_arr, st_arr):
        t = np.asarray(t_arr, np.float64)
        c_ev = (np.asarray(st_arr, int) == 0).astype(int)
        order = np.argsort(t, kind="mergesort")
        ts, cs = t[order], c_ev[order]
        uniq_t, f_idx, inv = np.unique(ts, return_index=True, return_inverse=True)
        n_risk = len(ts) - f_idx
        d_c = np.bincount(inv, weights=cs, minlength=len(uniq_t))
        surv = np.cumprod(1.0 - d_c / np.maximum(n_risk, 1.0))
        def eval_G(q, left_limit=False):
            q = np.asarray(q, np.float64)
            idx = np.searchsorted(uniq_t, q, side="left" if left_limit else "right") - 1
            vals = np.where(idx >= 0, surv[np.clip(idx, 0, len(surv) - 1)], 1.0)
            return np.clip(vals, 0.05, 1.0)
        return eval_G

    def aalen_johansen_curve(t_arr, st_arr):
        t, st = np.asarray(t_arr, np.float64), np.asarray(st_arr, int)
        order = np.argsort(t, kind="mergesort")
        ts, ss = t[order], st[order]
        uniq_t, f_idx, inv = np.unique(ts, return_index=True, return_inverse=True)
        n_risk = len(ts) - f_idx
        d1 = np.bincount(inv, weights=(ss == 1), minlength=len(uniq_t))
        d2 = np.bincount(inv, weights=(ss == 2), minlength=len(uniq_t))
        S_after = np.cumprod(1.0 - (d1 + d2) / np.maximum(n_risk, 1.0))
        S_prev = np.concatenate([[1.0], S_after[:-1]])
        cif1 = np.cumsum(S_prev * (d1 / np.maximum(n_risk, 1.0)))
        cif2 = np.cumsum(S_prev * (d2 / np.maximum(n_risk, 1.0)))
        return uniq_t, cif1, cif2

    def aj_cif_at(t_arr, st_arr, tau):
        if len(t_arr) == 0:
            return 0.0
        ut, c1, _ = aalen_johansen_curve(t_arr, st_arr)
        idx = np.searchsorted(ut, tau, side="right") - 1
        return float(c1[idx]) if idx >= 0 else 0.0

    def ipcw_cr_auc_brier(t_arr, st_arr, p_cif, tau, eval_G):
        t, st, p = np.asarray(t_arr, np.float64), np.asarray(st_arr, int), np.asarray(p_cif, np.float64)
        G_tm = eval_G(t, left_limit=True)
        G_tau = float(eval_G(np.array([tau]), left_limit=False)[0])
        is_case = (t <= tau) & (st == 1)
        is_comp = (t <= tau) & (st == 2)
        is_free = (t > tau)
        w = np.zeros(len(t), np.float64)
        w[is_case] = 1.0 / G_tm[is_case]
        w[is_comp] = 1.0 / G_tm[is_comp]
        w[is_free] = 1.0 / G_tau
        brier = float(np.sum(w * (is_case.astype(np.float64) - p) ** 2) / len(t))
        i_pos, i_neg = np.where(is_case)[0], np.where(is_comp | is_free)[0]
        if len(i_pos) == 0 or len(i_neg) == 0:
            return np.nan, brier
        p_pos, w_pos = p[i_pos], w[i_pos]
        p_neg, w_neg = p[i_neg], w[i_neg]
        num = sum(wp * np.sum(w_neg * ((pp > p_neg).astype(np.float64) + 0.5 * (pp == p_neg))) for pp, wp in zip(p_pos, w_pos))
        den = float(np.sum(w_pos) * np.sum(w_neg))
        return float(num / den) if den > 0 else np.nan, brier

    def wolbers_ipcw_c(t_arr, st_arr, risk, tau_max, eval_G):
        t, st, r = np.asarray(t_arr, np.float64), np.asarray(st_arr, int), np.asarray(risk, np.float64)
        G_tm = eval_G(t, left_limit=True)
        ev_i = np.where((st == 1) & (t <= tau_max))[0]
        num, den = 0.0, 0.0
        for i in ev_i:
            ti, ri, gi = t[i], r[i], G_tm[i]
            mA = t > ti
            if np.any(mA):
                wA = 1.0 / (gi * gi); den += wA * np.sum(mA)
                num += wA * (np.sum(ri > r[mA]) + 0.5 * np.sum(ri == r[mA]))
            mB = (st == 2) & (t <= ti)
            if np.any(mB):
                wB = 1.0 / (gi * G_tm[mB]); den += float(np.sum(wB))
                num += float(np.sum(wB * ((ri > r[mB]).astype(np.float64) + 0.5 * (ri == r[mB]))))
        return float(num / den) if den > 0 else np.nan

    def prune_corr(X_std, ranked, max_keep, thr=0.85):
        kept = []; n = float(X_std.shape[0])
        for j in ranked:
            if not kept or float(np.max(np.abs(X_std[:, kept].T @ X_std[:, int(j)]) / n)) < thr:
                kept.append(int(j))
            if len(kept) >= max_keep:
                break
        return np.array(kept, dtype=int)

    def build_cox_block_sig(X_tr, t_tr, st_tr, grp_tr, X_va, k_grid, l2_grid=(5.0, 25.0, 100.0, 300.0), corr_thr=0.85):
        """Within-fold cause-specific Cox block signature generation (inner four-fold tuning of k and l2, returning unbiased OOF linear predictors and validation-set predictions)."""
        ev1 = (st_tr == 1).astype(int)
        k_list = sorted(set(min(k, X_tr.shape[1]) for k in k_grid))
        max_k = max(k_list)
        in_folds = list(StratifiedGroupKFold(n_splits=4).split(X_tr, ev1, grp_tr))
        cache = []
        for itr, iva in in_folds:
            sc = StandardScaler()
            xtr = np.clip(sc.fit_transform(X_tr[itr]), -5.0, 5.0)
            xva = np.clip(sc.transform(X_tr[iva]), -5.0, 5.0)
            yt = ev1[itr]
            m1, m0 = xtr[yt == 1].mean(0), xtr[yt == 0].mean(0)
            v1, v0 = xtr[yt == 1].var(0) + 1e-8, xtr[yt == 0].var(0) + 1e-8
            rk = np.argsort(np.abs(m1 - m0) / np.sqrt(v1 / max(1, yt.sum()) + v0 / max(1, (yt == 0).sum())))[::-1]
            pr = prune_corr(xtr, rk[:min(len(rk), max(max_k * 5, 160))], max_k, corr_thr)
            cache.append((itr, iva, xtr, xva, pr))

        best_c, best_cfg, best_oof = -1.0, (k_list[0], l2_grid[1]), np.zeros(len(t_tr))
        for k in k_list:
            for l2 in l2_grid:
                oof = np.zeros(len(t_tr))
                for itr, iva, xtr, xva, pr in cache:
                    sel = pr[:min(k, len(pr))]
                    b, _, _ = fit_ridge_cox(xtr[:, sel], t_tr[itr], ev1[itr], l2=l2)
                    oof[iva] = xva[:, sel] @ b
                c_val = harrell_c_cs(t_tr, st_tr, oof)
                if c_val > best_c:
                    best_c, best_cfg, best_oof = c_val, (k, l2), oof

        sc_f = StandardScaler()
        xtr_f = np.clip(sc_f.fit_transform(X_tr), -5.0, 5.0)
        xva_f = np.clip(sc_f.transform(X_va), -5.0, 5.0)
        m1, m0 = xtr_f[ev1 == 1].mean(0), xtr_f[ev1 == 0].mean(0)
        v1, v0 = xtr_f[ev1 == 1].var(0) + 1e-8, xtr_f[ev1 == 0].var(0) + 1e-8
        rk_f = np.argsort(np.abs(m1 - m0) / np.sqrt(v1 / max(1, ev1.sum()) + v0 / max(1, (ev1 == 0).sum())))[::-1]
        pr_f = prune_corr(xtr_f, rk_f[:min(len(rk_f), max(best_cfg[0] * 5, 160))], best_cfg[0], corr_thr)
        bf, _, _ = fit_ridge_cox(xtr_f[:, pr_f], t_tr, ev1, l2=best_cfg[1])
        return best_oof, xva_f[:, pr_f] @ bf

    def fit_predict_cs_cox_pair(Z_tr_list, t_tr, st_tr, grp_tr, Z_va_list, horizons=(TAU_10Y, TAU_15Y)):
        """Jointly fit cause-specific Cox models (KR Event 1 + Death Event 2) and return validation-fold linear risk scores and absolute competing-risk CIF(tau)."""
        Xtr = np.column_stack(Z_tr_list)
        Xva = np.column_stack(Z_va_list)
        sc = StandardScaler()
        Xtr_s = np.clip(sc.fit_transform(Xtr), -5.0, 5.0)
        Xva_s = np.clip(sc.transform(Xva), -5.0, 5.0)
        ev1, ev2 = (st_tr == 1).astype(int), (st_tr == 2).astype(int)

    
        in_folds = list(StratifiedGroupKFold(n_splits=4).split(Xtr_s, ev1, grp_tr))
        best_c, best_l2 = -1.0, 5.0
        for l2 in (0.5, 2.0, 10.0, 30.0):
            oof = np.zeros(len(t_tr))
            for itr, iva in in_folds:
                b, _, _ = fit_ridge_cox(Xtr_s[itr], t_tr[itr], ev1[itr], l2=l2)
                oof[iva] = Xtr_s[iva] @ b
            cv = harrell_c_cs(t_tr, st_tr, oof)
            if cv > best_c:
                best_c, best_l2 = cv, l2

        b1, t1, h01 = fit_ridge_cox(Xtr_s, t_tr, ev1, l2=best_l2)
        b2, t2, h02 = fit_ridge_cox(Xtr_s, t_tr, ev2, l2=10.0)
        cifs = predict_cs_cox_cif(b1, t1, h01, b2, t2, h02, Xva_s, horizons)
        return Xva_s @ b1, cifs[horizons[0]], cifs[horizons[1]]

    def run_cox_cv_suite(X_clin_base, X_clin_strong, sub_mask, label_prefix=""):
        t_sub = time_16y[sub_mask]
        st_sub = status_16y[sub_mask]
        id_sub = ID_ALL[sub_mask]
        XC_sub = X_RAW[sub_mask][:, idx_C]
        XB_sub = X_RAW[sub_mask][:, idx_B]
        X1_sub = X_clin_base[sub_mask]
        X1p_sub = X_clin_strong[sub_mask] if X_clin_strong is not None else None

        m_keys = [f"{label_prefix}M1", f"{label_prefix}M2", f"{label_prefix}M3"]
        if X1p_sub is not None:
            m_keys += [f"{label_prefix}M1+", f"{label_prefix}M2+", f"{label_prefix}M3+"]
        out = {k: {"lp": np.zeros(len(t_sub)), "cif10": np.zeros(len(t_sub)), "cif15": np.zeros(len(t_sub))} for k in m_keys}

        ev1_sub = (st_sub == 1).astype(int)
        for fi, (tri, vai) in enumerate(StratifiedGroupKFold(n_splits=5).split(X1_sub, ev1_sub, id_sub)):
            c_oof, c_va = build_cox_block_sig(XC_sub[tri], t_sub[tri], st_sub[tri], id_sub[tri], XC_sub[vai], (8, 20, 42), corr_thr=0.90)
            b_oof, b_va = build_cox_block_sig(XB_sub[tri], t_sub[tri], st_sub[tri], id_sub[tri], XB_sub[vai], (12, 30, 60), corr_thr=0.85)

            for key_i, Ztr, Zva in [
                (f"{label_prefix}M1",  [X1_sub[tri]], [X1_sub[vai]]),
                (f"{label_prefix}M2",  [X1_sub[tri], c_oof[:, None]], [X1_sub[vai], c_va[:, None]]),
                (f"{label_prefix}M3",  [X1_sub[tri], c_oof[:, None], b_oof[:, None]], [X1_sub[vai], c_va[:, None], b_va[:, None]]),
            ]:
                lp, p10, p15 = fit_predict_cs_cox_pair(Ztr, t_sub[tri], st_sub[tri], id_sub[tri], Zva)
                out[key_i]["lp"][vai], out[key_i]["cif10"][vai], out[key_i]["cif15"][vai] = lp, p10, p15

            if X1p_sub is not None:
                for key_i, Ztr, Zva in [
                    (f"{label_prefix}M1+", [X1p_sub[tri]], [X1p_sub[vai]]),
                    (f"{label_prefix}M2+", [X1p_sub[tri], c_oof[:, None]], [X1p_sub[vai], c_va[:, None]]),
                    (f"{label_prefix}M3+", [X1p_sub[tri], c_oof[:, None], b_oof[:, None]], [X1p_sub[vai], c_va[:, None], b_va[:, None]]),
                ]:
                    lp, p10, p15 = fit_predict_cs_cox_pair(Ztr, t_sub[tri], st_sub[tri], id_sub[tri], Zva)
                    out[key_i]["lp"][vai], out[key_i]["cif10"][vai], out[key_i]["cif15"][vai] = lp, p10, p15
        return t_sub, st_sub, id_sub, out


    full_mask = np.ones(len(df24), dtype=bool)
    t_full, st_full, id_full, cox_full = run_cox_cv_suite(X_M1, X_M1_PLUS, full_mask, label_prefix="")


    jsw_mask = np.isfinite(jsw_vec)
    X_M1_JSW = np.column_stack([X_M1_PLUS, np.where(jsw_mask, jsw_vec, 0.0)])
    t_jsw, st_jsw, id_jsw, cox_jsw = run_cox_cv_suite(X_M1_JSW, None, jsw_mask, label_prefix="JSW_")


    def eval_survival_table(t_a, st_a, id_a, res_dict, cmp_pairs, n_boot=500, seed=2026):
        eval_G_obs = km_censoring_surv(t_a, st_a)
        aj10_obs = aj_cif_at(t_a, st_a, TAU_10Y)
        aj15_obs = aj_cif_at(t_a, st_a, TAU_15Y)

    
        s2r = {}
        for ri, sid in enumerate(id_a):
            s2r.setdefault(sid, []).append(ri)
        u_subjs = np.array(sorted(s2r.keys()))
        rng = np.random.default_rng(seed)
        boot_rows = [np.concatenate([s2r[s] for s in rng.choice(u_subjs, size=len(u_subjs), replace=True)]) for _ in range(n_boot)]

    
        boot_c = {k: np.empty(n_boot) for k in res_dict}
        boot_a15 = {k: np.empty(n_boot) for k in res_dict}
        obs_store = {}
        for k, d in res_dict.items():
            c_cs = harrell_c_cs(t_a, st_a, d["lp"])
            c_wol = wolbers_ipcw_c(t_a, st_a, d["cif15"], TAU_MAX, eval_G_obs)
            a10, bs10 = ipcw_cr_auc_brier(t_a, st_a, d["cif10"], TAU_10Y, eval_G_obs)
            a15, bs15 = ipcw_cr_auc_brier(t_a, st_a, d["cif15"], TAU_15Y, eval_G_obs)
            obs_store[k] = (c_cs, c_wol, a10, bs10, a15, bs15, float(d["cif15"].mean()), aj15_obs)

        for bi, rb in enumerate(boot_rows):
            tb, stb = t_a[rb], st_a[rb]
            g_b = km_censoring_surv(tb, stb)
            for k, d in res_dict.items():
                boot_c[k][bi] = harrell_c_cs(tb, stb, d["lp"][rb])
                boot_a15[k][bi], _ = ipcw_cr_auc_brier(tb, stb, d["cif15"][rb], TAU_15Y, g_b)

        rows = []
        for k in res_dict:
            c_cs, c_wol, a10, bs10, a15, bs15, m_p15, obs_aj15 = obs_store[k]
            clo, chi = np.nanpercentile(boot_c[k], [2.5, 97.5])
            alo, ahi = np.nanpercentile(boot_a15[k], [2.5, 97.5])
            rows.append({
                "MODEL": k, "N_KNEES / KR": f"{len(t_a)} / {int((st_a==1).sum())}",
                "CS_HARRELL_C (95% CI)": f"{c_cs:.3f} ({clo:.3f}–{chi:.3f})",
                "WOLBERS_IPCW_CR_C": round(c_wol, 3),
                "IPCW_AUC_10Y": round(a10, 3), "IPCW_BS_10Y": round(bs10, 4),
                "IPCW_AUC_15Y (95% CI)": f"{a15:.3f} ({alo:.3f}–{ahi:.3f})", "IPCW_BS_15Y": round(bs15, 4),
                "PRED_vs_AJ_CIF15": f"{m_p15*100:.1f}% vs {obs_aj15*100:.1f}%",
            })

        cmp_rows = []
        for k_new, k_ref, desc in cmp_pairs:
            dc = obs_store[k_new][0] - obs_store[k_ref][0]
            dc_b = boot_c[k_new] - boot_c[k_ref]
            dclo, dchi = np.nanpercentile(dc_b, [2.5, 97.5])
            pc = max(float(2.0 * min(np.nanmean(dc_b <= 0), np.nanmean(dc_b >= 0))), 1.0 / n_boot)

            da = obs_store[k_new][4] - obs_store[k_ref][4]
            da_b = boot_a15[k_new] - boot_a15[k_ref]
            dalo, dahi = np.nanpercentile(da_b, [2.5, 97.5])
            pa = max(float(2.0 * min(np.nanmean(da_b <= 0), np.nanmean(da_b >= 0))), 1.0 / n_boot)
            cmp_rows.append({
                "COMPARISON": desc,
                "ΔCS_HARRELL_C (95% CI)": f"{dc:+.3f} ({dclo:+.3f} to {dchi:+.3f})", "P_ΔC": f"{pc:.3f}",
                "ΔIPCW_AUC_15Y (95% CI)": f"{da:+.3f} ({dalo:+.3f} to {dahi:+.3f})", "P_ΔAUC15": f"{pa:.3f}",
            })
        return pd.DataFrame(rows), pd.DataFrame(cmp_rows)

    df_surv_full, df_cmp_full = eval_survival_table(
        t_full, st_full, id_full, cox_full,
        cmp_pairs=[
            ("M2", "M1", "M2 (+Block C) vs M1 (Clin+KL)"),
            ("M3", "M1", "M3 (+Block C+B) vs M1 (Clin+KL)"),
            ("M3", "M2", "M3 (+Block B) vs M2 (+Block C)"),
            ("M2+", "M1+", "M2+ (+Block C) vs M1+ (+WOMKP/WOMTS)"),
            ("M3+", "M1+", "M3+ (+Block C+B) vs M1+ (+WOMKP/WOMTS)"),
            ("M3+", "M2+", "M3+ (+Block B) vs M2+ (+Block C)"),
        ], n_boot=500, seed=2026
    )
    df_surv_jsw, df_cmp_jsw = eval_survival_table(
        t_jsw, st_jsw, id_jsw, cox_jsw,
        cmp_pairs=[
            ("JSW_M2", "JSW_M1", "JSW Subcohort: M2++ vs M1++ (+WOMKP/WOMTS/MCMJSW)"),
            ("JSW_M3", "JSW_M1", "JSW Subcohort: M3++ vs M1++ (+WOMKP/WOMTS/MCMJSW)"),
            ("JSW_M3", "JSW_M2", "JSW Subcohort: M3++ vs M2++"),
        ], n_boot=500, seed=2027
    )

    df_surv_all = pd.concat([df_surv_full, df_surv_jsw], ignore_index=True)
    df_cmp_all  = pd.concat([df_cmp_full, df_cmp_jsw], ignore_index=True)

    print(f"\n=== PART 2A. Within-fold cause-specific Cox 16-year KR competing-risk survival model benchmark table ({time.perf_counter()-t2_start:.1f}s) ===")
    display(df_surv_all)
    print("\n=== PART 2B. Participant-cluster bootstrap (B=500) paired incremental tests (including enhanced clinical baselines M1+ & M1++ and M3 vs M2) ===")
    display(df_cmp_all)


    fig_s3, axes_s3 = plt.subplots(1, 3, figsize=(17.2, 5.2), facecolor="white")


    axA = axes_s3[0]
    p15_m3p = cox_full["M3+"]["cif15"]
    q1, q2 = np.percentile(p15_m3p, [33.33, 66.67])
    groups_t = [("Low Risk Tertile", p15_m3p <= q1, "#2a9d8f"),
                ("Intermediate Risk", (p15_m3p > q1) & (p15_m3p <= q2), "#f4a261"),
                ("High Risk Tertile", p15_m3p > q2, "#d62828")]
    for glbl, gm, gcol in groups_t:
        ut, c1, _ = aalen_johansen_curve(t_full[gm], st_full[gm])
        c15_v = aj_cif_at(t_full[gm], st_full[gm], TAU_15Y) * 100
        axA.step(ut / 365.25, c1 * 100, where="post", lw=2.3, color=gcol, label=f"{glbl} (15y CIF={c15_v:.1f}%)")
    axA.set_xlim(0, 16.0); axA.set_ylim(0, 38)
    axA.set_xlabel("Follow-up Time (Years)", fontsize=9.5, fontweight="bold")
    axA.set_ylabel("Aalen-Johansen Cumulative KR Incidence (%)", fontsize=9.5, fontweight="bold")
    axA.set_title("A. Competing-Risk CIF by M3+ Risk Tertiles", fontsize=10.5, fontweight="bold", pad=8)
    axA.legend(loc="upper left", fontsize=8.2, frameon=True); axA.grid(alpha=0.22)
    axA.spines["top"].set_visible(False); axA.spines["right"].set_visible(False)


    axB = axes_s3[1]
    for mk, lbl, col in [("M1", "M1 (Clin+KL)", "#8d99ae"), ("M1+", "M1+ (+WOMKP/TS)", "#457b9d"), ("M3+", "M3+ (+Block C+B)", "#d62828")]:
        pv = cox_full[mk]["cif15"]
        edges = np.quantile(pv, np.linspace(0, 1, 7))
        edges[0] -= 1e-6; edges[-1] += 1e-6
        px, py = [], []
        for b_i in range(6):
            bm = (pv > edges[b_i]) & (pv <= edges[b_i + 1])
            if bm.sum() >= 20:
                px.append(pv[bm].mean()); py.append(aj_cif_at(t_full[bm], st_full[bm], TAU_15Y))
        axB.plot(px, py, marker="o", lw=2.0, color=col, label=lbl)
    axB.plot([0, 0.50], [0, 0.50], "k--", lw=1.0, alpha=0.65)
    axB.set_xlim(0, 0.45); axB.set_ylim(0, 0.45)
    axB.set_xlabel("Predicted 15-Year Competing-Risk CIF", fontsize=9.5, fontweight="bold")
    axB.set_ylabel("Observed 15-Year Aalen-Johansen CIF", fontsize=9.5, fontweight="bold")
    axB.set_title("B. 15-Year Competing-Risk Calibration (OOF)", fontsize=10.5, fontweight="bold", pad=8)
    axB.legend(loc="upper left", fontsize=8.2, frameon=True); axB.grid(alpha=0.22)
    axB.spines["top"].set_visible(False); axB.spines["right"].set_visible(False)


    axC = axes_s3[2]
    ths = np.linspace(0.02, 0.40, 50)
    aj15_all = aj_cif_at(t_full, st_full, TAU_15Y)
    nb_all = aj15_all - (1.0 - aj15_all) * (ths / (1.0 - ths))
    axC.plot(ths, nb_all, "k--", lw=1.1, alpha=0.65, label=f"Treat All (CIF={aj15_all*100:.1f}%)")
    axC.axhline(0.0, color="#666666", lw=1.0, ls=":", label="Treat None")
    nb_cr_store = {}
    for mk, lbl, col in [("M1", "M1 (Clin+KL)", "#8d99ae"), ("M1+", "M1+ (+WOMKP/TS)", "#457b9d"), ("M3+", "M3+ (+Block C+B)", "#d62828")]:
        pv = cox_full[mk]["cif15"]
        nbs = []
        for th in ths:
            sel = pv >= th
            p_pos = float(sel.mean())
            if sel.sum() < 10:
                nbs.append(0.0)
            else:
                cif_pos = aj_cif_at(t_full[sel], st_full[sel], TAU_15Y)
                tp = cif_pos * p_pos
                fp = (1.0 - cif_pos) * p_pos
                nbs.append(tp - fp * (th / (1.0 - th)))
        nb_cr_store[mk] = np.array(nbs)
        axC.plot(ths, nbs, lw=2.3 if mk == "M3+" else 1.6, color=col, label=lbl)
    axC.fill_between(ths, nb_cr_store["M1+"], np.maximum(nb_cr_store["M1+"], nb_cr_store["M3+"]), color="#d62828", alpha=0.10)
    axC.set_xlim(0.02, 0.40); axC.set_ylim(-0.012, aj15_all + 0.015)
    axC.set_xlabel("15-Year KR Risk Threshold Probability", fontsize=9.5, fontweight="bold")
    axC.set_ylabel("Competing-Risk Net Benefit", fontsize=9.5, fontweight="bold")
    axC.set_title("C. 15-Year Competing-Risk DCA (Aalen-Johansen)", fontsize=10.5, fontweight="bold", pad=8)
    axC.legend(loc="upper right", fontsize=8.0, frameon=True); axC.grid(alpha=0.22)
    axC.spines["top"].set_visible(False); axC.spines["right"].set_visible(False)

    fig_s3.suptitle("Supplementary Fig S3. Fold-based Cause-Specific Cox Competing-Risk Survival Validation (16-Year Horizon, N=1,938 Knees)",
                    fontsize=12.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    for base in [P7_DIR, CLEAN_DIR]:
        fig_s3.savefig(base / "fig_supp_s3_kr_competing_risk_survival.png", dpi=300, bbox_inches="tight")
    plt.show()

    for base in [P7_DIR, CLEAN_DIR]:
        atomic_save(df_surv_all, base / "table_final_2_kr_cscox_competing_risk_ipcw.csv")
        atomic_save(df_cmp_all, base / "table_final_3_kr_incremental_cluster_boot.csv")

# strict: source P08-B019
# Fold-imputed CV/IECV and horizon-aligned Wolbers metrics; distinct from archived CV.
if _stage == 'strict':
    import os
    import re
    import json
    import time
    import hashlib
    import warnings
    from pathlib import Path
    from datetime import datetime
    import numpy as np
    import pandas as pd
    from scipy import stats
    from scipy.optimize import minimize
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler
    from IPython.display import display

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 220)

    t_all = time.perf_counter()
    ROOT = Path(f"{OAI_ROOT}")
    CLEAN_DIR = ROOT / "cleaned_master_tables"
    OUTC_DIR = ROOT / "Outcomes_ASCII"
    CLIN_DIR = ROOT / "AllClinical_ASCII"
    P6_DIR = Path(f"{OAI_WORK}/oai_mri_radiomics_phase6")
    P7_DIR = Path(f"{OAI_WORK}/oai_mri_phase7_modeling")
    SCAN_LIST = ["20574", "20575", "20576", "20579"]

    TAU_10Y = 10.0 * 365.25   # 3,652.5 days
    TAU_15Y = 15.0 * 365.25   # 5,478.75 days
    TAU_MAX = 16.0 * 365.25   # 5,844.0 days

    def atomic_save(df: pd.DataFrame, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, dst)

    def sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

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


    fdict = pd.read_csv(P6_DIR / "20_oai_v00_tier1_2_radiomics_5808_feature_dict.csv")
    feat_cols = list(fdict["FEATURE_NAME"])
    col_idx = {c: i for i, c in enumerate(feat_cols)}
    idx_C = np.array([col_idx[c] for c in fdict.loc[fdict["BLOCK"] == "C", "FEATURE_NAME"]])
    idx_B = np.array([col_idx[c] for c in fdict.loc[(fdict["BLOCK"] == "B") & (fdict["IMAGE_TYPE"] != "qc"), "FEATURE_NAME"]])

    df20 = pd.read_parquet(P6_DIR / "20_oai_v00_tier1_2_radiomics_5808_raw.parquet")
    df21 = pd.read_parquet(P6_DIR / "21_oai_v00_tier1_2_radiomics_5808_combat8b.parquet")
    df24 = pd.read_parquet(P7_DIR / "24_phase7_knee_clinical_endpoints_1938.parquet")
    df25 = pd.read_parquet(P7_DIR / "25_phase7_pair_clinical_endpoints_960.parquet").sort_values("ID").reset_index(drop=True)
    for d in [df20, df21, df24, df25]:
        d["ID"] = d["ID"].astype(str).str.strip()
    df20 = df20.set_index("TAG").loc[df24["TAG"]].reset_index()
    df21 = df21.set_index("TAG").loc[df24["TAG"]].reset_index()
    cohort_ids = set(df24["ID"].unique())


    def parse_rntcnt_days(label: str) -> float:
        if pd.isna(label):
            return np.nan
        s = str(label).strip()
        m_yr = re.search(r"(?i)year\s*(\d+(?:\.\d+)?)", s)
        if m_yr:
            return float(m_yr.group(1)) * 365.25
        m_mo = re.search(r"(?i)(\d+(?:\.\d+)?)\s*[- ]*month", s)
        if m_mo:
            return float(m_mo.group(1)) * 30.4375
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
        if not p.exists():
            return pd.Series(dtype=float)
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
    fu_df["CENSOR_RAW"] = np.maximum(
        np.where((fu_df["DEATH_ANY"] == 1) & fu_df["DEATH_D"].notna(), fu_df["DEATH_D"], max_contact), 30.0
    )

    kr_ev_raw = df24["A3_KR_CONFIRMED"].to_numpy(dtype=int)
    kr_days_raw = pd.to_numeric(df24["A3_KR_DAYS"], errors="coerce").to_numpy(dtype=np.float64)
    censor_k = df24["ID"].map(fu_df["CENSOR_RAW"]).to_numpy(dtype=np.float64)
    dead_k = df24["ID"].map(fu_df["DEATH_ANY"]).to_numpy(dtype=int)

    t_raw_knee = np.where((kr_ev_raw == 1) & np.isfinite(kr_days_raw), kr_days_raw, censor_k)
    st_raw_knee = np.where(kr_ev_raw == 1, 1, np.where(dead_k == 1, 2, 0))
    time_16y = np.minimum(np.maximum(t_raw_knee, 1.0), TAU_MAX)
    status_16y = np.where(t_raw_knee > TAU_MAX, 0, st_raw_knee)

    t1_start = time.perf_counter()


    v00_07 = s07_c[s07_c["MONTHS"] == 0].drop_duplicates("ID").set_index("ID")
    womkp_raw = np.array([
        float(v00_07.loc[r["ID"], f"WOMKP{r['SIDE']}"]) if (r["ID"] in v00_07.index and pd.notna(v00_07.loc[r["ID"], f"WOMKP{r['SIDE']}"])) else np.nan
        for _, r in df24[["ID", "SIDE"]].iterrows()
    ], dtype=np.float64)
    womts_raw = np.array([
        float(v00_07.loc[r["ID"], f"WOMTS{r['SIDE']}"]) if (r["ID"] in v00_07.index and pd.notna(v00_07.loc[r["ID"], f"WOMTS{r['SIDE']}"])) else np.nan
        for _, r in df24[["ID", "SIDE"]].iterrows()
    ], dtype=np.float64)

    age_raw = pd.to_numeric(df24["V00AGE"], errors="coerce").to_numpy(np.float64)
    sex_raw = df24["IS_FEMALE"].to_numpy(np.float64)
    bmi_raw = pd.to_numeric(df24["P01BMI"], errors="coerce").to_numpy(np.float64)
    inj_raw = pd.to_numeric(df24["V00_INJ"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    srg_raw = pd.to_numeric(df24["V00_KSURG"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    side_raw = (df24["SIDE"] == "R").to_numpy(np.float64)
    kl_raw = pd.get_dummies(df24["KL"].astype(int), prefix="KL", drop_first=True, dtype=float).to_numpy()

    X_M1_RAW  = np.column_stack([age_raw, sex_raw, bmi_raw, side_raw, inj_raw, srg_raw, kl_raw])
    X_M1P_RAW = np.column_stack([X_M1_RAW, womkp_raw, womts_raw])
    X_RAW     = df20[feat_cols].to_numpy(np.float64)
    ID_ALL    = df24["ID"].to_numpy()
    SN_ALL    = df24["SERIAL_NUM"].astype(str).to_numpy()

    def impute_in_fold(X_tr, X_va):
        """Impute missing values in the training and validation folds using training-fold medians only."""
        med = np.nanmedian(X_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr_o = np.where(np.isfinite(X_tr), X_tr, med[None, :])
        Xva_o = np.where(np.isfinite(X_va), X_va, med[None, :])
        return Xtr_o, Xva_o

    def fit_ridge_cox(X, t_arr, ev_arr, l2=10.0):
        order = np.argsort(t_arr, kind="mergesort")
        Xs, ts, es = np.asarray(X[order], np.float64), np.asarray(t_arr[order], np.float64), np.asarray(ev_arr[order], int)
        uniq_t, first_idx, inv_idx = np.unique(ts, return_index=True, return_inverse=True)
        d_k = np.bincount(inv_idx, weights=es, minlength=len(uniq_t))
        ev_m = d_k > 0
        ev_f, ev_d = first_idx[ev_m], d_k[ev_m]
        sum_X_ev = Xs[es == 1].sum(axis=0)
        def obj(beta):
            ex = np.exp(np.clip(Xs @ beta, -20.0, 20.0))
            S0_rev = np.cumsum(ex[::-1])[::-1]
            S1_rev = np.cumsum((ex[:, None] * Xs)[::-1], axis=0)[::-1]
            S0_e = np.maximum(S0_rev[ev_f], 1e-12)
            ll = float(np.dot(beta, sum_X_ev) - np.dot(ev_d, np.log(S0_e)))
            grad = sum_X_ev - (ev_d[:, None] * (S1_rev[ev_f] / S0_e[:, None])).sum(axis=0)
            return -ll + 0.5 * l2 * float(np.dot(beta, beta)), -grad + l2 * beta
        beta = minimize(obj, np.zeros(Xs.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 100}).x
        ex = np.exp(np.clip(Xs @ beta, -20.0, 20.0))
        S0_rev = np.cumsum(ex[::-1])[::-1]
        return beta, uniq_t[ev_m], ev_d / np.maximum(S0_rev[ev_f], 1e-12)

    def predict_cs_cox_cif(b1, t1, h01, b2, t2, h02, X_new, horizons):
        e1 = np.exp(np.clip(X_new @ b1, -15.0, 15.0))
        e2 = np.exp(np.clip(X_new @ b2, -15.0, 15.0))
        all_t = np.union1d(t1, t2)
        h1_a = np.zeros_like(all_t); h2_a = np.zeros_like(all_t)
        h1_a[np.searchsorted(all_t, t1)] = h01
        h2_a[np.searchsorted(all_t, t2)] = h02
        H1_prev = np.concatenate([[0.0], np.cumsum(h1_a)[:-1]])
        H2_prev = np.concatenate([[0.0], np.cumsum(h2_a)[:-1]])
        out = {}
        for tau in horizons:
            m = (all_t <= tau) & (h1_a > 0)
            if not np.any(m):
                out[tau] = np.zeros(len(X_new), np.float64)
            else:
                S_prev = np.exp(-(e1[:, None] * H1_prev[None, m] + e2[:, None] * H2_prev[None, m]))
                out[tau] = np.clip(np.sum(S_prev * (e1[:, None] * h1_a[None, m]), axis=1), 0.0, 1.0)
        return out

    def harrell_c_cs(t_arr, st_arr, risk):
        t, st, r = np.asarray(t_arr, np.float64), np.asarray(st_arr, int), np.asarray(risk, np.float64)
        ev_i = np.where(st == 1)[0]
        conc, perm = 0.0, 0.0
        for i in ev_i:
            comp = t > t[i]
            if np.any(comp):
                rc = r[comp]; perm += rc.size
                conc += np.sum(r[i] > rc) + 0.5 * np.sum(r[i] == rc)
        return float(conc / perm) if perm > 0 else np.nan

    def km_censoring_surv(t_arr, st_arr, g_floor=0.05):
        """Standard Kaplan-Meier censoring survival estimate G(t) = P(C > t), with a configurable weight floor g_floor for sensitivity testing."""
        t = np.asarray(t_arr, np.float64)
        c_ev = (np.asarray(st_arr, int) == 0).astype(int)
        order = np.argsort(t, kind="mergesort")
        ts, cs = t[order], c_ev[order]
        uniq_t, f_idx, inv = np.unique(ts, return_index=True, return_inverse=True)
        n_risk = len(ts) - f_idx
        d_c = np.bincount(inv, weights=cs, minlength=len(uniq_t))
        surv = np.cumprod(1.0 - d_c / np.maximum(n_risk, 1.0))
        def eval_G(q, left_limit=False):
            q = np.asarray(q, np.float64)
            idx = np.searchsorted(uniq_t, q, side="left" if left_limit else "right") - 1
            vals = np.where(idx >= 0, surv[np.clip(idx, 0, len(surv) - 1)], 1.0)
            return np.clip(vals, g_floor, 1.0)
        return eval_G

    def ipcw_cr_auc_brier(t_arr, st_arr, p_cif, tau, eval_G):
        t, st, p = np.asarray(t_arr, np.float64), np.asarray(st_arr, int), np.asarray(p_cif, np.float64)
        G_tm = eval_G(t, left_limit=True)
        G_tau = float(eval_G(np.array([tau]), left_limit=False)[0])
        is_case = (t <= tau) & (st == 1)
        is_comp = (t <= tau) & (st == 2)
        is_free = (t > tau)
        w = np.zeros(len(t), np.float64)
        w[is_case] = 1.0 / G_tm[is_case]
        w[is_comp] = 1.0 / G_tm[is_comp]
        w[is_free] = 1.0 / G_tau
        brier = float(np.sum(w * (is_case.astype(np.float64) - p) ** 2) / len(t))
        i_pos, i_neg = np.where(is_case)[0], np.where(is_comp | is_free)[0]
        if len(i_pos) == 0 or len(i_neg) == 0:
            return np.nan, brier
        p_pos, w_pos, p_neg, w_neg = p[i_pos], w[i_pos], p[i_neg], w[i_neg]
        num = sum(wp * np.sum(w_neg * ((pp > p_neg).astype(np.float64) + 0.5 * (pp == p_neg))) for pp, wp in zip(p_pos, w_pos))
        den = float(np.sum(w_pos) * np.sum(w_neg))
        return float(num / den) if den > 0 else np.nan, brier

    def wolbers_ipcw_c(t_arr, st_arr, risk, tau_trunc, eval_G):
        """Wolbers (2014) IPCW competing-risk C-index, strictly aligning the prediction horizon with the truncation horizon tau_trunc."""
        t, st, r = np.asarray(t_arr, np.float64), np.asarray(st_arr, int), np.asarray(risk, np.float64)
        G_tm = eval_G(t, left_limit=True)
        ev_i = np.where((st == 1) & (t <= tau_trunc))[0]
        num, den = 0.0, 0.0
        for i in ev_i:
            ti, ri, gi = t[i], r[i], G_tm[i]
            mA = t > ti
            if np.any(mA):
                wA = 1.0 / (gi * gi); den += wA * np.sum(mA)
                num += wA * (np.sum(ri > r[mA]) + 0.5 * np.sum(ri == r[mA]))
            mB = (st == 2) & (t <= ti)
            if np.any(mB):
                wB = 1.0 / (gi * G_tm[mB]); den += float(np.sum(wB))
                num += float(np.sum(wB * ((ri > r[mB]).astype(np.float64) + 0.5 * (ri == r[mB]))))
        return float(num / den) if den > 0 else np.nan

    def prune_corr(X_std, ranked, max_keep, thr=0.85):
        kept = []; n = float(X_std.shape[0])
        for j in ranked:
            if not kept or float(np.max(np.abs(X_std[:, kept].T @ X_std[:, int(j)]) / n)) < thr:
                kept.append(int(j))
            if len(kept) >= max_keep:
                break
        return np.array(kept, dtype=int)

    def build_cox_block_sig(X_tr, t_tr, st_tr, grp_tr, X_va, k_grid, l2_grid=(5.0, 25.0, 100.0, 300.0), corr_thr=0.85):
        ev1 = (st_tr == 1).astype(int)
        k_list = sorted(set(min(k, X_tr.shape[1]) for k in k_grid))
        max_k = max(k_list)
        in_folds = list(StratifiedGroupKFold(n_splits=4).split(X_tr, ev1, grp_tr))
        cache = []
        for itr, iva in in_folds:
            xtr_i, xva_i = impute_in_fold(X_tr[itr], X_tr[iva])
            sc = StandardScaler()
            xtr = np.clip(sc.fit_transform(xtr_i), -5.0, 5.0)
            xva = np.clip(sc.transform(xva_i), -5.0, 5.0)
            yt = ev1[itr]
            m1, m0 = xtr[yt == 1].mean(0), xtr[yt == 0].mean(0)
            v1, v0 = xtr[yt == 1].var(0) + 1e-8, xtr[yt == 0].var(0) + 1e-8
            rk = np.argsort(np.abs(m1 - m0) / np.sqrt(v1 / max(1, yt.sum()) + v0 / max(1, (yt == 0).sum())))[::-1]
            pr = prune_corr(xtr, rk[:min(len(rk), max(max_k * 5, 160))], max_k, corr_thr)
            cache.append((itr, iva, xtr, xva, pr))
        best_c, best_cfg, best_oof = -1.0, (k_list[0], l2_grid[1]), np.zeros(len(t_tr))
        for k in k_list:
            for l2 in l2_grid:
                oof = np.zeros(len(t_tr))
                for itr, iva, xtr, xva, pr in cache:
                    sel = pr[:min(k, len(pr))]
                    b, _, _ = fit_ridge_cox(xtr[:, sel], t_tr[itr], ev1[itr], l2=l2)
                    oof[iva] = xva[:, sel] @ b
                cv = harrell_c_cs(t_tr, st_tr, oof)
                if cv > best_c:
                    best_c, best_cfg, best_oof = cv, (k, l2), oof
        xtr_f_i, xva_f_i = impute_in_fold(X_tr, X_va)
        sc_f = StandardScaler()
        xtr_f = np.clip(sc_f.fit_transform(xtr_f_i), -5.0, 5.0)
        xva_f = np.clip(sc_f.transform(xva_f_i), -5.0, 5.0)
        m1, m0 = xtr_f[ev1 == 1].mean(0), xtr_f[ev1 == 0].mean(0)
        v1, v0 = xtr_f[ev1 == 1].var(0) + 1e-8, xtr_f[ev1 == 0].var(0) + 1e-8
        rk_f = np.argsort(np.abs(m1 - m0) / np.sqrt(v1 / max(1, ev1.sum()) + v0 / max(1, (ev1 == 0).sum())))[::-1]
        pr_f = prune_corr(xtr_f, rk_f[:min(len(rk_f), max(best_cfg[0] * 5, 160))], best_cfg[0], corr_thr)
        bf, _, _ = fit_ridge_cox(xtr_f[:, pr_f], t_tr, ev1, l2=best_cfg[1])
        return best_oof, xva_f[:, pr_f] @ bf

    def fit_predict_cs_cox_infold(Z_tr_list, t_tr, st_tr, grp_tr, Z_va_list, horizons=(TAU_10Y, TAU_15Y, TAU_MAX)):
        Xtr_raw, Xva_raw = np.column_stack(Z_tr_list), np.column_stack(Z_va_list)
        ev1, ev2 = (st_tr == 1).astype(int), (st_tr == 2).astype(int)
        in_folds = list(StratifiedGroupKFold(n_splits=4).split(Xtr_raw, ev1, grp_tr))
        best_c, best_l2 = -1.0, 5.0
        for l2 in (0.5, 2.0, 10.0, 30.0):
            oof = np.zeros(len(t_tr))
            for itr, iva in in_folds:
                xti, xvi = impute_in_fold(Xtr_raw[itr], Xtr_raw[iva])
                sc_i = StandardScaler()
                xts = np.clip(sc_i.fit_transform(xti), -5.0, 5.0)
                xvs = np.clip(sc_i.transform(xvi), -5.0, 5.0)
                b, _, _ = fit_ridge_cox(xts, t_tr[itr], ev1[itr], l2=l2)
                oof[iva] = xvs @ b
            cv = harrell_c_cs(t_tr, st_tr, oof)
            if cv > best_c:
                best_c, best_l2 = cv, l2
        xtr_f, xva_f = impute_in_fold(Xtr_raw, Xva_raw)
        sc = StandardScaler()
        xtr_s = np.clip(sc.fit_transform(xtr_f), -5.0, 5.0)
        xva_s = np.clip(sc.transform(xva_f), -5.0, 5.0)
        b1, t1, h01 = fit_ridge_cox(xtr_s, t_tr, ev1, l2=best_l2)
        b2, t2, h02 = fit_ridge_cox(xtr_s, t_tr, ev2, l2=10.0)
        cifs = predict_cs_cox_cif(b1, t1, h01, b2, t2, h02, xva_s, horizons)
        return xva_s @ b1, cifs[TAU_10Y], cifs[TAU_15Y], cifs[TAU_MAX]

    def run_cox_scheme(scheme="CV5"):
        m_keys = ["M1", "M2", "M3", "M1+", "M2+", "M3+"]
        out = {k: {"lp": np.zeros(len(df24)), "cif10": np.zeros(len(df24)), "cif15": np.zeros(len(df24)), "cif16": np.zeros(len(df24))} for k in m_keys}
        ev1 = (status_16y == 1).astype(int)
        folds = list(StratifiedGroupKFold(n_splits=5).split(X_M1_RAW, ev1, ID_ALL)) if scheme == "CV5" else \
                [(np.where(SN_ALL != sn)[0], np.where(SN_ALL == sn)[0]) for sn in SCAN_LIST]
        for tri, vai in folds:
            assert set(ID_ALL[tri]).isdisjoint(set(ID_ALL[vai]))
            c_oof, c_va = build_cox_block_sig(X_RAW[tri][:, idx_C], time_16y[tri], status_16y[tri], ID_ALL[tri], X_RAW[vai][:, idx_C], (8, 20, 42), corr_thr=0.90)
            b_oof, b_va = build_cox_block_sig(X_RAW[tri][:, idx_B], time_16y[tri], status_16y[tri], ID_ALL[tri], X_RAW[vai][:, idx_B], (12, 30, 60), corr_thr=0.85)
            for mk, Ztr, Zva in [
                ("M1",  [X_M1_RAW[tri]], [X_M1_RAW[vai]]),
                ("M2",  [X_M1_RAW[tri], c_oof[:, None]], [X_M1_RAW[vai], c_va[:, None]]),
                ("M3",  [X_M1_RAW[tri], c_oof[:, None], b_oof[:, None]], [X_M1_RAW[vai], c_va[:, None], b_va[:, None]]),
                ("M1+", [X_M1P_RAW[tri]], [X_M1P_RAW[vai]]),
                ("M2+", [X_M1P_RAW[tri], c_oof[:, None]], [X_M1P_RAW[vai], c_va[:, None]]),
                ("M3+", [X_M1P_RAW[tri], c_oof[:, None], b_oof[:, None]], [X_M1P_RAW[vai], c_va[:, None], b_va[:, None]]),
            ]:
                lp, p10, p15, p16 = fit_predict_cs_cox_infold(Ztr, time_16y[tri], status_16y[tri], ID_ALL[tri], Zva)
                out[mk]["lp"][vai], out[mk]["cif10"][vai], out[mk]["cif15"][vai], out[mk]["cif16"][vai] = lp, p10, p15, p16
        return out

    cox_cv5  = run_cox_scheme("CV5")
    cox_iecv = run_cox_scheme("LOSO")
    eval_G_05 = km_censoring_surv(time_16y, status_16y, g_floor=0.05)

    iecv_rows = []
    for mk in ["M1", "M2", "M3", "M1+", "M2+", "M3+"]:
        d_cv, d_lo = cox_cv5[mk], cox_iecv[mk]
        site_cs = [harrell_c_cs(time_16y[SN_ALL == sn], status_16y[SN_ALL == sn], d_lo["lp"][SN_ALL == sn]) for sn in SCAN_LIST]
        a10_lo, _ = ipcw_cr_auc_brier(time_16y, status_16y, d_lo["cif10"], TAU_10Y, eval_G_05)
        a15_lo, bs15_lo = ipcw_cr_auc_brier(time_16y, status_16y, d_lo["cif15"], TAU_15Y, eval_G_05)
        a15_cv, _ = ipcw_cr_auc_brier(time_16y, status_16y, d_cv["cif15"], TAU_15Y, eval_G_05)
        iecv_rows.append({
            "MODEL": mk,
            "CV5_CS_C (InFold-Imp)": round(harrell_c_cs(time_16y, status_16y, d_cv["lp"]), 3),
            "CV5_IPCW_AUC15": round(a15_cv, 3),
            "IECV_POOLED_CS_C": round(harrell_c_cs(time_16y, status_16y, d_lo["lp"]), 3),
            "IECV_WOLBERS_C15": round(wolbers_ipcw_c(time_16y, status_16y, d_lo["cif15"], TAU_15Y, eval_G_05), 3),
            "IECV_IPCW_AUC10": round(a10_lo, 3),
            "IECV_IPCW_AUC15": round(a15_lo, 3),
            "IECV_BS15": round(bs15_lo, 4),
            "IECV_4SITE_MEAN±SD": f"{np.mean(site_cs):.3f} ± {np.std(site_cs, ddof=1):.3f}",
            "PER_SCANNER_C (74/75/76/79)": "/".join(f"{v:.3f}" for v in site_cs),
        })
    df_iecv_cox = pd.DataFrame(iecv_rows)


    ipcw_sens_rows = []
    d_m3p = cox_cv5["M3+"]
    for gf in (0.05, 0.01, 0.005):
        eG = km_censoring_surv(time_16y, status_16y, g_floor=gf)
        a10, bs10 = ipcw_cr_auc_brier(time_16y, status_16y, d_m3p["cif10"], TAU_10Y, eG)
        a15, bs15 = ipcw_cr_auc_brier(time_16y, status_16y, d_m3p["cif15"], TAU_15Y, eG)
        wc15_aligned = wolbers_ipcw_c(time_16y, status_16y, d_m3p["cif15"], TAU_15Y, eG)
        wc16_aligned = wolbers_ipcw_c(time_16y, status_16y, d_m3p["cif16"], TAU_MAX, eG)
        wc16_lp      = wolbers_ipcw_c(time_16y, status_16y, d_m3p["lp"],    TAU_MAX, eG)
        g_min_obs    = float(np.min(eG(time_16y[time_16y < TAU_MAX], left_limit=True)))
        ipcw_sens_rows.append({
            "MODEL": "M3+ (5-Fold CV)", "G_FLOOR": gf, "OBS_MIN_G_USED": round(g_min_obs, 4),
            "IPCW_AUC10": round(a10, 4), "IPCW_BS10": round(bs10, 4),
            "IPCW_AUC15": round(a15, 4), "IPCW_BS15": round(bs15, 4),
            "WOLBERS_C_15Y (CIF15@15y)": round(wc15_aligned, 4),
            "WOLBERS_C_16Y (CIF16@16y)": round(wc16_aligned, 4),
            "WOLBERS_C_16Y (LP@16y)":    round(wc16_lp, 4),
        })
    df_ipcw_sens = pd.DataFrame(ipcw_sens_rows)

    print(f"=== PART 1A. Cause-specific Cox with strict within-fold imputation: five-fold CV & frozen four-scanner IECV for cross-scanner generalizability ({time.perf_counter()-t1_start:.1f}s) ===")
    display(df_iecv_cox)
    print("\n=== PART 1B. Exact IPCW time-horizon alignment (CIF15@15y / CIF16@16y) and G(t) weight floor sensitivity ===")
    display(df_ipcw_sens)

    bilat_ids = df25["ID"].tolist()
    sub21 = df21[df21["ID"].isin(bilat_ids)]
    sd_k = np.where(sub21[feat_cols].std(ddof=1).to_numpy() > 1e-12, sub21[feat_cols].std(ddof=1).to_numpy(), 1.0)
    dZ_960 = ((sub21[sub21["SIDE"] == "L"].set_index("ID").loc[bilat_ids][feat_cols].to_numpy(np.float64)
             - sub21[sub21["SIDE"] == "R"].set_index("ID").loc[bilat_ids][feat_cols].to_numpy(np.float64)) / sd_k[None, :])

    def fit_1to1_clogit_or(x_vec, y_bin):
        X = np.column_stack([np.ones(len(y_bin)), x_vec])
        b = np.array([np.log(np.clip(y_bin.mean(), 1e-3, 1-1e-3) / (1 - np.clip(y_bin.mean(), 1e-3, 1-1e-3))), 0.0])
        for _ in range(25):
            mu = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -20, 20)))
            w = np.maximum(mu * (1 - mu), 1e-9)
            step = np.linalg.lstsq((X.T * w) @ X + 1e-7 * np.eye(2), X.T @ (y_bin - mu), rcond=None)[0]
            b += np.clip(step, -2.0, 2.0)
            if np.max(np.abs(step)) < 1e-7:
                break
        mu = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -20, 20)))
        cov = np.linalg.pinv((X.T * np.maximum(mu * (1 - mu), 1e-9)) @ X)
        se1 = float(np.sqrt(max(cov[1, 1], 1e-16)))
        z1 = b[1] / se1
        p1 = float(2.0 * stats.norm.sf(abs(z1)))
        return float(np.exp(b[1])), float(np.exp(b[1] - 1.96 * se1)), float(np.exp(b[1] + 1.96 * se1)), float(z1), p1


    jlong = pd.read_parquet(CLEAN_DIR / "03_oai_longitudinal_jsw_long.parquet")
    cols_u = {c.upper(): c for c in jlong.columns}
    id_jc, sd_jc = cols_u["ID"], cols_u["SIDE"]
    m_jc = cols_u.get("MONTHS", cols_u.get("VISIT_NUM"))
    jsw_jc = next(c for c in jlong.columns if "MCMJSW" in c.upper())
    jlong[id_jc] = jlong[id_jc].astype(str).str.strip()
    jlong["_S"] = jlong[sd_jc].astype(str).str.strip().str.upper().str[0].map({"1": "R", "2": "L", "R": "R", "L": "L"})
    jlong["_M"] = pd.to_numeric(jlong[m_jc], errors="coerce")
    jlong["_V"] = pd.to_numeric(jlong[jsw_jc], errors="coerce")

    arm1_mask_all = ((df25["ARM1_STRUCT_COX_48M"] == 1) & df25["ARM1_STRUCT_COX_SIDE"].isin(["L", "R"])).to_numpy()
    arm1_ids = set(df25.loc[arm1_mask_all, "ID"])
    jsub = jlong[jlong[id_jc].isin(arm1_ids) & jlong["_V"].notna() & (jlong["_M"] <= 48)].copy()


    max_m_lr = jsub.groupby([id_jc, "_S"])["_M"].max().unstack()
    v00_jsw = jsub[jsub["_M"] == 0].groupby([id_jc, "_S"])["_V"].first()
    jsub["_V00"] = jsub.set_index([id_jc, "_S"]).index.map(v00_jsw)
    jsub["_DELTA"] = jsub["_V"] - jsub["_V00"]
    ev_m_lr = jsub[(jsub["_M"] > 0) & (jsub["_DELTA"] <= -0.7)].groupby([id_jc, "_S"])["_M"].min().unstack()

    arm1_sym_mask = np.zeros(len(df25), dtype=bool)
    arm1_atrisk_mask = np.zeros(len(df25), dtype=bool)
    n_ctrl_not_at_risk_a1 = 0
    for i in np.where(arm1_mask_all)[0]:
        sid = df25.iloc[i]["ID"]
        cs = df25.iloc[i]["ARM1_STRUCT_COX_SIDE"]
        ct = "R" if cs == "L" else "L"
        mL = max_m_lr.loc[sid, "L"] if (sid in max_m_lr.index and pd.notna(max_m_lr.loc[sid, "L"])) else np.nan
        mR = max_m_lr.loc[sid, "R"] if (sid in max_m_lr.index and pd.notna(max_m_lr.loc[sid, "R"])) else np.nan
        if pd.notna(mL) and pd.notna(mR) and (mL == mR):
            arm1_sym_mask[i] = True
        ev_case = ev_m_lr.loc[sid, cs] if (sid in ev_m_lr.index and cs in ev_m_lr.columns and pd.notna(ev_m_lr.loc[sid, cs])) else np.nan
        m_ctrl = mR if cs == "L" else mL
        if pd.notna(ev_case) and pd.notna(m_ctrl) and (m_ctrl >= ev_case):
            arm1_atrisk_mask[i] = True
        elif pd.isna(ev_case) and pd.notna(mL) and pd.notna(mR) and (mL == mR):
            arm1_atrisk_mask[i] = True
        else:
            n_ctrl_not_at_risk_a1 += 1


    arm3_orig_mask = ((df25["ARM3_KR_STRAT_COX_16Y"] == 1) & df25["ARM3_KR_FIRST_SIDE"].isin(["L", "R"])).to_numpy()
    krL_p = pd.to_numeric(df25["KR_DAYS_CONF_L"], errors="coerce").to_numpy(np.float64)
    krR_p = pd.to_numeric(df25["KR_DAYS_CONF_R"], errors="coerce").to_numpy(np.float64)
    cen_p = df25["ID"].map(fu_df["CENSOR_RAW"]).to_numpy(np.float64)

    eL_16 = np.isfinite(krL_p) & (krL_p <= TAU_MAX)
    eR_16 = np.isfinite(krR_p) & (krR_p <= TAU_MAX)
    tL_16 = np.where(eL_16, krL_p, np.minimum(cen_p, TAU_MAX))
    tR_16 = np.where(eR_16, krR_p, np.minimum(cen_p, TAU_MAX))

    arm3_strict16_mask = np.zeros(len(df25), dtype=bool)
    arm3_strict16_side = np.full(len(df25), "", dtype=object)
    n_a3_ctrl_viol = 0
    for i in range(len(df25)):
        if eL_16[i] and (not eR_16[i]):
            arm3_strict16_mask[i] = True; arm3_strict16_side[i] = "L"
            if tR_16[i] < tL_16[i]: n_a3_ctrl_viol += 1
        elif eR_16[i] and (not eL_16[i]):
            arm3_strict16_mask[i] = True; arm3_strict16_side[i] = "R"
            if tL_16[i] < tR_16[i]: n_a3_ctrl_viol += 1
        elif eL_16[i] and eR_16[i] and (tL_16[i] != tR_16[i]):
            arm3_strict16_mask[i] = True
            arm3_strict16_side[i] = "L" if tL_16[i] < tR_16[i] else "R"

    print(f"\n=== PART 2A. Matched-pair risk-set integrity audit ===")
    print(f"  Arm 1 (48M JSW): Original={int(arm1_mask_all.sum())} pairs | Fully symmetric bilateral 48M follow-up={int(arm1_sym_mask.sum())} pairs ({arm1_sym_mask.sum()/arm1_mask_all.sum()*100:.1f}%) | Contralateral knee confirmed at risk at first collapse={int(arm1_atrisk_mask.sum())} pairs (contralateral knee not at risk={n_ctrl_not_at_risk_a1} pairs)")
    print(f"  Arm 3 (16Y KR) : Original={int(arm3_orig_mask.sum())} pairs | After strict ≤16.0-year truncation={int(arm3_strict16_mask.sum())} pairs (truncation removed {int(arm3_orig_mask.sum()-arm3_strict16_mask.sum())} pairs) | Contralateral knee not at risk at first replacement={n_a3_ctrl_viol} pairs")

    riskset_rows = []
    for arm_tag, cohort_lbl, msk, y_vec, feats in [
        ("Arm 1", f"All Pairs (n={int(arm1_mask_all.sum())})",      arm1_mask_all,      (df25["ARM1_STRUCT_COX_SIDE"] == "L").to_numpy(float),
         [("MedTib ThC_P10 (Block C)", "C__DESS__morph__MedTib__cart__ThC_P10_mm"),
          ("MedMen Extrusion (Block C)", "C__DESS__morph__MedMen__men__extrusion_mm"),
          ("DESS LoG2 MedFem_5_10 (Block A)", "A__DESS__log-sigma-2-0-mm-3D__MedFem_5_10__glszm__GrayLevelNonUniformity")]),
        ("Arm 1", f"Symmetric FU (n={int(arm1_sym_mask.sum())})",   arm1_sym_mask,      (df25["ARM1_STRUCT_COX_SIDE"] == "L").to_numpy(float),
         [("MedTib ThC_P10 (Block C)", "C__DESS__morph__MedTib__cart__ThC_P10_mm"),
          ("MedMen Extrusion (Block C)", "C__DESS__morph__MedMen__men__extrusion_mm"),
          ("DESS LoG2 MedFem_5_10 (Block A)", "A__DESS__log-sigma-2-0-mm-3D__MedFem_5_10__glszm__GrayLevelNonUniformity")]),
        ("Arm 1", f"Ctrl At-Risk (n={int(arm1_atrisk_mask.sum())})",arm1_atrisk_mask,   (df25["ARM1_STRUCT_COX_SIDE"] == "L").to_numpy(float),
         [("MedTib ThC_P10 (Block C)", "C__DESS__morph__MedTib__cart__ThC_P10_mm"),
          ("MedMen Extrusion (Block C)", "C__DESS__morph__MedMen__men__extrusion_mm"),
          ("DESS LoG2 MedFem_5_10 (Block A)", "A__DESS__log-sigma-2-0-mm-3D__MedFem_5_10__glszm__GrayLevelNonUniformity")]),
        ("Arm 3", f"Original (n={int(arm3_orig_mask.sum())})",      arm3_orig_mask,     (df25["ARM3_KR_FIRST_SIDE"] == "L").to_numpy(float),
         [("MedTib ThC_P10 (Block C)", "C__DESS__morph__MedTib__cart__ThC_P10_mm"),
          ("MedTib 0-5 BML Vol (Block B)", "B__SAG__native__MedTib_0_5__bml__vol_z2_mL"),
          ("DESS LoG1 MedFem_5_10 (Block A)", "A__DESS__log-sigma-1-0-mm-3D__MedFem_5_10__gldm__DependenceEntropy")]),
        ("Arm 3", f"Strict ≤16.0y (n={int(arm3_strict16_mask.sum())})", arm3_strict16_mask, (arm3_strict16_side == "L").astype(float),
         [("MedTib ThC_P10 (Block C)", "C__DESS__morph__MedTib__cart__ThC_P10_mm"),
          ("MedTib 0-5 BML Vol (Block B)", "B__SAG__native__MedTib_0_5__bml__vol_z2_mL"),
          ("DESS LoG1 MedFem_5_10 (Block A)", "A__DESS__log-sigma-1-0-mm-3D__MedFem_5_10__gldm__DependenceEntropy")]),
    ]:
        for flbl, fcol in feats:
            o, lo, hi, z, p = fit_1to1_clogit_or(dZ_960[msk, col_idx[fcol]], y_vec[msk])
            riskset_rows.append({
                "ARM": arm_tag, "COHORT_DEF": cohort_lbl, "BIOMARKER": flbl,
                "OR/HR (95% CI)": f"{o:.2f} ({lo:.2f}–{hi:.2f})", "Z": round(z, 2), "P_VALUE": f"{p:.2e}",
            })
    df_riskset = pd.DataFrame(riskset_rows)
    print("\n=== PART 2B. Arm 1 & Arm 3 risk-set sensitivity checks (SIDE-adjusted 1:1 matched conditional regression) ===")
    display(df_riskset)

    t3_start = time.perf_counter()
    sh_B = fdict[(fdict["BLOCK"] == "B") & (fdict["DEPTH"] == "0_5mm") & (fdict["IMAGE_TYPE"] != "qc")]["FEATURE_NAME"].tolist()
    dp_B = [c.replace("_0_5__", "_5_10__") for c in sh_B]
    dZ_B_both = np.hstack([dZ_960[:, [col_idx[c] for c in sh_B]], dZ_960[:, [col_idx[c] for c in dp_B]]]).astype(np.float32)

    def fast_clogit_beta_z_f32(X_m, y_m, n_iter=5, l2_b1=0.5):
        """Vectorized 1:1 conditional regression with mild ridge stabilization (l2=0.5 to prevent quasi-separation for rare cyst features), returning both |log-OR| and |Z|."""
        p_bar = np.float32(np.clip(y_m.mean(), 1e-4, 1.0 - 1e-4))
        b0 = np.full(X_m.shape[1], np.log(p_bar / (1.0 - p_bar)), dtype=np.float32)
        b1 = np.zeros(X_m.shape[1], dtype=np.float32)
        yc = y_m[:, None]
        l2 = np.float32(l2_b1)
        for _ in range(n_iter):
            p = 1.0 / (1.0 + np.exp(-np.clip(b0[None, :] + b1[None, :] * X_m, -15.0, 15.0)))
            w = np.maximum(p * (1.0 - p), np.float32(1e-7))
            r = yc - p
            g0 = r.sum(0); g1 = (r * X_m).sum(0) - l2 * b1
            h00 = w.sum(0); h01 = (w * X_m).sum(0); h11 = (w * X_m * X_m).sum(0) + l2
            det = np.maximum(h00 * h11 - h01 * h01, np.float32(1e-9))
            b0 += np.clip((h11 * g0 - h01 * g1) / det, -2.0, 2.0)
            b1 += np.clip((-h01 * g0 + h00 * g1) / det, -2.0, 2.0)
        p = 1.0 / (1.0 + np.exp(-np.clip(b0[None, :] + b1[None, :] * X_m, -15.0, 15.0)))
        w = np.maximum(p * (1.0 - p), np.float32(1e-7))
        h00 = w.sum(0); h01 = (w * X_m).sum(0); h11 = (w * X_m * X_m).sum(0) + l2
        se1 = np.sqrt(h00 / np.maximum(h00 * h11 - h01 * h01, np.float32(1e-9)))
        return np.abs(b1), np.abs(b1 / se1)


    arm_m_b = {
        "Arm4":       ((df25["ARM4_CROSS_PAIN_0_VS_GE3"] == 1) & df25["ARM4_PAIN_SIDE"].isin(["L", "R"])).to_numpy(),
        "Arm1":       arm1_mask_all,
        "Arm1_Sym":   arm1_sym_mask,
        "OARSI":      ((df25["OARSI_JSN_DISCORDANT"] == 1) & df25["OARSI_JSN_PROG_SIDE"].isin(["L", "R"])).to_numpy(),
        "Arm3_16y":   arm3_strict16_mask,
    }
    arm_y_b = {
        "Arm4":       (df25["ARM4_PAIN_SIDE"] == "L").to_numpy(np.float32),
        "Arm1":       (df25["ARM1_STRUCT_COX_SIDE"] == "L").to_numpy(np.float32),
        "Arm1_Sym":   (df25["ARM1_STRUCT_COX_SIDE"] == "L").to_numpy(np.float32),
        "OARSI":      (df25["OARSI_JSN_PROG_SIDE"] == "L").to_numpy(np.float32),
        "Arm3_16y":   (arm3_strict16_side == "L").astype(np.float32),
    }

    obs_b, obs_z = {}, {}
    for k in arm_m_b:
        bv, zv = fast_clogit_beta_z_f32(dZ_B_both[arm_m_b[k]], arm_y_b[k][arm_m_b[k]], n_iter=7)
        obs_b[k] = float(bv[:90].mean() - bv[90:].mean())
        obs_z[k] = float(zv[:90].mean() - zv[90:].mean())

    N_SYNC = 1000
    rng_s = np.random.default_rng(2026)
    boot_b = {k: np.empty(N_SYNC) for k in arm_m_b}
    boot_z = {k: np.empty(N_SYNC) for k in arm_m_b}
    for bi in range(N_SYNC):
        idx_960 = rng_s.integers(0, 960, size=960)
        for k in arm_m_b:
            sel = idx_960[arm_m_b[k][idx_960]]
            bv, zv = fast_clogit_beta_z_f32(dZ_B_both[sel], arm_y_b[k][sel], n_iter=5)
            boot_b[k][bi] = float(bv[:90].mean() - bv[90:].mean())
            boot_z[k][bi] = float(zv[:90].mean() - zv[90:].mean())

    b_rows = []
    for k, lbl in [
        ("Arm4",     "Arm 4: Pain Dissociation (n=310)"),
        ("Arm1",     f"Arm 1: 48M JSW All (n={int(arm1_mask_all.sum())})"),
        ("Arm1_Sym", f"Arm 1: 48M JSW Sym-FU (n={int(arm1_sym_mask.sum())})"),
        ("OARSI",    "External: OARSI JSN (n=227)"),
        ("Arm3_16y", f"Arm 3: Strict ≤16.0y KR (n={int(arm3_strict16_mask.sum())})"),
    ]:
        blo, bhi = np.percentile(boot_b[k], [2.5, 97.5])
        pb = max(float(2.0 * min(np.mean(boot_b[k] <= 0), np.mean(boot_b[k] >= 0))), 1.0 / N_SYNC)
        zlo, zhi = np.percentile(boot_z[k], [2.5, 97.5])
        pz = max(float(2.0 * min(np.mean(boot_z[k] <= 0), np.mean(boot_z[k] >= 0))), 1.0 / N_SYNC)
        b_rows.append({
            "TARGET": lbl,
            "Δ|log-OR| (95% Sync-Boot CI)": f"{obs_b[k]:+.3f} ({blo:+.3f} to {bhi:+.3f})", "P_logOR": round(pb, 4), "HOLM_P_logOR": "—",
            "Δ|Z| (95% Sync-Boot CI)":      f"{obs_z[k]:+.3f} ({zlo:+.3f} to {zhi:+.3f})", "P_Z": round(pz, 4), "HOLM_P_Z": "—",
        })


    cross_specs = [("Arm4", "Arm3_16y", "Cross-Arm: Arm 4 minus Arm 3 (≤16y)"),
                   ("Arm4", "Arm1",     "Cross-Arm: Arm 4 minus Arm 1 (All)")]
    raw_pb, raw_pz, c_tmp = [], [], []
    for k1, k2, lbl in cross_specs:
        db_o, db_a = obs_b[k1] - obs_b[k2], boot_b[k1] - boot_b[k2]
        dz_o, dz_a = obs_z[k1] - obs_z[k2], boot_z[k1] - boot_z[k2]
        blo, bhi = np.percentile(db_a, [2.5, 97.5])
        zlo, zhi = np.percentile(dz_a, [2.5, 97.5])
        pb = max(float(2.0 * min(np.mean(db_a <= 0), np.mean(db_a >= 0))), 1.0 / N_SYNC)
        pz = max(float(2.0 * min(np.mean(dz_a <= 0), np.mean(dz_a >= 0))), 1.0 / N_SYNC)
        raw_pb.append(pb); raw_pz.append(pz)
        c_tmp.append((lbl, db_o, blo, bhi, pb, dz_o, zlo, zhi, pz))

    holm_pb, holm_pz = holm_adjust(raw_pb), holm_adjust(raw_pz)
    for (lbl, db_o, blo, bhi, pb, dz_o, zlo, zhi, pz), hpb, hpz in zip(c_tmp, holm_pb, holm_pz):
        b_rows.append({
            "TARGET": lbl,
            "Δ|log-OR| (95% Sync-Boot CI)": f"{db_o:+.3f} ({blo:+.3f} to {bhi:+.3f})", "P_logOR": round(pb, 4), "HOLM_P_logOR": round(float(hpb), 4),
            "Δ|Z| (95% Sync-Boot CI)":      f"{dz_o:+.3f} ({zlo:+.3f} to {zhi:+.3f})", "P_Z": round(pz, 4), "HOLM_P_Z": round(float(hpz), 4),
        })

    df_blockb_es = pd.DataFrame(b_rows)
    print(f"\n=== PART 3. Block B synchronized cross-arm check in 960 pairs: sample-size-independent Δ|log-OR| vs Δ|Z| + Holm correction ({time.perf_counter()-t3_start:.1f}s) ===")
    display(df_blockb_es)

    for base in [P7_DIR, CLEAN_DIR]:
        atomic_save(df_iecv_cox,  base / "table_final_5_cscox_4site_iecv.csv")
        atomic_save(df_ipcw_sens, base / "table_final_6_ipcw_alignment_floor_sens.csv")
        atomic_save(df_riskset,   base / "table_final_7_arm1_arm3_riskset_sens.csv")
        atomic_save(df_blockb_es, base / "table_final_8_blockb_logOR_holm_verif.csv")

# figure6: source P10A-B036
if _stage == 'figure6':
    # Publication Edition V2.1 | 7.00 x 4.90 inches | read-only frozen-source audit
    # Outputs: EPS + PDF + SVG + 1200 dpi RGB LZW-TIFF + 300 dpi Preview PNG
    # Audit  : Existing OOF reuse; optional unchanged Cell 18 replication; prior-run rounded anchors
    import io
    import json
    import hashlib
    from datetime import datetime
    import re
    import time
    import warnings
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from PIL import Image
    from scipy.optimize import minimize
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler

    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D


    t0 = time.perf_counter()

    # ------------------------------------------------------------------------------

    # ------------------------------------------------------------------------------
    BASE = Path(os.environ["OAI_ROOT"])
    CMT = BASE / "cleaned_master_tables"
    OUTC_DIR = BASE / "Outcomes_ASCII"
    CLIN_DIR = BASE / "AllClinical_ASCII"
    FIG_OUT = BASE / "Radiology_20261207" / "fig_20261209"
    TAB_OUT = BASE / "Radiology_20261207" / "table_20261209"
    # Default: reuse the previous run's exact OOF predictions; never overwrite them.
    OOF_SOURCE = TAB_OUT / "fig6_cscox_16y_oof_preds_audit.csv"
    ALLOW_REFIT_IF_MISSING = False  # explicitly opt in only if original OOF is unavailable
    EXPORT_DPI = 1200
    RUN_DIR = FIG_OUT / ("Figure6_V2.1_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    INTERNAL = RUN_DIR / "INTERNAL_DO_NOT_SUBMIT"
    RUN_DIR.mkdir(parents=True, exist_ok=False)
    INTERNAL.mkdir()


    TAU_10Y = 10.0 * 365.25   # 3,652.5 days
    TAU_15Y = 15.0 * 365.25   # 5,478.75 days
    TAU_MAX = 16.0 * 365.25   # 5,844.0 days

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#334155",
        "xtick.color": "#1F2937",
        "ytick.color": "#1F2937",
        "text.color": "#1F2937",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.framealpha": 1.0,
    })


    COL_LOW     = "#537FA8"   
    COL_INT     = "#C69A60"   
    COL_HIGH    = "#B24A38"   
    COL_M3      = "#368D83"   
    COL_M3_DARK = "#25665F"
    COL_M3_ERR  = "#7BB8B0"   
    COL_HIST    = "#C5E0DC"   
    COL_TEXT    = "#1F2937"
    COL_MUTED   = "#5A6577"
    COL_GRID    = "#E5E7EB"
    COL_REF     = "#9CA3AF"

    # ------------------------------------------------------------------------------

    # ------------------------------------------------------------------------------
    fdict = pd.read_csv(CMT / "20_oai_v00_tier1_2_radiomics_5808_feature_dict.csv")
    cols_C = fdict.loc[fdict["BLOCK"] == "C", "FEATURE_NAME"].tolist()
    cols_B = fdict.loc[(fdict["BLOCK"] == "B") & (fdict["IMAGE_TYPE"] != "qc"), "FEATURE_NAME"].tolist()
    assert len(cols_C) == 42 and len(cols_B) == 180

    df24 = pd.read_parquet(CMT / "24_phase7_knee_clinical_endpoints_1938.parquet")
    df24["ID"] = df24["ID"].astype(str).str.strip()
    cohort_ids = set(df24["ID"].unique())


    df20 = pd.read_parquet(
        CMT / "20_oai_v00_tier1_2_radiomics_5808_raw.parquet",
        columns=["TAG", "ID", "SIDE", "SERIAL_NUM"] + cols_C + cols_B,
    )
    df20["ID"] = df20["ID"].astype(str).str.strip()
    df20 = df20.set_index("TAG").loc[df24["TAG"]].reset_index()
    assert (df20["TAG"].values == df24["TAG"].values).all()

    XC_ALL = df20[cols_C].to_numpy(dtype=np.float64)
    XB_ALL = df20[cols_B].to_numpy(dtype=np.float64)
    ID_ALL = df24["ID"].to_numpy()
    SN_ALL = df24["SERIAL_NUM"].astype(str).to_numpy()

    def parse_rntcnt_days(label: str) -> float:
        if pd.isna(label):
            return np.nan
        s = str(label).strip()
        m_yr = re.search(r"(?i)year\s*(\d+(?:\.\d+)?)", s)
        if m_yr:
            return float(m_yr.group(1)) * 365.25
        m_mo = re.search(r"(?i)(\d+(?:\.\d+)?)\s*[- ]*month", s)
        if m_mo:
            return float(m_mo.group(1)) * 30.4375
        return 0.0 if re.search(r"(?i)baseline|enrol|no\s*follow", s) else np.nan

    o99 = pd.read_csv(OUTC_DIR / "OUTCOMES99.txt", sep="|", usecols=["id", "V99RNTCNT"], dtype=str, low_memory=False)
    o99["ID"] = o99["id"].str.strip().str.strip('"')
    o99_coh = o99[o99["ID"].isin(cohort_ids)].drop_duplicates("ID").set_index("ID")

    ac00 = pd.read_csv(BASE / "AllClinical00.txt", sep="|", usecols=["ID", "V00EVDATE", "P01SVDATE"], dtype=str, low_memory=False)
    ac00.columns = [c.strip().strip('"') for c in ac00.columns]
    ac00["ID"] = ac00["ID"].str.strip().str.strip('"')
    ac00 = ac00[ac00["ID"].isin(cohort_ids)].drop_duplicates("ID").set_index("ID")
    v00_dt = pd.to_datetime(ac00["V00EVDATE"], errors="coerce").fillna(pd.to_datetime(ac00["P01SVDATE"], errors="coerce"))

    df06 = pd.read_parquet(CMT / "06_oai_outcomes_clean.parquet")
    df06["ID"] = df06["ID"].astype(str).str.strip()
    s06 = df06[df06["ID"].isin(cohort_ids)].drop_duplicates("ID").set_index("ID")

    df07 = pd.read_parquet(CMT / "07_oai_longitudinal_clinical_long.parquet")
    df07["ID"] = df07["ID"].astype(str).str.strip()
    s07_c = df07[df07["ID"].isin(cohort_ids)].copy()
    max_d07 = s07_c[s07_c["DAYS_FROM_V00"].notna()].groupby("ID")["DAYS_FROM_V00"].max()

    def read_fv_days(fname: str, dcol: str) -> pd.Series:
        p = CLIN_DIR / fname
        if not p.exists():
            return pd.Series(dtype=float)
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
    fu_df["CENSOR_RAW"] = np.maximum(
        np.where((fu_df["DEATH_ANY"] == 1) & fu_df["DEATH_D"].notna(), fu_df["DEATH_D"], max_contact), 30.0
    )

    kr_ev_raw = df24["A3_KR_CONFIRMED"].to_numpy(dtype=int)
    kr_days_raw = pd.to_numeric(df24["A3_KR_DAYS"], errors="coerce").to_numpy(dtype=np.float64)
    censor_k = df24["ID"].map(fu_df["CENSOR_RAW"]).to_numpy(dtype=np.float64)
    dead_k = df24["ID"].map(fu_df["DEATH_ANY"]).to_numpy(dtype=int)

    t_raw_knee = np.where((kr_ev_raw == 1) & np.isfinite(kr_days_raw), kr_days_raw, censor_k)
    st_raw_knee = np.where(kr_ev_raw == 1, 1, np.where(dead_k == 1, 2, 0))
    time_16y = np.minimum(np.maximum(t_raw_knee, 1.0), TAU_MAX)
    status_16y = np.where(t_raw_knee > TAU_MAX, 0, st_raw_knee)

    assert len(time_16y) == 1938
    assert int((status_16y == 1).sum()) == 218
    assert int((status_16y == 2).sum()) == 241
    assert int((status_16y == 0).sum()) == 1479
    print("[CHECK 1/4] Strict 16.0-year timeline check passed: N=1,938 | KR=218 | Death=241 | Censored=1,479")

    # ------------------------------------------------------------------------------

    # ------------------------------------------------------------------------------
    v00_07 = s07_c[s07_c["MONTHS"] == 0].drop_duplicates("ID").set_index("ID")
    womkp_raw = np.array([
        float(v00_07.loc[r["ID"], f"WOMKP{r['SIDE']}"]) if (r["ID"] in v00_07.index and pd.notna(v00_07.loc[r["ID"], f"WOMKP{r['SIDE']}"])) else np.nan
        for _, r in df24[["ID", "SIDE"]].iterrows()
    ], dtype=np.float64)
    womts_raw = np.array([
        float(v00_07.loc[r["ID"], f"WOMTS{r['SIDE']}"]) if (r["ID"] in v00_07.index and pd.notna(v00_07.loc[r["ID"], f"WOMTS{r['SIDE']}"])) else np.nan
        for _, r in df24[["ID", "SIDE"]].iterrows()
    ], dtype=np.float64)

    age_raw = pd.to_numeric(df24["V00AGE"], errors="coerce").to_numpy(np.float64)
    sex_raw = df24["IS_FEMALE"].to_numpy(np.float64)
    bmi_raw = pd.to_numeric(df24["P01BMI"], errors="coerce").to_numpy(np.float64)
    inj_raw = pd.to_numeric(df24["V00_INJ"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    srg_raw = pd.to_numeric(df24["V00_KSURG"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    side_raw = (df24["SIDE"] == "R").to_numpy(np.float64)
    kl_raw = pd.get_dummies(df24["KL"].astype(int), prefix="KL", drop_first=True, dtype=float).to_numpy()

    X_M1_RAW  = np.column_stack([age_raw, sex_raw, bmi_raw, side_raw, inj_raw, srg_raw, kl_raw])
    X_M1P_RAW = np.column_stack([X_M1_RAW, womkp_raw, womts_raw])

    def impute_in_fold(X_tr, X_va):
        med = np.nanmedian(X_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        return np.where(np.isfinite(X_tr), X_tr, med[None, :]), np.where(np.isfinite(X_va), X_va, med[None, :])

    def fit_ridge_cox(X, t_arr, ev_arr, l2=10.0):
        order = np.argsort(t_arr, kind="mergesort")
        Xs, ts, es = np.asarray(X[order], np.float64), np.asarray(t_arr[order], np.float64), np.asarray(ev_arr[order], int)
        uniq_t, first_idx, inv_idx = np.unique(ts, return_index=True, return_inverse=True)
        d_k = np.bincount(inv_idx, weights=es, minlength=len(uniq_t))
        ev_m = d_k > 0
        ev_f, ev_d = first_idx[ev_m], d_k[ev_m]
        sum_X_ev = Xs[es == 1].sum(axis=0)
        def obj(beta):
            ex = np.exp(np.clip(Xs @ beta, -20.0, 20.0))
            S0_rev = np.cumsum(ex[::-1])[::-1]
            S1_rev = np.cumsum((ex[:, None] * Xs)[::-1], axis=0)[::-1]
            S0_e = np.maximum(S0_rev[ev_f], 1e-12)
            ll = float(np.dot(beta, sum_X_ev) - np.dot(ev_d, np.log(S0_e)))
            grad = sum_X_ev - (ev_d[:, None] * (S1_rev[ev_f] / S0_e[:, None])).sum(axis=0)
            return -ll + 0.5 * l2 * float(np.dot(beta, beta)), -grad + l2 * beta
        beta = minimize(obj, np.zeros(Xs.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 100}).x
        ex = np.exp(np.clip(Xs @ beta, -20.0, 20.0))
        S0_rev = np.cumsum(ex[::-1])[::-1]
        return beta, uniq_t[ev_m], ev_d / np.maximum(S0_rev[ev_f], 1e-12)

    def predict_cs_cox_cif(b1, t1, h01, b2, t2, h02, X_new, horizons):
        e1 = np.exp(np.clip(X_new @ b1, -15.0, 15.0))
        e2 = np.exp(np.clip(X_new @ b2, -15.0, 15.0))
        all_t = np.union1d(t1, t2)
        h1_a = np.zeros_like(all_t); h2_a = np.zeros_like(all_t)
        h1_a[np.searchsorted(all_t, t1)] = h01
        h2_a[np.searchsorted(all_t, t2)] = h02
        H1_prev = np.concatenate([[0.0], np.cumsum(h1_a)[:-1]])
        H2_prev = np.concatenate([[0.0], np.cumsum(h2_a)[:-1]])
        out = {}
        for tau in horizons:
            m = (all_t <= tau) & (h1_a > 0)
            if not np.any(m):
                out[tau] = np.zeros(len(X_new), np.float64)
            else:
                S_prev = np.exp(-(e1[:, None] * H1_prev[None, m] + e2[:, None] * H2_prev[None, m]))
                out[tau] = np.clip(np.sum(S_prev * (e1[:, None] * h1_a[None, m]), axis=1), 0.0, 1.0)
        return out

    def harrell_c_cs(t_arr, st_arr, risk):
        t, st, r = np.asarray(t_arr, np.float64), np.asarray(st_arr, int), np.asarray(risk, np.float64)
        ev_i = np.where(st == 1)[0]
        conc, perm = 0.0, 0.0
        for i in ev_i:
            comp = t > t[i]
            if np.any(comp):
                rc = r[comp]; perm += rc.size
                conc += np.sum(r[i] > rc) + 0.5 * np.sum(r[i] == rc)
        return float(conc / perm) if perm > 0 else np.nan

    def km_censoring_surv(t_arr, st_arr, g_floor=0.05):
        t = np.asarray(t_arr, np.float64)
        c_ev = (np.asarray(st_arr, int) == 0).astype(int)
        order = np.argsort(t, kind="mergesort")
        ts, cs = t[order], c_ev[order]
        uniq_t, f_idx, inv = np.unique(ts, return_index=True, return_inverse=True)
        n_risk = len(ts) - f_idx
        d_c = np.bincount(inv, weights=cs, minlength=len(uniq_t))
        surv = np.cumprod(1.0 - d_c / np.maximum(n_risk, 1.0))
        def eval_G(q, left_limit=False):
            q = np.asarray(q, np.float64)
            idx = np.searchsorted(uniq_t, q, side="left" if left_limit else "right") - 1
            vals = np.where(idx >= 0, surv[np.clip(idx, 0, len(surv) - 1)], 1.0)
            return np.clip(vals, g_floor, 1.0)
        return eval_G

    def aalen_johansen_curve(t_arr, st_arr):
        t, st = np.asarray(t_arr, np.float64), np.asarray(st_arr, int)
        order = np.argsort(t, kind="mergesort")
        ts, ss = t[order], st[order]
        uniq_t, f_idx, inv = np.unique(ts, return_index=True, return_inverse=True)
        n_risk = len(ts) - f_idx
        d1 = np.bincount(inv, weights=(ss == 1), minlength=len(uniq_t))
        d2 = np.bincount(inv, weights=(ss == 2), minlength=len(uniq_t))
        S_after = np.cumprod(1.0 - (d1 + d2) / np.maximum(n_risk, 1.0))
        S_prev = np.concatenate([[1.0], S_after[:-1]])
        cif1 = np.cumsum(S_prev * (d1 / np.maximum(n_risk, 1.0)))
        cif2 = np.cumsum(S_prev * (d2 / np.maximum(n_risk, 1.0)))
        return uniq_t, cif1, cif2

    def aj_cif_at(t_arr, st_arr, tau):
        if len(t_arr) == 0:
            return np.nan
        ut, c1, _ = aalen_johansen_curve(t_arr, st_arr)
        idx = np.searchsorted(ut, tau, side="right") - 1
        return float(c1[idx]) if idx >= 0 else 0.0

    def ipcw_cr_auc_brier(t_arr, st_arr, p_cif, tau, eval_G):
        t, st, p = np.asarray(t_arr, np.float64), np.asarray(st_arr, int), np.asarray(p_cif, np.float64)
        G_tm = eval_G(t, left_limit=True)
        G_tau = float(eval_G(np.array([tau]), left_limit=False)[0])
        is_case = (t <= tau) & (st == 1)
        is_comp = (t <= tau) & (st == 2)
        is_free = (t > tau)
        w = np.zeros(len(t), np.float64)
        w[is_case] = 1.0 / G_tm[is_case]
        w[is_comp] = 1.0 / G_tm[is_comp]
        w[is_free] = 1.0 / G_tau
        brier = float(np.sum(w * (is_case.astype(np.float64) - p) ** 2) / len(t))
        i_pos, i_neg = np.where(is_case)[0], np.where(is_comp | is_free)[0]
        p_pos, w_pos, p_neg, w_neg = p[i_pos], w[i_pos], p[i_neg], w[i_neg]
        num = sum(wp * np.sum(w_neg * ((pp > p_neg).astype(np.float64) + 0.5 * (pp == p_neg))) for pp, wp in zip(p_pos, w_pos))
        den = float(np.sum(w_pos) * np.sum(w_neg))
        return float(num / den), brier

    def wolbers_ipcw_c(t_arr, st_arr, risk, tau_trunc, eval_G):
        t, st, r = np.asarray(t_arr, np.float64), np.asarray(st_arr, int), np.asarray(risk, np.float64)
        G_tm = eval_G(t, left_limit=True)
        ev_i = np.where((st == 1) & (t <= tau_trunc))[0]
        num, den = 0.0, 0.0
        for i in ev_i:
            ti, ri, gi = t[i], r[i], G_tm[i]
            mA = t > ti
            if np.any(mA):
                wA = 1.0 / (gi * gi); den += wA * np.sum(mA)
                num += wA * (np.sum(ri > r[mA]) + 0.5 * np.sum(ri == r[mA]))
            mB = (st == 2) & (t <= ti)
            if np.any(mB):
                wB = 1.0 / (gi * G_tm[mB]); den += float(np.sum(wB))
                num += float(np.sum(wB * ((ri > r[mB]).astype(np.float64) + 0.5 * (ri == r[mB]))))
        return float(num / den)

    def prune_corr(X_std, ranked, max_keep, thr=0.85):
        kept = []; n = float(X_std.shape[0])
        for j in ranked:
            if not kept or float(np.max(np.abs(X_std[:, kept].T @ X_std[:, int(j)]) / n)) < thr:
                kept.append(int(j))
            if len(kept) >= max_keep:
                break
        return np.array(kept, dtype=int)

    def build_cox_block_sig(X_tr, t_tr, st_tr, grp_tr, X_va, k_grid, l2_grid=(5.0, 25.0, 100.0, 300.0), corr_thr=0.85):
        ev1 = (st_tr == 1).astype(int)
        k_list = sorted(set(min(k, X_tr.shape[1]) for k in k_grid))
        max_k = max(k_list)
        in_folds = list(StratifiedGroupKFold(n_splits=4).split(X_tr, ev1, grp_tr))
        cache = []
        for itr, iva in in_folds:
            xtr_i, xva_i = impute_in_fold(X_tr[itr], X_tr[iva])
            sc = StandardScaler()
            xtr = np.clip(sc.fit_transform(xtr_i), -5.0, 5.0)
            xva = np.clip(sc.transform(xva_i), -5.0, 5.0)
            yt = ev1[itr]
            m1, m0 = xtr[yt == 1].mean(0), xtr[yt == 0].mean(0)
            v1, v0 = xtr[yt == 1].var(0) + 1e-8, xtr[yt == 0].var(0) + 1e-8
            rk = np.argsort(np.abs(m1 - m0) / np.sqrt(v1 / max(1, yt.sum()) + v0 / max(1, (yt == 0).sum())))[::-1]
            pr = prune_corr(xtr, rk[:min(len(rk), max(max_k * 5, 160))], max_k, corr_thr)
            cache.append((itr, iva, xtr, xva, pr))
        best_c, best_cfg, best_oof = -1.0, (k_list[0], l2_grid[1]), np.zeros(len(t_tr))
        for k in k_list:
            for l2 in l2_grid:
                oof = np.zeros(len(t_tr))
                for itr, iva, xtr, xva, pr in cache:
                    sel = pr[:min(k, len(pr))]
                    b, _, _ = fit_ridge_cox(xtr[:, sel], t_tr[itr], ev1[itr], l2=l2)
                    oof[iva] = xva[:, sel] @ b
                cv = harrell_c_cs(t_tr, st_tr, oof)
                if cv > best_c:
                    best_c, best_cfg, best_oof = cv, (k, l2), oof
        xtr_f_i, xva_f_i = impute_in_fold(X_tr, X_va)
        sc_f = StandardScaler()
        xtr_f = np.clip(sc_f.fit_transform(xtr_f_i), -5.0, 5.0)
        xva_f = np.clip(sc_f.transform(xva_f_i), -5.0, 5.0)
        m1, m0 = xtr_f[ev1 == 1].mean(0), xtr_f[ev1 == 0].mean(0)
        v1, v0 = xtr_f[ev1 == 1].var(0) + 1e-8, xtr_f[ev1 == 0].var(0) + 1e-8
        rk_f = np.argsort(np.abs(m1 - m0) / np.sqrt(v1 / max(1, ev1.sum()) + v0 / max(1, (ev1 == 0).sum())))[::-1]
        pr_f = prune_corr(xtr_f, rk_f[:min(len(rk_f), max(best_cfg[0] * 5, 160))], best_cfg[0], corr_thr)
        bf, _, _ = fit_ridge_cox(xtr_f[:, pr_f], t_tr, ev1, l2=best_cfg[1])
        return best_oof, xva_f[:, pr_f] @ bf

    def fit_predict_cs_cox_infold(Z_tr_list, t_tr, st_tr, grp_tr, Z_va_list, horizons=(TAU_10Y, TAU_15Y, TAU_MAX)):
        Xtr_raw, Xva_raw = np.column_stack(Z_tr_list), np.column_stack(Z_va_list)
        ev1, ev2 = (st_tr == 1).astype(int), (st_tr == 2).astype(int)
        in_folds = list(StratifiedGroupKFold(n_splits=4).split(Xtr_raw, ev1, grp_tr))
        best_c, best_l2 = -1.0, 5.0
        for l2 in (0.5, 2.0, 10.0, 30.0):
            oof = np.zeros(len(t_tr))
            for itr, iva in in_folds:
                xti, xvi = impute_in_fold(Xtr_raw[itr], Xtr_raw[iva])
                sc_i = StandardScaler()
                xts = np.clip(sc_i.fit_transform(xti), -5.0, 5.0)
                xvs = np.clip(sc_i.transform(xvi), -5.0, 5.0)
                b, _, _ = fit_ridge_cox(xts, t_tr[itr], ev1[itr], l2=l2)
                oof[iva] = xvs @ b
            cv = harrell_c_cs(t_tr, st_tr, oof)
            if cv > best_c:
                best_c, best_l2 = cv, l2
        xtr_f, xva_f = impute_in_fold(Xtr_raw, Xva_raw)
        sc = StandardScaler()
        xtr_s = np.clip(sc.fit_transform(xtr_f), -5.0, 5.0)
        xva_s = np.clip(sc.transform(xva_f), -5.0, 5.0)
        b1, t1, h01 = fit_ridge_cox(xtr_s, t_tr, ev1, l2=best_l2)
        b2, t2, h02 = fit_ridge_cox(xtr_s, t_tr, ev2, l2=10.0)
        cifs = predict_cs_cox_cif(b1, t1, h01, b2, t2, h02, xva_s, horizons)
        return xva_s @ b1, cifs[TAU_10Y], cifs[TAU_15Y], cifs[TAU_MAX]

    m_keys = ["M1", "M2", "M3", "M1+", "M2+", "M3+"]
    cox_cv5 = {k: {"lp": np.zeros(len(df24)), "cif10": np.zeros(len(df24)), "cif15": np.zeros(len(df24)), "cif16": np.zeros(len(df24))} for k in m_keys}
    ev1_all = (status_16y == 1).astype(int)

    if OOF_SOURCE.is_file():
        original_oof = pd.read_csv(OOF_SOURCE, dtype={"TAG": str, "ID": str, "SIDE": str, "SERIAL_NUM": str}, float_precision="round_trip")
        expected_tags = df24["TAG"].astype(str).tolist()
        assert len(original_oof) == len(expected_tags) and original_oof["TAG"].is_unique
        assert len(set(expected_tags)) == len(expected_tags) and set(original_oof["TAG"]) == set(expected_tags), "OOF cohort mismatch"
        original_oof = original_oof.set_index("TAG").loc[expected_tags].reset_index()
        for key, values in [("ID", ID_ALL), ("SIDE", df24["SIDE"]), ("SERIAL_NUM", SN_ALL)]:
            assert np.array_equal(original_oof[key].astype(str).str.strip().to_numpy(), np.asarray(values).astype(str)), f"OOF {key} mismatch"
        assert np.array_equal(original_oof["STATUS_16Y"].to_numpy(), status_16y), "OOF status mismatch"
        assert np.allclose(original_oof["TIME_16Y_DAYS"].to_numpy(), time_16y, atol=1e-8, rtol=0), "OOF time mismatch"
        for mk in m_keys:
            for key, suffix in [("lp", "LP"), ("cif10", "CIF10"), ("cif15", "CIF15"), ("cif16", "CIF16")]:
                cox_cv5[mk][key] = pd.to_numeric(original_oof[mk.replace("+", "_plus") + "_" + suffix], errors="raise").to_numpy(float)
        prediction_source = str(OOF_SOURCE)
        print("[PASS] Existing OOF: aligned by TAG; ID, side, scanner, event and time verified. No model refit.")
    else:
        if not ALLOW_REFIT_IF_MISSING:
            raise FileNotFoundError(f"Missing prior OOF: {OOF_SOURCE}. Restore it or explicitly enable ALLOW_REFIT_IF_MISSING.")
        prediction_source = "Original Cell 18 replication (explicit opt-in)"
        for tri, vai in StratifiedGroupKFold(n_splits=5).split(X_M1_RAW, ev1_all, ID_ALL):
            assert set(ID_ALL[tri]).isdisjoint(set(ID_ALL[vai]))
            c_oof, c_va = build_cox_block_sig(XC_ALL[tri], time_16y[tri], status_16y[tri], ID_ALL[tri], XC_ALL[vai], (8, 20, 42), corr_thr=0.90)
            b_oof, b_va = build_cox_block_sig(XB_ALL[tri], time_16y[tri], status_16y[tri], ID_ALL[tri], XB_ALL[vai], (12, 30, 60), corr_thr=0.85)
            for mk, Ztr, Zva in [
                ("M1",  [X_M1_RAW[tri]], [X_M1_RAW[vai]]),
                ("M2",  [X_M1_RAW[tri], c_oof[:, None]], [X_M1_RAW[vai], c_va[:, None]]),
                ("M3",  [X_M1_RAW[tri], c_oof[:, None], b_oof[:, None]], [X_M1_RAW[vai], c_va[:, None], b_va[:, None]]),
                ("M1+", [X_M1P_RAW[tri]], [X_M1P_RAW[vai]]),
                ("M2+", [X_M1P_RAW[tri], c_oof[:, None]], [X_M1P_RAW[vai], c_va[:, None]]),
                ("M3+", [X_M1P_RAW[tri], c_oof[:, None], b_oof[:, None]], [X_M1P_RAW[vai], c_va[:, None], b_va[:, None]]),
            ]:
                lp, p10, p15, p16 = fit_predict_cs_cox_infold(Ztr, time_16y[tri], status_16y[tri], ID_ALL[tri], Zva)
                cox_cv5[mk]["lp"][vai], cox_cv5[mk]["cif10"][vai], cox_cv5[mk]["cif15"][vai], cox_cv5[mk]["cif16"][vai] = lp, p10, p15, p16
    for mk, d in cox_cv5.items():
        for k, arr in d.items():
            assert np.isfinite(arr).all(), f"Nonfinite {mk} {k}"
            if k.startswith("cif"):
                assert ((arr >= 0) & (arr <= 1)).all(), f"Out-of-range {mk} {k}"


    eval_G = km_censoring_surv(time_16y, status_16y, g_floor=0.05)
    d_m3p = cox_cv5["M3+"]
    cs_c_m3p = harrell_c_cs(time_16y, status_16y, d_m3p["lp"])
    a10_m3p, bs10_m3p = ipcw_cr_auc_brier(time_16y, status_16y, d_m3p["cif10"], TAU_10Y, eval_G)
    a15_m3p, bs15_m3p = ipcw_cr_auc_brier(time_16y, status_16y, d_m3p["cif15"], TAU_15Y, eval_G)
    wc15_m3p = wolbers_ipcw_c(time_16y, status_16y, d_m3p["cif15"], TAU_15Y, eval_G)
    pred15_mean = float(d_m3p["cif15"].mean()) * 100.0
    obs15_aj    = aj_cif_at(time_16y, status_16y, TAU_15Y) * 100.0

    print(f"\n[CHECK 2/4] Recalculation assertions for frozen M3+ competing-risk metrics:")
    print(f"  CS Harrell's C   = {cs_c_m3p:.3f} (locked 0.789)")
    print(f"  10y IPCW AUC/BS  = {a10_m3p:.4f} / {bs10_m3p:.4f} (locked 0.8177 / 0.0579)")
    print(f"  15y IPCW AUC/BS  = {a15_m3p:.4f} / {bs15_m3p:.4f} (locked 0.7946 / 0.0910)")
    print(f"  Wolbers C15@15y  = {wc15_m3p:.4f} (locked 0.7788)")
    print(f"  15y Mean CIF     = {pred15_mean:.1f}% pred vs {obs15_aj:.1f}% obs (locked 12.7% vs 12.2%)")

    assert round(cs_c_m3p, 3) == 0.789
    assert round(a10_m3p, 4)  == 0.8177
    assert round(bs10_m3p, 4) == 0.0579
    assert round(a15_m3p, 4)  == 0.7946
    assert round(bs15_m3p, 4) == 0.0910
    assert round(wc15_m3p, 4) == 0.7788
    assert round(pred15_mean, 1) == 12.7 and round(obs15_aj, 1) == 12.2
    print("  >>> All 8 M3+ metrics match the original run logs at the recorded precision! <<<")


    oof_df = pd.DataFrame({
        "TAG": df24["TAG"], "ID": ID_ALL, "SIDE": df24["SIDE"], "SERIAL_NUM": SN_ALL,
        "TIME_16Y_DAYS": time_16y, "STATUS_16Y": status_16y,
    })
    for mk in m_keys:
        safe_k = mk.replace("+", "_plus")
        oof_df[f"{safe_k}_LP"]    = cox_cv5[mk]["lp"]
        oof_df[f"{safe_k}_CIF10"] = cox_cv5[mk]["cif10"]
        oof_df[f"{safe_k}_CIF15"] = cox_cv5[mk]["cif15"]
        oof_df[f"{safe_k}_CIF16"] = cox_cv5[mk]["cif16"]
    # The original OOF remains untouched. Save a new internal snapshot only after checks.
    oof_df.to_csv(INTERNAL / "fig6_cscox_16y_oof_preds_audit.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------------------

    # ------------------------------------------------------------------------------
    p15_m3p = d_m3p["cif15"]
    q1, q2 = np.percentile(p15_m3p, [33.33, 66.67])
    tertile_specs = [
        ("Low risk",          "Low",     p15_m3p <= q1,                         COL_LOW),
        ("Intermediate risk", "Interm.", (p15_m3p > q1) & (p15_m3p <= q2),      COL_INT),
        ("High risk",         "High",    p15_m3p > q2,                          COL_HIGH),
    ]
    risk_years = [0, 4, 8, 12, 16]

    print(f"\n[CHECK 3/4] Panel A M3+ risk tertile thresholds and 15y / 16y Aalen-Johansen CIF:")
    print(f"  Tertile cutoffs (predicted 15y CIF): T1/T2 = {q1*100:.2f}%, T2/T3 = {q2*100:.2f}%")
    tertile_data = []
    for lbl, short_lbl, mask_g, col in tertile_specs:
        tg, stg = time_16y[mask_g], status_16y[mask_g]
        ut, c1, c2 = aalen_johansen_curve(tg, stg)
        c15 = aj_cif_at(tg, stg, TAU_15Y) * 100.0
        c16 = aj_cif_at(tg, stg, TAU_MAX) * 100.0
        n_at_risk = [int(np.sum(tg >= yr * 365.25)) for yr in risk_years]
        n_kr = int((stg == 1).sum())
        n_dt = int((stg == 2).sum())
        tertile_data.append({
            "label": lbl, "short": short_lbl, "color": col, "n": int(mask_g.sum()),
            "n_kr": n_kr, "n_death": n_dt, "ut_yr": ut / 365.25, "cif1_pct": c1 * 100.0,
            "cif15_pct": c15, "cif16_pct": c16, "at_risk": n_at_risk,
        })
        print(f"  {lbl:17s} (n={int(mask_g.sum()):3d} | KR={n_kr:3d}, Death={n_dt:3d}) | "
              f"15y CIF={c15:4.1f}% | 16y CIF={c16:4.1f}% | At-risk(0/4/8/12/16y)={n_at_risk}")


    edges = np.quantile(p15_m3p, np.linspace(0, 1, 7))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    bin_ids = np.digitize(p15_m3p, edges[1:-1], right=True)  # 0..5


    s2r = {}
    for ri, sid in enumerate(ID_ALL):
        s2r.setdefault(sid, []).append(ri)
    u_subjs = np.array(sorted(s2r.keys()))
    N_BOOT_CAL = 2000
    rng_cal = np.random.default_rng(2026)

    boot_bin_cif = np.full((N_BOOT_CAL, 6), np.nan, dtype=np.float64)
    for bi in range(N_BOOT_CAL):
        sampled_subjs = rng_cal.choice(u_subjs, size=len(u_subjs), replace=True)
        rb = np.concatenate([s2r[s] for s in sampled_subjs])
        tb, stb, bb = time_16y[rb], status_16y[rb], bin_ids[rb]
        for k in range(6):
            mk = (bb == k)
            if np.any(mk):
                boot_bin_cif[bi, k] = aj_cif_at(tb[mk], stb[mk], TAU_15Y) * 100.0

    cal_rows = []
    for k in range(6):
        mk = (bin_ids == k)
        px = float(p15_m3p[mk].mean()) * 100.0
        py = aj_cif_at(time_16y[mk], status_16y[mk], TAU_15Y) * 100.0
        lo, hi = np.nanpercentile(boot_bin_cif[:, k], [2.5, 97.5])
        cal_rows.append({
            "Bin": k + 1, "N_knees": int(mk.sum()),
            "KR_le15y": int(((status_16y[mk] == 1) & (time_16y[mk] <= TAU_15Y)).sum()),
            "Pred_CIF15_pct": px, "Obs_AJ_CIF15_pct": py, "Obs_CI_lo_pct": lo, "Obs_CI_hi_pct": hi,
        })
    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(INTERNAL / "fig6_m3plus_calibration_bins_audit.csv", index=False, encoding="utf-8-sig")

    print(f"\n[CHECK 4/4] Panel B M3+ 15-year competing-risk calibration table by sextile (participant-cluster bootstrap B={N_BOOT_CAL}):")
    print(df_cal.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # Frozen anchors from the original user-supplied run log; check at recorded precision.
    assert round(q1 * 100, 2) == 5.02 and round(q2 * 100, 2) == 12.35
    for row, expected in zip(tertile_data, [
        (646, 16, 74, 2.4, 3.0, [646,626,591,468,360]),
        (646, 45, 82, 7.5, 8.7, [646,614,541,433,315]),
        (646,157, 85,27.2,29.5, [646,598,481,333,211]),
    ]):
        got = (row["n"], row["n_kr"], row["n_death"], round(row["cif15_pct"],1), round(row["cif16_pct"],1), row["at_risk"])
        assert got == expected, ("Tertile anchor mismatch", got, expected)
    cal_expected = np.array([
        [323,8,3.20,2.88,1.06,4.89], [323,5,4.41,1.84,.36,3.70],
        [323,15,5.86,5.58,2.72,8.62], [323,25,9.61,9.50,6.04,13.22],
        [323,49,16.52,18.57,13.37,24.18], [323,99,36.89,36.21,29.89,42.68],
    ])
    assert np.array_equal(np.round(df_cal.iloc[:,1:].to_numpy(float),2), cal_expected), "Calibration anchor mismatch"
    print("[PASS] All three tertile/risk-table rows and six calibration bins match prior log at recorded precision.")

    # Report alternative event-date handling without altering frozen timeline.
    print("[AUDIT] KR records with missing exact event days:", int(((kr_ev_raw == 1) & ~np.isfinite(kr_days_raw)).sum()))
    print("[AUDIT] Death-flagged participants with missing exact death date:", int(((fu_df.DEATH_ANY == 1) & fu_df.DEATH_D.isna()).sum()))

    # ------------------------------------------------------------------------------
    # 4. Publication Edition V2.1: separate physical layouts for combined/standalone
    # ------------------------------------------------------------------------------
    def draw_figure(panels="AB"):
        combined = panels == "AB"
        w, h = (7.0, 4.90) if combined else (4.50, 5.25)
        fig = plt.figure(figsize=(w,h), facecolor="white")
        fs = 7.5 if combined else 9.5
        title_fs = 9.0 if combined else 12.0
        label_fs = 11.5 if combined else 14.0
        def ax_in(x,y,ww,hh):
            return fig.add_axes([x/w,y/h,ww/w,hh/h])
        def header(letter, text, x):
            fig.text(x/w,(h-.26)/h,letter,fontsize=label_fs,weight="bold",va="top")
            fig.text((x+.25)/w,(h-.28)/h,text,fontsize=title_fs,weight="bold",va="top")
        def style_axis(ax):
            for side in ('top','right'):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis='both',labelsize=fs,length=3,width=.7)

        if 'A' in panels:
            x, width = (.83,2.59) if combined else (1.00,3.30)
            y, height = (1.53,2.68) if combined else (1.62,2.92)
            ax = ax_in(x,y,width,height)
            header('A','KR incidence by risk tertile',.12)
            ax.grid(axis='y',color=COL_GRID,lw=.55,zorder=0)
            ax.axvline(15,color='#CBD5E1',ls=':',lw=.95,zorder=1)
            ax.text(14.85,36.8,'15-y landmark',ha='right',va='top',fontsize=fs-.6,color=COL_MUTED,style='italic')
            for td in tertile_data:
                ax.step(np.r_[0,td['ut_yr'],16],np.r_[0,td['cif1_pct'],td['cif1_pct'][-1]],where='post',lw=1.95,color=td['color'],zorder=4,label=f"{td['label']} ({td['cif15_pct']:.1f}%)")
                ax.scatter([15],[td['cif15_pct']],s=20,color=td['color'],edgecolor='white',linewidths=.6,zorder=5)
            ax.set(xlim=(0,16.3),ylim=(0,38),xticks=risk_years,yticks=[0,10,20,30])
            ax.set_xlabel('Follow-up time (years)',fontsize=fs+.4,weight='bold',labelpad=4)
            ax.set_ylabel('Cumulative KR incidence (%)',fontsize=fs+.4,weight='bold',labelpad=5)
            style_axis(ax)
            ax.legend(loc='upper left',frameon=True,facecolor='white',edgecolor='#E2E8F0',framealpha=1,fontsize=fs-.6,handlelength=1.55,handletextpad=.4,borderpad=.35,labelspacing=.3,title='15-y observed CIF',title_fontsize=fs-.6)
            ax.text(.03,.66,'Aalen–Johansen CIF\n1,938 knees; 218 KR events',transform=ax.transAxes,ha='left',va='top',fontsize=fs-.55,color=COL_MUTED,linespacing=1.24)
            # Column positions use exact same x coordinate as primary time axis.
            risk = ax_in(x,.29,width,.86)
            risk.set(xlim=ax.get_xlim(),ylim=(-.45,3.35))
            risk.axis('off')
            risk.text(0,3.08,'No. of knees at risk',ha='left',va='center',fontsize=fs+.1,weight='bold')
            risk.plot([0,16],[2.68,2.68],color='#CBD5E1',lw=.65,clip_on=False)
            # 0-year number is centered at 0; labels end well to its left.
            label_x = -1.25 if combined else -1.35
            for yy,td in zip([2.04,1.03,.02],tertile_data):
                risk.text(label_x,yy,td['short'],ha='right',va='center',fontsize=fs-.15,weight='bold',color=td['color'],clip_on=False)
                for yr,n in zip(risk_years,td['at_risk']):
                    risk.text(yr,yy,str(n),ha='center',va='center',fontsize=fs,color=COL_TEXT,clip_on=False)

        if 'B' in panels:
            x, width = (4.28,2.57) if combined else (1.00,3.16)
            y = 1.58 if combined else 1.65
            # Square physical axes preserve identity-line geometry.
            ax = ax_in(x,y,width,width)
            header('B','15-y competing-risk calibration (M3+)',3.72 if combined else .12)
            max_cal = max(float(df_cal.Obs_CI_hi_pct.max()),float(df_cal.Pred_CIF15_pct.max()))
            lim = max(45.0, 5.0*np.ceil((max_cal+1.0)/5.0))
            ticks = np.arange(0,lim+.001,10)
            ax.grid(True,color=COL_GRID,lw=.55,zorder=0)
            ax.plot([0,lim],[0,lim],color=COL_REF,ls='--',lw=.95,zorder=1,label='Perfect calibration')
            px = df_cal.Pred_CIF15_pct.to_numpy(); py = df_cal.Obs_AJ_CIF15_pct.to_numpy()
            low = df_cal.Obs_CI_lo_pct.to_numpy(); high = df_cal.Obs_CI_hi_pct.to_numpy()
            # Draw exact endpoints, including if the percentile CI does not contain point estimate.
            ax.vlines(px,low,high,color=COL_M3_ERR,lw=1.25,zorder=3)
            cap = lim*.012
            ax.hlines(low,px-cap,px+cap,color=COL_M3_ERR,lw=1.0,zorder=3)
            ax.hlines(high,px-cap,px+cap,color=COL_M3_ERR,lw=1.0,zorder=3)
            ax.plot(px,py,color=COL_M3,lw=1.85,marker='o',markersize=5.2,markeredgecolor='white',markeredgewidth=.7,zorder=4,label='M3+ OOF (95% CI)')
            ax.set(xlim=(-1,lim),ylim=(-1,lim),xticks=ticks,yticks=ticks)
            ax.set_xlabel('Predicted 15-y KR CIF (%)',fontsize=fs+.4,weight='bold',labelpad=4)
            ax.set_ylabel('Observed 15-y KR CIF (%)',fontsize=fs+.4,weight='bold',labelpad=4)
            style_axis(ax)
            ax.legend(loc='upper left',frameon=True,facecolor='white',edgecolor='#E2E8F0',framealpha=1,fontsize=fs-.6,handlelength=1.6,borderpad=.35,labelspacing=.28)
            ax.text(.97,.045,f'Mean predicted: {pred15_mean:.1f}%\nObserved: {obs15_aj:.1f}%\n15-y Brier score: {bs15_m3p:.3f}',transform=ax.transAxes,ha='right',va='bottom',fontsize=fs-.5,weight='bold',color=COL_M3_DARK,linespacing=1.25,bbox=dict(facecolor='#F0F8F7',edgecolor='#B7DDD8',boxstyle='round,pad=0.30',lw=.65))
            # Full original probability range, independently labelled x axis.
            # Do not clip, drop, winsorize, or pile tail values into a last bin.
            p_pct = np.asarray(p15_m3p)*100.0
            assert np.isfinite(p_pct).all() and np.all((p_pct>=0)&(p_pct<=100))
            hmax = min(100.,max(10.,10.*np.ceil(p_pct.max()/10.)))
            edges_h = np.linspace(0,hmax,int(hmax/2)+1)
            counts,_ = np.histogram(p_pct,bins=edges_h)
            assert counts.sum() == len(p_pct), 'Histogram dropped observations'
            hist = ax_in(x,.50,width,.54)
            hist.hist(p_pct,bins=edges_h,color=COL_HIST,edgecolor=COL_M3,linewidth=.45)
            hist.set_xlim(0,hmax)
            hist.set_xticks(np.arange(0,hmax+.001,20 if hmax>60 else 10))
            hist.set_yticks([])
            for side in ('top','right','left'):
                hist.spines[side].set_visible(False)
            hist.spines['bottom'].set_color('#94A3B8')
            hist.tick_params(axis='x',labelsize=fs-.5,length=2,width=.6,pad=2)
            hist.set_xlabel('Predicted 15-y risk (%)',fontsize=fs-.5,labelpad=1)
            hist.text(0,1.10,'Full risk distribution (1,938 knees)',transform=hist.transAxes,ha='left',va='bottom',fontsize=fs-.45,color=COL_MUTED)
            print(f'[HIST] N={len(p_pct)} | >45%={np.sum(p_pct>45)} | range={p_pct.min():.4f}–{p_pct.max():.4f}% | displayed 0–{hmax:g}% | counted={counts.sum()}')
        return fig


    def export_figure(fig, name, dpi=1200, directory=None):
        dest = Path(directory) if directory is not None else RUN_DIR
        dest.mkdir(parents=True,exist_ok=True)
        stem = dest/name
        for ext in ['pdf','svg','eps']:
            fig.savefig(str(stem)+'.'+ext,facecolor='white')
        fig.savefig(str(stem)+'_preview.png',dpi=300,facecolor='white')
        # Convert one raster at a time; RGB LZW TIFF, no tight bounding-box resizing.
        with io.BytesIO() as buf:
            fig.savefig(buf,format='png',dpi=dpi,facecolor='white')
            buf.seek(0)
            with Image.open(buf) as im:
                with im.convert('RGB') as rgb:
                    rgb.save(str(stem)+'.tif',compression='tiff_lzw',dpi=(dpi,dpi))
        with Image.open(str(stem)+'.tif') as im:
            target = tuple(round(v*dpi) for v in fig.get_size_inches())
            assert im.size==target and im.mode=='RGB'
            assert np.allclose(im.info['dpi'],[dpi,dpi])
            print(f'[OK] {name}: {im.size}, {im.mode}, DPI={im.info["dpi"]}')
        plt.close(fig)

    # ------------------------------------------------------------------------------
    # 5. Final export and provenance (do not publish internal files)
    # ------------------------------------------------------------------------------
    for panels,name in [('AB','Figure6_kr_competing_risk_calibration_V2.1'),('A','Figure_6A'),('B','Figure_6B')]:
        export_figure(draw_figure(panels),name,EXPORT_DPI)

    hist_pct = p15_m3p*100
    metadata = dict(prediction_source=prediction_source,
        original_oof_sha256=hashlib.sha256(OOF_SOURCE.read_bytes()).hexdigest() if OOF_SOURCE.is_file() else None,
        cohort=dict(knees=1938,KR=218,death_knee_records=241,censored=1479),
        metrics=dict(cs_c=cs_c_m3p,auc10=a10_m3p,bs10=bs10_m3p,auc15=a15_m3p,bs15=bs15_m3p,wolbers_c15=wc15_m3p,mean_pred15=pred15_mean,obs15=obs15_aj),
        histogram=dict(n=int(len(hist_pct)),above_45=int((hist_pct>45).sum()),minimum=float(hist_pct.min()),maximum=float(hist_pct.max())),
        missing_kr_event_days=int(((kr_ev_raw==1)&~np.isfinite(kr_days_raw)).sum()),
        missing_death_dates_subjects=int(((fu_df.DEATH_ANY==1)&fu_df.DEATH_D.isna()).sum()),
        verification='Matches prior execution log at recorded precision; frozen table_final_2/6 not independently parsed.')
    (INTERNAL/'render_audit.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    (RUN_DIR/'Figure_6_legend_notes.txt').write_text(
        'M3+ is the participant-grouped fivefold OOF cause-specific Cox model with baseline WOMAC pain and total scores added to M3. '
        'Risk tertiles use 15-y predicted CIF cutoffs 5.02% and 12.35% (cohort-specific, not clinical thresholds). '
        'Aalen–Johansen KR CIF accounts for competing mortality; 241 knee-level competing-death records, not 241 independent participants. '
        'Risk table counts knees with follow-up time >= each time point. '
        'Panel B: six fixed quantile bins; vertical intervals are percentile 95% CIs from participant-cluster bootstrap (B=2,000) of observed CIF. '
        'Histogram uses its own labelled full risk axis; all 1,938 predictions included. '
        'M3+ 15-y IPCW AUC 0.795; cause-specific C-index 0.789; 15-y Brier 0.091. '
        'Calibration pertains to the selected OAI analysis cohort, not an independent external population.\n',encoding='utf-8')
    print(f'[COMPLETE] {RUN_DIR} ({time.perf_counter()-t0:.1f}s); do not publish INTERNAL_DO_NOT_SUBMIT.')

