"""Incremental Models — source-derived research code (RC2).
Run a named stage on authorized local OAI data; see README.md.
Original statistical logic retained; this release candidate has not been run on OAI data.
"""
import os
import sys
from pathlib import Path

_STAGES = ['sparse', 'figure5']
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Stages: " + ", ".join(_STAGES))
        raise SystemExit(0)
    _stage = sys.argv.pop(1)
    if _stage not in _STAGES:
        raise SystemExit("Unknown stage: " + _stage)
    os.environ['KOA_STAGE_06'] = _stage
elif __name__ == "__mp_main__":
    _stage = os.environ.get('KOA_STAGE_06', "")
else:
    _stage = ""
if _stage:
    OAI_ROOT = str(Path(os.environ["OAI_ROOT"]).expanduser().resolve())
    OAI_WORK = str(Path(os.environ.get("OAI_WORK", OAI_ROOT)).expanduser().resolve())

# sparse: source P07-B030 + P07-B037
if _stage == 'sparse':
    import os
    import time
    import warnings
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from scipy import stats
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
    from sklearn.calibration import calibration_curve
    import matplotlib.pyplot as plt
    from IPython.display import display

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 200)

    t_all = time.perf_counter()
    ROOT = Path(f"{OAI_ROOT}")
    CLEAN_DIR = ROOT / "cleaned_master_tables"
    P6_DIR = Path(f"{OAI_WORK}/oai_mri_radiomics_phase6")
    P7_DIR = Path(f"{OAI_WORK}/oai_mri_phase7_modeling")

    def atomic_save(df: pd.DataFrame, dst: Path, fmt: str):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
        if fmt == "parquet":
            df.to_parquet(tmp, index=False, engine="pyarrow", compression="snappy")
        else:
            df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, dst)


    df06 = pd.read_parquet(CLEAN_DIR / "06_oai_outcomes_clean.parquet")
    df06["ID"] = df06["ID"].astype(str).str.strip()
    df24 = pd.read_parquet(P7_DIR / "24_phase7_knee_clinical_endpoints_1938.parquet")
    df25 = pd.read_parquet(P7_DIR / "25_phase7_pair_clinical_endpoints_960.parquet").sort_values("ID").reset_index(drop=True)
    for d in [df24, df25]:
        d["ID"] = d["ID"].astype(str).str.strip()

    def parse_oarsi_code(s: pd.Series) -> np.ndarray:
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().any():
            return num.to_numpy(dtype=np.float64)
        return pd.to_numeric(s.astype(str).str.extract(r"^\s*(\d+)")[0], errors="coerce").to_numpy(dtype=np.float64)

    m06 = df25[["ID"]].merge(df06[["ID", "V99ELXJSNM", "V99ERXJSNM", "V99ELXJSNL", "V99ERXJSNL"]], on="ID", how="left")
    jsn_l = ((parse_oarsi_code(m06["V99ELXJSNM"]) == 4) | (parse_oarsi_code(m06["V99ELXJSNL"]) == 4)).astype(int)
    jsn_r = ((parse_oarsi_code(m06["V99ERXJSNM"]) == 4) | (parse_oarsi_code(m06["V99ERXJSNL"]) == 4)).astype(int)
    df25["OARSI_JSN_DISCORDANT"] = (jsn_l != jsn_r).astype(int)
    df25["OARSI_JSN_PROG_SIDE"] = np.where(jsn_l != jsn_r, np.where(jsn_r == 1, "R", "L"), None)
    for base in [P7_DIR, CLEAN_DIR]:
        atomic_save(df25, base / "25_phase7_pair_clinical_endpoints_960.parquet", "parquet")
        atomic_save(df25, base / "25_phase7_pair_clinical_endpoints_960.csv", "csv")


    df21_tmp = pd.read_parquet(P6_DIR / "21_oai_v00_tier1_2_radiomics_5808_combat8b.parquet")
    df21_tmp["ID"] = df21_tmp["ID"].astype(str).str.strip()
    fdict = pd.read_csv(P6_DIR / "20_oai_v00_tier1_2_radiomics_5808_feature_dict.csv")
    feat_cols = list(fdict["FEATURE_NAME"])
    bilat_ids = df25["ID"].tolist()
    sub21 = df21_tmp[df21_tmp["ID"].isin(bilat_ids)]
    sd21 = np.where(sub21[feat_cols].std(ddof=1).to_numpy() > 1e-12, sub21[feat_cols].std(ddof=1).to_numpy(), 1.0)
    dZ_oarsi = (
        sub21[sub21["SIDE"] == "L"].set_index("ID").loc[bilat_ids][feat_cols].to_numpy(dtype=np.float64)
        - sub21[sub21["SIDE"] == "R"].set_index("ID").loc[bilat_ids][feat_cols].to_numpy(dtype=np.float64)
    ) / sd21[None, :]
    idx_oa = np.where(df25["OARSI_JSN_DISCORDANT"].values == 1)[0]
    y_oa = (df25.iloc[idx_oa]["OARSI_JSN_PROG_SIDE"].values == "L").astype(np.float64)

    b0 = np.full(len(feat_cols), np.log(y_oa.mean() / (1 - y_oa.mean())))
    b1 = np.zeros(len(feat_cols))
    X_oa = dZ_oarsi[idx_oa]
    for _ in range(18):
        p = 1.0 / (1.0 + np.exp(-np.clip(b0[None, :] + b1[None, :] * X_oa, -18, 18)))
        w = np.maximum(p * (1 - p), 1e-9); r = y_oa[:, None] - p
        h00, h01, h11 = w.sum(0), (w * X_oa).sum(0), (w * X_oa * X_oa).sum(0)
        det = np.maximum(h00 * h11 - h01 * h01, 1e-12)
        b0 += np.clip((h11 * r.sum(0) - h01 * (r * X_oa).sum(0)) / det, -2, 2)
        b1 += np.clip((-h01 * r.sum(0) + h00 * (r * X_oa).sum(0)) / det, -2, 2)
    p = 1.0 / (1.0 + np.exp(-np.clip(b0[None, :] + b1[None, :] * X_oa, -18, 18)))
    w = np.maximum(p * (1 - p), 1e-9)
    h00, h01, h11 = w.sum(0), (w * X_oa).sum(0), (w * X_oa * X_oa).sum(0)
    z_oa = b1 / np.sqrt(h00 / np.maximum(h00 * h11 - h01 * h01, 1e-12))
    p_oa = 2.0 * stats.norm.sf(np.abs(z_oa))
    ord_oa = np.argsort(p_oa); q_oa = np.empty_like(p_oa)
    q_oa[ord_oa] = np.clip(np.minimum.accumulate((p_oa[ord_oa] * len(p_oa) / np.arange(1, len(p_oa) + 1))[::-1])[::-1], 0, 1)
    top_oa = int(np.argmax(np.abs(z_oa)))
    print(f"=== 0. OARSI JSN supplementary analysis check complete | N_PAIRS={len(idx_oa)} | R_SIDE={(y_oa==0).mean()*100:.1f}% | FDR<0.05={int((q_oa<0.05).sum())} | MED|Z|={np.median(np.abs(z_oa)):.3f} | P95|Z|={np.percentile(np.abs(z_oa),95):.2f} ===")
    print(f"  Top feature: {feat_cols[top_oa]} | OR={np.exp(b1[top_oa]):.2f}, Z={z_oa[top_oa]:+.2f}, p={p_oa[top_oa]:.2e}, q={q_oa[top_oa]:.3e}")
    del df21_tmp, sub21, dZ_oarsi  


    df20 = pd.read_parquet(P6_DIR / "20_oai_v00_tier1_2_radiomics_5808_raw.parquet")
    df20["ID"] = df20["ID"].astype(str).str.strip()

    df20 = df20.set_index("TAG").loc[df24["TAG"]].reset_index()
    assert (df20["TAG"].values == df24["TAG"].values).all()

    col_idx = {c: i for i, c in enumerate(feat_cols)}
    idx_A = np.array([col_idx[c] for c in fdict.loc[fdict["BLOCK"] == "A", "FEATURE_NAME"]])
    idx_A_orig = np.array([col_idx[c] for c in fdict.loc[(fdict["BLOCK"] == "A") & (fdict["IMAGE_TYPE"] == "original"), "FEATURE_NAME"]])
    idx_A_log = np.array([col_idx[c] for c in fdict.loc[(fdict["BLOCK"] == "A") & (fdict["IMAGE_TYPE"] != "original"), "FEATURE_NAME"]])
    idx_B = np.array([col_idx[c] for c in fdict.loc[(fdict["BLOCK"] == "B") & (fdict["IMAGE_TYPE"] != "qc"), "FEATURE_NAME"]])
    idx_C = np.array([col_idx[c] for c in fdict.loc[fdict["BLOCK"] == "C", "FEATURE_NAME"]])


    a_sh_cols = fdict.loc[(fdict["BLOCK"] == "A") & (fdict["DEPTH"] == "0_5mm"), "FEATURE_NAME"].tolist()
    a_dp_cols = [c.replace("_0_5__", "_5_10__") for c in a_sh_cols]
    idx_A_sh = np.array([col_idx[c] for c in a_sh_cols])
    idx_A_dp = np.array([col_idx[c] for c in a_dp_cols])

    X_RAW_ALL = df20[feat_cols].to_numpy(dtype=np.float64)
    BATCH8_ALL = (df20["SERIAL_NUM"].astype(str) + "_" + df20["SIDE"].astype(str)).to_numpy()
    SCANNER_ALL = df20["SERIAL_NUM"].astype(str).to_numpy()
    SIDE_ALL = df20["SIDE"].astype(str).to_numpy()
    ID_ALL = df20["ID"].to_numpy()


    pos_L_map = {r["ID"]: i for i, r in df20[["ID", "SIDE"]].iterrows() if r["SIDE"] == "L"}
    pos_R_map = {r["ID"]: i for i, r in df20[["ID", "SIDE"]].iterrows() if r["SIDE"] == "R"}
    pair_L_idx = np.array([pos_L_map[i] for i in bilat_ids])
    pair_R_idx = np.array([pos_R_map[i] for i in bilat_ids])


    class FoldComBat:
        def fit(self, X: np.ndarray, batch_labels: np.ndarray):
            X = np.asarray(X, dtype=np.float64)
            N, P = X.shape
            uniq_b, b_idx = np.unique(batch_labels, return_inverse=True)
            B = len(uniq_b)
            D_b = np.eye(B, dtype=np.float64)[b_idx]
            B_hat, _, _, _ = np.linalg.lstsq(D_b, X, rcond=None)
            n_b = D_b.sum(axis=0)
            grand_mean = (n_b[:, None] * B_hat).sum(axis=0) / N
            sd_pooled = np.sqrt(np.maximum(np.mean((X - D_b @ B_hat) ** 2, axis=0), 1e-12))
            Z = (X - grand_mean) / sd_pooled

            gamma_hat = np.zeros((B, P)); delta_hat = np.zeros((B, P))
            for b in range(B):
                zb = Z[b_idx == b]
                gamma_hat[b] = zb.mean(axis=0)
                delta_hat[b] = np.maximum(zb.var(axis=0, ddof=1), 1e-8)

            gamma_bar = gamma_hat.mean(axis=1)
            t2 = np.maximum(gamma_hat.var(axis=1, ddof=1), 1e-8)
            m_d = delta_hat.mean(axis=1)
            s2_d = np.maximum(delta_hat.var(axis=1, ddof=1), 1e-8)
            a_prior = (2.0 * s2_d + m_d ** 2) / s2_d
            b_prior = (m_d * s2_d + m_d ** 3) / s2_d

            gamma_star, delta_star = np.zeros_like(gamma_hat), np.zeros_like(delta_hat)
            for b in range(B):
                zb = Z[b_idx == b]; nb = zb.shape[0]
                g_old, d_old = gamma_hat[b].copy(), delta_hat[b].copy()
                for _ in range(80):
                    g_new = (nb * t2[b] * gamma_hat[b] + d_old * gamma_bar[b]) / (nb * t2[b] + d_old)
                    d_new = (0.5 * np.sum((zb - g_new[None, :]) ** 2, axis=0) + b_prior[b]) / (0.5 * nb + a_prior[b] - 1.0)
                    if max(np.max(np.abs(g_new - g_old) / (np.abs(g_old) + 1e-8)),
                           np.max(np.abs(d_new - d_old) / (np.abs(d_old) + 1e-8))) < 1e-4:
                        g_old, d_old = g_new, d_new; break
                    g_old, d_old = g_new, d_new
                gamma_star[b], delta_star[b] = g_old, np.maximum(d_old, 1e-8)

            self.batches_ = {str(u): i for i, u in enumerate(uniq_b)}
            self.grand_mean_ = grand_mean
            self.sd_pooled_ = sd_pooled
            self.gamma_star_ = gamma_star
            self.delta_star_ = delta_star
            return self

        def transform(self, X: np.ndarray, batch_labels: np.ndarray, unseen_mode="side_align") -> np.ndarray:
            """
            Known batches (validation folds in five-fold CV): apply the (gamma_star, delta_star) transformation fitted strictly on the training fold;
            Unseen scanner (LOSO held-out site): unseen_mode='side_align' aligns unlabeled images from the new site to the reference mean/variance by side in an unsupervised manner (no label leakage).
            """
            X = np.asarray(X, dtype=np.float64)
            X_adj = np.empty_like(X)
            bl_str = np.asarray(batch_labels, dtype=str)
            Z = (X - self.grand_mean_) / self.sd_pooled_
            handled = np.zeros(len(X), dtype=bool)
            for b_name, bi in self.batches_.items():
                m = bl_str == b_name
                if np.any(m):
                    X_adj[m] = ((Z[m] - self.gamma_star_[bi]) / np.sqrt(self.delta_star_[bi])) * self.sd_pooled_ + self.grand_mean_
                    handled[m] = True
            if not np.all(handled):
                for u in np.unique(bl_str[~handled]):
                    m = bl_str == u
                    if unseen_mode == "side_align" and np.sum(m) >= 10:
                        mu_u = X[m].mean(axis=0)
                        sd_u = np.maximum(X[m].std(axis=0, ddof=1), 1e-8)
                        X_adj[m] = ((X[m] - mu_u) / sd_u) * self.sd_pooled_ + self.grand_mean_
                    else:
                        X_adj[m] = X[m]
            return X_adj


    def build_block_signature(X_tr, y_tr, X_va, top_k_grid, C_grid=(0.002, 0.01, 0.05, 0.25),
                              groups_tr=None, inner_splits=4, seed=42):
        """
        Tune (top_k, C) strictly within the training fold and generate:
          1) oof_tr: unbiased log-odds risk scores from cross-validation within the training fold (for meta-model fitting, avoiding overfitted weights)
          2) pred_va: validation-fold log-odds risk scores after refitting on the full training fold
          3) coef_full: sparse vector of standardized coefficients from the full training fold (for subsequent feature importance summaries)
        """
        P_dim = X_tr.shape[1]
        k_list = sorted(set(min(k, P_dim) for k in top_k_grid))
        if groups_tr is not None:
            splitter = StratifiedGroupKFold(n_splits=inner_splits)
            folds = list(splitter.split(X_tr, y_tr, groups_tr))
        else:
            splitter = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
            folds = list(splitter.split(X_tr, y_tr))

        cache = []
        for itr, iva in folds:
            sc = StandardScaler()
            xtr = np.clip(sc.fit_transform(X_tr[itr]), -6.0, 6.0)
            xva = np.clip(sc.transform(X_tr[iva]), -6.0, 6.0)
            ytr = y_tr[itr]
            if len(k_list) == 1 and k_list[0] == P_dim:
                order = np.arange(P_dim)
            else:
                m1, m0 = xtr[ytr == 1].mean(0), xtr[ytr == 0].mean(0)
                v1, v0 = xtr[ytr == 1].var(0) + 1e-8, xtr[ytr == 0].var(0) + 1e-8
                t_abs = np.abs(m1 - m0) / np.sqrt(v1 / max(1, (ytr == 1).sum()) + v0 / max(1, (ytr == 0).sum()))
                order = np.argsort(t_abs)[::-1]
            cache.append((iva, xtr, xva, ytr, order))

        best_auc, best_cfg, best_oof = -1.0, (k_list[0], C_grid[0]), np.zeros(len(y_tr))
        for k in k_list:
            for C in C_grid:
                oof = np.zeros(len(y_tr))
                for iva, xtr, xva, ytr, order in cache:
                    sel = order[:k]
                    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=300)
                    clf.fit(xtr[:, sel], ytr)
                    oof[iva] = clf.decision_function(xva[:, sel])
                auc = roc_auc_score(y_tr, oof)
                if auc > best_auc:
                    best_auc, best_cfg, best_oof = auc, (k, C), oof

        sc_f = StandardScaler()
        xtr_f = np.clip(sc_f.fit_transform(X_tr), -6.0, 6.0)
        xva_f = np.clip(sc_f.transform(X_va), -6.0, 6.0)
        if best_cfg[0] == P_dim:
            sel_f = np.arange(P_dim)
        else:
            m1, m0 = xtr_f[y_tr == 1].mean(0), xtr_f[y_tr == 0].mean(0)
            v1, v0 = xtr_f[y_tr == 1].var(0) + 1e-8, xtr_f[y_tr == 0].var(0) + 1e-8
            t_abs = np.abs(m1 - m0) / np.sqrt(v1 / max(1, (y_tr == 1).sum()) + v0 / max(1, (y_tr == 0).sum()))
            sel_f = np.argsort(t_abs)[::-1][:best_cfg[0]]
        clf_f = LogisticRegression(C=best_cfg[1], solver="lbfgs", max_iter=400)
        clf_f.fit(xtr_f[:, sel_f], y_tr)
        pred_va = clf_f.decision_function(xva_f[:, sel_f])

        coef_full = np.zeros(P_dim, dtype=np.float64)
        coef_full[sel_f] = clf_f.coef_[0]
        return best_oof, pred_va, coef_full

    def fit_meta_and_predict(Z_tr_list, y_tr, Z_va_list):
        Xtr = np.column_stack(Z_tr_list)
        Xva = np.column_stack(Z_va_list)
        sc = StandardScaler()
        Xtr_s = np.clip(sc.fit_transform(Xtr), -6.0, 6.0)
        Xva_s = np.clip(sc.transform(Xva), -6.0, 6.0)
        meta = LogisticRegression(C=1.0, solver="lbfgs", max_iter=400)
        meta.fit(Xtr_s, y_tr)
        return meta.predict_proba(Xva_s)[:, 1]

    def paired_bootstrap_auc_diff(y_true, p_new, p_base, n_boot=2000, seed=42):
        rng = np.random.default_rng(seed)
        y_true = np.asarray(y_true)
        p_new, p_base = np.asarray(p_new), np.asarray(p_base)
        auc_new = roc_auc_score(y_true, p_new)
        auc_base = roc_auc_score(y_true, p_base)
        diff_obs = auc_new - auc_base
        n = len(y_true)
        diffs, aucs_n = [], []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = y_true[idx]
            if yb.min() == yb.max():
                continue
            an = roc_auc_score(yb, p_new[idx])
            ab = roc_auc_score(yb, p_base[idx])
            aucs_n.append(an); diffs.append(an - ab)
        aucs_n, diffs = np.array(aucs_n), np.array(diffs)
        ci_lo, ci_hi = np.percentile(aucs_n, [2.5, 97.5])
        d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])
    
        p_val = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
        p_val = max(p_val, 1.0 / len(diffs))
        return auc_new, ci_lo, ci_hi, diff_obs, d_lo, d_hi, p_val


    MODEL_NAMES = [
        "M1: Clin+Xray",
        "M2: +Block C (Cart/Men)",
        "M3: +Block B (BML/Hypo)",
        "M4: +Block A (Orig Only)",
        "M5: +Block A (LoG+Grad)",
    ]


    p_d_inj = pd.to_numeric(df25["V00_INJ_L"], errors="coerce").fillna(0).to_numpy() - pd.to_numeric(df25["V00_INJ_R"], errors="coerce").fillna(0).to_numpy()
    p_d_srg = pd.to_numeric(df25["V00_KSURG_L"], errors="coerce").fillna(0).to_numpy() - pd.to_numeric(df25["V00_KSURG_R"], errors="coerce").fillna(0).to_numpy()
    p_d_jsw_raw = pd.to_numeric(df25["V00_MCMJSW_L"], errors="coerce").to_numpy() - pd.to_numeric(df25["V00_MCMJSW_R"], errors="coerce").to_numpy()
    p_d_jsw = np.nan_to_num(p_d_jsw_raw, nan=0.0)
    X_PAIR_CLIN = np.column_stack([p_d_inj, p_d_srg, p_d_jsw])


    age_k = pd.to_numeric(df24["V00AGE"], errors="coerce").fillna(df24["V00AGE"].median()).to_numpy(float)
    sex_k = df24["IS_FEMALE"].to_numpy(float)
    bmi_k = pd.to_numeric(df24["P01BMI"], errors="coerce").fillna(df24["P01BMI"].median()).to_numpy(float)
    inj_k = pd.to_numeric(df24["V00_INJ"], errors="coerce").fillna(0.0).to_numpy(float)
    srg_k = pd.to_numeric(df24["V00_KSURG"], errors="coerce").fillna(0.0).to_numpy(float)
    side_k = (df24["SIDE"] == "R").to_numpy(float)
    kl_k = pd.get_dummies(df24["KL"].astype(int), prefix="KL", drop_first=True, dtype=float).to_numpy()
    X_KNEE_CLIN = np.column_stack([age_k, sex_k, bmi_k, side_k, inj_k, srg_k, kl_k])

    TASKS = [
        {"key": "ARM4_PAIR",  "title": "Arm 4: Cross-Sec Pain (Paired, n=310)",     "mode": "pair",
         "pair_idx": np.where((df25["ARM4_CROSS_PAIN_0_VS_GE3"] == 1) & (df25["ARM4_PAIN_SIDE"].isin(["L", "R"])))[0],
         "side_col": "ARM4_PAIN_SIDE"},
        {"key": "ARM1_PAIR",  "title": "Arm 1: 48M JSW Collapse (Paired, n=381)",   "mode": "pair",
         "pair_idx": np.where((df25["ARM1_STRUCT_COX_48M"] == 1) & (df25["ARM1_STRUCT_COX_SIDE"].isin(["L", "R"])))[0],
         "side_col": "ARM1_STRUCT_COX_SIDE"},
        {"key": "ARM3_PAIR",  "title": "Arm 3: 16Y KR (Paired, n=166)",             "mode": "pair",
         "pair_idx": np.where((df25["ARM3_KR_STRAT_COX_16Y"] == 1) & (df25["ARM3_KR_FIRST_SIDE"].isin(["L", "R"])))[0],
         "side_col": "ARM3_KR_FIRST_SIDE"},
        {"key": "KR16Y_KNEE", "title": "Full Cohort: 16Y KR (Knee-Level, N=1938)",  "mode": "knee",
         "y_all": df24["A3_KR_CONFIRMED"].to_numpy(dtype=int)},
    ]

    def run_cv_scheme(task: dict, scheme: str):
        """
        scheme = 'CV5' (five-fold ID-grouped stratified cross-validation; ComBat for validation folds uses training-fold parameters only)
               | 'LOSO' (leave-one-scanner-out external validation across four scanners; unsupervised side-specific alignment of the held-out site, with no label leakage)
        """
        mode = task["mode"]
        if mode == "pair":
            pidx = task["pair_idx"]
            y = (df25.iloc[pidx][task["side_col"]].values == "L").astype(int)
            ids = df25.iloc[pidx]["ID"].to_numpy()
            scanners = df25.iloc[pidx]["SERIAL_NUM"].astype(str).to_numpy()
            X_clin = X_PAIR_CLIN[pidx]
            if scheme == "CV5":
                strata = pd.Series(y).astype(str) + "_" + pd.Series(scanners)
                folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), strata))
            else:
                uniq_sn = sorted(np.unique(scanners))
                folds = [(np.where(scanners != sn)[0], np.where(scanners == sn)[0]) for sn in uniq_sn]
        else:
            y = task["y_all"]
            ids = ID_ALL
            scanners = SCANNER_ALL
            X_clin = X_KNEE_CLIN
            if scheme == "CV5":
                folds = list(StratifiedGroupKFold(n_splits=5).split(np.zeros(len(y)), y, ids))
            else:
                uniq_sn = sorted(np.unique(scanners))
                folds = [(np.where(scanners != sn)[0], np.where(scanners == sn)[0]) for sn in uniq_sn]

        preds = {m: np.zeros(len(y), dtype=np.float64) for m in MODEL_NAMES}
        fold_aucs_m5 = []
        rad_coefs = []  

        for f_i, (tr_i, va_i) in enumerate(folds):
        
            train_ids_set = set(ids[tr_i])
            val_ids_set = set(ids[va_i])
            assert train_ids_set.isdisjoint(val_ids_set), "FATAL: Train/Val subject ID leakage detected!"

        
        
        
            knee_tr_mask = np.isin(ID_ALL, list(train_ids_set))
            knee_va_mask = np.isin(ID_ALL, list(val_ids_set))
            cb = FoldComBat().fit(X_RAW_ALL[knee_tr_mask][:, idx_A], BATCH8_ALL[knee_tr_mask])

        
            X_work = X_RAW_ALL.copy()
            # X_work[knee_tr_mask[:, None], idx_A[None, :]] = cb.transform(X_RAW_ALL[knee_tr_mask][:, idx_A], BATCH8_ALL[knee_tr_mask])
            # X_work[knee_va_mask[:, None], idx_A[None, :]] = cb.transform(
            #     X_RAW_ALL[knee_va_mask][:, idx_A], BATCH8_ALL[knee_va_mask],
            #     unseen_mode="side_align" if scheme == "LOSO" else "known"
            # )
            X_work[np.ix_(knee_tr_mask, idx_A)] = cb.transform(
                X_RAW_ALL[np.ix_(knee_tr_mask, idx_A)], BATCH8_ALL[knee_tr_mask]
            )
            X_work[np.ix_(knee_va_mask, idx_A)] = cb.transform(
                X_RAW_ALL[np.ix_(knee_va_mask, idx_A)], BATCH8_ALL[knee_va_mask],
                unseen_mode="side_align" if scheme == "LOSO" else "known"
            )
        
            X_A_grad = X_work[:, idx_A_sh] - X_work[:, idx_A_dp]

        
            if mode == "pair":
                L_tr, R_tr = pair_L_idx[pidx[tr_i]], pair_R_idx[pidx[tr_i]]
                L_va, R_va = pair_L_idx[pidx[va_i]], pair_R_idx[pidx[va_i]]
                def get_blk(cols_idx):
                    return X_work[L_tr][:, cols_idx] - X_work[R_tr][:, cols_idx], X_work[L_va][:, cols_idx] - X_work[R_va][:, cols_idx]
                XC_tr, XC_va = get_blk(idx_C)
                XB_tr, XB_va = get_blk(idx_B)
                XA0_tr, XA0_va = get_blk(idx_A_orig)
                XAL_tr, XAL_va = get_blk(idx_A_log)
                XAG_tr, XAG_va = X_A_grad[L_tr] - X_A_grad[R_tr], X_A_grad[L_va] - X_A_grad[R_va]
                grp_in = None
            else:
                XC_tr, XC_va = X_work[tr_i][:, idx_C], X_work[va_i][:, idx_C]
                XB_tr, XB_va = X_work[tr_i][:, idx_B], X_work[va_i][:, idx_B]
                XA0_tr, XA0_va = X_work[tr_i][:, idx_A_orig], X_work[va_i][:, idx_A_orig]
                XAL_tr, XAL_va = X_work[tr_i][:, idx_A_log], X_work[va_i][:, idx_A_log]
                XAG_tr, XAG_va = X_A_grad[tr_i], X_A_grad[va_i]
                grp_in = ids[tr_i]

        
            XA_full_tr = np.hstack([XA0_tr, XAL_tr, XAG_tr])
            XA_full_va = np.hstack([XA0_va, XAL_va, XAG_va])

            y_tr, y_va = y[tr_i], y[va_i]
            Xcl_tr, Xcl_va = X_clin[tr_i], X_clin[va_i]

        
            c_oof, c_va, _ = build_block_signature(XC_tr, y_tr, XC_va, top_k_grid=(42,), groups_tr=grp_in, seed=42 + f_i)
            b_oof, b_va, _ = build_block_signature(XB_tr, y_tr, XB_va, top_k_grid=(30, 180), groups_tr=grp_in, seed=142 + f_i)
            a0_oof, a0_va, _ = build_block_signature(XA0_tr, y_tr, XA0_va, top_k_grid=(60, 200, 600, XA0_tr.shape[1]), groups_tr=grp_in, seed=242 + f_i)
            af_oof, af_va, af_coef = build_block_signature(XA_full_tr, y_tr, XA_full_va, top_k_grid=(80, 250, 800, XA_full_tr.shape[1]), groups_tr=grp_in, seed=342 + f_i)
            rad_coefs.append(af_coef)

        
            preds[MODEL_NAMES[0]][va_i] = fit_meta_and_predict([Xcl_tr], y_tr, [Xcl_va])
            preds[MODEL_NAMES[1]][va_i] = fit_meta_and_predict([Xcl_tr, c_oof[:, None]], y_tr, [Xcl_va, c_va[:, None]])
            preds[MODEL_NAMES[2]][va_i] = fit_meta_and_predict([Xcl_tr, c_oof[:, None], b_oof[:, None]], y_tr, [Xcl_va, c_va[:, None], b_va[:, None]])
            preds[MODEL_NAMES[3]][va_i] = fit_meta_and_predict([Xcl_tr, c_oof[:, None], b_oof[:, None], a0_oof[:, None]], y_tr, [Xcl_va, c_va[:, None], b_va[:, None], a0_va[:, None]])
            preds[MODEL_NAMES[4]][va_i] = fit_meta_and_predict([Xcl_tr, c_oof[:, None], b_oof[:, None], af_oof[:, None]], y_tr, [Xcl_va, c_va[:, None], b_va[:, None], af_va[:, None]])
            fold_aucs_m5.append(roc_auc_score(y_va, preds[MODEL_NAMES[4]][va_i]))

        return y, preds, fold_aucs_m5, np.mean(rad_coefs, axis=0)


    import os
    import time
    import warnings
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss
    from IPython.display import display

    assert all(k in globals() for k in ["X_RAW_ALL", "FoldComBat", "df24", "df25", "idx_A", "idx_B", "idx_C", "TASKS"]), \
        "Ensure that Cell 7 has finished running in the current kernel!"

    t0 = time.perf_counter()

    def fast_corr_prune(X_std: np.ndarray, ranked_idx: np.ndarray, max_keep: int, corr_thr: float = 0.85) -> np.ndarray:
        """Perform greedy redundancy pruning (|r| < corr_thr) in order of importance on the standardized matrix, within the training fold only."""
        kept = []
        n = float(X_std.shape[0])
        for j in ranked_idx:
            if not kept:
                kept.append(int(j))
            else:
                corrs = np.abs(X_std[:, kept].T @ X_std[:, int(j)]) / n
                if float(np.max(corrs)) < corr_thr:
                    kept.append(int(j))
            if len(kept) >= max_keep:
                break
        return np.array(kept, dtype=int)

    def rank_features(X_std: np.ndarray, y: np.ndarray, target_resid: np.ndarray = None) -> np.ndarray:
        """If target_resid (= y - p_base_oof) is supplied, perform orthogonal selection by absolute correlation with the residuals; otherwise rank by the two-sample |t| statistic."""
        if target_resid is not None:
            r = target_resid - target_resid.mean()
            scores = np.abs(X_std.T @ r)
            return np.argsort(scores)[::-1]
        m1, m0 = X_std[y == 1].mean(0), X_std[y == 0].mean(0)
        v1, v0 = X_std[y == 1].var(0) + 1e-8, X_std[y == 0].var(0) + 1e-8
        t_abs = np.abs(m1 - m0) / np.sqrt(v1 / max(1, (y == 1).sum()) + v0 / max(1, (y == 0).sum()))
        return np.argsort(t_abs)[::-1]

    def build_sparse_signature(
        X_tr, y_tr, X_va,
        k_grid=(8, 20, 50),
        pen_C_grid=(("l1", 0.05), ("l1", 0.2), ("l2", 0.02), ("l2", 0.1), ("l2", 0.5)),
        corr_thr=0.85,
        resid_tr=None,
        groups_tr=None,
        inner_splits=4,
        seed=42,
    ):
        """
        Enhanced within-fold sparse block signature estimator:
        - Within-fold standardization -> rank by |t| or residual-based orthogonal selection -> greedy correlation pruning (|r|<0.85) -> L1/L2 tuning;
        - Return unbiased training-fold OOF risk scores, validation-fold risk scores, and final feature coefficients.
        """
        P_dim = X_tr.shape[1]
        k_list = sorted(set(min(k, P_dim) for k in k_grid))
        max_k = max(k_list)
        cand_pool = min(P_dim, max(max_k * 6, 200))

        if groups_tr is not None:
            folds = list(StratifiedGroupKFold(n_splits=inner_splits).split(X_tr, y_tr, groups_tr))
        else:
            folds = list(StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed).split(X_tr, y_tr))

        cache = []
        for itr, iva in folds:
            sc = StandardScaler()
            xtr = np.clip(sc.fit_transform(X_tr[itr]), -6.0, 6.0)
            xva = np.clip(sc.transform(X_tr[iva]), -6.0, 6.0)
            ytr = y_tr[itr]
            rtr = resid_tr[itr] if resid_tr is not None else None
            ranked = rank_features(xtr, ytr, rtr)
            pruned = fast_corr_prune(xtr, ranked[:cand_pool], max_keep=max_k, corr_thr=corr_thr) if corr_thr < 1.0 else ranked[:max_k]
            cache.append((iva, xtr, xva, ytr, pruned))

        best_auc, best_cfg, best_oof = -1.0, (k_list[0], pen_C_grid[0][0], pen_C_grid[0][1]), np.zeros(len(y_tr))
        for k in k_list:
            for pen, C in pen_C_grid:
                oof = np.zeros(len(y_tr))
                for iva, xtr, xva, ytr, pruned in cache:
                    sel = pruned[:min(k, len(pruned))]
                    clf = LogisticRegression(penalty=pen, C=C, solver="liblinear", max_iter=300, random_state=seed)
                    clf.fit(xtr[:, sel], ytr)
                    oof[iva] = clf.decision_function(xva[:, sel])
                auc = roc_auc_score(y_tr, oof)
                if auc > best_auc:
                    best_auc, best_cfg, best_oof = auc, (k, pen, C), oof

    
        sc_f = StandardScaler()
        xtr_f = np.clip(sc_f.fit_transform(X_tr), -6.0, 6.0)
        xva_f = np.clip(sc_f.transform(X_va), -6.0, 6.0)
        ranked_f = rank_features(xtr_f, y_tr, resid_tr)
        pruned_f = fast_corr_prune(xtr_f, ranked_f[:cand_pool], max_keep=best_cfg[0], corr_thr=corr_thr) if corr_thr < 1.0 else ranked_f[:best_cfg[0]]
        clf_f = LogisticRegression(penalty=best_cfg[1], C=best_cfg[2], solver="liblinear", max_iter=400, random_state=seed)
        clf_f.fit(xtr_f[:, pruned_f], y_tr)
        pred_va = clf_f.decision_function(xva_f[:, pruned_f])
        coef_full = np.zeros(P_dim, dtype=np.float64)
        coef_full[pruned_f] = clf_f.coef_[0]
        return best_oof, pred_va, coef_full

    def fit_meta_tuned(Z_tr_list, y_tr, Z_va_list, groups_tr=None, seed=42):
        """Tune an L2-regularized meta-fusion model within the training fold to prevent AUC degradation from small samples or highly collinear signatures."""
        Xtr = np.column_stack(Z_tr_list)
        Xva = np.column_stack(Z_va_list)
        sc = StandardScaler()
        Xtr_s = np.clip(sc.fit_transform(Xtr), -6.0, 6.0)
        Xva_s = np.clip(sc.transform(Xva), -6.0, 6.0)

        if groups_tr is not None:
            folds = list(StratifiedGroupKFold(n_splits=4).split(Xtr_s, y_tr, groups_tr))
        else:
            folds = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=seed).split(Xtr_s, y_tr))

        best_auc, best_C, best_oof_p = -1.0, 0.2, np.zeros(len(y_tr))
        for C in (0.02, 0.1, 0.5, 2.0):
            oof_p = np.zeros(len(y_tr))
            for itr, iva in folds:
                m = LogisticRegression(C=C, solver="lbfgs", max_iter=300)
                m.fit(Xtr_s[itr], y_tr[itr])
                oof_p[iva] = m.predict_proba(Xtr_s[iva])[:, 1]
            auc = roc_auc_score(y_tr, oof_p)
            if auc > best_auc:
                best_auc, best_C, best_oof_p = auc, C, oof_p

        m_full = LogisticRegression(C=best_C, solver="lbfgs", max_iter=400)
        m_full.fit(Xtr_s, y_tr)
        return best_oof_p, m_full.predict_proba(Xva_s)[:, 1]

    def harrell_c_index(time_arr, event_arr, risk_score) -> float:
        t = np.asarray(time_arr, dtype=np.float64)
        e = np.asarray(event_arr, dtype=int)
        r = np.asarray(risk_score, dtype=np.float64)
        ev_idx = np.where(e == 1)[0]
        conc, perm = 0.0, 0.0
        for i in ev_idx:
            comp = t > t[i]
            if not np.any(comp):
                continue
            rc = r[comp]
            perm += rc.size
            conc += np.sum(r[i] > rc) + 0.5 * np.sum(r[i] == rc)
        return float(conc / perm) if perm > 0 else np.nan


    TASKS_V2 = list(TASKS) + [
        {"key": "OARSI_JSN_PAIR", "title": "External: Official OARSI JSN (Paired, n=227)", "mode": "pair",
         "pair_idx": np.where((df25["OARSI_JSN_DISCORDANT"] == 1) & (df25["OARSI_JSN_PROG_SIDE"].isin(["L", "R"])))[0],
         "side_col": "OARSI_JSN_PROG_SIDE"},
    ]


    idx_A_dess_log = np.array([col_idx[c] for c in fdict.loc[(fdict["BLOCK"] == "A") & (fdict["SEQ"] == "DESS") & (fdict["IMAGE_TYPE"] != "original"), "FEATURE_NAME"]])

    STANDALONE_KEYS = ["Only_BlockC (42)", "Only_BlockB (180)", "Only_BlockA_Orig (3348)", "Only_BlockA_LoG+Grad (5022)"]
    NESTED_KEYS = ["M1: Clin+Xray", "M2: +BlockC (Sparse)", "M3: +BlockB (Sparse)", "M5_Std: +BlockA (Pruned)", "M5_Orth: +BlockA (Resid-Orth)"]

    def run_optimized_cv(task: dict, scheme: str = "CV5"):
        mode = task["mode"]
        if mode == "pair":
            pidx = task["pair_idx"]
            y = (df25.iloc[pidx][task["side_col"]].values == "L").astype(int)
            ids = df25.iloc[pidx]["ID"].to_numpy()
            scanners = df25.iloc[pidx]["SERIAL_NUM"].astype(str).to_numpy()
            X_clin = X_PAIR_CLIN[pidx]
            if scheme == "CV5":
                strata = pd.Series(y).astype(str) + "_" + pd.Series(scanners)
                folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), strata))
            else:
                folds = [(np.where(scanners != sn)[0], np.where(scanners == sn)[0]) for sn in sorted(np.unique(scanners))]
        else:
            y = task["y_all"]
            ids = ID_ALL
            scanners = SCANNER_ALL
            X_clin = X_KNEE_CLIN
            if scheme == "CV5":
                folds = list(StratifiedGroupKFold(n_splits=5).split(np.zeros(len(y)), y, ids))
            else:
                folds = [(np.where(scanners != sn)[0], np.where(scanners == sn)[0]) for sn in sorted(np.unique(scanners))]

        preds_sa = {k: np.zeros(len(y)) for k in STANDALONE_KEYS}
        preds_ns = {k: np.zeros(len(y)) for k in NESTED_KEYS}
        orth_coefs = []

        for f_i, (tr_i, va_i) in enumerate(folds):
            tr_ids, va_ids = set(ids[tr_i]), set(ids[va_i])
            assert tr_ids.isdisjoint(va_ids)

            knee_tr_m = np.isin(ID_ALL, list(tr_ids))
            knee_va_m = np.isin(ID_ALL, list(va_ids))
            cb = FoldComBat().fit(X_RAW_ALL[np.ix_(knee_tr_m, idx_A)], BATCH8_ALL[knee_tr_m])

            X_work = X_RAW_ALL.copy()
            X_work[np.ix_(knee_tr_m, idx_A)] = cb.transform(X_RAW_ALL[np.ix_(knee_tr_m, idx_A)], BATCH8_ALL[knee_tr_m])
            X_work[np.ix_(knee_va_m, idx_A)] = cb.transform(
                X_RAW_ALL[np.ix_(knee_va_m, idx_A)], BATCH8_ALL[knee_va_m],
                unseen_mode="side_align" if scheme == "LOSO" else "known"
            )
            X_A_grad = X_work[:, idx_A_sh] - X_work[:, idx_A_dp]

            if mode == "pair":
                L_tr, R_tr = pair_L_idx[pidx[tr_i]], pair_R_idx[pidx[tr_i]]
                L_va, R_va = pair_L_idx[pidx[va_i]], pair_R_idx[pidx[va_i]]
                def blk(cidx):
                    return X_work[L_tr][:, cidx] - X_work[R_tr][:, cidx], X_work[L_va][:, cidx] - X_work[R_va][:, cidx]
                XC_tr, XC_va = blk(idx_C)
                XB_tr, XB_va = blk(idx_B)
                XA0_tr, XA0_va = blk(idx_A_orig)
                XAL_tr, XAL_va = blk(idx_A_dess_log)
                XAG_tr, XAG_va = X_A_grad[L_tr] - X_A_grad[R_tr], X_A_grad[L_va] - X_A_grad[R_va]
                grp_in = None
            else:
                XC_tr, XC_va = X_work[tr_i][:, idx_C], X_work[va_i][:, idx_C]
                XB_tr, XB_va = X_work[tr_i][:, idx_B], X_work[va_i][:, idx_B]
                XA0_tr, XA0_va = X_work[tr_i][:, idx_A_orig], X_work[va_i][:, idx_A_orig]
                XAL_tr, XAL_va = X_work[tr_i][:, idx_A_dess_log], X_work[va_i][:, idx_A_dess_log]
                XAG_tr, XAG_va = X_A_grad[tr_i], X_A_grad[va_i]
                grp_in = ids[tr_i]

            XA_lg_tr = np.hstack([XAL_tr, XAG_tr])     
            XA_lg_va = np.hstack([XAL_va, XAG_va])
            XA_all_tr = np.hstack([XA0_tr, XA_lg_tr])  
            XA_all_va = np.hstack([XA0_va, XA_lg_va])

            y_tr, Xcl_tr, Xcl_va = y[tr_i], X_clin[tr_i], X_clin[va_i]

        
            c_oof, c_va, _ = build_sparse_signature(XC_tr, y_tr, XC_va, k_grid=(6, 15, 42), corr_thr=0.90, groups_tr=grp_in, seed=42 + f_i)
            b_oof, b_va, _ = build_sparse_signature(XB_tr, y_tr, XB_va, k_grid=(10, 25, 60), corr_thr=0.85, groups_tr=grp_in, seed=142 + f_i)
            a0_oof, a0_va, _ = build_sparse_signature(XA0_tr, y_tr, XA0_va, k_grid=(15, 40, 100), corr_thr=0.85, groups_tr=grp_in, seed=242 + f_i)
            alg_oof, alg_va, _ = build_sparse_signature(XA_lg_tr, y_tr, XA_lg_va, k_grid=(15, 40, 100), corr_thr=0.85, groups_tr=grp_in, seed=342 + f_i)
            af_oof, af_va, _ = build_sparse_signature(XA_all_tr, y_tr, XA_all_va, k_grid=(20, 50, 120), corr_thr=0.85, groups_tr=grp_in, seed=442 + f_i)

            preds_sa[STANDALONE_KEYS[0]][va_i] = c_va
            preds_sa[STANDALONE_KEYS[1]][va_i] = b_va
            preds_sa[STANDALONE_KEYS[2]][va_i] = a0_va
            preds_sa[STANDALONE_KEYS[3]][va_i] = alg_va

        
            _, preds_ns[NESTED_KEYS[0]][va_i] = fit_meta_tuned([Xcl_tr], y_tr, [Xcl_va], groups_tr=grp_in, seed=10 + f_i)
            _, preds_ns[NESTED_KEYS[1]][va_i] = fit_meta_tuned([Xcl_tr, c_oof[:, None]], y_tr, [Xcl_va, c_va[:, None]], groups_tr=grp_in, seed=20 + f_i)
            m3_oof_p, preds_ns[NESTED_KEYS[2]][va_i] = fit_meta_tuned([Xcl_tr, c_oof[:, None], b_oof[:, None]], y_tr, [Xcl_va, c_va[:, None], b_va[:, None]], groups_tr=grp_in, seed=30 + f_i)

        
            _, preds_ns[NESTED_KEYS[3]][va_i] = fit_meta_tuned([Xcl_tr, c_oof[:, None], b_oof[:, None], af_oof[:, None]], y_tr, [Xcl_va, c_va[:, None], b_va[:, None], af_va[:, None]], groups_tr=grp_in, seed=40 + f_i)

            resid_m3 = y_tr - m3_oof_p
            ao_oof, ao_va, ao_coef = build_sparse_signature(
                XA_lg_tr, y_tr, XA_lg_va, k_grid=(10, 25, 60), corr_thr=0.85,
                resid_tr=resid_m3, groups_tr=grp_in, seed=542 + f_i
            )
            orth_coefs.append(ao_coef)
            _, preds_ns[NESTED_KEYS[4]][va_i] = fit_meta_tuned([Xcl_tr, c_oof[:, None], b_oof[:, None], ao_oof[:, None]], y_tr, [Xcl_va, c_va[:, None], b_va[:, None], ao_va[:, None]], groups_tr=grp_in, seed=50 + f_i)

        return y, preds_sa, preds_ns, np.mean(orth_coefs, axis=0)


    sa_rows, ns_rows = [], []
    opt_store = {}


    kr_ev_arr = df24["A3_KR_CONFIRMED"].to_numpy(dtype=int)
    kr_days_raw = pd.to_numeric(df24["A3_KR_DAYS"], errors="coerce").to_numpy(dtype=np.float64)
    max_day = float(np.nanmax(kr_days_raw)) + 1.0
    kr_time_arr = np.where((kr_ev_arr == 1) & np.isfinite(kr_days_raw), kr_days_raw, max_day)

    for task in TASKS_V2:
        tk0 = time.perf_counter()
        y_cv, psa_cv, pns_cv, _ = run_optimized_cv(task, "CV5")
        y_lo, psa_lo, pns_lo, _ = run_optimized_cv(task, "LOSO")
        opt_store[task["key"]] = {"y": y_cv, "psa_cv": psa_cv, "pns_cv": pns_cv, "pns_lo": pns_lo}

        sa_r = {"TASK": task["title"]}
        for k in STANDALONE_KEYS:
            sa_r[k] = f"{roc_auc_score(y_cv, psa_cv[k]):.3f} (LOSO {roc_auc_score(y_lo, psa_lo[k]):.3f})"
        sa_rows.append(sa_r)

        p_m2 = pns_cv[NESTED_KEYS[1]]
        p_m3 = pns_cv[NESTED_KEYS[2]]
        for k in NESTED_KEYS:
            pm = pns_cv[k]
            auc, lo, hi, d2, _, _, p2 = paired_bootstrap_auc_diff(y_cv, pm, p_m2, n_boot=2000, seed=42)
            _, _, _, d3, _, _, p3 = paired_bootstrap_auc_diff(y_cv, pm, p_m3, n_boot=2000, seed=43)
            c_str = f"{harrell_c_index(kr_time_arr, kr_ev_arr, pm):.3f}" if task["key"] == "KR16Y_KNEE" else "—"
            ns_rows.append({
                "TASK": task["title"], "MODEL": k,
                "CV5_AUC (95% CI)": f"{auc:.3f} ({lo:.3f}–{hi:.3f})",
                "Δvs_M2 (p)": "Ref" if k == NESTED_KEYS[1] else (f"{d2:+.3f} (p={p2:.3f})" if k != NESTED_KEYS[0] else f"{d2:+.3f}"),
                "Δvs_M3 (p)": "Ref" if k == NESTED_KEYS[2] else (f"{d3:+.3f} (p={p3:.3f})" if k in NESTED_KEYS[3:] else "—"),
                "BRIER": round(brier_score_loss(y_cv, pm), 4),
                "LOSO_AUC": round(roc_auc_score(y_lo, pns_lo[k]), 3),
                "C_INDEX": c_str,
            })
        print(f"[DONE] {task['title']:46s} ({time.perf_counter()-tk0:.1f}s) | Best Standalone: {max(roc_auc_score(y_cv, psa_cv[k]) for k in STANDALONE_KEYS):.3f} | M2→M3→M5_Orth: {roc_auc_score(y_cv, p_m2):.3f}→{roc_auc_score(y_cv, p_m3):.3f}→{roc_auc_score(y_cv, pns_cv[NESTED_KEYS[4]]):.3f}")

    df_sa = pd.DataFrame(sa_rows)
    df_ns = pd.DataFrame(ns_rows)

    print(f"\n=== 1. Standalone predictive performance ablation table by block (within-fold CV5 / four-scanner LOSO, without clinical covariates) ===")
    display(df_sa)

    print(f"\n=== 2. Enhanced nested fusion summary (sparse redundancy pruning + residual-based orthogonal selection + within-fold meta-model tuning | Total elapsed {time.perf_counter()-t0:.1f}s) ===")
    display(df_ns)

    for base in [P7_DIR, CLEAN_DIR]:
        atomic_save(df_sa, base / "table3c_phase7_standalone_block_ablation.csv", "csv")
        atomic_save(df_ns, base / "table3d_phase7_optimized_nested_cv_loso.csv", "csv")

# figure5: source Figure5_V2.2.py
if _stage == 'figure5':
    # -*- coding: utf-8 -*-
    """Figure 5 — Radiology Publication Edition V2.2 (read-only frozen inputs). ChatGPT 6.2 revision
    Original sparse model functions retained from Pasted text(5).txt.
    Default: reuse existing subject-level OOF audit; deterministic replay only if opted in.
    Python 3.9+; no new tuning or model selection.
    """
    import io
    import re
    import time
    import json
    import hashlib
    from datetime import datetime
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib import font_manager

    BASE = Path(os.environ["OAI_ROOT"])
    CMT = BASE / "cleaned_master_tables"
    FIG_OUT = BASE / "Radiology_20261207" / "fig_20261209"
    TAB_OUT = BASE / "Radiology_20261207" / "table_20261209"
    OOF_SOURCE = TAB_OUT / "fig5_sparse_arm4_oof_preds_audit.csv"
    ALLOW_DETERMINISTIC_REPLAY = False  # only change if previous OOF file is unavailable
    EXPORT_DPI = 1200
    SHOW_FIGURE = True
    SAVE_INTERNAL_OOF = False  # never submit or publicly share participant-level files

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.linewidth": .75, "axes.edgecolor": "#334155", "xtick.color": "#1F2937",
        "ytick.color": "#1F2937", "text.color": "#1F2937", "figure.facecolor": "white",
        "savefig.facecolor": "white", "savefig.transparent": False, "legend.framealpha": 1.0,
    })
    COL_M1, COL_M2, COL_M3 = "#929292", "#537FA8", "#368D83"
    COL_M3_DARK, COL_BLOCKB = "#25665F", "#C69A60"
    COL_TEXT, COL_MUTED, COL_GRID, COL_REF = "#1F2937", "#5A6577", "#E5E7EB", "#9CA3AF"
    COL_BAND, COL_SEG = "#F3F6F8", "#CBD5E1"
    TASK_A4 = "Arm 4: Cross-Sec Pain (Paired, n=310)"
    MODEL_NAMES = {"M1": "M1: Clin+Xray", "M2": "M2: +BlockC (Sparse)", "M3": "M3: +BlockB (Sparse)"}
    SCAN_LIST = ["20574", "20575", "20576", "20579"]

    def fast_corr_prune(X_std: np.ndarray, ranked_idx: np.ndarray, max_keep: int, corr_thr: float = 0.85) -> np.ndarray:
        kept = []
        n = float(X_std.shape[0])
        for j in ranked_idx:
            if not kept:
                kept.append(int(j))
            else:
                corrs = np.abs(X_std[:, kept].T @ X_std[:, int(j)]) / n
                if float(np.max(corrs)) < corr_thr:
                    kept.append(int(j))
            if len(kept) >= max_keep:
                break
        return np.array(kept, dtype=int)

    def rank_features(X_std: np.ndarray, y: np.ndarray) -> np.ndarray:
        m1, m0 = X_std[y == 1].mean(0), X_std[y == 0].mean(0)
        v1, v0 = X_std[y == 1].var(0) + 1e-8, X_std[y == 0].var(0) + 1e-8
        t_abs = np.abs(m1 - m0) / np.sqrt(v1 / max(1, (y == 1).sum()) + v0 / max(1, (y == 0).sum()))
        return np.argsort(t_abs)[::-1]

    def build_sparse_signature(
        X_tr, y_tr, X_va,
        k_grid=(8, 20, 50),
        pen_C_grid=(("l1", 0.05), ("l1", 0.2), ("l2", 0.02), ("l2", 0.1), ("l2", 0.5)),
        corr_thr=0.85,
        inner_splits=4,
        seed=42,
    ):
        P_dim = X_tr.shape[1]
        k_list = sorted(set(min(k, P_dim) for k in k_grid))
        max_k = max(k_list)
        cand_pool = min(P_dim, max(max_k * 6, 200))
        folds = list(StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed).split(X_tr, y_tr))

        cache = []
        for itr, iva in folds:
            sc = StandardScaler()
            xtr = np.clip(sc.fit_transform(X_tr[itr]), -6.0, 6.0)
            xva = np.clip(sc.transform(X_tr[iva]), -6.0, 6.0)
            ytr = y_tr[itr]
            ranked = rank_features(xtr, ytr)
            pruned = fast_corr_prune(xtr, ranked[:cand_pool], max_keep=max_k, corr_thr=corr_thr) if corr_thr < 1.0 else ranked[:max_k]
            cache.append((iva, xtr, xva, ytr, pruned))

        best_auc, best_cfg, best_oof = -1.0, (k_list[0], pen_C_grid[0][0], pen_C_grid[0][1]), np.zeros(len(y_tr))
        for k in k_list:
            for pen, C in pen_C_grid:
                oof = np.zeros(len(y_tr))
                for iva, xtr, xva, ytr, pruned in cache:
                    sel = pruned[:min(k, len(pruned))]
                    clf = LogisticRegression(penalty=pen, C=C, solver="liblinear", max_iter=300, random_state=seed)
                    clf.fit(xtr[:, sel], ytr)
                    oof[iva] = clf.decision_function(xva[:, sel])
                auc = roc_auc_score(y_tr, oof)
                if auc > best_auc:
                    best_auc, best_cfg, best_oof = auc, (k, pen, C), oof

        sc_f = StandardScaler()
        xtr_f = np.clip(sc_f.fit_transform(X_tr), -6.0, 6.0)
        xva_f = np.clip(sc_f.transform(X_va), -6.0, 6.0)
        ranked_f = rank_features(xtr_f, y_tr)
        pruned_f = fast_corr_prune(xtr_f, ranked_f[:cand_pool], max_keep=best_cfg[0], corr_thr=corr_thr) if corr_thr < 1.0 else ranked_f[:best_cfg[0]]
        clf_f = LogisticRegression(penalty=best_cfg[1], C=best_cfg[2], solver="liblinear", max_iter=400, random_state=seed)
        clf_f.fit(xtr_f[:, pruned_f], y_tr)
        pred_va = clf_f.decision_function(xva_f[:, pruned_f])
        return best_oof, pred_va

    def fit_meta_tuned(Z_tr_list, y_tr, Z_va_list, seed=42):
        Xtr = np.column_stack(Z_tr_list)
        Xva = np.column_stack(Z_va_list)
        sc = StandardScaler()
        Xtr_s = np.clip(sc.fit_transform(Xtr), -6.0, 6.0)
        Xva_s = np.clip(sc.transform(Xva), -6.0, 6.0)
        folds = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=seed).split(Xtr_s, y_tr))

        best_auc, best_C = -1.0, 0.2
        for C in (0.02, 0.1, 0.5, 2.0):
            oof_p = np.zeros(len(y_tr))
            for itr, iva in folds:
                m = LogisticRegression(C=C, solver="lbfgs", max_iter=300)
                m.fit(Xtr_s[itr], y_tr[itr])
                oof_p[iva] = m.predict_proba(Xtr_s[iva])[:, 1]
            auc = roc_auc_score(y_tr, oof_p)
            if auc > best_auc:
                best_auc, best_C = auc, C

        m_full = LogisticRegression(C=best_C, solver="lbfgs", max_iter=400)
        m_full.fit(Xtr_s, y_tr)
        return m_full.predict_proba(Xva_s)[:, 1]

    def paired_bootstrap_auc_diff(y_true, p_new, p_base, n_boot=2000, seed=42):
        rng = np.random.default_rng(seed)
        y_true = np.asarray(y_true)
        p_new, p_base = np.asarray(p_new), np.asarray(p_base)
        auc_new = roc_auc_score(y_true, p_new)
        auc_base = roc_auc_score(y_true, p_base)
        diff_obs = auc_new - auc_base
        n = len(y_true)
        diffs, aucs_n = [], []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = y_true[idx]
            if yb.min() == yb.max():
                continue
            an = roc_auc_score(yb, p_new[idx])
            ab = roc_auc_score(yb, p_base[idx])
            aucs_n.append(an)
            diffs.append(an - ab)
        aucs_n, diffs = np.array(aucs_n), np.array(diffs)
        ci_lo, ci_hi = np.percentile(aucs_n, [2.5, 97.5])
        d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])
        p_val = max(float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))), 1.0 / len(diffs))
        return auc_new, ci_lo, ci_hi, diff_obs, d_lo, d_hi, p_val

    def boot_auc_ci(y_true, p_pred, n_boot=2000, seed=42):
        rng = np.random.default_rng(seed)
        y_true, p_pred = np.asarray(y_true), np.asarray(p_pred)
        n = len(y_true)
        aucs = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = y_true[idx]
            if yb.min() == yb.max():
                continue
            aucs.append(roc_auc_score(yb, p_pred[idx]))
        lo, hi = np.percentile(aucs, [2.5, 97.5])
        return float(roc_auc_score(y_true, p_pred)), float(lo), float(hi)


    def deterministic_replay():
        """Original V1 fitting pipeline; opt-in reproducibility fallback only."""
        fdict = pd.read_csv(CMT / "20_oai_v00_tier1_2_radiomics_5808_feature_dict.csv")
        cols_C = fdict.loc[fdict["BLOCK"] == "C", "FEATURE_NAME"].tolist()
        cols_B = fdict.loc[(fdict["BLOCK"] == "B") & (fdict["IMAGE_TYPE"] != "qc"), "FEATURE_NAME"].tolist()
        assert len(cols_C) == 42 and len(cols_B) == 180

        df24 = pd.read_parquet(CMT / "24_phase7_knee_clinical_endpoints_1938.parquet")
        df25 = pd.read_parquet(CMT / "25_phase7_pair_clinical_endpoints_960.parquet").sort_values("ID").reset_index(drop=True)
        df24["ID"] = df24["ID"].astype(str).str.strip()
        df25["ID"] = df25["ID"].astype(str).str.strip()

    
        df20 = pd.read_parquet(
            CMT / "20_oai_v00_tier1_2_radiomics_5808_raw.parquet",
            columns=["TAG", "ID", "SIDE", "SERIAL_NUM"] + cols_C + cols_B,
        )
        df20["ID"] = df20["ID"].astype(str).str.strip()
        df20 = df20.set_index("TAG").loc[df24["TAG"]].reset_index()
        assert (df20["TAG"].values == df24["TAG"].values).all()
        assert df20["TAG"].is_unique and df25["ID"].is_unique
        assert not df20.duplicated(["ID", "SIDE"]).any()

        XC_ALL = df20[cols_C].to_numpy(dtype=np.float64)
        XB_ALL = df20[cols_B].to_numpy(dtype=np.float64)

        bilat_ids = df25["ID"].tolist()
        pos_L_map = {r["ID"]: i for i, r in df20[["ID", "SIDE"]].iterrows() if r["SIDE"] == "L"}
        pos_R_map = {r["ID"]: i for i, r in df20[["ID", "SIDE"]].iterrows() if r["SIDE"] == "R"}
        pair_L_idx = np.array([pos_L_map[i] for i in bilat_ids])
        pair_R_idx = np.array([pos_R_map[i] for i in bilat_ids])

    
        p_d_inj = pd.to_numeric(df25["V00_INJ_L"], errors="coerce").fillna(0).to_numpy() - \
                  pd.to_numeric(df25["V00_INJ_R"], errors="coerce").fillna(0).to_numpy()
        p_d_srg = pd.to_numeric(df25["V00_KSURG_L"], errors="coerce").fillna(0).to_numpy() - \
                  pd.to_numeric(df25["V00_KSURG_R"], errors="coerce").fillna(0).to_numpy()
        p_d_jsw = np.nan_to_num(
            pd.to_numeric(df25["V00_MCMJSW_L"], errors="coerce").to_numpy() -
            pd.to_numeric(df25["V00_MCMJSW_R"], errors="coerce").to_numpy(),
            nan=0.0,
        )
        X_PAIR_CLIN = np.column_stack([p_d_inj, p_d_srg, p_d_jsw])

    
        pidx_a4 = np.where((df25["ARM4_CROSS_PAIN_0_VS_GE3"] == 1) & (df25["ARM4_PAIN_SIDE"].isin(["L", "R"])))[0]
        assert len(pidx_a4) == 310
        y_a4 = (df25.iloc[pidx_a4]["ARM4_PAIN_SIDE"].values == "L").astype(int)
        ids_a4 = df25.iloc[pidx_a4]["ID"].to_numpy()
        scanners_a4 = df25.iloc[pidx_a4]["SERIAL_NUM"].astype(str).to_numpy()
        Xcl_a4 = X_PAIR_CLIN[pidx_a4]
        XC_a4 = XC_ALL[pair_L_idx[pidx_a4]] - XC_ALL[pair_R_idx[pidx_a4]]
        XB_a4 = XB_ALL[pair_L_idx[pidx_a4]] - XB_ALL[pair_R_idx[pidx_a4]]

        def run_arm4_sparse_m1_m3(scheme: str):
            if scheme == "CV5":
                strata = pd.Series(y_a4).astype(str) + "_" + pd.Series(scanners_a4)
                folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y_a4)), strata))
            else:
                folds = [(np.where(scanners_a4 != sn)[0], np.where(scanners_a4 == sn)[0]) for sn in sorted(np.unique(scanners_a4))]

            coverage = np.zeros(len(y_a4), dtype=int)
            preds = {k: np.zeros(len(y_a4), dtype=np.float64) for k in ("M1", "M2", "M3")}
            for f_i, (tr_i, va_i) in enumerate(folds):
                coverage[va_i] += 1
                assert set(ids_a4[tr_i]).isdisjoint(set(ids_a4[va_i]))
                c_oof, c_va = build_sparse_signature(XC_a4[tr_i], y_a4[tr_i], XC_a4[va_i], k_grid=(6, 15, 42), corr_thr=0.90, seed=42 + f_i)
                b_oof, b_va = build_sparse_signature(XB_a4[tr_i], y_a4[tr_i], XB_a4[va_i], k_grid=(10, 25, 60), corr_thr=0.85, seed=142 + f_i)
                preds["M1"][va_i] = fit_meta_tuned([Xcl_a4[tr_i]], y_a4[tr_i], [Xcl_a4[va_i]], seed=10 + f_i)
                preds["M2"][va_i] = fit_meta_tuned([Xcl_a4[tr_i], c_oof[:, None]], y_a4[tr_i], [Xcl_a4[va_i], c_va[:, None]], seed=20 + f_i)
                preds["M3"][va_i] = fit_meta_tuned([Xcl_a4[tr_i], c_oof[:, None], b_oof[:, None]], y_a4[tr_i], [Xcl_a4[va_i], c_va[:, None], b_va[:, None]], seed=30 + f_i)
            assert (coverage == 1).all(), "Outer fold coverage error"
            return preds

        assert len(np.unique(ids_a4)) == 310
        assert all(np.isfinite(x).all() for x in (Xcl_a4, XC_a4, XB_a4))
        preds_cv5 = run_arm4_sparse_m1_m3("CV5")
        preds_lo  = run_arm4_sparse_m1_m3("LOSO")

        return pd.DataFrame({"ID": ids_a4, "SERIAL_NUM": scanners_a4, "Y_LEFT_PAIN": y_a4,
            **{f"CV5_{m}": preds_cv5[m] for m in MODEL_NAMES},
            **{f"IECV_{m}": preds_lo[m] for m in MODEL_NAMES}})

    def sha256(path):
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1024*1024), b''):
                h.update(block)
        return h.hexdigest()


    def require(condition, message):
        if not condition:
            raise ValueError(message)


    def same_rounded(actual, expected, digits, name):
        require(f'{actual:.{digits}f}' == f'{expected:.{digits}f}',
                f'{name}: reproduced={actual:.12g}, frozen={expected}; check source/version, do not override.')


    def read_panel_a(df):
        specs = [(TASK_A4, 'Concurrent\npain\n310 pairs', .594, .702),
                 ('Arm 1: 48M JSW Collapse (Paired, n=381)', '48-mo JSW\nprogression\n381 pairs', .620, .590),
                 ('External: Official OARSI JSN (Paired, n=227)', 'OARSI JSN\nprogression\n227 pairs', .703, .658)]
        rows = []
        for task, label, c0, b0 in specs:
            r = df.loc[df['TASK'] == task]
            require(len(r) == 1, f'table3c task not unique: {task}')
            c, b = [float(str(r.iloc[0][col]).split()[0]) for col in ['Only_BlockC (42)', 'Only_BlockB (180)']]
            same_rounded(c, c0, 3, task+' C'); same_rounded(b, b0, 3, task+' B')
            rows.append(dict(label=label, auc_c=c, auc_b=b))
        return rows


    def read_frozen_t3d(df):
        """Exact field names from Phase 7 table3d writer (not guessed aliases)."""
        columns = ['TASK','MODEL','CV5_AUC (95% CI)','Δvs_M2 (p)','BRIER','LOSO_AUC']
        require(set(columns).issubset(df.columns), f'table3d schema mismatch: {list(df.columns)}')
        frozen = {}
        for m, name in MODEL_NAMES.items():
            r = df.loc[(df.TASK == TASK_A4) & (df.MODEL == name)]
            require(len(r) == 1, f'table3d row not unique: {TASK_A4} / {name}')
            row = r.iloc[0]
            s = str(row['CV5_AUC (95% CI)']).replace('−','-').replace('–','-').replace('—','-')
            match = re.fullmatch(r'\s*(\d*\.?\d+)\s*\(\s*(\d*\.?\d+)\s*-\s*(\d*\.?\d+)\s*\)\s*',s)
            require(match is not None, f'Invalid AUC/CI cell: {s}')
            a, lo, hi = map(float, match.groups())
            frozen[m] = dict(auc=a, lo=lo, hi=hi, brier=float(row.BRIER), loso=float(row.LOSO_AUC))
            if m == 'M3':
                s = str(row['Δvs_M2 (p)']).replace('−','-')
                match = re.fullmatch(r'\s*([+-]?\d*\.?\d+)\s*\(\s*p\s*=\s*(\d*\.?\d+)\s*\)\s*', s, re.I)
                require(match is not None, f'Invalid increment/P cell: {s}')
                frozen[m].update(delta=float(match[1]), p=float(match[2]))
        return frozen


    def check_oof(oof, pairs):
        """Align cached predictions to original 310 participants and true labels; no silent reordering."""
        cols = ['ID','SERIAL_NUM','Y_LEFT_PAIN'] + [f'{s}_{m}' for s in ('CV5','IECV') for m in MODEL_NAMES]
        require(set(cols).issubset(oof.columns), 'Missing OOF fields')
        oof = oof[cols].copy(); pairs = pairs.sort_values("ID").copy()
        for df in (oof,pairs):
            df['ID'] = df.ID.astype(str).str.strip()
            df['SERIAL_NUM'] = df.SERIAL_NUM.astype(str).str.strip()
        eligible = pairs.loc[(pairs.ARM4_CROSS_PAIN_0_VS_GE3 == 1) & pairs.ARM4_PAIN_SIDE.isin(['L','R'])]
        require(len(eligible)==310 and eligible.ID.is_unique, 'Frozen Arm4 membership mismatch')
        require(len(oof)==310 and oof.ID.is_unique and set(oof.ID)==set(eligible.ID), 'OOF membership mismatch')
        oof=oof.set_index('ID').loc[eligible.ID].reset_index()
        require(np.array_equal(oof.SERIAL_NUM.to_numpy(),eligible.SERIAL_NUM.to_numpy()),'Scanner mismatch')
        require(np.array_equal(oof.Y_LEFT_PAIN.to_numpy(),(eligible.ARM4_PAIN_SIDE=='L').astype(int).to_numpy()),'Outcome mismatch')
        p=oof[cols[3:]].to_numpy(float)
        require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'OOF probability invalid')
        require(set(oof.SERIAL_NUM)==set(SCAN_LIST),'Scanner domains mismatch')
        return oof


    def calculate_metrics(oof, frozen, check_log=True):
        y=oof.Y_LEFT_PAIN.to_numpy(int)
        cv={m:oof[f'CV5_{m}'].to_numpy(float) for m in MODEL_NAMES}
        iecv={m:oof[f'IECV_{m}'].to_numpy(float) for m in MODEL_NAMES}
        results={}; increment={}
        for m in MODEL_NAMES:
            a,l,u,d,dl,du,p=paired_bootstrap_auc_diff(y,cv[m],cv['M2'],n_boot=2000,seed=42)
            results[m]=dict(auc=a,lo=l,hi=u,brier=brier_score_loss(y,cv[m]),loso=roc_auc_score(y,iecv[m]))
            for key in results[m]:
                same_rounded(results[m][key],frozen[m][key],4 if key=='brier' else 3,m+' '+key)
            if check_log:
                original = {'M1':(.629,.570,.692,.2249,.628), 'M2':(.657,.597,.716,.2269,.709), 'M3':(.750,.696,.804,.2035,.765)}[m]
                for key,v in zip(('auc','lo','hi','brier','loso'),original):
                    same_rounded(results[m][key],v,4 if key=='brier' else 3,m+' prior run '+key)
            if m=='M3':
                increment=dict(delta=d,lo=dl,hi=du,p=p)
                same_rounded(d,frozen[m]['delta'],3,'M3-M2 delta')
                same_rounded(p,frozen[m]['p'],3,'M3-M2 P')
                if check_log:
                    same_rounded(d,.093,3,'Delta AUC (prior run log)')
                    same_rounded(p,.001,3,'Delta P (prior run log)')
                    same_rounded(dl,.055,3,'Delta CI lower (prior run log)')
                    same_rounded(du,.134,3,'Delta CI upper (prior run log)')
        rows=[]
        for sn in SCAN_LIST+['ALL']:
            mask=np.ones(len(y),bool) if sn=='ALL' else oof.SERIAL_NUM.to_numpy()==sn
            y0=y[mask]; a3,l,u=boot_auc_ci(y0,iecv['M3'][mask],n_boot=2000,seed=42)
            a1=roc_auc_score(y0,iecv['M1'][mask]); a2=roc_auc_score(y0,iecv['M2'][mask])
            rows.append(dict(Domain='Pooled IECV' if sn=='ALL' else 'Scanner '+sn,Scanner=sn,
                N_pairs=int(mask.sum()),Left_pain_n=int(y0.sum()),M1_AUC=a1,M2_AUC=a2,M3_AUC=a3,
                M3_CI_lo=l,M3_CI_hi=u,Delta_M3_M2=a3-a2))
        sites=pd.DataFrame(rows)
        if check_log:
            anchors=[(66,25,.679,.750,.811,.060,.698,.908),(93,41,.617,.667,.757,.089,.652,.856),
                     (86,32,.558,.683,.759,.076,.646,.865),(65,33,.760,.795,.767,-.027,.639,.878),
                     (310,131,.628,.709,.765,.057,.713,.817)]
            keys=['N_pairs','Left_pain_n','M1_AUC','M2_AUC','M3_AUC','Delta_M3_M2','M3_CI_lo','M3_CI_hi']
            for (_,row), exp in zip(sites.iterrows(), anchors):
                for k,v in zip(keys,exp):
                    same_rounded(float(row[k]),float(v),0 if k in keys[:2] else 3,row.Domain+' '+k)
        return results, increment, sites, y, cv


    def fmt_p_frozen(p):
        # Format the unrounded bootstrap P; retain frozen rounded P for audit.
        return 'P = '+f'{p:.3f}'.lstrip('0') if p>=.001 else 'P < .001'


    def header(fig, x, y, letter, title, subtitle=None, standalone=False):
        fig.text(x,y,letter,fontsize=14 if standalone else 12,fontweight='bold',va='top')
        fig.text(x+(.045 if standalone else .032),y,title,fontsize=12 if standalone else 9.8,fontweight='bold',va='top')
        if subtitle:
            fig.text(x+(.045 if standalone else .032),y-.043,subtitle,fontsize=9 if standalone else 7.4,color=COL_MUTED,va='top')


    def draw_a(ax, rows, scale=1):
        xs=np.arange(3); dx=.16
        c=np.array([r['auc_c'] for r in rows]); b=np.array([r['auc_b'] for r in rows])
        ax.axhline(.5,color=COL_REF,ls='--',lw=.8)
        ax.grid(axis='y',color=COL_GRID,lw=.55); ax.set_axisbelow(True)
        for x,ac,ab in zip(xs,c,b):
            ax.plot([x-dx,x+dx],[ac,ab],color=COL_SEG,lw=1.1,zorder=2)
        ax.scatter(xs-dx,c,s=42*scale,marker='s',c=COL_M2,edgecolors='white',lw=.6,zorder=3,label='Block C: morphology (42)')
        ax.scatter(xs+dx,b,s=49*scale,marker='o',c=COL_BLOCKB,edgecolors='white',lw=.6,zorder=3,label='Block B: bone signal (180)')
        for x,ac,ab in zip(xs,c,b):
            ax.annotate(f'{ac:.3f}',(x-dx,ac),xytext=(-2,7),textcoords='offset points',ha='center',fontsize=8*scale,fontweight='bold',color=COL_M2)
            ax.annotate(f'{ab:.3f}',(x+dx,ab),xytext=(2,7),textcoords='offset points',ha='center',fontsize=8*scale,fontweight='bold',color='#966B31')
        ax.set(xticks=xs,xlim=(-.48,2.48),ylim=(.48,.79),yticks=np.arange(.5,.76,.05))
        ax.set_xticklabels([r['label'] for r in rows],fontsize=8*scale,linespacing=1.13)
        ax.set_ylabel('Out-of-fold AUC',fontsize=9*scale,fontweight='bold')
        ax.tick_params(axis='y',labelsize=8*scale); ax.tick_params(axis='x',length=0,pad=4)
        ax.legend(loc='upper left',ncol=1,frameon=False,fontsize=7.5*scale,handletextpad=.3,labelspacing=.25,borderaxespad=.25)
        for s in ['top','right']: ax.spines[s].set_visible(False)


    def draw_b(ax, y, cv, results, scale=1):
        ax.set_box_aspect(1); ax.set_axisbelow(True); ax.grid(color=COL_GRID,lw=.55)
        ax.plot([0,1],[0,1],ls='--',color=COL_REF,lw=.8)
        for m,c,ls,lw,label in [('M1',COL_M1,'--',1.35,'M1 (clinical/X-ray differences)'),('M2',COL_M2,'-',1.6,'M2 (+Block C)'),('M3',COL_M3,'-',2.0,'M3 (+Block B)')]:
            fpr,tpr,_=roc_curve(y,cv[m]); ax.plot(fpr,tpr,c=c,ls=ls,lw=lw,label=f'{label}: {results[m]["auc"]:.3f}')
        ax.set(xlim=(0,1),ylim=(0,1),xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6))
        ax.set_xlabel('1 − Specificity',fontsize=9*scale,fontweight='bold'); ax.set_ylabel('Sensitivity',fontsize=9*scale,fontweight='bold')
        ax.tick_params(labelsize=8*scale)
        ax.legend(loc='lower right',frameon=True,framealpha=1,facecolor='white',edgecolor='#E2E8F0',fontsize=6.4*scale,handlelength=1.5,handletextpad=.3,borderpad=.35,labelspacing=.35)
        for s in ['top','right']: ax.spines[s].set_visible(False)


    def increment_note(fig,x,y,inc,p,scale=1):
        fig.text(x,y,f'M3 vs M2: ΔAUC = {inc["delta"]:+.3f}',ha='center',va='top',fontsize=8.6*scale,fontweight='bold',color=COL_M3_DARK)
        fig.text(x,y-.027,f'95% CI {inc["lo"]:+.3f} to {inc["hi"]:+.3f}; {fmt_p_frozen(p)}',ha='center',va='top',fontsize=7.7*scale,color=COL_M3_DARK)


    def draw_c(ax, tab, sites, scale=1):
        ys=[4,3,2,1,-.15]; lim=(-.63,4.7)
        for a in (ax,tab):
            a.axhspan(-.58,.30,color=COL_BAND,zorder=0); a.axhline(.45,c=COL_SEG,lw=.7,ls='--')
            a.set_ylim(*lim)
        ax.set_axisbelow(True); ax.grid(axis='x',color=COL_GRID,lw=.55)
        ax.axvline(float(sites.iloc[-1].M3_AUC),color='#9BD0C9',ls='--',lw=.85)
        for yi,(_,r) in zip(ys,sites.iterrows()):
            pool=r.Scanner=='ALL'; a,b=r.M2_AUC,r.M3_AUC
            ax.plot([a,b],[yi,yi],c='#7BB8B0' if pool else '#A9C0D4',lw=1.5)
            ax.scatter(a,yi,s=35*scale,marker='s',facecolor=COL_M2 if pool else 'white',edgecolor=COL_M2,lw=1.1,zorder=3)
            ax.scatter(b,yi,s=(59 if pool else 43)*scale,marker='D' if pool else 'o',c=COL_M3,edgecolor='white',lw=.65,zorder=4)
        ax.set(xlim=(.50,.88),xticks=np.arange(.5,.86,.05),yticks=ys)
        ax.set_yticklabels(sites.Domain,fontsize=8*scale); ax.get_yticklabels()[-1].set_fontweight('bold')
        ax.tick_params(axis='y',length=0); ax.tick_params(axis='x',labelsize=8*scale)
        ax.set_xlabel('Held-out scanner AUC',fontsize=9*scale,fontweight='bold')
        for s in ['top','right']: ax.spines[s].set_visible(False)
        tab.set_xlim(0,1); tab.axis('off')
        xx=[.13,.36,.62,.88]
        for x,name,color in zip(xx,['Pairs','M2 AUC','M3 AUC','ΔAUC'],[COL_MUTED,COL_M2,COL_M3_DARK,COL_MUTED]):
            tab.text(x,4.65,name,ha='center',va='bottom',fontsize=7.8*scale,fontweight='bold',color=color)
        for yi,(_,r) in zip(ys,sites.iterrows()):
            pool=r.Scanner=='ALL'; vals=[str(int(r.N_pairs)),f'{r.M2_AUC:.3f}',f'{r.M3_AUC:.3f}',f'{r.Delta_M3_M2:+.3f}']
            for x,v,c in zip(xx,vals,[COL_TEXT,COL_M2,COL_M3_DARK,COL_TEXT]):
                tab.text(x,yi,v,ha='center',va='center',fontsize=8*scale,fontweight='bold' if pool else 'normal',color=c)


    def c_legend(fig,x,y,scale=1):
        handles=[Line2D([],[],marker='s',ls='none',mfc='white',mec=COL_M2,ms=5.5,label='M2 (+Block C)'),
                 Line2D([],[],marker='o',ls='none',mfc=COL_M3,mec=COL_M3,ms=5.5,label='M3 (+Block B)'),
                 Line2D([],[],marker='D',ls='none',mfc=COL_M3,mec=COL_M3,ms=5.5,label='Pooled M3')]
        fig.legend(handles=handles,loc='center',bbox_to_anchor=(x,y),ncol=3,frameon=False,fontsize=8*scale,handletextpad=.25,columnspacing=1.0)


    def make_figures(rows,results,inc,sites,y,cv,p):
        """Independent artists for each production panel, not cropped from composite."""
        f=plt.figure(figsize=(7,6.4))
        header(f,.025,.975,'A','Standalone MRI blocks','Nested CV5; no clinical covariates')
        header(f,.515,.975,'B','Painful-side discrimination','Sparse nested CV5; 310 pairs')
        a=f.add_axes([.10,.595,.365,.305]); b=f.add_axes([.59,.595,.375,.305])
        draw_a(a,rows); draw_b(b,y,cv,results); increment_note(f,.777,.505,inc,p)
        header(f,.025,.425,'C','Scanner-held-out validation','Four scanners; pain-discordant pairs')
        c=f.add_axes([.175,.095,.445,.245]); t=f.add_axes([.635,.095,.335,.245])
        draw_c(c,t,sites); c_legend(f,.36,.355)
        yield 'Figure5_pain_discrimination_iecv_V2.2', f
        fa=plt.figure(figsize=(5.2,4.6)); header(fa,.035,.965,'A','Standalone MRI blocks','Nested CV5; no clinical covariates',True)
        draw_a(fa.add_axes([.15,.19,.81,.68]),rows,1.2); yield 'Figure_5A',fa
        fb=plt.figure(figsize=(5.2,5.25)); header(fb,.035,.965,'B','Painful-side discrimination','Sparse nested CV5; 310 pairs',True)
        draw_b(fb.add_axes([.14,.23,.81,.64]),y,cv,results,1.3); increment_note(fb,.54,.108,inc,p,1.15); yield 'Figure_5B',fb
        fc=plt.figure(figsize=(7,3.85)); header(fc,.025,.965,'C','Scanner-held-out validation','Four scanners; pain-discordant pairs',True)
        draw_c(fc.add_axes([.18,.17,.44,.56]),fc.add_axes([.635,.17,.335,.56]),sites,1.15)
        c_legend(fc,.38,.78,1.12); yield 'Figure_5C',fc


    def export_figure(fig,stem,dpi=1200):
        # EPS cannot represent partial alpha: fail rather than silently change appearance.
        for a in fig.findobj():
            if hasattr(a,'get_alpha'):
                alpha=a.get_alpha()
                if alpha is not None and np.isscalar(alpha) and 0<alpha<1:
                    raise ValueError(f'Partially transparent artist: {type(a).__name__}')
        for ext in ('pdf','svg','eps'):
            fig.savefig(str(stem)+'.'+ext,facecolor='white',transparent=False)
        fig.savefig(str(stem)+'_preview.png',dpi=300,facecolor='white',transparent=False)
        with io.BytesIO() as buf:
            fig.savefig(buf,format='png',dpi=dpi,facecolor='white',transparent=False); buf.seek(0)
            with Image.open(buf) as im:
                rgb=im.convert('RGB'); rgb.save(str(stem)+'.tif',compression='tiff_lzw',dpi=(dpi,dpi)); rgb.close()
        with Image.open(str(stem)+'.tif') as im:
            print(f'[OK] {stem.name}: {im.size}, {im.mode}, DPI={im.info.get("dpi")}')


    def main():
        start=time.perf_counter()
        p3c=CMT/'table3c_phase7_standalone_block_ablation.csv'; p3d=CMT/'table3d_phase7_optimized_nested_cv_loso.csv'
        pair_path=CMT/'25_phase7_pair_clinical_endpoints_960.parquet'
        rows=read_panel_a(pd.read_csv(p3c)); frozen=read_frozen_t3d(pd.read_csv(p3d))
        pairs=pd.read_parquet(pair_path)
        if OOF_SOURCE.is_file():
            oof=pd.read_csv(OOF_SOURCE,dtype={'ID':str,'SERIAL_NUM':str},float_precision='round_trip'); source='existing V1 OOF audit (no refit)'
        elif ALLOW_DETERMINISTIC_REPLAY:
            oof=deterministic_replay(); source='original sparse pipeline deterministic replay'
        else:
            raise FileNotFoundError(f'{OOF_SOURCE} not found. Set OOF_SOURCE to the existing V1 audit, or explicitly enable ALLOW_DETERMINISTIC_REPLAY.')
        oof=check_oof(oof,pairs); results,inc,sites,y,cv=calculate_metrics(oof,frozen)
        print('[PASS] table3c, table3d, Arm4 membership and prior-run CI/site anchors at recorded precision')
        print(pd.DataFrame(results).T.to_string()); print('Increment (raw):',inc); print(sites.to_string(index=False))
        out=FIG_OUT/('Figure5_V2.2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); out.mkdir(parents=True,exist_ok=False)
        internal=out/'INTERNAL_DO_NOT_SUBMIT'; internal.mkdir()
        sites.to_csv(internal/'fig5_sparse_arm4_iecv_by_scanner_audit.csv',index=False,encoding='utf-8-sig')
        if SAVE_INTERNAL_OOF: oof.to_csv(internal/'fig5_sparse_arm4_oof_preds_audit.csv',index=False,encoding='utf-8-sig')
        paths=[p3c,p3d,pair_path]+([OOF_SOURCE] if OOF_SOURCE.is_file() else [CMT/'20_oai_v00_tier1_2_radiomics_5808_feature_dict.csv',CMT/'20_oai_v00_tier1_2_radiomics_5808_raw.parquet',CMT/'24_phase7_knee_clinical_endpoints_1938.parquet'])
        audit=dict(source=source, input_sha256={p.name:sha256(p) for p in paths},results=results,increment=inc,
                   frozen_table3d=frozen,
    p_display=fmt_p_frozen(inc['p']),
    font=font_manager.findfont(
        mpl.font_manager.FontProperties(family=['sans-serif'])
    ))


        (internal/'INTERNAL_Figure5_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
        (out/'Figure_5_legend_notes.txt').write_text(
            'A: Standalone block CV5 AUCs; descriptive, no formal cross-task comparison.\n'
            'B: Left-versus-right painful-side discrimination in 310 pain-discordant KL-matched pairs. M1 uses injury, surgery and baseline MCMJSW left-minus-right differences; M2 adds C; M3 adds B. Raw C/B input, no ComBat in this sparse pipeline.\n'
            'Paired bootstrap B=2,000 of fixed OOF predictions; empirical two-sided tail with floor 1/B_valid. '
            f'Raw P={inc["p"]:.12g}; frozen three-decimal P={frozen["M3"]["p"]:.3f}; figure {fmt_p_frozen(inc["p"])} to match current manuscript/table. '
            'Figure P display uses the unrounded bootstrap P; frozen rounded P is retained for audit. Increment CI not a field in table3d; reproduced from OOF and checked against prior run log.\n'
            'C: Lines connect M2 and M3 AUC point estimates, not confidence intervals. Pooled IECV is the AUC of pooled held-out predictions, not the mean across scanners. Dashed vertical line indicates pooled M3 AUC. Scanner-specific intervals retained in internal aggregate audit.\n',encoding='utf-8')
        for name,fig in make_figures(rows,results,inc,sites,y,cv,inc['p']):
            export_figure(fig,out/name,EXPORT_DPI)
            if SHOW_FIGURE and name.startswith('Figure5_'): plt.show()
            plt.close(fig)
        print(f'[COMPLETE] {out} ({time.perf_counter()-start:.1f}s); do not publish INTERNAL_DO_NOT_SUBMIT.')


    if __name__=='__main__':
        main()

