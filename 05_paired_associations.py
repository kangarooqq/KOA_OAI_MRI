"""Paired Associations — source-derived research code (RC2).
Run a named stage on authorized local OAI data; see README.md.
Original statistical logic retained; this release candidate has not been run on OAI data.
"""
import os
import sys
from pathlib import Path

_STAGES = ['scan', 'adjust']
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Stages: " + ", ".join(_STAGES))
        raise SystemExit(0)
    _stage = sys.argv.pop(1)
    if _stage not in _STAGES:
        raise SystemExit("Unknown stage: " + _stage)
    os.environ['KOA_STAGE_05'] = _stage
elif __name__ == "__mp_main__":
    _stage = os.environ.get('KOA_STAGE_05', "")
else:
    _stage = ""
if _stage:
    OAI_ROOT = str(Path(os.environ["OAI_ROOT"]).expanduser().resolve())
    OAI_WORK = str(Path(os.environ.get("OAI_WORK", OAI_ROOT)).expanduser().resolve())

# scan: source P07-B019
# Archived difference-logistic screening; not a separately fitted stratified Cox model.
# ARM3 legacy flags use full follow-up; strict risk-set sensitivity is in module 07.
if _stage == 'scan':
    import os
    import time
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from scipy import stats
    import matplotlib.pyplot as plt
    from IPython.display import display

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.max_colwidth", 90)
    pd.set_option("display.width", 200)

    t0 = time.perf_counter()
    P6_DIR = Path(f"{OAI_WORK}/oai_mri_radiomics_phase6")
    P7_DIR = Path(f"{OAI_WORK}/oai_mri_phase7_modeling")
    CLEAN_DIR = Path(f"{OAI_ROOT}/cleaned_master_tables")

    def atomic_save(df: pd.DataFrame, dst: Path, fmt: str):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
        if fmt == "parquet":
            df.to_parquet(tmp, index=False, engine="pyarrow", compression="snappy")
        else:
            df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, dst)

    def bh_fdr(pvals: np.ndarray) -> np.ndarray:
        p = np.asarray(pvals, dtype=np.float64)
        n = p.size
        order = np.argsort(p)
        ranked = p[order]
        q = ranked * n / np.arange(1, n + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        out = np.empty(n, dtype=np.float64)
        out[order] = np.clip(q, 0.0, 1.0)
        return out

    def vectorized_clogit_side_adj(dZ: np.ndarray, y_is_L: np.ndarray, max_iter=20, tol=1e-6):
        """
        Exact 1:1 matched conditional logistic regression (explicit adjustment for the SIDE main effect):
          logit P(Case == L) = b0 + b1 * (Z_L - Z_R)
        Here, dZ is standardized by the overall knee-level SD, so exp(b1) corresponds exactly to the odds ratio (OR) per 1-SD higher value in the affected knee relative to the contralateral knee.
        """
        N, P = dZ.shape
        y_col = y_is_L[:, None].astype(np.float64)
        p_bar = np.clip(y_is_L.mean(), 1e-4, 1.0 - 1e-4)
        b0 = np.full(P, np.log(p_bar / (1.0 - p_bar)), dtype=np.float64)
        b1 = np.zeros(P, dtype=np.float64)

        for _ in range(max_iter):
            eta = np.clip(b0[None, :] + b1[None, :] * dZ, -18.0, 18.0)
            p = 1.0 / (1.0 + np.exp(-eta))
            w = np.maximum(p * (1.0 - p), 1e-9)
            r = y_col - p

            g0 = r.sum(axis=0)
            g1 = (r * dZ).sum(axis=0)
            h00 = w.sum(axis=0)
            h01 = (w * dZ).sum(axis=0)
            h11 = (w * dZ * dZ).sum(axis=0)

            det = np.maximum(h00 * h11 - h01 * h01, 1e-12)
            step0 = np.clip((h11 * g0 - h01 * g1) / det, -2.0, 2.0)
            step1 = np.clip((-h01 * g0 + h00 * g1) / det, -2.0, 2.0)
            b0 += step0
            b1 += step1
            if np.max(np.abs(step1)) < tol:
                break

        eta = np.clip(b0[None, :] + b1[None, :] * dZ, -18.0, 18.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-9)
        h00 = w.sum(axis=0)
        h01 = (w * dZ).sum(axis=0)
        h11 = (w * dZ * dZ).sum(axis=0)
        det = np.maximum(h00 * h11 - h01 * h01, 1e-12)
        se1 = np.sqrt(h00 / det)
        z1 = b1 / se1
        p1 = 2.0 * stats.norm.sf(np.abs(z1))
        return b1, se1, z1, p1


    fdict = pd.read_csv(P6_DIR / "20_oai_v00_tier1_2_radiomics_5808_feature_dict.csv")
    feat_cols = list(fdict["FEATURE_NAME"])

    df21 = pd.read_parquet(P6_DIR / "21_oai_v00_tier1_2_radiomics_5808_combat8b.parquet")
    df21["ID"] = df21["ID"].astype(str).str.strip()
    df25 = pd.read_parquet(P7_DIR / "25_phase7_pair_clinical_endpoints_960.parquet")
    df25["ID"] = df25["ID"].astype(str).str.strip()
    df25 = df25.sort_values("ID").reset_index(drop=True)


    bilat_ids = df25["ID"].tolist()
    sub21 = df21[df21["ID"].isin(bilat_ids)].copy()
    sd_knee = sub21[feat_cols].to_numpy(dtype=np.float64).std(axis=0, ddof=1)
    sd_knee = np.where(sd_knee > 1e-12, sd_knee, 1.0)

    dL = sub21[sub21["SIDE"] == "L"].set_index("ID").loc[bilat_ids].reset_index()
    dR = sub21[sub21["SIDE"] == "R"].set_index("ID").loc[bilat_ids].reset_index()
    assert (dL["ID"].values == df25["ID"].values).all() and (dR["ID"].values == df25["ID"].values).all()
    dZ_all = (dL[feat_cols].to_numpy(dtype=np.float64) - dR[feat_cols].to_numpy(dtype=np.float64)) / sd_knee[None, :]


    df22 = pd.read_parquet(P6_DIR / "22_oai_v00_tier1_2_shallow_deep_grad_2880.parquet")
    df22["ID"] = df22["ID"].astype(str).str.strip()
    grad_cols = [c for c in df22.columns if "_grad05m510__" in c]
    sub22 = df22[df22["ID"].isin(bilat_ids)]
    sd_grad = sub22[grad_cols].to_numpy(dtype=np.float64).std(axis=0, ddof=1)
    sd_grad = np.where(sd_grad > 1e-12, sd_grad, 1.0)
    gL = sub22[sub22["SIDE"] == "L"].set_index("ID").loc[bilat_ids].reset_index()
    gR = sub22[sub22["SIDE"] == "R"].set_index("ID").loc[bilat_ids].reset_index()
    dZ_grad_all = (gL[grad_cols].to_numpy(dtype=np.float64) - gR[grad_cols].to_numpy(dtype=np.float64)) / sd_grad[None, :]


    ARMS = [
        ("ARM4_PAIN",   "Arm 4: Cross-Sec Pain (0 vs ≥3)", "ARM4_CROSS_PAIN_0_VS_GE3", "ARM4_PAIN_SIDE"),
        ("ARM1_STRUCT", "Arm 1: 48M JSW Collapse",         "ARM1_STRUCT_COX_48M",      "ARM1_STRUCT_COX_SIDE"),
        ("ARM2_PAIN96", "Arm 2: 96M Incident Pain",        "ARM2_PAIN_COX_96M",        "ARM2_PAIN_COX_96M_SIDE"),
        ("ARM3_KR16Y",  "Arm 3: 16Y Knee Replacement",     "ARM3_KR_STRAT_COX_16Y",    "ARM3_KR_FIRST_SIDE"),
    ]

    atlas = fdict.copy()
    grad_summary = []

    for arm_key, arm_title, flag_col, side_col in ARMS:
        idx = np.where((df25[flag_col].values == 1) & (df25[side_col].isin(["L", "R"]).values))[0]
        y_L = (df25.iloc[idx][side_col].values == "L").astype(np.float64)
        b1, se1, z1, p1 = vectorized_clogit_side_adj(dZ_all[idx], y_L)

    
        q_all = bh_fdr(p1)
        q_blk = np.empty_like(q_all)
        for blk in ["A", "B", "C"]:
            m_b = (atlas["BLOCK"].values == blk)
            q_blk[m_b] = bh_fdr(p1[m_b])

        atlas[f"{arm_key}__BETA"] = b1
        atlas[f"{arm_key}__SE"] = se1
        atlas[f"{arm_key}__OR"] = np.exp(b1)
        atlas[f"{arm_key}__OR_LO"] = np.exp(b1 - 1.96 * se1)
        atlas[f"{arm_key}__OR_HI"] = np.exp(b1 + 1.96 * se1)
        atlas[f"{arm_key}__Z"] = z1
        atlas[f"{arm_key}__P"] = p1
        atlas[f"{arm_key}__Q_ALL"] = q_all
        atlas[f"{arm_key}__Q_BLK"] = q_blk

    
        gb, gse, gz, gp = vectorized_clogit_side_adj(dZ_grad_all[idx], y_L)
        gq = bh_fdr(gp)
        grad_summary.append({
            "ARM": arm_title, "N_PAIRS": len(idx),
            "GRAD_FDR05_N": int((gq < 0.05).sum()),
            "GRAD_FDR05_%": round(float((gq < 0.05).mean() * 100), 1),
            "GRAD_MAX_ABS_Z": round(float(np.abs(gz).max()), 2),
            "GRAD_TOP_FEATURE": grad_cols[int(np.argmax(np.abs(gz)))],
        })


    for base in [P7_DIR, CLEAN_DIR]:
        atomic_save(atlas, base / "26_phase7_paired_4arm_atlas_5808.parquet", "parquet")
        atomic_save(atlas, base / "26_phase7_paired_4arm_atlas_5808.csv", "csv")


    print(f"=== 1. Full-spectrum conditional logistic regression completed for the four primary study arms ({time.perf_counter()-t0:.2f}s) | Summary by block/sequence (global FDR q<0.05) ===")
    sum_rows = []
    for (blk, seq, imgt), g in atlas.groupby(["BLOCK", "SEQ", "IMAGE_TYPE"], sort=False):
        if imgt == "qc":
            continue
        row = {"BLOCK": blk, "SEQ": seq, "IMAGE_TYPE": imgt, "N_FEATS": len(g)}
        for arm_key, _, _, _ in ARMS:
            n05 = int((g[f"{arm_key}__Q_ALL"] < 0.05).sum())
            maxz = float(g[f"{arm_key}__Z"].abs().max())
            row[f"{arm_key}_FDR05"] = f"{n05} ({n05/len(g)*100:.1f}%) | max|Z|={maxz:.2f}"
        sum_rows.append(row)
    display(pd.DataFrame(sum_rows))

    print("\n=== 2. Tests of significant differences in shallow-minus-deep gradients (0–5 mm minus 5–10 mm, 2,880 dimensions) across the four study arms ===")
    display(pd.DataFrame(grad_summary))


    print("\n=== 3. Paired test of shallow (0–5 mm) vs deep (5–10 mm) predominance in |Z| for the same features (2,880 feature pairs, Wilcoxon test) ===")
    sh_df = atlas[atlas["DEPTH"] == "0_5mm"].copy()
    sh_df["PAIR_KEY"] = sh_df["FEATURE_NAME"].str.replace("_0_5__", "__", regex=False)
    dp_df = atlas[atlas["DEPTH"] == "5_10mm"].copy()
    dp_df["PAIR_KEY"] = dp_df["FEATURE_NAME"].str.replace("_5_10__", "__", regex=False)
    sd_cmp = sh_df.merge(dp_df, on="PAIR_KEY", suffixes=("_SH", "_DP"))

    depth_rows = []
    for arm_key, arm_title, _, _ in ARMS:
        z_sh = sd_cmp[f"{arm_key}__Z_SH"].abs().to_numpy()
        z_dp = sd_cmp[f"{arm_key}__Z_DP"].abs().to_numpy()
        q_sh = (sd_cmp[f"{arm_key}__Q_ALL_SH"] < 0.05).sum()
        q_dp = (sd_cmp[f"{arm_key}__Q_ALL_DP"] < 0.05).sum()
        stat_w, p_w = stats.wilcoxon(z_sh, z_dp)
        depth_rows.append({
            "ARM": arm_title,
            "SHALLOW_0_5_FDR05": int(q_sh), "DEEP_5_10_FDR05": int(q_dp),
            "SHALLOW_MED_|Z|": round(float(np.median(z_sh)), 3),
            "DEEP_MED_|Z|": round(float(np.median(z_dp)), 3),
            "SHALLOW_P90_|Z|": round(float(np.percentile(z_sh, 90)), 2),
            "DEEP_P90_|Z|": round(float(np.percentile(z_dp, 90)), 2),
            "SHALLOW_WIN_%": round(float(np.mean(z_sh > z_dp) * 100), 1),
            "WILCOXON_P": f"{p_w:.2e}",
        })
    display(pd.DataFrame(depth_rows))


    for arm_key, arm_title, _, _ in ARMS:
        print(f"\n--- [{arm_title}] Top-8 Block B/C clinically interpretable probes and morphologic benchmarks (OR per 1-SD, SIDE-adjusted) ---")
        sub_bc = atlas[(atlas["BLOCK"].isin(["B", "C"])) & (atlas["IMAGE_TYPE"] != "qc")].copy()
        sub_bc["ABS_Z"] = sub_bc[f"{arm_key}__Z"].abs()
        top_bc = sub_bc.sort_values("ABS_Z", ascending=False).head(8)
        disp_bc = pd.DataFrame({
            "BLOCK": top_bc["BLOCK"],
            "FEATURE": top_bc["FEATURE_NAME"],
            "OR (95% CI)": [f"{r[f'{arm_key}__OR']:.2f} ({r[f'{arm_key}__OR_LO']:.2f}–{r[f'{arm_key}__OR_HI']:.2f})" for _, r in top_bc.iterrows()],
            "Z": top_bc[f"{arm_key}__Z"].round(2),
            "P": top_bc[f"{arm_key}__P"].map(lambda x: f"{x:.2e}"),
            "FDR_Q_ALL": top_bc[f"{arm_key}__Q_ALL"].map(lambda x: f"{x:.2e}"),
        })
        display(disp_bc.reset_index(drop=True))

        print(f"--- [{arm_title}] Top-5 Block A core subchondral bone radiomic features ---")
        sub_a = atlas[atlas["BLOCK"] == "A"].copy()
        sub_a["ABS_Z"] = sub_a[f"{arm_key}__Z"].abs()
        top_a = sub_a.sort_values("ABS_Z", ascending=False).head(5)
        disp_a = pd.DataFrame({
            "SEQ_FILTER": top_a["SEQ"] + "_" + top_a["IMAGE_TYPE"],
            "REGION": top_a["ANAT_REGION"],
            "FEATURE": top_a["FEATURE_CLASS"] + "__" + top_a["STAT_NAME"],
            "OR (95% CI)": [f"{r[f'{arm_key}__OR']:.2f} ({r[f'{arm_key}__OR_LO']:.2f}–{r[f'{arm_key}__OR_HI']:.2f})" for _, r in top_a.iterrows()],
            "Z": top_a[f"{arm_key}__Z"].round(2),
            "FDR_Q_ALL": top_a[f"{arm_key}__Q_ALL"].map(lambda x: f"{x:.2e}"),
        })
        display(disp_a.reset_index(drop=True))

# adjust: source P07-B027
if _stage == 'adjust':
    import os
    import time
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from scipy import stats
    import matplotlib.pyplot as plt
    from IPython.display import display

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.max_colwidth", 95)
    pd.set_option("display.width", 200)

    t0 = time.perf_counter()
    P6_DIR = Path(f"{OAI_WORK}/oai_mri_radiomics_phase6")
    P7_DIR = Path(f"{OAI_WORK}/oai_mri_phase7_modeling")
    CLEAN_DIR = Path(f"{OAI_ROOT}/cleaned_master_tables")

    def atomic_save(df: pd.DataFrame, dst: Path, fmt: str):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
        if fmt == "parquet":
            df.to_parquet(tmp, index=False, engine="pyarrow", compression="snappy")
        else:
            df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, dst)

    def bh_fdr(pvals: np.ndarray) -> np.ndarray:
        p = np.asarray(pvals, dtype=np.float64)
        n = p.size
        order = np.argsort(p)
        q = p[order] * n / np.arange(1, n + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        out = np.empty(n, dtype=np.float64)
        out[order] = np.clip(q, 0.0, 1.0)
        return out

    def fit_logit_exact(X_cov: np.ndarray, y: np.ndarray, cluster_ids=None, max_iter=35, tol=1e-8):
        """
        Exact Newton-Raphson multivariable logistic / 1:1 matched conditional logistic regression (the intercept is automatically included to adjust for SIDE).
        When cluster_ids (participant IDs) are supplied, compute Liang-Zeger cluster-robust sandwich standard errors matching statsmodels exactly.
        """
        y = np.asarray(y, dtype=np.float64)
        X_cov = np.asarray(X_cov, dtype=np.float64)
        if X_cov.ndim == 1:
            X_cov = X_cov[:, None]
        X = np.column_stack([np.ones(len(y)), X_cov])
        n, p = X.shape
        beta = np.zeros(p, dtype=np.float64)
        p_bar = np.clip(y.mean(), 1e-4, 1.0 - 1e-4)
        beta[0] = np.log(p_bar / (1.0 - p_bar))

        for _ in range(max_iter):
            eta = np.clip(X @ beta, -25.0, 25.0)
            mu = 1.0 / (1.0 + np.exp(-eta))
            w = np.maximum(mu * (1.0 - mu), 1e-10)
            grad = X.T @ (y - mu)
            H = (X.T * w) @ X
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.solve(H + 1e-6 * np.eye(p), grad)
            step = np.clip(step, -3.0, 3.0)
            beta += step
            if np.max(np.abs(step)) < tol:
                break

        eta = np.clip(X @ beta, -25.0, 25.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(mu * (1.0 - mu), 1e-10)
        llf = float(np.sum(y * np.log(np.clip(mu, 1e-15, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - mu, 1e-15, 1.0))))
        H = (X.T * w) @ X
        H_inv = np.linalg.pinv(H)

        if cluster_ids is not None:
            scores = X * (y - mu)[:, None]
            _, inv_idx = np.unique(cluster_ids, return_inverse=True)
            G = int(inv_idx.max()) + 1
            U_g = np.zeros((G, p), dtype=np.float64)
            np.add.at(U_g, inv_idx, scores)
            meat = U_g.T @ U_g
            scale = (G / max(1, G - 1)) * ((n - 1) / max(1, n - p))
            cov = scale * (H_inv @ meat @ H_inv)
        else:
            cov = H_inv

        se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
        z = beta / se
        pval = 2.0 * stats.norm.sf(np.abs(z))
        return {
            "beta": beta, "se": se, "z": z, "p": pval, "llf": llf,
            "or": np.exp(beta), "or_lo": np.exp(beta - 1.96 * se), "or_hi": np.exp(beta + 1.96 * se),
        }

    def vectorized_clogit_scan(dZ: np.ndarray, y_is_L: np.ndarray, max_iter=20):
        N, P = dZ.shape
        y_col = y_is_L[:, None].astype(np.float64)
        p_bar = np.clip(y_is_L.mean(), 1e-4, 1.0 - 1e-4)
        b0 = np.full(P, np.log(p_bar / (1.0 - p_bar)), dtype=np.float64)
        b1 = np.zeros(P, dtype=np.float64)
        for _ in range(max_iter):
            eta = np.clip(b0[None, :] + b1[None, :] * dZ, -18.0, 18.0)
            p = 1.0 / (1.0 + np.exp(-eta))
            w = np.maximum(p * (1.0 - p), 1e-9)
            r = y_col - p
            h00, h01, h11 = w.sum(axis=0), (w * dZ).sum(axis=0), (w * dZ * dZ).sum(axis=0)
            det = np.maximum(h00 * h11 - h01 * h01, 1e-12)
            s0 = np.clip((h11 * r.sum(axis=0) - h01 * (r * dZ).sum(axis=0)) / det, -2.0, 2.0)
            s1 = np.clip((-h01 * r.sum(axis=0) + h00 * (r * dZ).sum(axis=0)) / det, -2.0, 2.0)
            b0 += s0; b1 += s1
            if np.max(np.abs(s1)) < 1e-6:
                break
        eta = np.clip(b0[None, :] + b1[None, :] * dZ, -18.0, 18.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-9)
        h00, h01, h11 = w.sum(axis=0), (w * dZ).sum(axis=0), (w * dZ * dZ).sum(axis=0)
        se1 = np.sqrt(h00 / np.maximum(h00 * h11 - h01 * h01, 1e-12))
        z1 = b1 / se1
        return b1, se1, z1, 2.0 * stats.norm.sf(np.abs(z1))


    df21 = pd.read_parquet(P6_DIR / "21_oai_v00_tier1_2_radiomics_5808_combat8b.parquet")
    df22 = pd.read_parquet(P6_DIR / "22_oai_v00_tier1_2_shallow_deep_grad_2880.parquet")
    df24 = pd.read_parquet(P7_DIR / "24_phase7_knee_clinical_endpoints_1938.parquet")
    df25 = pd.read_parquet(P7_DIR / "25_phase7_pair_clinical_endpoints_960.parquet").sort_values("ID").reset_index(drop=True)
    atlas = pd.read_parquet(P7_DIR / "26_phase7_paired_4arm_atlas_5808.parquet")

    for d in [df21, df22, df24, df25]:
        d["ID"] = d["ID"].astype(str).str.strip()

    feat_cols = list(atlas["FEATURE_NAME"])
    bilat_ids = df25["ID"].tolist()


    sub21 = df21[df21["ID"].isin(bilat_ids)].copy()
    sd_map = {c: float(sub21[c].std(ddof=1)) or 1.0 for c in feat_cols}
    dL = sub21[sub21["SIDE"] == "L"].set_index("ID").loc[bilat_ids].reset_index()
    dR = sub21[sub21["SIDE"] == "R"].set_index("ID").loc[bilat_ids].reset_index()
    dZ_mat = (dL[feat_cols].to_numpy(dtype=np.float64) - dR[feat_cols].to_numpy(dtype=np.float64)) / np.array([sd_map[c] for c in feat_cols])[None, :]
    col_to_j = {c: j for j, c in enumerate(feat_cols)}


    grad_col_a4 = "A__COR__original__Trochlea_grad05m510__firstorder__90Percentile"
    sub22 = df22[df22["ID"].isin(bilat_ids)]
    sd_g4 = float(sub22[grad_col_a4].std(ddof=1)) or 1.0
    gL = sub22[sub22["SIDE"] == "L"].set_index("ID").loc[bilat_ids][grad_col_a4].to_numpy(dtype=np.float64)
    gR = sub22[sub22["SIDE"] == "R"].set_index("ID").loc[bilat_ids][grad_col_a4].to_numpy(dtype=np.float64)
    dZ_grad_a4 = (gL - gR) / sd_g4


    d_inj = pd.to_numeric(df25["V00_INJ_L"], errors="coerce").fillna(0.0).to_numpy() - pd.to_numeric(df25["V00_INJ_R"], errors="coerce").fillna(0.0).to_numpy()
    d_surg = pd.to_numeric(df25["V00_KSURG_L"], errors="coerce").fillna(0.0).to_numpy() - pd.to_numeric(df25["V00_KSURG_R"], errors="coerce").fillna(0.0).to_numpy()
    jsw_L = pd.to_numeric(df25["V00_MCMJSW_L"], errors="coerce").to_numpy()
    jsw_R = pd.to_numeric(df25["V00_MCMJSW_R"], errors="coerce").to_numpy()
    d_jsw_raw = jsw_L - jsw_R
    sd_jsw = float(np.nanstd(np.concatenate([jsw_L, jsw_R]), ddof=1)) or 1.0
    dZ_jsw = d_jsw_raw / sd_jsw

    def get_dZ(cname: str) -> np.ndarray:
        return dZ_grad_a4 if cname == grad_col_a4 else dZ_mat[:, col_to_j[cname]]


    sub_scans = [
        ("Arm 2: 48M Short-Window Pain",        (df25["ARM2_PAIN_COX_48M"] == 1),                                      "ARM2_PAIN_COX_48M_SIDE"),
        ("Arm 2: 96M Sustained Pain",           (df25["ARM2_PAIN_SUST_96M"] == 1),                                     "ARM2_PAIN_SUST_96M_SIDE"),
        ("Arm 2: 96M Pure-Zero BL (WOMKP 0/0)", (df25["ARM2_PAIN_COX_96M"] == 1) & (df25["POOL_BOTH_PAIN_ZERO"] == 1), "ARM2_PAIN_COX_96M_SIDE"),
        ("Arm 1: 48M Sustained JSW Collapse",   (df25["ARM1_STRUCT_SUST_48M"] == 1),                                   "ARM1_STRUCT_SUST_SIDE"),
        ("Arm 1 External: Official OARSI JSN",  (df25["OARSI_JSN_DISCORDANT"] == 1),                                   "OARSI_JSN_PROG_SIDE"),
    ]
    scan_rows = []
    for name, mask_s, scol in sub_scans:
        idx = np.where(mask_s.values & df25[scol].isin(["L", "R"]).values)[0]
        y_L = (df25.iloc[idx][scol].values == "L").astype(np.float64)
        b1, se1, z1, p1 = vectorized_clogit_scan(dZ_mat[idx], y_L)
        q1 = bh_fdr(p1)
        top_j = int(np.argmax(np.abs(z1)))
        scan_rows.append({
            "SUB_ENDPOINT": name, "N_PAIRS": len(idx),
            "R_SIDE_%": round(float((y_L == 0).mean() * 100), 1),
            "MED_|Z|": round(float(np.median(np.abs(z1))), 3),
            "P95_|Z|": round(float(np.percentile(np.abs(z1), 95)), 2),
            "FDR05_N": int((q1 < 0.05).sum()),
            "TOP_FEATURE": feat_cols[top_j],
            "TOP_OR_Z": f"OR={np.exp(b1[top_j]):.2f}, Z={z1[top_j]:+.2f} (q={q1[top_j]:.3f})",
        })
    print("=== 1. Arm 2 secondary analysis boundary check & Arm 1 cross-outcome external consistency test (Sustained / Official OARSI JSN) ===")
    display(pd.DataFrame(scan_rows))


    a1_top_log2 = (
        atlas[(atlas["BLOCK"] == "A") & (atlas["SEQ"] == "DESS") & (atlas["IMAGE_TYPE"] == "log-sigma-2-0-mm-3D")]
        .assign(AZ=lambda d: d["ARM1_STRUCT__Z"].abs())
        .sort_values("AZ", ascending=False)["FEATURE_NAME"].iloc[0]
    )

    HIER_SPECS = [
        {
            "arm": "Arm 4: Cross-Sec Pain (0 vs ≥3)",
            "mask": df25["ARM4_CROSS_PAIN_0_VS_GE3"] == 1,
            "side_col": "ARM4_PAIN_SIDE",
            "metric": "OR",
            "targets": [
                ("COR Trochlea Grad (0-5 vs 5-10)", grad_col_a4),
                ("DESS LoG2 Patella_0_5 GLCM-Corr", "A__DESS__log-sigma-2-0-mm-3D__Patella_0_5__glcm__Correlation"),
                ("DESS LoG2 MedFem_0_5 GLSZM-GLNU", "A__DESS__log-sigma-2-0-mm-3D__MedFem_0_5__glszm__GrayLevelNonUniformity"),
                ("SAG Patella_0_5 Energy",          "A__SAG__original__Patella_0_5__firstorder__Energy"),
            ],
            "block_c": [
                "C__DESS__morph__MedFem__cart__tAB_cm2",
                "C__DESS__morph__Patella__cart__ThCtAB_mm",
                "C__DESS__morph__MedTib__cart__ThC_P10_mm",
                "C__DESS__morph__MedMen__men__extrusion_mm",
            ],
            "block_b": [
                "B__SAG__native__Patella_0_5__bml__vol_z2_mL",
                "B__SAG__native__MedFem_0_5__bml__vol_z2_mL",
            ],
        },
        {
            "arm": "Arm 1: 48M JSW Collapse (Strat Cox)",
            "mask": df25["ARM1_STRUCT_COX_48M"] == 1,
            "side_col": "ARM1_STRUCT_COX_SIDE",
            "metric": "HR",
            "targets": [
                ("SAG MedTib_0_5 GLCM-Imc2",         "A__SAG__original__MedTib_0_5__glcm__Imc2"),
                ("SAG MedTib_0_5 GLCM-SumEntropy",   "A__SAG__original__MedTib_0_5__glcm__SumEntropy"),
                (f"DESS LoG2 ({a1_top_log2.split('__')[3]})", a1_top_log2),
            ],
            "block_c": [
                "C__DESS__morph__MedFem__cart__tAB_cm2",
                "C__DESS__morph__MedTib__cart__ThC_P10_mm",
                "C__DESS__morph__MedMen__men__extrusion_mm",
            ],
            "block_b": [
                "B__SAG__native__MedTib_0_5__bml__vol_z2_mL",
                "B__SAG__native__MedFem_0_5__bml__vol_z2_mL",
            ],
        },
        {
            "arm": "Arm 3: 16Y Knee Replacement (Strat Cox)",
            "mask": df25["ARM3_KR_STRAT_COX_16Y"] == 1,
            "side_col": "ARM3_KR_FIRST_SIDE",
            "metric": "HR",
            "targets": [
                ("SAG Trochlea_5_10 GLCM-DiffVar",   "A__SAG__original__Trochlea_5_10__glcm__DifferenceVariance"),
                ("DESS LoG1 MedFem_5_10 GLDM-DepEnt","A__DESS__log-sigma-1-0-mm-3D__MedFem_5_10__gldm__DependenceEntropy"),
                ("COR MedTib_5_10 GLCM-Imc1",        "A__COR__original__MedTib_5_10__glcm__Imc1"),
            ],
            "block_c": [
                "C__DESS__morph__MedTib__cart__ThC_P10_mm",
                "C__DESS__morph__MedFem__cart__tAB_cm2",
                "C__DESS__morph__MedMen__men__extrusion_mm",
            ],
            "block_b": [
                "B__SAG__native__MedTib_0_5__bml__vol_z2_mL",
                "B__COR__native__MedFem_5_10__hypo__vol_zm2_mL",
            ],
        },
    ]

    hier_rows = []
    for sp in HIER_SPECS:
        idx = np.where(sp["mask"].values & df25[sp["side_col"]].isin(["L", "R"]).values)[0]
        y_L = (df25.iloc[idx][sp["side_col"]].values == "L").astype(np.float64)
        X_clin = np.column_stack([d_inj[idx], d_surg[idx]])
        X_bc = np.column_stack([get_dZ(c)[idx] for c in sp["block_c"]])
        X_bb = np.column_stack([get_dZ(c)[idx] for c in sp["block_b"]])

    
        base_m2 = fit_logit_exact(np.column_stack([X_clin, X_bc]), y_L)
        base_m3 = fit_logit_exact(np.column_stack([X_clin, X_bc, X_bb]), y_L)

        for label, fcol in sp["targets"]:
            xf = get_dZ(fcol)[idx][:, None]
            m0 = fit_logit_exact(xf, y_L)
            m1 = fit_logit_exact(np.column_stack([xf, X_clin]), y_L)
            m2 = fit_logit_exact(np.column_stack([xf, X_clin, X_bc]), y_L)
            m3 = fit_logit_exact(np.column_stack([xf, X_clin, X_bc, X_bb]), y_L)
            lrt_m2 = stats.chi2.sf(max(0.0, 2.0 * (m2["llf"] - base_m2["llf"])), df=1)
            lrt_m3 = stats.chi2.sf(max(0.0, 2.0 * (m3["llf"] - base_m3["llf"])), df=1)

        
            jsw_ok = np.isfinite(dZ_jsw[idx])
            m3_jsw = fit_logit_exact(
                np.column_stack([xf[jsw_ok], X_clin[jsw_ok], X_bc[jsw_ok], X_bb[jsw_ok], dZ_jsw[idx][jsw_ok][:, None]]),
                y_L[jsw_ok]
            )

            def fmt_est(m):
                return f"{m['or'][1]:.2f} ({m['or_lo'][1]:.2f}–{m['or_hi'][1]:.2f}), p={m['p'][1]:.2e}"

            hier_rows.append({
                "ARM": sp["arm"], "N": len(idx), "METRIC": sp["metric"], "BIOMARKER": label,
                "M0_SIDE_Only": fmt_est(m0),
                "M1_+InjSurg": fmt_est(m1),
                "M2_+BlockC": fmt_est(m2),
                "M2_LRT_P": f"{lrt_m2:.2e}",
                "M3_+BlockC+BlockB": fmt_est(m3),
                "M3_LRT_P": f"{lrt_m3:.2e}",
                "M3_+MCMJSW_Sens": f"{m3_jsw['or'][1]:.2f} (p={m3_jsw['p'][1]:.2e}, n={int(jsw_ok.sum())})",
            
                "_m0_or": m0["or"][1], "_m0_lo": m0["or_lo"][1], "_m0_hi": m0["or_hi"][1],
                "_m2_or": m2["or"][1], "_m2_lo": m2["or_lo"][1], "_m2_hi": m2["or_hi"][1],
                "_m3_or": m3["or"][1], "_m3_lo": m3["or_lo"][1], "_m3_hi": m3["or_hi"][1],
                "_m3_p": m3["p"][1],
            })

    hier_df = pd.DataFrame(hier_rows)
    print("\n=== 2. Four-stage sequential multivariable independence tests for the three primary arms (Table 2 core data, adjusted for SIDE + injury/surgery + Block C + Block B) ===")
    display(hier_df[[c for c in hier_df.columns if not c.startswith("_")]])


    print("\n=== 3. Arm 3 (16Y KR) full cohort N=1,938 knees (225 confirmed replacements): cluster-robust multivariable validation (Cluster SE by ID) ===")
    kfull = df24[["TAG", "ID", "SIDE", "SERIAL_NUM", "KL", "V00AGE", "IS_FEMALE", "P01BMI", "V00_INJ", "V00_KSURG", "A3_KR_CONFIRMED"]].merge(
        df21[["TAG",
              "C__DESS__morph__MedTib__cart__ThC_P10_mm", "C__DESS__morph__MedFem__cart__tAB_cm2",
              "C__DESS__morph__MedMen__men__extrusion_mm", "B__SAG__native__MedTib_0_5__bml__vol_z2_mL",
              "B__COR__native__MedFem_5_10__hypo__vol_zm2_mL",
              "A__SAG__original__Trochlea_5_10__glcm__DifferenceVariance",
              "A__DESS__log-sigma-1-0-mm-3D__MedFem_5_10__gldm__DependenceEntropy",
              "A__COR__original__MedTib_5_10__glcm__Imc1"]],
        on="TAG", how="inner"
    ).copy()

    for num_c in ["V00AGE", "P01BMI", "V00_INJ", "V00_KSURG"]:
        kfull[num_c] = pd.to_numeric(kfull[num_c], errors="coerce")
        kfull[num_c] = kfull[num_c].fillna(kfull[num_c].median() if num_c in ["V00AGE", "P01BMI"] else 0.0)

    def zstd(s):
        v = s.to_numpy(dtype=np.float64)
        return (v - v.mean()) / (v.std(ddof=1) or 1.0)


    kl_dum = pd.get_dummies(kfull["KL"].astype(int), prefix="KL", drop_first=True, dtype=float).to_numpy()
    sn_dum = pd.get_dummies(kfull["SERIAL_NUM"].astype(str), prefix="SN", drop_first=True, dtype=float).to_numpy()
    side_r = (kfull["SIDE"] == "R").astype(float).to_numpy()
    X_k_clin = np.column_stack([zstd(kfull["V00AGE"]), kfull["IS_FEMALE"].to_numpy(float), zstd(kfull["P01BMI"]),
                                side_r, kfull["V00_INJ"].to_numpy(float), kfull["V00_KSURG"].to_numpy(float), kl_dum, sn_dum])
    X_k_bc = np.column_stack([zstd(kfull["C__DESS__morph__MedTib__cart__ThC_P10_mm"]),
                              zstd(kfull["C__DESS__morph__MedFem__cart__tAB_cm2"]),
                              zstd(kfull["C__DESS__morph__MedMen__men__extrusion_mm"])])
    X_k_bb = np.column_stack([zstd(kfull["B__SAG__native__MedTib_0_5__bml__vol_z2_mL"]),
                              zstd(kfull["B__COR__native__MedFem_5_10__hypo__vol_zm2_mL"])])
    y_kr_all = kfull["A3_KR_CONFIRMED"].to_numpy(dtype=np.float64)
    cid_all = kfull["ID"].to_numpy()

    kr_full_rows = []
    for lbl, fcol in [
        ("Block C: MedTib ThC_P10_CVaR (mm)",       "C__DESS__morph__MedTib__cart__ThC_P10_mm"),
        ("Block C: MedMen Extrusion (mm)",          "C__DESS__morph__MedMen__men__extrusion_mm"),
        ("Block B: MedTib_0_5 BML Vol Z>2",         "B__SAG__native__MedTib_0_5__bml__vol_z2_mL"),
        ("Block B: COR MedFem_5_10 Hypo Vol",       "B__COR__native__MedFem_5_10__hypo__vol_zm2_mL"),
        ("Block A: SAG Trochlea_5_10 DiffVar",      "A__SAG__original__Trochlea_5_10__glcm__DifferenceVariance"),
        ("Block A: DESS LoG1 MedFem_5_10 DepEnt",   "A__DESS__log-sigma-1-0-mm-3D__MedFem_5_10__gldm__DependenceEntropy"),
        ("Block A: COR MedTib_5_10 GLCM-Imc1",      "A__COR__original__MedTib_5_10__glcm__Imc1"),
    ]:
        xf = zstd(kfull[fcol])[:, None]
        mk_clin = fit_logit_exact(np.column_stack([xf, X_k_clin]), y_kr_all, cluster_ids=cid_all)
        if fcol.startswith("A__"):
            mk_full = fit_logit_exact(np.column_stack([xf, X_k_clin, X_k_bc, X_k_bb]), y_kr_all, cluster_ids=cid_all)
            full_str = f"{mk_full['or'][1]:.2f} ({mk_full['or_lo'][1]:.2f}–{mk_full['or_hi'][1]:.2f}), Z={mk_full['z'][1]:+.2f}, p={mk_full['p'][1]:.2e}"
        else:
            full_str = "— (baseline covariates)"
        kr_full_rows.append({
            "BIOMARKER (per 1-SD)": lbl,
            "N_KNEES / EVENTS": f"{len(kfull)} / {int(y_kr_all.sum())}",
            "Adj_Clin+KL+Scanner+Side": f"{mk_clin['or'][1]:.2f} ({mk_clin['or_lo'][1]:.2f}–{mk_clin['or_hi'][1]:.2f}), Z={mk_clin['z'][1]:+.2f}, p={mk_clin['p'][1]:.2e}",
            "Fully_Adj_+BlockC+BlockB": full_str,
        })
    display(pd.DataFrame(kr_full_rows))


    print("\n=== 4. Stringent sensitivity analyses for the three primary arms & early (KL 0–1) vs late (KL 2–3) subgroup consistency ===")
    sens_rows = []
    primary_rep = [
        ("Arm 4", df25["ARM4_CROSS_PAIN_0_VS_GE3"] == 1, "ARM4_PAIN_SIDE", "COR Trochlea Grad (0-5 vs 5-10)", grad_col_a4,
         ["C__DESS__morph__MedFem__cart__tAB_cm2", "C__DESS__morph__Patella__cart__ThCtAB_mm", "B__SAG__native__Patella_0_5__bml__vol_z2_mL"]),
        ("Arm 4", df25["ARM4_CROSS_PAIN_0_VS_GE3"] == 1, "ARM4_PAIN_SIDE", "DESS LoG2 Patella_0_5 GLCM-Corr", "A__DESS__log-sigma-2-0-mm-3D__Patella_0_5__glcm__Correlation",
         ["C__DESS__morph__MedFem__cart__tAB_cm2", "C__DESS__morph__Patella__cart__ThCtAB_mm", "B__SAG__native__Patella_0_5__bml__vol_z2_mL"]),
        ("Arm 1", df25["ARM1_STRUCT_COX_48M"] == 1, "ARM1_STRUCT_COX_SIDE", "SAG MedTib_0_5 GLCM-Imc2", "A__SAG__original__MedTib_0_5__glcm__Imc2",
         ["C__DESS__morph__MedFem__cart__tAB_cm2", "C__DESS__morph__MedMen__men__extrusion_mm", "B__SAG__native__MedTib_0_5__bml__vol_z2_mL"]),
        ("Arm 3", df25["ARM3_KR_STRAT_COX_16Y"] == 1, "ARM3_KR_FIRST_SIDE", "SAG Trochlea_5_10 GLCM-DiffVar", "A__SAG__original__Trochlea_5_10__glcm__DifferenceVariance",
         ["C__DESS__morph__MedTib__cart__ThC_P10_mm", "C__DESS__morph__MedFem__cart__tAB_cm2", "B__SAG__native__MedTib_0_5__bml__vol_z2_mL"]),
        ("Arm 3", df25["ARM3_KR_STRAT_COX_16Y"] == 1, "ARM3_KR_FIRST_SIDE", "DESS LoG1 MedFem_5_10 GLDM-DepEnt", "A__DESS__log-sigma-1-0-mm-3D__MedFem_5_10__gldm__DependenceEntropy",
         ["C__DESS__morph__MedTib__cart__ThC_P10_mm", "C__DESS__morph__MedFem__cart__tAB_cm2", "B__SAG__native__MedTib_0_5__bml__vol_z2_mL"]),
    ]
    subsets = [
        ("Full_Arm", np.ones(len(df25), dtype=bool)),
        ("KL&JSN_Equal", (df25["BILAT_KL_AND_JSN_EQUAL"] == 1).to_numpy()),
        ("No_Unilat_InjSurg", (df25["HAS_UNILAT_LOCAL_CONF_ASYM"] == 0).to_numpy()),
        ("Early_KL0_1", df25["V00XRKL_R"].isin([0, 1]).to_numpy()),
        ("Estab_KL2_3", df25["V00XRKL_R"].isin([2, 3]).to_numpy()),
    ]

    for arm_n, base_m, scol, lbl, fcol, adj_cols in primary_rep:
        rec = {"ARM": arm_n, "BIOMARKER": lbl}
        for sname, smask in subsets:
            idx = np.where(base_m.values & smask & df25[scol].isin(["L", "R"]).values)[0]
            if len(idx) < 25:
                rec[sname] = f"n={len(idx)} (too small)"
                continue
            y_L = (df25.iloc[idx][scol].values == "L").astype(np.float64)
            X_adj = np.column_stack([get_dZ(fcol)[idx]] + [get_dZ(c)[idx] for c in adj_cols])
            m = fit_logit_exact(X_adj, y_L)
            rec[sname] = f"{m['or'][1]:.2f} (p={m['p'][1]:.2e}, n={len(idx)})"
        sens_rows.append(rec)
    sens_df = pd.DataFrame(sens_rows)
    display(sens_df)


    print("\n=== 5. Spatial coupling of the osteochondral unit (N=960 within-participant matched pairs, Spearman r: cartilage loss Δ vs directly underlying 0–5mm / 5–10mm bone microenvironment Δ) ===")
    coup_rows = []
    for comp in ["MedTib", "MedFem", "LatTib", "LatFem", "Patella", "Trochlea"]:
        d_thk = get_dZ(f"C__DESS__morph__{comp}__cart__ThCtAB_mm")
        d_dab = get_dZ(f"C__DESS__morph__{comp}__cart__dAB_pct")
        bml_05 = get_dZ(f"B__SAG__native__{comp}_0_5__bml__vol_z2_mL")
        bml_510 = get_dZ(f"B__SAG__native__{comp}_5_10__bml__vol_z2_mL")
        cor_05 = get_dZ(f"B__COR__native__{comp}_0_5__hypo__vol_zm2_mL")
        cor_510 = get_dZ(f"B__COR__native__{comp}_5_10__hypo__vol_zm2_mL")

        r_thk_b05, p1 = stats.spearmanr(d_thk, bml_05)
        r_thk_b510, p2 = stats.spearmanr(d_thk, bml_510)
        r_dab_b05, p3 = stats.spearmanr(d_dab, bml_05)
        r_dab_c05, p4 = stats.spearmanr(d_dab, cor_05)
        r_dab_c510, p5 = stats.spearmanr(d_dab, cor_510)
        coup_rows.append({
            "COMPARTMENT": comp,
            "ΔThCtAB vs ΔBML_0_5": f"r={r_thk_b05:+.3f} (p={p1:.1e})",
            "ΔThCtAB vs ΔBML_5_10": f"r={r_thk_b510:+.3f} (p={p2:.1e})",
            "ΔdAB% vs ΔBML_0_5": f"r={r_dab_b05:+.3f} (p={p3:.1e})",
            "ΔdAB% vs ΔCOR_Hypo_0_5": f"r={r_dab_c05:+.3f} (p={p4:.1e})",
            "ΔdAB% vs ΔCOR_Hypo_5_10": f"r={r_dab_c510:+.3f} (p={p5:.1e})",
        })
    coup_df = pd.DataFrame(coup_rows)
    display(coup_df)


    for base in [P7_DIR, CLEAN_DIR]:
        atomic_save(hier_df[[c for c in hier_df.columns if not c.startswith("_")]], base / "table2_phase7_multivariable_independence.csv", "csv")
        atomic_save(sens_df, base / "table2b_phase7_sensitivity_subgroups.csv", "csv")
        atomic_save(coup_df, base / "table2c_phase7_osteochondral_coupling.csv", "csv")

