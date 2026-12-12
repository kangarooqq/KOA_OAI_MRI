"""Feature Extraction — source-derived research code (RC2).
Run a named stage on authorized local OAI data; see README.md.
Original statistical logic retained; this release candidate has not been run on OAI data.
"""
import os
import sys
from pathlib import Path

_STAGES = ['extract', 'harmonize']
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Stages: " + ", ".join(_STAGES))
        raise SystemExit(0)
    _stage = sys.argv.pop(1)
    if _stage not in _STAGES:
        raise SystemExit("Unknown stage: " + _stage)
    os.environ['KOA_STAGE_03'] = _stage
elif __name__ == "__mp_main__":
    _stage = os.environ.get('KOA_STAGE_03', "")
else:
    _stage = ""
if _stage:
    OAI_ROOT = str(Path(os.environ["OAI_ROOT"]).expanduser().resolve())
    OAI_WORK = str(Path(os.environ.get("OAI_WORK", OAI_ROOT)).expanduser().resolve())

# extract: source P06-B028
# Cross-checked against standalone phase6_extract_radiomics_5808.py (path-normalized AST identical).
if _stage == 'extract':
    #!/usr/bin/env python3
    """
    Phase 6 production script for multisequence radiomics, domain-specific probes, and morphologic benchmarks in all 1,938 knees (5,808 dimensions):
    - Block A (5,580): DESS_3D (Original bw=0.20 + LoG 1.0mm bw=0.10 + LoG 2.0mm bw=0.08, 3D)
                       + SAG_IW_FS (Original bw=0.20, force2D dim=2)
                       + COR_IW (Original bw=0.12, force2D dim=1), voxelArrayShift=20
    - Block B (180) + 6 QC fields: Bone microenvironment probes (SAG BML burden/0.05mL connected components/cyst extrema + COR low signal + DESS probes + knee-level med/mad)
    - Block C (42)   : Conventional MRI morphologic benchmarks (Eckstein cartilage Vol/tAB/dAB%/ThCtAB/ThCcAB/ThC_P10_CVaR in six compartments + bilateral meniscal Vol/extrusion/coverage)
    Supports per-knee JSONL + fsync checkpoints for resumption, live progress every 8 knees (~30s), and Parquet + CSV + feature dictionary exports to both locations.
    """

    import argparse
    import json
    import os
    import sys
    import time
    import traceback
    from datetime import datetime
    from multiprocessing import Pool
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import pyarrow  
    import radiomics
    import scipy.ndimage as ndi
    import SimpleITK as sitk
    from radiomics import featureextractor

    CLEAN_DIR = Path(f"{OAI_ROOT}/cleaned_master_tables")
    CSV_16 = CLEAN_DIR / "16_oai_v00_tier1_2_preproc_qc_master.csv"
    CSV_18 = Path(f"{OAI_WORK}/oai_mri_seg_nnunet/18_oai_v00_tier1_2_dess_seg_qc_master.csv")
    CSV_19 = Path(f"{OAI_WORK}/oai_mri_shells_multiseq/19_oai_v00_tier1_2_shells_multiseq_qc_master.csv")

    OUT_DIR = Path(f"{OAI_WORK}/oai_mri_radiomics_phase6")
    CKPT_JSONL = OUT_DIR / "phase6_radiomics_checkpoint.jsonl"
    SCHEMA_JSON = OUT_DIR / "phase6_feature_schema.json"
    LOG_PATH = OUT_DIR / "phase6_run.log"
    QC_CSV_L = OUT_DIR / "phase6_extraction_qc_summary.csv"

    PARQUET_NAME = "20_oai_v00_tier1_2_radiomics_5808_raw.parquet"
    CSV_NAME = "20_oai_v00_tier1_2_radiomics_5808_raw.csv"
    DICT_NAME = "20_oai_v00_tier1_2_radiomics_5808_feature_dict.csv"

    SHELL_NAMES = {
        1: "MedFem_0_5",   2: "MedFem_5_10",
        3: "LatFem_0_5",   4: "LatFem_5_10",
        5: "Trochlea_0_5", 6: "Trochlea_5_10",
        7: "MedTib_0_5",   8: "MedTib_5_10",
        9: "LatTib_0_5",   10: "LatTib_5_10",
        11: "Patella_0_5", 12: "Patella_5_10",
    }
    STRUCT6 = ndi.generate_binary_structure(3, 1)
    EXPECTED_TOTAL_FEATS = 5808
    _WORKER_EXTS = None


    def log_msg(msg: str):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


    def _make_ext(bw: float, img_types: dict, pad_dist: int, f2d_dim=None):
        params = {
            "setting": {
                "binWidth": bw,
                "normalize": False,
                "resampledPixelSpacing": None,
                "preCrop": True,
                "padDistance": pad_dist,
                "voxelArrayShift": 20,
                "distances": [1],
                "force2D": f2d_dim is not None,
            },
            "imageType": img_types,
            "featureClass": {
                "firstorder": [], "glcm": [], "glrlm": [],
                "glszm": [], "gldm": [], "ngtdm": [],
            },
        }
        if f2d_dim is not None:
            params["setting"]["force2Ddimension"] = f2d_dim
        return featureextractor.RadiomicsFeatureExtractor(params)


    def _init_worker():
        global _WORKER_EXTS
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        radiomics.setVerbosity(40)
        _WORKER_EXTS = {
            "DESS": [
                _make_ext(0.20, {"Original": {}}, pad_dist=5, f2d_dim=None),
                _make_ext(0.10, {"LoG": {"sigma": [1.0]}}, pad_dist=10, f2d_dim=None),
                _make_ext(0.08, {"LoG": {"sigma": [2.0]}}, pad_dist=10, f2d_dim=None),
            ],
            "SAG": [_make_ext(0.20, {"Original": {}}, pad_dist=5, f2d_dim=2)],
            "COR": [_make_ext(0.12, {"Original": {}}, pad_dist=5, f2d_dim=1)],
        }


    def prep_seq_image_and_mask(img_path: str, mask_path: str, seq_key: str):
        img = sitk.ReadImage(str(img_path), sitk.sitkFloat32)
        msk = sitk.ReadImage(str(mask_path), sitk.sitkUInt8)
        assert img.GetSize() == msk.GetSize(), f"{seq_key} size mismatch"
        assert float(np.max(np.abs(np.array(img.GetOrigin()) - np.array(msk.GetOrigin())))) < 1e-3
        assert float(np.max(np.abs(np.array(img.GetSpacing()) - np.array(msk.GetSpacing())))) < 1e-4

        arr = sitk.GetArrayFromImage(img)
        m_arr = sitk.GetArrayFromImage(msk)
        bone_vals = arr[m_arr > 0]
        med = float(np.median(bone_vals))
        mad = float(1.4826 * np.median(np.abs(bone_vals - med)))
        if mad < 1e-6:
            mad = float(np.std(bone_vals)) + 1e-6
        z_native = ((arr - med) / mad).astype(np.float32)
        z_img = sitk.GetImageFromArray(z_native)
        z_img.CopyInformation(img)

        orig_sp = np.array(img.GetSpacing(), dtype=float)
        orig_sz = np.array(img.GetSize(), dtype=float)
        vox_ml_native = float(np.prod(orig_sp) / 1000.0)

        if seq_key == "DESS":
            tgt_sp = np.array([0.7, 0.7, 0.7])
        elif seq_key == "SAG":
            assert int(np.argmax(orig_sp)) == 0, f"SAG thick axis err: {orig_sp}"
            tgt_sp = np.array([orig_sp[0], 0.5, 0.5])
        elif seq_key == "COR":
            assert int(np.argmax(orig_sp)) == 1, f"COR thick axis err: {orig_sp}"
            tgt_sp = np.array([0.5, orig_sp[1], 0.5])
        else:
            raise ValueError(seq_key)

        tgt_sz = np.maximum(np.round(orig_sz * orig_sp / tgt_sp).astype(int), 1).tolist()
        res_z = sitk.Resample(
            z_img, tgt_sz, sitk.Transform(), sitk.sitkBSpline,
            img.GetOrigin(), tgt_sp.tolist(), img.GetDirection(), 0.0, sitk.sitkFloat32,
        )
        res_m = sitk.Resample(msk, res_z, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        return res_z, res_m, z_native, m_arr, vox_ml_native, med, mad


    def extract_block_b_v2(z_native: np.ndarray, m_native: np.ndarray, vox_ml: float, seq_key: str, med: float, mad: float) -> dict:
        out = {
            f"B__QC__{seq_key}__Knee__norm__med": med,
            f"B__QC__{seq_key}__Knee__norm__mad": mad,
        }
        min_cluster_vox = max(3, int(np.ceil(0.05 / vox_ml)))

        for k, sname in SHELL_NAMES.items():
            roi_mask = m_native == k
            vals = z_native[roi_mask]
            n_tot = int(vals.size)

            if seq_key == "SAG":
                if n_tot == 0:
                    for suf in ["frac_z2", "vol_z2_mL", "frac_z4", "vol_z4_mL", "p95_z", "cyst_vol_z5_mL", "max_cluster_vol_mL", "n_clusters"]:
                        out[f"B__SAG__native__{sname}__bml__{suf}"] = float("nan")
                    continue
                gt2 = vals > 2.0
                gt4 = vals > 4.0
                gt5 = vals > 5.0
                out[f"B__SAG__native__{sname}__bml__frac_z2"] = float(np.sum(gt2) / n_tot)
                out[f"B__SAG__native__{sname}__bml__vol_z2_mL"] = float(np.sum(gt2) * vox_ml)
                out[f"B__SAG__native__{sname}__bml__frac_z4"] = float(np.sum(gt4) / n_tot)
                out[f"B__SAG__native__{sname}__bml__vol_z4_mL"] = float(np.sum(gt4) * vox_ml)
                out[f"B__SAG__native__{sname}__bml__p95_z"] = float(np.percentile(vals, 95))
                out[f"B__SAG__native__{sname}__bml__cyst_vol_z5_mL"] = float(np.sum(gt5) * vox_ml)

                bml_bin = roi_mask & (z_native > 2.5)
                if np.sum(bml_bin) >= min_cluster_vox:
                    sl = ndi.find_objects(bml_bin.astype(np.uint8))[0]
                    lbl_arr, _ = ndi.label(bml_bin[sl], structure=STRUCT6)
                    counts = np.bincount(lbl_arr.ravel())[1:]
                    valid_c = counts[counts >= min_cluster_vox]
                    out[f"B__SAG__native__{sname}__bml__max_cluster_vol_mL"] = float(valid_c.max() * vox_ml) if valid_c.size > 0 else 0.0
                    out[f"B__SAG__native__{sname}__bml__n_clusters"] = float(valid_c.size)
                else:
                    out[f"B__SAG__native__{sname}__bml__max_cluster_vol_mL"] = 0.0
                    out[f"B__SAG__native__{sname}__bml__n_clusters"] = 0.0

            elif seq_key == "COR":
                if n_tot == 0:
                    for suf in ["frac_zm2", "vol_zm2_mL", "frac_zm3", "vol_zm3_mL", "p05_z"]:
                        out[f"B__COR__native__{sname}__hypo__{suf}"] = float("nan")
                    continue
                lt2 = vals < -2.0
                lt3 = vals < -3.0
                out[f"B__COR__native__{sname}__hypo__frac_zm2"] = float(np.sum(lt2) / n_tot)
                out[f"B__COR__native__{sname}__hypo__vol_zm2_mL"] = float(np.sum(lt2) * vox_ml)
                out[f"B__COR__native__{sname}__hypo__frac_zm3"] = float(np.sum(lt3) / n_tot)
                out[f"B__COR__native__{sname}__hypo__vol_zm3_mL"] = float(np.sum(lt3) * vox_ml)
                out[f"B__COR__native__{sname}__hypo__p05_z"] = float(np.percentile(vals, 5))

            elif seq_key == "DESS":
                if n_tot == 0:
                    out[f"B__DESS__native__{sname}__probe__cyst_frac_z3"] = float("nan")
                    out[f"B__DESS__native__{sname}__probe__scler_frac_zm2"] = float("nan")
                    continue
                out[f"B__DESS__native__{sname}__probe__cyst_frac_z3"] = float(np.sum(vals > 3.0) / n_tot)
                out[f"B__DESS__native__{sname}__probe__scler_frac_zm2"] = float(np.sum(vals < -2.0) / n_tot)

        return out


    def crop_slice_zclip(mask: np.ndarray, margin_vox: np.ndarray, z_bounds=None):
        coords = np.argwhere(mask)
        mins = np.maximum(coords.min(axis=0) - margin_vox, 0)
        maxs = np.minimum(coords.max(axis=0) + margin_vox + 1, mask.shape)
        if z_bounds is not None:
            mins[2] = max(int(mins[2]), int(z_bounds[0]))
            maxs[2] = min(int(maxs[2]), int(z_bounds[1]))
        return tuple(slice(int(a), int(b)) for a, b in zip(mins, maxs))


    def compute_outward_normals(mask: np.ndarray, sp):
        sm = ndi.gaussian_filter(mask.astype(np.float32), sigma=(1.2 / sp[0], 1.2 / sp[1], 1.2 / sp[2]))
        gx, gy, gz = np.gradient(sm, sp[0], sp[1], sp[2])
        gnorm = np.sqrt(gx**2 + gy**2 + gz**2) + 1e-8
        return -gx / gnorm, -gy / gnorm, -gz / gnorm


    def smooth_plate_area_mm2(bone_mask: np.ndarray, plate_mask: np.ndarray, sp, nx, ny, nz) -> float:
        if not np.any(plate_mask):
            return 0.0
        m = bone_mask
        fx = np.zeros(m.shape, dtype=np.float32)
        fy = np.zeros(m.shape, dtype=np.float32)
        fz = np.zeros(m.shape, dtype=np.float32)
        fx[1:, :, :] += m[1:, :, :] & (~m[:-1, :, :])
        fx[:-1, :, :] += m[:-1, :, :] & (~m[1:, :, :])
        fy[:, 1:, :] += m[:, 1:, :] & (~m[:, :-1, :])
        fy[:, :-1, :] += m[:, :-1, :] & (~m[:, 1:, :])
        fz[:, :, 1:] += m[:, :, 1:] & (~m[:, :, :-1])
        fz[:, :, :-1] += m[:, :, :-1] & (~m[:, :, 1:])
        Ax, Ay, Az = sp[1] * sp[2], sp[0] * sp[2], sp[0] * sp[1]
        p = plate_mask
        return float(np.sum(fx[p] * Ax * np.abs(nx[p]) + fy[p] * Ay * np.abs(ny[p]) + fz[p] * Az * np.abs(nz[p])))


    def extract_block_c_v2(seg_path: str) -> dict:
        seg_img = sitk.ReadImage(str(seg_path), sitk.sitkUInt8)
        seg_xyz = sitk.GetArrayFromImage(seg_img).transpose(2, 1, 0)
        sp = seg_img.GetSpacing()
        vox_mm3 = float(sp[0] * sp[1] * sp[2])
        vox_ml = vox_mm3 / 1000.0
        out = {}

        mc5 = np.argwhere(seg_xyz == 5)
        mc6 = np.argwhere(seg_xyz == 6)
        x_med_c = mc5[:, 0].mean() if len(mc5) >= 50 else np.argwhere(np.isin(seg_xyz, [5, 8]))[:, 0].mean()
        x_lat_c = mc6[:, 0].mean() if len(mc6) >= 50 else np.argwhere(np.isin(seg_xyz, [6, 9]))[:, 0].mean()
        x_mid = 0.5 * (x_med_c + x_lat_c)
        med_sign = 1.0 if (x_med_c > x_lat_c) else -1.0

        med_inner_mm = float(np.clip(np.percentile((mc5[:, 0] - x_mid) * sp[0] * med_sign, 2), 3.0, 11.0)) if len(mc5) >= 100 else 5.5
        lat_inner_mm = float(np.clip(np.percentile((mc6[:, 0] - x_mid) * sp[0] * med_sign, 98), -11.0, -3.0)) if len(mc6) >= 100 else -5.5
        tf_coords = np.argwhere(np.isin(seg_xyz, [5, 6, 8, 9]))
        y_ant_tf = float(np.percentile(tf_coords[:, 1], 95))

        pat_x = np.argwhere(seg_xyz == 3)[:, 0]
        x_pat_min, x_pat_max = float(np.percentile(pat_x, 5)), float(np.percentile(pat_x, 95))
        fc_z = np.argwhere(seg_xyz == 4)[:, 2]
        z_troch_ceil = float(np.percentile(fc_z, 99.0)) if len(fc_z) > 0 else seg_xyz.shape[2]
        pad_vox = np.ceil(12.0 / np.array(sp)).astype(int)
        rim_ksize = tuple(2 * max(1, int(round(1.5 / s))) + 1 for s in sp)

        z_art_all = np.argwhere(np.isin(seg_xyz, [4, 5, 6, 7, 8, 9]))[:, 2]
        z_pad18 = int(np.ceil(18.0 / sp[2]))
        z_fem_bounds = (max(0, int(z_art_all.min()) - z_pad18), min(seg_xyz.shape[2], int(z_art_all.max()) + z_pad18 + 1))
        z_tib_bounds = (max(0, int(tf_coords[:, 2].min()) - z_pad18), min(seg_xyz.shape[2], int(tf_coords[:, 2].max()) + z_pad18 + 1))

        def pack_cart_metrics(cname, bone_m, plate_m, cart_anch_m, cart_m, art_surf_m, near_outer_margin_m, d_to_bone, nx, ny, nz):
            vol_mm3 = float(np.sum(cart_m) * vox_mm3)
            tAB_mm2 = smooth_plate_area_mm2(bone_m, plate_m, sp, nx, ny, nz)
            cAB_mm2 = smooth_plate_area_mm2(bone_m, plate_m & cart_anch_m, sp, nx, ny, nz)
            dAB_pct = float(100.0 * max(0.0, tAB_mm2 - cAB_mm2) / tAB_mm2) if tAB_mm2 > 1e-6 else 0.0
            ThCtAB = float(vol_mm3 / tAB_mm2) if tAB_mm2 > 1e-6 else 0.0
            ThCcAB = float(vol_mm3 / cAB_mm2) if cAB_mm2 > 1e-6 else 0.0

            int_surf = art_surf_m & (~near_outer_margin_m)
            thk_pts = d_to_bone[int_surf] if int(np.sum(int_surf)) >= 20 else d_to_bone[art_surf_m]
            if thk_pts.size >= 10:
                k10 = max(1, int(np.ceil(0.10 * thk_pts.size)))
                ThC_P10 = float(np.partition(thk_pts, k10 - 1)[:k10].mean())
            else:
                ThC_P10 = 0.0

            out[f"C__DESS__morph__{cname}__cart__vol_mL"] = vol_mm3 / 1000.0
            out[f"C__DESS__morph__{cname}__cart__tAB_cm2"] = tAB_mm2 / 100.0
            out[f"C__DESS__morph__{cname}__cart__dAB_pct"] = dAB_pct
            out[f"C__DESS__morph__{cname}__cart__ThCtAB_mm"] = ThCtAB
            out[f"C__DESS__morph__{cname}__cart__ThCcAB_mean_mm"] = ThCcAB
            out[f"C__DESS__morph__{cname}__cart__ThC_P10_mm"] = ThC_P10

    
        sl_f = crop_slice_zclip((seg_xyz == 4) | np.isin(seg_xyz, [5, 6, 7]), pad_vox, z_bounds=z_fem_bounds)
        sf = seg_xyz[sl_f]
        Xf = np.arange(sl_f[0].start, sl_f[0].stop)[:, None, None]
        Yf = np.arange(sl_f[1].start, sl_f[1].stop)[None, :, None]
        Zf = np.arange(sl_f[2].start, sl_f[2].stop)[None, None, :]
        is_med_f = ((Xf - x_mid) * med_sign) > 0

        fem = sf == 1
        fem_surf = fem & (~ndi.binary_erosion(fem, structure=STRUCT6))
        fnx, fny, fnz = compute_outward_normals(fem, sp)
        d_femcart = ndi.distance_transform_edt(~(sf == 4), sampling=sp)
        d_opp_tib = ndi.distance_transform_edt(~np.isin(sf, [2, 5, 6]), sampling=sp)
        d_opp_pat = ndi.distance_transform_edt(~np.isin(sf, [3, 7]), sampling=sp)

        fem_cart_anch = fem_surf & (d_femcart <= 1.6)
        fem_denud_tf = fem_surf & (d_opp_tib <= 5.0) & (fnz < -0.40)
        in_pat_x = (Xf >= x_pat_min) & (Xf <= x_pat_max)
        fem_denud_pf = fem_surf & in_pat_x & (d_opp_pat <= 10.0) & (fny > 0.65) & (Yf > y_ant_tf) & (Zf <= z_troch_ceil)
        fem_plate = fem_cart_anch | fem_denud_tf | fem_denud_pf
        fem_near_margin = ndi.maximum_filter((fem_surf & (~fem_plate)).astype(np.uint8), size=rim_ksize) > 0

        is_troch = fem_plate & ((Yf > y_ant_tf) | ((fny > 0.60) & (d_opp_pat <= 14.0)))
        fem_plate_comp = np.zeros(sf.shape, dtype=np.uint8)
        fem_plate_comp[fem_plate & (~is_troch) & is_med_f] = 1
        fem_plate_comp[fem_plate & (~is_troch) & (~is_med_f)] = 2
        fem_plate_comp[is_troch] = 3

        _, idx_f = ndi.distance_transform_edt(~(fem_plate_comp > 0), sampling=sp, return_indices=True)
        comp_f = fem_plate_comp[idx_f[0], idx_f[1], idx_f[2]]
        fc_all = sf == 4
        d_to_fem = ndi.distance_transform_edt(~fem, sampling=sp)
        fc_art_surf = fc_all & (~ndi.binary_erosion(fem | fc_all, structure=STRUCT6))
        for cid, cname in [(1, "MedFem"), (2, "LatFem"), (3, "Trochlea")]:
            cm = fc_all & (comp_f == cid)
            pack_cart_metrics(cname, fem, fem_plate_comp == cid, fem_cart_anch, cm,
                              fc_art_surf & (comp_f == cid), fem_near_margin, d_to_fem, fnx, fny, fnz)

    
        sl_t = crop_slice_zclip(np.isin(seg_xyz, [5, 6, 8, 9]), pad_vox, z_bounds=z_tib_bounds)
        st = seg_xyz[sl_t]
        Xt = np.arange(sl_t[0].start, sl_t[0].stop)[:, None, None]
        x_ml_t = (Xt - x_mid) * sp[0] * med_sign
        is_med_t = x_ml_t > 0
        in_tib_spine = (x_ml_t < med_inner_mm) & (x_ml_t > lat_inner_mm)

        tib = st == 2
        tib_surf = tib & (~ndi.binary_erosion(tib, structure=STRUCT6))
        tnx, tny, tnz = compute_outward_normals(tib, sp)
        d_tibcart = ndi.distance_transform_edt(~np.isin(st, [5, 6]), sampling=sp)
        d_opp_fem = ndi.distance_transform_edt(~np.isin(st, [1, 4]), sampling=sp)

        tib_cart_anch = tib_surf & (d_tibcart <= 1.6) & (tnz > 0.25)
        tib_denud_tf = tib_surf & (~in_tib_spine) & (d_opp_fem <= 5.0) & (tnz > 0.50)
        tib_plate = tib_cart_anch | tib_denud_tf
        tib_near_margin = ndi.maximum_filter((tib_surf & (~tib_plate)).astype(np.uint8), size=rim_ksize) > 0
        tib_plate_comp = np.zeros(st.shape, dtype=np.uint8)
        tib_plate_comp[tib_plate & is_med_t] = 1
        tib_plate_comp[tib_plate & (~is_med_t)] = 2

        d_to_tib = ndi.distance_transform_edt(~tib, sampling=sp)
        for cid, clbl, cname in [(1, 5, "MedTib"), (2, 6, "LatTib")]:
            cm = st == clbl
            art_m = cm & (~ndi.binary_erosion(tib | cm, structure=STRUCT6))
            pack_cart_metrics(cname, tib, tib_plate_comp == cid, tib_cart_anch, cm,
                              art_m, tib_near_margin, d_to_tib, tnx, tny, tnz)

        dz_5mm = int(round(5.0 / sp[2]))
        dz_2mm = int(round(2.0 / sp[2]))
        x_ml_1d = (np.arange(sl_t[0].start, sl_t[0].stop) - x_mid) * sp[0] * med_sign
        for cid, mlbl, side_sign, mname in [(1, 8, 1.0, "MedMen"), (2, 9, -1.0, "LatMen")]:
            men_m = st == mlbl
            tplate_m = tib_plate_comp == cid
            men_vol_ml = float(np.sum(men_m) * vox_ml)

            tib_xy = np.any(tplate_m, axis=2)
            men_xy = np.any(men_m, axis=2)
            cov_pct = float(100.0 * np.sum(tib_xy & men_xy) / max(1, np.sum(tib_xy)))

            ext_mm = 0.0
            if np.sum(men_m) >= 30 and np.any(tplate_m):
                side_x_mask = (x_ml_1d * side_sign) > 0
                men_y_coords = np.argwhere(men_m)[:, 1]
                y_lo, y_hi = int(np.percentile(men_y_coords, 25)), int(np.percentile(men_y_coords, 75))
                ext_slices = []
                for y in range(y_lo, y_hi + 1):
                    tp_sl = tplate_m[:, y, :]
                    if not np.any(tp_sl):
                        continue
                    m_xs = np.where(men_m[:, y, :])[0]
                    if m_xs.size < 3:
                        continue
                    tp_zs = np.where(tp_sl)[1]
                    z0 = max(0, int(tp_zs.min()) - dz_5mm)
                    z1 = min(st.shape[2], int(tp_zs.max()) + dz_2mm + 1)
                    tib_sl = tib[:, y, z0:z1] & side_x_mask[:, None]
                    t_xs = np.where(tib_sl)[0]
                    if t_xs.size >= 3:
                        u_m = x_ml_1d[m_xs] * side_sign
                        u_t = x_ml_1d[t_xs] * side_sign
                        ext_slices.append(float(np.max(u_m) - np.max(u_t)))
                if ext_slices:
                    arr_e = np.sort(np.array(ext_slices, dtype=float))
                    k_top = max(1, int(np.ceil(0.25 * arr_e.size)))
                    ext_mm = float(arr_e[-k_top:].mean())

            out[f"C__DESS__morph__{mname}__men__vol_mL"] = men_vol_ml
            out[f"C__DESS__morph__{mname}__men__extrusion_mm"] = ext_mm
            out[f"C__DESS__morph__{mname}__men__tib_coverage_pct"] = cov_pct

    
        pad_pat = np.ceil(20.0 / np.array(sp)).astype(int)
        sl_p = crop_slice_zclip((seg_xyz == 3) | (seg_xyz == 7), pad_pat)
        sp_seg = seg_xyz[sl_p]
        pat = sp_seg == 3
        pat_surf = pat & (~ndi.binary_erosion(pat, structure=STRUCT6))
        pnx, pny, pnz = compute_outward_normals(pat, sp)

        pat_z_coords = np.argwhere(pat)[:, 2]
        z_apex_cut = pat_z_coords.min() + 0.15 * (pat_z_coords.max() - pat_z_coords.min())
        Zp = np.arange(sp_seg.shape[2])[None, None, :]
        d_patcart = ndi.distance_transform_edt(~(sp_seg == 7), sampling=sp)
        d_opp_pf = ndi.distance_transform_edt(~np.isin(sp_seg, [1, 4]), sampling=sp)

        pat_cart_anch = pat_surf & (d_patcart <= 1.6) & (pny < -0.15)
        pat_denud_pf = pat_surf & (d_opp_pf <= 15.0) & (pny < -0.50) & (pnz > -0.35) & (pnz < 0.45) & (Zp >= z_apex_cut)
        pat_plate = pat_cart_anch | pat_denud_pf
        pat_near_margin = ndi.maximum_filter((pat_surf & (~pat_plate)).astype(np.uint8), size=rim_ksize) > 0

        pc_m = sp_seg == 7
        d_to_pat = ndi.distance_transform_edt(~pat, sampling=sp)
        pc_art = pc_m & (~ndi.binary_erosion(pat | pc_m, structure=STRUCT6))
        pack_cart_metrics("Patella", pat, pat_plate, pat_cart_anch, pc_m,
                          pc_art, pat_near_margin, d_to_pat, pnx, pny, pnz)

        return out


    def process_one_knee(task: dict) -> dict:
        tk0 = time.perf_counter()
        tag = task["TAG"]
        meta = {
            "TAG": tag, "ID": task["ID"], "SIDE": task["SIDE"],
            "SERIAL_NUM": task["SERIAL_NUM"],
            "KL": float(task["KL"]) if pd.notna(task["KL"]) else None,
            "WOMKP": float(task["WOMKP"]) if pd.notna(task["WOMKP"]) else None,
        }
        try:
            feats = {}
            t_ab0 = time.perf_counter()
            seq_inputs = [
                ("DESS", task["DESS_NII_PATH"], task["SHELL_DESS_PATH"]),
                ("SAG",  task["SAG_NII_PATH"],  task["SHELL_SAG_PATH"]),
                ("COR",  task["COR_NII_PATH"],  task["SHELL_COR_PATH"]),
            ]
            for seq_key, ipath, mpath in seq_inputs:
                rz, rm, z_nat, m_nat, vox_ml_nat, med, mad = prep_seq_image_and_mask(ipath, mpath, seq_key)
                feats.update(extract_block_b_v2(z_nat, m_nat, vox_ml_nat, seq_key, med, mad))
                for ext in _WORKER_EXTS[seq_key]:
                    for k, sname in SHELL_NAMES.items():
                        res = ext.execute(rz, rm, label=k)
                        for fk, fv in res.items():
                            if fk.startswith("diagnostics_"):
                                continue
                            img_t, fcls, fname = fk.split("_", 2)
                            feats[f"A__{seq_key}__{img_t}__{sname}__{fcls}__{fname}"] = float(fv)
            t_ab = time.perf_counter() - t_ab0

            t_c0 = time.perf_counter()
            feats.update(extract_block_c_v2(task["SEG_RAS_NII_PATH"]))
            t_c = time.perf_counter() - t_c0

            non_fin = sum(1 for v in feats.values() if not np.isfinite(v))
            if len(feats) != EXPECTED_TOTAL_FEATS:
                raise ValueError(f"Expected {EXPECTED_TOTAL_FEATS} feats, got {len(feats)}")

            return {
                **meta,
                "STATUS": "OK",
                "N_FEATS": len(feats),
                "NON_FINITE_CNT": int(non_fin),
                "TIME_AB_S": round(t_ab, 2),
                "TIME_C_S": round(t_c, 2),
                "TOTAL_S": round(time.perf_counter() - tk0, 2),
                "ERROR": "",
                "FEATS": feats,
            }
        except Exception as exc:
            return {
                **meta,
                "STATUS": "FAIL",
                "N_FEATS": 0,
                "NON_FINITE_CNT": -1,
                "TIME_AB_S": 0.0,
                "TIME_C_S": 0.0,
                "TOTAL_S": round(time.perf_counter() - tk0, 2),
                "ERROR": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                "FEATS": None,
            }


    def build_feature_dict(schema_cols: list) -> pd.DataFrame:
        bw_lookup = {
            ("DESS", "original"): 0.20,
            ("DESS", "log-sigma-1-0-mm-3D"): 0.10,
            ("DESS", "log-sigma-2-0-mm-3D"): 0.08,
            ("SAG", "original"): 0.20,
            ("COR", "original"): 0.12,
        }
        dim_lookup = {"DESS": "3D_iso_0.7mm", "SAG": "2D_inplane_0.5mm_f2d2", "COR": "2D_inplane_0.5mm_f2d1"}
        rows = []
        for col in schema_cols:
            parts = col.split("__")
            blk = parts[0]
            if blk == "B" and parts[1] == "QC":
                seq, img_t, region, fcls, stat = parts[2], "qc", parts[3], parts[4], parts[5]
                comp, depth, bw, dmode = "Knee", "All", np.nan, "native"
            else:
                seq, img_t, region, fcls, stat = parts[1], parts[2], parts[3], parts[4], parts[5]
                if region.endswith("_0_5"):
                    comp, depth = region[:-4], "0_5mm"
                elif region.endswith("_5_10"):
                    comp, depth = region[:-5], "5_10mm"
                elif blk == "C":
                    comp = region
                    depth = "Meniscus" if fcls == "men" else "Cartilage"
                else:
                    comp, depth = region, "All"
                bw = bw_lookup.get((seq, img_t), np.nan) if blk == "A" else np.nan
                dmode = dim_lookup.get(seq, "native") if blk == "A" else "native"
            rows.append({
                "FEATURE_NAME": col, "BLOCK": blk, "SEQ": seq, "IMAGE_TYPE": img_t,
                "COMPARTMENT": comp, "DEPTH": depth, "ANAT_REGION": region,
                "FEATURE_CLASS": fcls, "STAT_NAME": stat,
                "BIN_WIDTH": bw, "DIMENSION_MODE": dmode,
            })
        return pd.DataFrame(rows)


    def load_checkpoint():
        schema_cols = json.loads(SCHEMA_JSON.read_text(encoding="utf-8")) if SCHEMA_JSON.exists() else None
        done_ok = {}
        if CKPT_JSONL.exists():
            with CKPT_JSONL.open("r", encoding="utf-8") as f:
                for ln, line in enumerate(f, 1):
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                        if rec.get("STATUS") == "OK":
                            done_ok[rec["TAG"]] = rec
                    except json.JSONDecodeError:
                        log_msg(f"Warning: ignoring incomplete JSON at checkpoint line {ln} (left over from the previous interruption)")
        return schema_cols, done_ok


    def atomic_write_df(df: pd.DataFrame, dst: Path, fmt: str):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
        if fmt == "parquet":
            df.to_parquet(tmp, index=False, engine="pyarrow", compression="snappy")
        elif fmt == "csv":
            df.to_csv(tmp, index=False, encoding="utf-8-sig")
        else:
            raise ValueError(fmt)
        os.replace(tmp, dst)


    def export_all_outputs(strict_meta: pd.DataFrame, schema_cols: list):
        log_msg("Aggregating checkpoints and exporting Parquet / CSV / feature dictionary...")
        t0 = time.perf_counter()
        order_tags = list(strict_meta["TAG"])
        rec_by_tag = {}
        qc_by_tag = {}

        with CKPT_JSONL.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                tag = rec["TAG"]
                qc_by_tag[tag] = {
                    "TAG": tag, "ID": rec["ID"], "SIDE": rec["SIDE"], "SERIAL_NUM": rec["SERIAL_NUM"],
                    "KL": rec["KL"], "WOMKP": rec["WOMKP"], "STATUS": rec["STATUS"],
                    "N_FEATS": rec["N_FEATS"], "NON_FINITE_CNT": rec["NON_FINITE_CNT"],
                    "TIME_AB_S": rec["TIME_AB_S"], "TIME_C_S": rec["TIME_C_S"],
                    "TOTAL_S": rec["TOTAL_S"], "ERROR": rec.get("ERROR", ""),
                }
                if rec.get("STATUS") == "OK":
                    rec_by_tag[tag] = rec

        ok_tags = [t for t in order_tags if t in rec_by_tag]
        meta_rows = []
        val_mat = np.empty((len(ok_tags), len(schema_cols)), dtype=np.float64)
        for i, t in enumerate(ok_tags):
            r = rec_by_tag[t]
            meta_rows.append({
                "TAG": r["TAG"], "ID": r["ID"], "SIDE": r["SIDE"],
                "SERIAL_NUM": r["SERIAL_NUM"], "KL": r["KL"], "WOMKP": r["WOMKP"],
            })
            vals = r["VALUES"]
            assert len(vals) == len(schema_cols), f"{t} schema length mismatch"
            val_mat[i, :] = [np.nan if v is None else v for v in vals]

        meta_df = pd.DataFrame(meta_rows)
        feat_df = pd.DataFrame(val_mat, columns=schema_cols)
        full_df = pd.concat([meta_df, feat_df], axis=1)
        qc_df = pd.DataFrame([qc_by_tag[t] for t in order_tags if t in qc_by_tag])
        dict_df = build_feature_dict(schema_cols)

    
        atomic_write_df(qc_df, QC_CSV_L, "csv")
        for base in [OUT_DIR, CLEAN_DIR]:
            atomic_write_df(full_df, base / PARQUET_NAME, "parquet")
            atomic_write_df(full_df, base / CSV_NAME, "csv")
            atomic_write_df(dict_df, base / DICT_NAME, "csv")

        pq_mb = (OUT_DIR / PARQUET_NAME).stat().st_size / (1024 ** 2)
        csv_mb = (OUT_DIR / CSV_NAME).stat().st_size / (1024 ** 2)
        tot_nan = int(np.isnan(val_mat).sum()) + int(np.isinf(val_mat).sum())
        log_msg(
            f"Export complete ({time.perf_counter() - t0:.1f}s) | Dimensions={full_df.shape[0]}×{full_df.shape[1]} "
            f"| Total nonfinite values={tot_nan} | Parquet={pq_mb:.1f}MB | CSV={csv_mb:.1f}MB | Synchronized to Windows as well"
        )


    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("--workers", type=int, default=8)
        parser.add_argument("--log-every", type=int, default=8)
        args = parser.parse_args()

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        df19 = pd.read_csv(CSV_19, dtype={"ID": str, "SERIAL_NUM": str})
        df18 = pd.read_csv(CSV_18, dtype={"ID": str, "SERIAL_NUM": str})
        df16 = pd.read_csv(CSV_16, dtype={"ID": str, "SERIAL_NUM": str})

        ok16 = df16[df16["PREPROC_STATUS"] == "OK"].copy()
        ok16["TAG"] = "sub-" + ok16["ID"] + "_ses-V00_" + ok16["SIDE"]
        ok16 = ok16.drop_duplicates(["TAG", "SEQ_STD"])

        strict_meta = df19[df19["PHASE5B_USE_STRICT"] == 1].merge(
            df18[["TAG", "SEG_RAS_NII_PATH"]], on="TAG", how="left"
        )
        for seq, col in [("DESS_3D", "DESS_NII_PATH"), ("SAG_IW_FS", "SAG_NII_PATH"), ("COR_IW", "COR_NII_PATH")]:
            sub = ok16[ok16["SEQ_STD"] == seq][["TAG", "PREPROC_NII_PATH"]].rename(columns={"PREPROC_NII_PATH": col})
            strict_meta = strict_meta.merge(sub, on="TAG", how="left")

        req_cols = ["DESS_NII_PATH", "SAG_NII_PATH", "COR_NII_PATH", "SHELL_DESS_PATH", "SHELL_SAG_PATH", "SHELL_COR_PATH", "SEG_RAS_NII_PATH"]
        assert strict_meta[req_cols].notna().all().all(), "Missing input paths; check the master table linkage!"
        total_n = len(strict_meta)

        schema_cols, done_ok = load_checkpoint()
        todo_df = strict_meta[~strict_meta["TAG"].isin(done_ok.keys())].copy()
        done_init = len(done_ok)

        log_msg(
            f"Starting Phase 6 (5,808 dimensions) | Total targets={total_n} | Already completed and skipped={done_init} | Pending={len(todo_df)} "
            f"| workers={args.workers} | Python={sys.executable}"
        )

        if len(todo_df) > 0:
            tasks = todo_df[["TAG", "ID", "SIDE", "SERIAL_NUM", "KL", "WOMKP"] + req_cols].to_dict(orient="records")
            t_start = time.perf_counter()
            run_ok, run_fail, run_nonfin = 0, 0, 0

            with CKPT_JSONL.open("a", encoding="utf-8") as ckpt_f, Pool(processes=args.workers, initializer=_init_worker) as pool:
                for idx, res in enumerate(pool.imap_unordered(process_one_knee, tasks, chunksize=1), 1):
                    feats = res.pop("FEATS")
                    if res["STATUS"] == "OK":
                        if schema_cols is None:
                            schema_cols = sorted(feats.keys())
                            tmp_s = SCHEMA_JSON.with_suffix(".tmp")
                            tmp_s.write_text(json.dumps(schema_cols, indent=2), encoding="utf-8")
                            os.replace(tmp_s, SCHEMA_JSON)
                        vals = [None if not np.isfinite(feats[c]) else feats[c] for c in schema_cols]
                        res["VALUES"] = vals
                        run_ok += 1
                        run_nonfin += int(res["NON_FINITE_CNT"])
                    else:
                        res["VALUES"] = None
                        run_fail += 1
                        log_msg(f"FAIL [{res['TAG']}]: {res['ERROR'].splitlines()[0]}")

                    ckpt_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    ckpt_f.flush()
                    os.fsync(ckpt_f.fileno())

                    if idx == 1 or idx % args.log_every == 0 or idx == len(tasks):
                        elap = time.perf_counter() - t_start
                        speed = idx / max(elap, 1e-6)
                        eta_min = (len(tasks) - idx) / max(speed, 1e-6) / 60.0
                        tot_ok = done_init + run_ok
                        pct = 100.0 * tot_ok / total_n
                        log_msg(
                            f"[{tot_ok:4d}/{total_n} | {pct:5.1f}%] OK in this run={run_ok}, FAIL={run_fail}, NonFin={run_nonfin} "
                            f"| Last={res['TAG']} ({res['TOTAL_S']:.1f}s) | Speed={speed:.2f} knee/s | Elapsed={elap/60:.1f}m | ETA={eta_min:.1f}m"
                        )

            log_msg(f"Extraction complete | OK in this run={run_ok}, FAIL={run_fail}, NonFin={run_nonfin} | Elapsed={(time.perf_counter()-t_start)/60:.1f} min")

        assert schema_cols is not None, "Feature schema was not generated; cannot export!"
        export_all_outputs(strict_meta, schema_cols)


    if __name__ == "__main__":
        main()

# harmonize: source P06-B045
if _stage == 'harmonize':
    import os
    import time
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from IPython.display import display

    t0 = time.perf_counter()
    OUT_DIR = Path(f"{OAI_WORK}/oai_mri_radiomics_phase6")
    CLEAN_DIR = Path(f"{OAI_ROOT}/cleaned_master_tables")

    df20 = pd.read_parquet(OUT_DIR / "20_oai_v00_tier1_2_radiomics_5808_raw.parquet")
    fdict = pd.read_csv(OUT_DIR / "20_oai_v00_tier1_2_radiomics_5808_feature_dict.csv")

    meta_cols = ["TAG", "ID", "SIDE", "SERIAL_NUM", "KL", "WOMKP"]
    feat_cols = list(fdict["FEATURE_NAME"])
    cols_A = fdict.loc[fdict["BLOCK"] == "A", "FEATURE_NAME"].tolist()
    cols_BC = fdict.loc[fdict["BLOCK"] != "A", "FEATURE_NAME"].tolist()


    class ComBatHarmonizer:
        """Parametric empirical Bayes ComBat (Johnson et al., 2007), supporting within-fold fit(train) -> transform(test) processing."""
        def fit(self, X: np.ndarray, batch_labels: np.ndarray):
            X = np.asarray(X, dtype=np.float64)
            N, P = X.shape
            uniq_b, b_idx = np.unique(batch_labels, return_inverse=True)
            B = len(uniq_b)
            D_b = np.eye(B, dtype=np.float64)[b_idx]
            B_hat, _, _, _ = np.linalg.lstsq(D_b, X, rcond=None)
            n_b = D_b.sum(axis=0)
            grand_mean = (n_b[:, None] * B_hat).sum(axis=0) / N
            var_pooled = np.maximum(np.mean((X - D_b @ B_hat) ** 2, axis=0), 1e-12)
            sd_pooled = np.sqrt(var_pooled)
            Z = (X - grand_mean) / sd_pooled

            gamma_hat = np.zeros((B, P))
            delta_hat = np.zeros((B, P))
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
                zb = Z[b_idx == b]
                nb = zb.shape[0]
                g_old, d_old = gamma_hat[b].copy(), delta_hat[b].copy()
                for _ in range(100):
                    g_new = (nb * t2[b] * gamma_hat[b] + d_old * gamma_bar[b]) / (nb * t2[b] + d_old)
                    sum2 = np.sum((zb - g_new[None, :]) ** 2, axis=0)
                    d_new = (0.5 * sum2 + b_prior[b]) / (0.5 * nb + a_prior[b] - 1.0)
                    if max(np.max(np.abs(g_new - g_old) / (np.abs(g_old) + 1e-8)),
                           np.max(np.abs(d_new - d_old) / (np.abs(d_old) + 1e-8))) < 1e-4:
                        g_old, d_old = g_new, d_new
                        break
                    g_old, d_old = g_new, d_new
                gamma_star[b], delta_star[b] = g_old, np.maximum(d_old, 1e-8)

            self.batches_ = {str(u): i for i, u in enumerate(uniq_b)}
            self.grand_mean_ = grand_mean
            self.sd_pooled_ = sd_pooled
            self.gamma_star_ = gamma_star
            self.delta_star_ = delta_star
            return self

        def transform(self, X: np.ndarray, batch_labels: np.ndarray) -> np.ndarray:
            X = np.asarray(X, dtype=np.float64)
            Z = (X - self.grand_mean_) / self.sd_pooled_
            X_adj = np.empty_like(X)
            bl_str = np.asarray(batch_labels, dtype=str)
            for b_name, bi in self.batches_.items():
                m = bl_str == b_name
                if np.any(m):
                    X_adj[m] = ((Z[m] - self.gamma_star_[bi]) / np.sqrt(self.delta_star_[bi])) * self.sd_pooled_ + self.grand_mean_
            return X_adj

    def compute_eta2(X: np.ndarray, g: np.ndarray) -> np.ndarray:
        gm = X.mean(axis=0)
        sst = np.sum((X - gm) ** 2, axis=0)
        ssb = sum(np.sum(g == u) * (X[g == u].mean(axis=0) - gm) ** 2 for u in np.unique(g))
        return np.divide(ssb, sst, out=np.zeros_like(ssb), where=sst > 1e-12)

    def atomic_save(df: pd.DataFrame, dst: Path, fmt: str):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
        if fmt == "parquet":
            df.to_parquet(tmp, index=False, engine="pyarrow", compression="snappy")
        else:
            df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, dst)


    batch_8 = (df20["SERIAL_NUM"].astype(str) + "_" + df20["SIDE"].astype(str)).to_numpy()
    X_A_raw = df20[cols_A].to_numpy(dtype=np.float64)
    cb = ComBatHarmonizer().fit(X_A_raw, batch_8)
    X_A_cb = cb.transform(X_A_raw, batch_8)
    assert np.isfinite(X_A_cb).all(), "ComBat results contain nonfinite values!"

    df21 = pd.concat(
        [df20[meta_cols].reset_index(drop=True),
         pd.DataFrame(X_A_cb, columns=cols_A),
         df20[cols_BC].reset_index(drop=True)],
        axis=1,
    )[meta_cols + feat_cols]


    shallow_cols = [c for c in feat_cols if "_0_5__" in c]
    deep_cols = [c.replace("_0_5__", "_5_10__") for c in shallow_cols]
    assert all(dc in df21.columns for dc in deep_cols), "Shallow and deep shell column names are not fully paired!"
    grad_cols = [c.replace("_0_5__", "_grad05m510__") for c in shallow_cols]
    X_grad = df21[shallow_cols].to_numpy(dtype=np.float64) - df21[deep_cols].to_numpy(dtype=np.float64)
    assert np.isfinite(X_grad).all()
    df22 = pd.concat([df21[meta_cols].reset_index(drop=True), pd.DataFrame(X_grad, columns=grad_cols)], axis=1)


    bilat_ids = sorted(df21.groupby("ID")["SIDE"].nunique().pipe(lambda s: s[s == 2].index.tolist()))
    dL = df21[(df21["ID"].isin(bilat_ids)) & (df21["SIDE"] == "L")].sort_values("ID").reset_index(drop=True)
    dR = df21[(df21["ID"].isin(bilat_ids)) & (df21["SIDE"] == "R")].sort_values("ID").reset_index(drop=True)
    assert (dL["ID"].values == dR["ID"].values).all()

    delta_meta = pd.DataFrame({
        "ID": dL["ID"],
        "SERIAL_NUM": dL["SERIAL_NUM"],
        "KL_L": dL["KL"],
        "KL_R": dR["KL"],
        "DELTA_KL_L_MINUS_R": dL["KL"] - dR["KL"],
        "WOMKP_L": dL["WOMKP"],
        "WOMKP_R": dR["WOMKP"],
        "DELTA_WOMKP_L_MINUS_R": dL["WOMKP"] - dR["WOMKP"],
        "DISCORDANT_PAIN_GE2": ((dL["WOMKP"] - dR["WOMKP"]).abs() >= 2).astype(int),
        "DISCORDANT_PAIN_GE3": ((dL["WOMKP"] - dR["WOMKP"]).abs() >= 3).astype(int),
        "DISCORDANT_KL_GE1": ((dL["KL"] - dR["KL"]).abs() >= 1).astype(int),
    })
    X_delta_cb = dL[feat_cols].to_numpy(dtype=np.float64) - dR[feat_cols].to_numpy(dtype=np.float64)
    assert np.isfinite(X_delta_cb).all()
    df23 = pd.concat([delta_meta, pd.DataFrame(X_delta_cb, columns=[f"DELTA__{c}" for c in feat_cols])], axis=1)


    X_raw_all = df20[feat_cols].to_numpy(dtype=np.float64)
    X_cb_all = df21[feat_cols].to_numpy(dtype=np.float64)
    scanners_all = df20["SERIAL_NUM"].to_numpy()
    scanners_pair = dL["SERIAL_NUM"].to_numpy()

    dL_raw = df20[(df20["ID"].isin(bilat_ids)) & (df20["SIDE"] == "L")].sort_values("ID")
    dR_raw = df20[(df20["ID"].isin(bilat_ids)) & (df20["SIDE"] == "R")].sort_values("ID")
    X_delta_raw_all = dL_raw[feat_cols].to_numpy(dtype=np.float64) - dR_raw[feat_cols].to_numpy(dtype=np.float64)

    qc_rep = fdict.copy()
    qc_rep["COMBAT_APPLIED"] = (qc_rep["BLOCK"] == "A").astype(int)
    qc_rep["RAW_MEAN"] = X_raw_all.mean(axis=0)
    qc_rep["RAW_STD"] = X_raw_all.std(axis=0)
    qc_rep["ETA2_4SCAN_PRE"] = compute_eta2(X_raw_all, scanners_all)
    qc_rep["ETA2_8BATCH_PRE"] = compute_eta2(X_raw_all, batch_8)
    qc_rep["ETA2_8BATCH_POST"] = compute_eta2(X_cb_all, batch_8)
    qc_rep["ETA2_DELTA_PRE"] = compute_eta2(X_delta_raw_all, scanners_pair)
    qc_rep["ETA2_DELTA_POST"] = compute_eta2(X_delta_cb, scanners_pair)


    targets = [
        (df21, "21_oai_v00_tier1_2_radiomics_5808_combat8b.parquet", "parquet"),
        (df22, "22_oai_v00_tier1_2_shallow_deep_grad_2880.parquet", "parquet"),
        (df23, "23_oai_v00_tier1_2_bilateral_delta_960pairs.parquet", "parquet"),
        (qc_rep, "20b_phase6_feature_qc_batch_report.csv", "csv"),
    ]
    for base in [OUT_DIR, CLEAN_DIR]:
        for obj, fname, fmt in targets:
            atomic_save(obj, base / fname, fmt)

