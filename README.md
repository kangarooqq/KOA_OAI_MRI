# Depth-Stratified Subchondral Bone MRI in Knee Osteoarthritis

Research code accompanying a clinical MRI study using the Osteoarthritis Initiative (OAI). The study investigates region- and depth-specific marrow MRI measures, within-person knee associations, incremental discrimination, and knee replacement (KR) prognosis accounting for competing mortality.

**Status: RC4 — author-approved MIT license; scientific review pending.** This is a source-derived, selectively consolidated research-code collection, not an independently validated end-to-end software package. The original research was conducted in several notebook and batch-processing environments. The present consolidation has been syntax checked, but has not been executed on the OAI cohort. Public release remains subject to the scientific checks below and confirmation of third-party and institutional rights.

## Source verification

The five standalone production scripts for RAS/N4, full nnU-Net segmentation, shell construction and registration, registration rescue, and feature extraction were cross-checked against modules 02 and 03. Their Python ASTs match after local path normalization (comments excluded). The cleaned implementations are retained. Pilot segmentation, Slicer rendering and compiled caches are excluded. This check does not establish numerical reproducibility.

## English localization of RC4

This copy preserves the original RC4 file names, stage names, analysis logic, numeric parameters, input/output paths, and existing scientific release qualifications. Chinese documentation, diagnostic messages, command-line help, and display labels have been translated. Eight named-aggregation keywords in module 01 have been renamed for English console summaries. The `VISIT_TYPE` column name is unchanged, but its three generated text values are now `Baseline in-person visit`, `In-person examination`, and `Telephone/mail`. Existing intermediate tables or external consumers that expect the original Chinese labels may require regeneration or label mapping; do not overwrite frozen research data.

All seven localized scripts were compiled and checked against Python 3.9 grammar using Python 3.13. Their abstract syntax trees were compared with the supplied RC4 sources: differences were limited to originally Chinese-containing string constants and the eight named-aggregation keywords. All top-level `--help` commands exited successfully. No data-dependent stage or full pipeline was executed, and numerical reproducibility has not been established by localization.

## Data and workflow

Obtain authorized OAI clinical, radiographic, MRI and outcome data from the [NIMH Data Archive](https://nda.nih.gov/oai/). No participant data, image files, segmentation masks, private adjudication lists or individual predictions are distributed. The study used an outcome-enriched, baseline KL-matched cohort of 978 participants (1,938 knees; 960 complete pairs), not a population-representative risk sample.

The workflow is clinical screening → MRI acquisition and quality control → segmentation and depth-resolved feature extraction → final cohort lock → MOAKS validation, matched associations, incremental models and competing-risk analysis. The seven files are organized by scientific task rather than by every historical notebook cell.

| File | Named stages / purpose |
| --- | --- |
| `01_cohort_and_outcomes.py` | `baseline`, `structural`, `longitudinal`, `pain_targets`, `lock`: clinical ETL, magnification-corrected JSW, incident pain and cohort integration |
| `02_mri_preprocessing.py` | `barcodes`, `convert`, `image_qc`, `n4`, `segment`, `shells`, `rescue`, `shell_qc`: DICOM conversion, N4, OpenMSK, rigid registration, 12 shells and QC |
| `03_feature_extraction.py` | `extract`, `harmonize`: 5,802 MRI features plus six QC fields; 2,880 separate gradients; descriptive scanner-by-side ComBat |
| `04_moaks_validation.py` | `validate`: anatomical mapping, clustered resampling, Holm correction and inflammation sensitivity |
| `05_paired_associations.py` | `scan`, `adjust`: archived paired screening and adjusted association analyses; see qualification below |
| `06_incremental_models.py` | `sparse`, `figure5`: fold-based feature selection and hierarchical discrimination, scanner IECV, representative ROC figure |
| `07_competing_risk.py` | `archived_cv`, `strict`, `figure6`: archived CV/bootstrap, strict 16-year fold-imputed Cox/CIF evaluation, risk-set and depth contrasts, representative CIF/calibration figure |

## Environment and usage

Use Linux/WSL and the documented Python 3.9.23 analysis environment. `requirements.txt` records known versions; MRI conversion additionally needs dcm2niix and segmentation needs the separately installed OpenMSK/nnU-Net software and weights under `$OAI_WORK/OpenMSK`. Follow upstream installation and licensing instructions. Different original stages used different environments; the dependency list is not a verified lockfile.

```bash
export OAI_ROOT=/path/to/authorized/oai_project
export OAI_WORK=/path/to/local/working_directory
python 01_cohort_and_outcomes.py --help
python 01_cohort_and_outcomes.py baseline
python 01_cohort_and_outcomes.py structural
python 01_cohort_and_outcomes.py longitudinal
python 01_cohort_and_outcomes.py pain_targets
```

Use a **separate working copy**, not the frozen research directory: original routines write or replace intermediate files and checkpoints. Input paths stored inside local manifests must also point to the local files. Run named stages separately; the batch stages retain their original command-line options. The scripts are not a one-command workflow.

The clinical stages expect original OAI filenames and subdirectories, including `AllClinical_ASCII`, `Outcomes_ASCII`, and radiographic tables. The MRI `barcodes` stage uses the target list (09) and MRI00 metadata. Download selected MRI series through NDA separately and prepare `cleaned_master_tables/nda_download_manifests/13_oai_v00_tier1_2_local_index.csv` with `ID`, `SIDE`, `SEQ_STD`, `BARCD_NORM`, `LOCAL_PATH` and original metadata. The download manifest construction and account operations are intentionally omitted.

Run MRI stages in listed order. Image QC requires a private `private_image_qc_rules.csv` under OAI_ROOT (`ID,SIDE,SEQ_STD,STATUS,REASON`), containing the four original locally adjudicated records (three exclusions and one warning). Shell QC requires the original local visual review sheet under `oai_mri_shells_multiseq/qc_visual_audit/` and `private_shell_qc_rules.csv` (`TAG,VISUAL_GRADE,CLINICAL_NOTE`, ten original reviewed entries). These decisions must be supplied by an authorized researcher, not guessed or replaced with empty lists. The segmentation and shell outputs must match the original numbered CSV contracts (18, 19).

After feature extraction and harmonization, run `01_cohort_and_outcomes.py lock` to produce 24/25. The sparse modeling stage also updates the same-cohort OARSI JSN fields in 25; use this updated table for adjusted analyses. Run the MOAKS and association stages using the corresponding local intermediate files. The MOAKS file is expected at `OAIMOAKS2026/oai_kmrisemiquant01.txt` under OAI_ROOT. Figure stages require the original local aggregate tables and private out-of-fold audit files in the manuscript asset directories; they are not bundled. Figure 5 defaults to no new refitting. Figure 6 likewise uses existing OOF predictions by default.

## Scientific qualifications and remaining checks

**Release gate:** the legacy `ARM3_KR_STRAT_COX_16Y` flag in module 01 is built from full-follow-up confirmed KR records without a 5,844-day filter. Module 05 consumes this flag; its archived scan must not be presented as the strict 160-pair analysis. Module 07 `strict` explicitly reconstructs the strict risk set and reports selected-feature sensitivity, not a replacement full-spectrum atlas. The exact final strict atlas and adjusted participant-stratified Cox source remain unresolved.

The archived CV stage in module 07 also applies the 5,844-day cutoff for knee-level prognosis; its archived Wolbers metric uses CIF15 evaluated at 16 years, whereas `strict` reports horizon-aligned CIF15 at 15 years and CIF16 at 16 years. Preserve these distinct definitions.

RC3 adds these source-based qualifications and comments only; the Python AST of each module is unchanged from RC2. All seven scripts compile and their top-level help commands exit successfully. No data-dependent stage has been run in this review.

- Incident pain uses both WOMAC pain ≥3 and increase ≥3 from baseline, with bilateral baseline scores ≤1 and injury/surgery censoring. Strict KR truncation is 5,844 days; the strict analysis distinguishes 218 KR and 241 knee-level competing death records. Historical full-period paired/binary KR results are exploratory and not interchangeable with strict survival results.
- The primary FDR family contains 5,808 fields including six QC fields; the 2,880 gradients form a separate family. MRI feature hit counts exclude QC fields. The paired screening code in module 05 is the archived side-adjusted difference-logistic implementation; the exact final participant-stratified Cox association implementation and all final adjusted estimates have not yet been independently reconciled with the manuscript. Do not represent this module as a complete reproduction of those estimates.
- Block A descriptive ComBat and predictive fold-based harmonization are distinct. Unseen scanner Block A alignment uses unsupervised target-side centering; IECV is not independent external validation. The sparse modeling archive uses `M5_Orth` for the orthogonal radiomics extension referred to as M4 in the manuscript. Dense models are not included in this lightweight candidate.
- The archived CV/bootstrap stage and strict fold-imputed stage retain distinct original implementations. The archived CIF15-at-16-year Wolbers statistic is not the same as the 15-year-aligned statistic in Figure 6. Do not substitute one for the other. The strict stage also includes the synchronized Block B depth contrasts and risk-set checks.
- The original source comments and diagnostic output have been reduced selectively. In this English-localized RC4 copy, the remaining Chinese source text and diagnostic labels have been translated into English. Final source-to-result verification, dependency checks, and a local run on authorized data are still required. No claims of reproduced AUCs or hazard ratios are made for RC4.

## Citation and license

Cite the accompanying manuscript once its bibliographic details are available. The author has approved the MIT License for original research code (see `LICENSE`). This license does not extend to OAI data, third-party software, model weights, or materials governed by separate terms. Third-party compatibility and any institutional ownership requirements remain to be confirmed before public release.

**Author:** Cheng-Wei Kang

**Affiliations:**

- Department of Orthopaedic Surgery, The Second Qilu Hospital of Shandong University, Shandong University
- Department of Orthopaedic Surgery, Qingdao Hospital, University of Health and Rehabilitation Sciences (Qingdao Municipal Hospital)

Copyright (c) 2026 Cheng-Wei Kang.
