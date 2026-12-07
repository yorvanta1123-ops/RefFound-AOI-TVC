# RefFound-AOI — Code, Verification Logs, Evidence Package, and Checkpoints (*The Visual Computer*)

Official code, board-grouped 5-fold and outer-isolated 5×4 nested-CV splits, evaluation JSON logs, anonymized per-connector verification scores, public VisA PCB evaluation scripts, and trained fold checkpoints for:

> **Mitigating Residual Connector Misalignment in Printed Circuit Board Assembly Inspection via Slot Reference Banks and Local Shift Matching**  
> Wenwen Lu, Xiaoyong He, Peiyun Li, and Yadong Wei*

## Repository Structure

| Directory / File | Contents |
| :--- | :--- |
| `01_lot1_and_registration/` | Lot-I masked sliding-window YOLO11n training/inference (`train_yolo216.py`, `infer_yolo216.py`, `train_full222.py`, `train_verifier215.py`), two-stage ORB–RANSAC + 2D Hann-windowed Sobel FFT sub-pixel registration (`infer_ro_back_v7.py`), and per-fold registration ablation & perturbation stress tests (`exp_part10b_strict_perfold_a5000.py`). |
| `02_branch1_optical_diff/` | Native-resolution optical differencing (`SOD-Net`, `HR-CenterFPN`), median/MAD slot template construction, adaptive $K$-ref (`MinDiff_K`), and lightweight local refiners. |
| `03_branch2_3_foundation_matching/` | Frozen-weight vision foundation feature extraction (`DINOv2-ViT-B/14-Reg4`, `DINOv2-Large-Reg4`, `ConvNeXt-Base`, `WideResNet50-2`), slot-indexed normal reference banks, boundary-masked local-shift matching, `MS-FoundDiff`, `TriFound-Verifier`, and Branch 2 Siamese difference FPNs. |
| `04_fdss_and_branch4_fusion/` | Optional dual-stream dichromatic–Haar DWT/FFT specular suppression branch (`FDSS-Net`, `exp_part11_fdss_wavelet_glare_boost.py`), Branch 4 PatchCore + fixed-$\lambda$ linear-shrinkage Woodbury Mahalanobis scoring, and supervised logit fusion. |
| `05_tvc_a5000_experiments/` | Core verification scripts reported in the manuscript: controlled 2×2 mechanism ablation (`exp_tvc_2x2_exact.py`), same-slot global vs. local search (`exp_tvc_global_vs_local.py`), all-normal board banks / board-level locked thresholding / supervised residual controls (`exp_tvc_reviewer_controls.py`), **outer-isolated 5×4 end-to-end nested CV** (`exp_tvc_true_nested_5x4_e2e.py`), **unified VisA/timing/Fig. 1 audit** (`exp_tvc_visa_and_timing_audit.py`), **same-backbone GPU timing & equal-capacity mixed-slot bank controls** (`exp_tvc_final_controls_a5000.py`), figure regeneration (`generate_tvc_figures_v2.py`), original 5-fold head-to-head comparison (`exp_tvc_h2h_exact.py`), standalone layer-depth / FDSS cue suite (`exp_tvc_a5000_suite.py`), and archived single-seed 5-fold retraining (`exp_tvc_strict_nested_e2e.py`). |
| `06_sota_baselines_and_visa/` | External baselines (`PatchCore`, `AnomalyDINO`, `SimpleNet`, `SuperSimpleNet`, `Dinomaly`, `DFRD`, `INP-Former`, `GLASS`, `FixMatch+EMA`), few-shot $k$-board adaptation, public VisA `pcb1–pcb4` evaluation (`download_visa_pcb.py`, `exp_part6_visa_public_eval.py`, `exp_part12a_visa_pixel_pro_a5000.py`), and FLOPs / latency / Triton `torch.compile` profiling. |
| `08_results_json/` | Complete verified JSON logs, anonymized 1,790-row per-connector outer-isolated score CSV (`tvc_true_nested_5x4_per_connector_scores.csv`), outer-isolated 5×4 OOF arrays (`tvc_true_nested_5x4_oofs.npz`), and 15 per-split cache files (`nested_5x4_cache/`). |
| `WEIGHTS_INVENTORY.txt` | Complete checkpoint inventory with byte sizes and SHA-256 checksums for the 20 independently retrained 5-fold checkpoints (`tvc_nested_e2e_20weights.tar.gz`). |
| `WEIGHTS_INVENTORY_5x4.txt` | Complete checkpoint inventory with byte sizes and SHA-256 checksums for the 30 outer-isolated 5×4 outer-fold checkpoints (20 CNN/FDSS + 10 residual verifier heads; `tvc_true_nested_5x4_outer_weights.tar.gz`). |
| `SHA256SUMS.txt` | SHA-256 checksums for all tracked repository files and the release weights archive. |

## Direct Artifact-to-File Mapping (Manuscript Traceability)

| Manuscript Table / Figure | Exact Repository Path |
| :--- | :--- |
| Fig. 1 controlled same-image / same-shift mechanism audit | `05_tvc_a5000_experiments/exp_tvc_visa_and_timing_audit.py`, `05_tvc_a5000_experiments/generate_tvc_figures_v2.py` |
| Table 3(a) & Fig. 6 registration ablation & perturbation stress tests | `01_lot1_and_registration/exp_part10b_strict_perfold_a5000.py`, `08_results_json/dsp_part10b_strict_perfold_a5000.json` |
| Table 3(b) controlled slot-indexing, equal-capacity mixed-slot control, & spatial search scope | `05_tvc_a5000_experiments/exp_tvc_2x2_exact.py`, `05_tvc_a5000_experiments/exp_tvc_global_vs_local.py`, `05_tvc_a5000_experiments/exp_tvc_final_controls_a5000.py`, `08_results_json/tvc_2x2_exact.json`, `08_results_json/tvc_global_vs_local.json`, `08_results_json/tvc_final_controls_a5000.json` |
| Table 4(a)–(b) original 5-fold pipeline & retrospective board Q85 controls | `05_tvc_a5000_experiments/exp_tvc_h2h_exact.py`, `05_tvc_a5000_experiments/exp_tvc_reviewer_controls.py`, `08_results_json/tvc_h2h_exact.json`, `08_results_json/tvc_reviewer_controls.json` |
| Table 5 & Online Resource 1 Table S5 outer-isolated 5×4 end-to-end nested CV (4× TTA, 1× no-TTA, EqualWt, per-fold board IDs & locked thresholds) | `05_tvc_a5000_experiments/exp_tvc_true_nested_5x4_e2e.py`, `08_results_json/tvc_true_nested_5x4_e2e.json`, `08_results_json/tvc_true_nested_5x4_per_connector_scores.csv`, `08_results_json/tvc_true_nested_5x4_oofs.npz`, `08_results_json/nested_5x4_cache/` |
| Table 7 & Fig. 8(d) public VisA `pcb1–pcb4` image/pixel verification (4-PCB macro-avg, F1-max, normalized AUPRO@0.30, Pixel-AP) | `05_tvc_a5000_experiments/exp_tvc_visa_and_timing_audit.py`, `08_results_json/tvc_visa_timing_fig1_audit.json` |
| Table 8 RTX A5000 unified runtime profiling & same-backbone local vs. global GPU timing | `05_tvc_a5000_experiments/exp_tvc_visa_and_timing_audit.py`, `05_tvc_a5000_experiments/exp_tvc_final_controls_a5000.py`, `08_results_json/tvc_visa_timing_fig1_audit.json`, `08_results_json/tvc_final_controls_a5000.json` |
| Fig. 8(a)–(c) & Online Resource 1 Table S3 layer depth ($K_{\mathrm{nn}}=3$) & FDSS cue ablation | `05_tvc_a5000_experiments/exp_tvc_a5000_suite.py`, `08_results_json/tvc_a5000_results.json` |
| 20 independently retrained 5-fold checkpoints & 30 outer-isolated 5×4 outer-fold checkpoints | [Release `v1.0-tvc-submission`](https://github.com/yorvanta1123-ops/RefFound-AOI-TVC/releases/tag/v1.0-tvc-submission), `WEIGHTS_INVENTORY.txt`, `WEIGHTS_INVENTORY_5x4.txt`, `SHA256SUMS.txt` |

## Trained Model Weights & Verification Archives

- **30 Outer-Isolated 5×4 Outer-Fold Checkpoints (Table 5 & Table S5)**: Download `tvc_true_nested_5x4_outer_weights.tar.gz` (131.10 MB; SHA-256: `0deebc60830e5631a4959b1719e0713c58dc597f0fcadbf50f04adf92a4c1c9c`; 20 outer-fold CNN/FDSS `.pt` weights + 10 DINOv2-L/WRN50-2 residual verifier head `.pt` bundles; generated by `05_tvc_a5000_experiments/exp_tvc_export_5x4_outer_weights.py`) from [GitHub Release `v1.0-tvc-submission`](https://github.com/yorvanta1123-ops/RefFound-AOI-TVC/releases/tag/v1.0-tvc-submission). Note: residual verifier heads match `08_results_json/nested_5x4_cache/` bit-for-bit (`max_diff = 0.0`); CNN checkpoints reflect standard non-deterministic cuDNN backward kernels (`cudnn.benchmark=True`) under identical seeds and data splits.
- **20 Independent Per-Fold Checkpoints**: Download `tvc_nested_e2e_20weights.tar.gz` (102.7 MB; SHA-256: `f0db4045134b69c452057b5a9d26299945d160c79243ac455a30e934daefd8e5`) from [GitHub Release `v1.0-tvc-submission`](https://github.com/yorvanta1123-ops/RefFound-AOI-TVC/releases/tag/v1.0-tvc-submission).
- **Outer-Isolated 5×4 Split Score Caches & Anonymized 1,790-Row Score Table**: Tracked directly under `08_results_json/tvc_true_nested_5x4_per_connector_scores.csv`, `08_results_json/tvc_true_nested_5x4_oofs.npz`, and `08_results_json/nested_5x4_cache/` for direct third-party recomputation of all metrics, locked counts, and paired bootstrap tests in Table 5 and Online Resource 1 Table S5.
- **Pretrained Vision Foundation Backbones**: Public frozen weights (`DINOv2-ViT-B/14-Reg4`, `DINOv2-Large-Reg4`, `ConvNeXt-Base`, `WideResNet50-2`) are loaded via `timm` / HuggingFace Hub.

## Data Availability

- **Public VisA PCB Dataset (`pcb1–pcb4`)**: Independently available from its original authors (Zou et al., ECCV 2022, CC BY 4.0); see `06_sota_baselines_and_visa/download_visa_pcb.py`.
- **Proprietary Production PCBA Imagery**: Raw full-resolution ($5472\times 3648$) PCBA images from Lot-I and Lot-II are subject to hardware confidentiality restrictions associated with the image provider (Institute of High Energy Physics, Chinese Academy of Sciences) and are not publicly redistributed. Academic access to derived non-proprietary subsets requires written institutional approval via the corresponding author (Yadong Wei, `weiyd@foxmail.com`).
