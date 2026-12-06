# RefFound-AOI — Code, Evaluation Logs, and Checkpoints (*The Visual Computer*)

Official code, board-grouped 5-fold splits, evaluation JSON logs, VisA public PCB evaluation scripts, and trained fold checkpoints for:

> **Resolving Residual Connector Misalignment in Printed Circuit Board Assembly Inspection via Slot Reference Banks and Local Shift Matching**  
> Wenwen Lu, Hongbin Liu, Yingjie Li, Xiaoyong He, Peiyun Li, Zhijia Sun, and Yadong Wei*

## Repository Structure

| Directory | Contents |
| :--- | :--- |
| `01_lot1_and_registration/` | Lot-I masked sliding-window YOLO11n training/inference (`train_yolo216.py`, `infer_yolo216.py`, `train_full222.py`, `train_verifier215.py`), two-stage ORB–RANSAC + 2D Hann-windowed Sobel FFT sub-pixel registration (`infer_ro_back_v7.py`), and per-fold registration ablation & perturbation stress tests (`exp_part10b_strict_perfold_a5000.py`). |
| `02_branch1_optical_diff/` | Native-resolution optical differencing (`SOD-Net`, `HR-CenterFPN`), median/MAD slot template construction, adaptive $K$-ref (`MinDiff_K`), and lightweight local refiners. |
| `03_branch2_3_foundation_matching/` | Fixed-weight vision foundation feature extraction (`DINOv2-ViT-B/14-Reg4`, `DINOv2-Large-Reg4`, `ConvNeXt-Base`, `WideResNet50-2`), slot-indexed normal reference banks, discrete local-shift matching, `MS-FoundDiff`, `TriFound-Verifier`, and Branch 2 Siamese difference FPNs. |
| `04_fdss_and_branch4_fusion/` | Optional dual-stream dichromatic–Haar DWT/FFT specular suppression branch (`FDSS-Net`, `exp_part11_fdss_wavelet_glare_boost.py`), Branch 4 PatchCore + Ledoit–Wolf Woodbury Mahalanobis scoring, and supervised logit fusion. |
| `05_tvc_a5000_experiments/` | Core verification scripts reported in the manuscript: controlled 2×2 mechanism ablation (`exp_tvc_2x2_exact.py`), same-slot global vs. local search (`exp_tvc_global_vs_local.py`), all-normal board banks / board-level locked thresholding / supervised residual controls (`exp_tvc_reviewer_controls.py`), independent from-scratch per-fold retraining & nested fusion (`exp_tvc_strict_nested_e2e.py`), head-to-head comparison (`exp_tvc_h2h_exact.py`), and RTX A5000 layer-depth / FDSS / VisA sweep (`exp_tvc_a5000_suite.py`). |
| `06_sota_baselines_and_visa/` | External baselines (`PatchCore`, `AnomalyDINO`, `SimpleNet`, `SuperSimpleNet`, `Dinomaly`, `DFRD`, `INP-Former`, `GLASS`, `FixMatch+EMA`), few-shot $k$-board adaptation, public VisA `pcb1–pcb4` evaluation (`download_visa_pcb.py`, `exp_part6_visa_public_eval.py`, `exp_part12a_visa_pixel_pro_a5000.py`), and FLOPs / latency / Triton `torch.compile` profiling. |
| `08_results_json/` | Verified per-fold JSON benchmark logs (`tvc_2x2_exact.json`, `tvc_global_vs_local.json`, `tvc_reviewer_controls.json`, `tvc_strict_nested_e2e.json`, `tvc_h2h_exact.json`, `tvc_a5000_results.json`, `dsp_part10b_strict_perfold_a5000.json`). |
| `WEIGHTS_INVENTORY.txt` | Complete checkpoint inventory with byte sizes and SHA-256 checksums for the 20 independently retrained fold checkpoints. |
| `SHA256SUMS.txt` | SHA-256 checksums for all tracked repository files and the release weights archive. |

## Direct Artifact-to-File Mapping (Manuscript Traceability)

| Manuscript Claim / Table | Exact Repository Path |
| :--- | :--- |
| Board-grouped 5-fold splitting & upper-1.65% / Q85 threshold-locking code | `05_tvc_a5000_experiments/exp_tvc_strict_nested_e2e.py`, `05_tvc_a5000_experiments/exp_tvc_reviewer_controls.py` |
| Registration shift stats (`stage2_shift_stats`), Table 2(a), & Fig. 6 perturbation tests | `01_lot1_and_registration/exp_part10b_strict_perfold_a5000.py`, `08_results_json/dsp_part10b_strict_perfold_a5000.json` |
| Table 2(b) controlled 2×2 & same-slot global vs. local search ablations | `05_tvc_a5000_experiments/exp_tvc_2x2_exact.py`, `05_tvc_a5000_experiments/exp_tvc_global_vs_local.py`, `08_results_json/tvc_2x2_exact.json`, `08_results_json/tvc_global_vs_local.json` |
| Table 3(a)–(c) head-to-head, fresh single-seed retraining, & board-level Q85 controls | `05_tvc_a5000_experiments/exp_tvc_h2h_exact.py`, `08_results_json/tvc_h2h_exact.json`, `08_results_json/tvc_reviewer_controls.json`, `08_results_json/tvc_strict_nested_e2e.json` |
| Table 5 & Fig. 8 VisA `pcb1–pcb4` evaluation, ViT layer depth, & FDSS-Net ablation | `06_sota_baselines_and_visa/download_visa_pcb.py`, `06_sota_baselines_and_visa/exp_part6_visa_public_eval.py`, `06_sota_baselines_and_visa/exp_part12a_visa_pixel_pro_a5000.py`, `05_tvc_a5000_experiments/exp_tvc_a5000_suite.py`, `08_results_json/tvc_a5000_results.json` |
| 20 trained per-fold checkpoints (Table 3(b)) & SHA-256 inventory | [Release `v1.0-tvc-submission`](https://github.com/yorvanta1123-ops/RefFound-AOI-TVC/releases/tag/v1.0-tvc-submission), `WEIGHTS_INVENTORY.txt`, `SHA256SUMS.txt` |

## Trained Model Weights

- **20 Independent Per-Fold Checkpoints (Table 3(b))**: Download `tvc_nested_e2e_20weights.tar.gz` (102.7 MB; SHA-256: `f0db4045134b69c452057b5a9d26299945d160c79243ac455a30e934daefd8e5`) from [GitHub Release `v1.0-tvc-submission`](https://github.com/yorvanta1123-ops/RefFound-AOI-TVC/releases/tag/v1.0-tvc-submission).
- **Pretrained Vision Foundation Backbones**: Public weights (`DINOv2-ViT-B/14-Reg4`, `DINOv2-Large-Reg4`, `ConvNeXt-Base`, `WideResNet50-2`) are downloaded automatically via `timm` / HuggingFace Hub.

## Data Availability

- **Public VisA PCB Dataset (`pcb1–pcb4`)**: Available from the original authors (Zou et al., ECCV 2022, CC BY 4.0); see `06_sota_baselines_and_visa/download_visa_pcb.py`.
- **Proprietary Production PCBA Imagery**: Raw full-resolution (5472×3648) PCBA images from Lot-I and Lot-II are subject to hardware non-disclosure restrictions and are not included in this repository. They are available from the corresponding author (Yadong Wei, `weiyd@foxmail.com`) upon reasonable academic request.
