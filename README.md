# OD_Image_Quant_QAT

**Phase 2 item `QuantizationAwareTraining` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| QuantizationAwareTraining | M01 perception.detection | supervised (fine-tune) | adapted | pass | 0.679 mean over 12 seeds (range 0.555 - 0.731) |

## Method

Same simulated W8A8 as PTQ with straight-through gradients; 10 epochs at lr 1e-5 from the fp32 reference.

Paper: Krishnamoorthi, Quantizing deep convolutional networks for efficient inference (arXiv:1806.08342)

## Results (FL36 test, 1,024 images)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| qat_int8 | 777 | pass | mAP50_FL36_36cls | 0.680 | 0.747 -> 0.652 | 0.34 | map50_fp32=0.578, map50_int8_start=0.575, sec_per_epoch=120.700, peak_vram_gb=1.080 |
| qat_int8_s778 | 778 | pass | mAP50_FL36_36cls | 0.672 | 0.735 -> 0.641 | 0.33 | map50_fp32=0.607, map50_int8_start=0.601, sec_per_epoch=117.200, peak_vram_gb=1.080 |
| qat_int8_s779 | 779 | pass | mAP50_FL36_36cls | 0.668 | 0.769 -> 0.663 | 0.35 | map50_fp32=0.587, map50_int8_start=0.586, sec_per_epoch=124.500, peak_vram_gb=1.080 |
| qat_int8_s780 | 780 | pass | mAP50_FL36_36cls | 0.672 | 0.756 -> 0.662 | 0.36 | map50_fp32=0.591, map50_int8_start=0.588, sec_per_epoch=126.700, peak_vram_gb=1.080 |
| qat_int8_s781 | 781 | pass | mAP50_FL36_36cls | 0.731 | 0.706 -> 0.612 | 0.35 | map50_fp32=0.640, map50_int8_start=0.634, sec_per_epoch=123.400, peak_vram_gb=1.080 |
| qat_int8_s782 | 782 | pass | mAP50_FL36_36cls | 0.673 | 0.773 -> 0.672 | 0.35 | map50_fp32=0.568, map50_int8_start=0.568, sec_per_epoch=122.700, peak_vram_gb=1.080 |
| qat_int8_s783 | 783 | pass | mAP50_FL36_36cls | 0.709 | 0.724 -> 0.629 | 0.35 | map50_fp32=0.601, map50_int8_start=0.600, sec_per_epoch=123.700, peak_vram_gb=1.080 |
| qat_int8_s784 | 784 | pass | mAP50_FL36_36cls | 0.714 | 0.724 -> 0.634 | 0.35 | map50_fp32=0.605, map50_int8_start=0.603, sec_per_epoch=124.800, peak_vram_gb=1.080 |
| qat_int8_s785 | 785 | pass | mAP50_FL36_36cls | 0.555 | 0.869 -> 0.769 | 0.36 | map50_fp32=0.450, map50_int8_start=0.451, sec_per_epoch=125.300, peak_vram_gb=1.080 |
| qat_int8_s786 | 786 | pass | mAP50_FL36_36cls | 0.720 | 0.705 -> 0.613 | 0.35 | map50_fp32=0.610, map50_int8_start=0.606, sec_per_epoch=124.700, peak_vram_gb=1.080 |
| qat_int8_s787 | 787 | pass | mAP50_FL36_36cls | 0.675 | 0.764 -> 0.674 | 0.35 | map50_fp32=0.588, map50_int8_start=0.590, sec_per_epoch=124.900, peak_vram_gb=1.080 |
| qat_int8_s788 | 788 | pass | mAP50_FL36_36cls | 0.676 | 0.767 -> 0.673 | 0.35 | map50_fp32=0.588, map50_int8_start=0.584, sec_per_epoch=123.800, peak_vram_gb=1.080 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| qat_int8_qat_state.pth | qat_int8 | `6a846d54f1a98d4a7e75a500c11a9f9ac6b9f9e200b1d7b2570381d578570094` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code && python data_prep.py fl36c && python data_prep.py semseg   # derived FL36-C / FL36_SemSeg
python det_train.py --method qat --name qat_int8 --epochs 10 --lr 1e-05 --init $P2_ROOT/results/base_fp32/model.pth
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Quantisation is simulated (fake-quant); it measures accuracy, not INT8 speed.
