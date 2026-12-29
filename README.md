# FocusCodec

**AI-guided region-of-interest video coding for low-bandwidth video calls.**
A segmentation network finds the people in each frame. The HEVC encoder ([Kvazaar](https://github.com/ultravideo/kvazaar)) then spends more bits on them and fewer on the background.

> Status: local experiments done (results below). Planned next: the same pipeline as a serverless AWS workflow (Terraform, ECS Fargate, Step Functions, S3, CloudFront), so experiments fan out in parallel.

## Question
At equal bitrate:
- How much better do people look?
- What do the background and the full frame lose?
- Is segmentation fast enough for live calls?

## Pipeline
```
video ─► segment (DeepLabV3 baseline, or our U-Net) ─► person masks
masks ─► roi_map (64×64 CTU grid, coverage threshold + hysteresis) ─► per-frame ΔQP ─► roi.bin
video + roi.bin ─► kvazaar --qp Q --roi roi.bin ─► .hevc   (baseline: no --roi)
.hevc ─► decode ─► Y-PSNR (full | people | background), VMAF, bitrate ─► BD-rate
```
- **ΔQP:** −d on people CTUs, +d on the rest. A CTU joins the ROI when at least `on` of it is person pixels, and leaves when it drops below 0.6 · `on`.
- **GOP:** low-delay (`lp-g4d3t1`), as in a real-time call. Kvazaar reads the ROI maps in coding order, and the default B-frame GOP reorders frames, so the maps would land on the wrong frames. `make smoke` checks this.
- **Evaluation:**
  - 120 frames per clip, baseline and ROI encodes at QP 27/32/37/42.
  - BD-rate (PCHIP) of the ROI encode against the baseline. Negative means fewer bits for the same quality.

## Results
Six Xiph test clips. All numbers come from the CSV files in [`results/`](results/).

### 1. People get cheaper, the background pays for it
BD-rate at d = 4, ROI on DeepLab masks, coverage ≥ 0.1, no dilation ([`results/bdrate_<clip>.csv`](results/)):

| Clip | ROI share of CTUs | People | Background | Full frame | VMAF |
|---|---|---|---|---|---|
| news | 60% | **−28.3%** | +35.2% | +4.0% | +1.0% |
| FourPeople | 37% | **−13.4%** | +80.9% | +48.9% | +38.5% |
| KristenAndSara | 58% | −5.0% | +107.9% | +40.4% | +28.1% |
| Johnny | 46% | −2.7% | +81.3% | +23.5% | +20.5% |
| mother | 79% | +0.9% | +67.0% | +12.5% | +10.8% |
| akiyo | 47% | +1.2% | +88.0% | +18.2% | +22.0% |

- **Caveat:** people and background are scored on DeepLab's masks, the same masks that drew the ROI, which favours it (see [result 4](#4-whose-masks-define-people-decides-the-people-score)). The full-frame and VMAF columns don't depend on masks.
- **The gain depends on the background, not on the people.** A moving background (news) costs many bits, so lowering its quality frees bits for the people. A static background (akiyo, mother) is nearly free to encode, so there is nothing to take from it.
- **Full-frame quality per bit gets worse almost everywhere.** ROI coding moves quality to the people; it does not make the whole frame cheaper. The one exception is news at d = 2: people −17.5%, full frame −3.1%, VMAF −2.9%.

### 2. The ROI was too big at first
64×64 CTUs are coarse. With a one-CTU dilation ring and coverage ≥ 0.5, the ROI covered 61% of the CTUs on FourPeople, so too few bits came from the background. The sweep over coverage {0.1, 0.5} × dilation {0, 1} × d {2, 4, 6, 8} picked coverage ≥ 0.1 with no dilation: 37% of the CTUs, and people BD-rate improved from −7.0% to −13.4% at d = 4 ([`results/bdrate_FourPeople.csv`](results/bdrate_FourPeople.csv)).

### 3. Our U-Net: more accurate and ~3× faster than the baseline
- **Model:** a U-Net decoder on an ImageNet ResNet-18 encoder (14.3M parameters).
- **Training:**
  - Data: COCO person images with at least 5% person area (9,000 images, 90/10 train/val split).
  - Loss: BCE + soft Dice. 15 epochs; best val IoU 0.811 ([`results/unet_training.csv`](results/unet_training.csv)).
- **Test:**
  - Compared with torchvision DeepLabV3-MobileNetV3 on 1,000 held-out COCO val2017 images.
  - Speed measured on 720p video, on an Apple M2 GPU (MPS) ([`results/seg_compare.csv`](results/seg_compare.csv)):

| Model | Person IoU | Dice | 720p frames/s |
|---|---|---|---|
| DeepLabV3-MobileNetV3 | 0.762 | 0.865 | 10.4 |
| U-Net (ours) | **0.776** | **0.874** | **29.6** |

The U-Net runs at a 320 px shorter side and DeepLab at full 720p, so part of the speed gap comes from input size.

### 4. Whose masks define "people" decides the people score
The clips have no ground-truth person masks, so the people and background scores use one model's masks. Scoring the same encodes on each model's masks shows the bias. People BD-rate at d = 4 for DeepLab ROI vs U-Net ROI; the better value in each pair is in bold ([`results/bdrate_<clip>{,_unet}{,_evalunet}.csv`](results/)):

| Clip | Scored on DeepLab masks | Scored on U-Net masks | Full frame (mask-independent) |
|---|---|---|---|
| FourPeople | **−13.4%** vs −7.8% | −9.4% vs **−13.9%** | +48.9% vs +48.3% |
| Johnny | **−2.7%** vs −0.3% | +0.6% vs **−1.4%** | +23.5% vs +16.9% |
| news | **−28.3%** vs −7.6% | **−14.4%** vs −6.4% | +4.0% vs +13.9% |

- **Each model's ROI scores best on its own masks.**
- **The full-frame BD-rate doesn't use the masks.** It shows one real difference: on news the U-Net also marks the dancer on the background TV. Spending bits on that moving screen is expensive.
- **Better segmentation accuracy alone doesn't help.** What matters is which people the ROI covers: the call participants, not people on a screen.

## Quick start
```bash
brew install kvazaar ffmpeg   # FFmpeg with libvmaf
make setup      # venv + package
make test       # unit tests
make smoke      # checks Kvazaar applies per-frame ROI maps
make videos     # fetch Xiph test sequences into data/
```

### Reproduce the results
```bash
pip install -e ".[seg]"                                         # PyTorch + torchvision
python scripts/rate_quality.py --clips data/videos/*.y4m \
    --d 2 4 6 8 --dilation 0 1 --on 0.1 0.5                     # results 1 and 2
python scripts/fetch_coco_person.py --split train               # COCO person subset
python scripts/fetch_coco_person.py --split val --count 1000
python scripts/train_unet.py                                    # → data/weights/unet.pt
python scripts/bench_seg.py                                     # result 3
python scripts/rate_quality.py --clips data/videos/*.y4m --seg unet           # U-Net ROI
python scripts/rate_quality.py --clips data/videos/*.y4m --eval-seg unet      # result 4
python scripts/rate_quality.py --clips data/videos/*.y4m --seg unet --eval-seg unet
```
Training is also available as a Colab notebook: [`notebooks/train_unet_colab.ipynb`](notebooks/train_unet_colab.ipynb).

## Related work
Foveated image/video communication (A. Basu et al., University of Alberta); ROI coding in HEVC. *(citations to be added)*
