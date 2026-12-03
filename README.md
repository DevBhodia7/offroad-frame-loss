# Liquid Neural Networks for Off-Road Terrain Perception Under Camera Frame Loss

Experiment code and results for a conference paper in preparation (first author: Dev Bhodia).

When a robot's camera drops frames or sends bad ones, does a recurrent model that knows how much time has passed keep its picture of the terrain better than a model that sees each frame on its own? This repository compares four models on the [RUGD](http://rugd.vision/) off-road dataset, with its 24 classes merged into six navigability groups after GA-Nav:

| Model | What it is |
|---|---|
| Per-frame | CNN segmenter with no memory: MobileNetV3-Small encoder (ImageNet weights) and a light decoder |
| GRU | The same encoder, with a GRU cell carrying state from frame to frame |
| GRU + elapsed time | The GRU also receives the time since its last frame |
| CfC + elapsed time | A closed-form continuous-time ("liquid") cell from [`ncps`](https://github.com/mlech26l/ncps), which uses the elapsed time directly |

![Creek test sequence: the input, the true terrain and three models' predictions while frames are clean, noisy or lost](assets/demo_creek.gif)

## Status

Work in progress (December 2026).

- **Done:** frame-loss and degraded-frame experiments on RUGD, three seeds per model.
- **Not done yet:** RELLIS-3D runs, confidence-driven frame sampling, energy measurement, and a learned frame-quality classifier. The quality gate used below is an ideal one that knows which frames were degraded.

## Results so far

mIoU (%) over the six groups on every labelled test frame, mean ± standard deviation over three seeds. At 50%, half the labelled frames reach the model, and it keeps its last output for the ones it misses.

| Model | All frames | 50% regular | 50% random | 50% burst |
|---|---|---|---|---|
| Per-frame | 50.92 ± 0.40 | 48.04 ± 0.33 | 47.10 ± 0.29 | 45.76 ± 0.35 |
| GRU | 51.20 ± 0.15 | 48.17 ± 0.11 | 47.25 ± 0.02 | 45.88 ± 0.27 |
| GRU + elapsed time | 51.39 ± 0.24 | 48.35 ± 0.26 | 47.33 ± 0.21 | 46.13 ± 0.37 |
| CfC + elapsed time | **51.54 ± 0.30** | **48.47 ± 0.25** | **47.52 ± 0.24** | **46.30 ± 0.35** |

What the runs show:

- **Frame loss.** CfC has the top score in every column, but only 0.1–0.2 points above GRU + elapsed time, less than the spread between seeds. Losing half the frames costs every model about 3 points with regular gaps, 4 with random gaps and 5 with bursts. With only a quarter of the frames, the per-frame model matches or beats the recurrent ones (bursts: 42.7 against 42.0 for CfC).
- **Degraded frames** (30% of frames grainy, blurred, blocked or sun-glared). Memory clearly helps here. When the degraded frames are fed in, the three recurrent models score 2–6 points above the per-frame model; on grainy frames the per-frame model falls to 42.7 while the recurrent models stay at 48.0–48.9. Dropping the bad frames at the ideal gate lifts the per-frame model by 3.4–6.0 points, and the recurrent models by 2 points at most.
- **Predicting through gaps.** Letting the elapsed-time models update their state with no image (`advance`) did not beat simply holding the last output. Holding scored as high or higher in 12 of the 13 conditions with missing frames, for both models.
- **Speed.** Every model takes about 7 ms per processed frame on the RTX 5070 Ti laptop GPU used for these runs, so the recurrent block adds next to nothing.

The paper draft set three targets before these runs, and `plot_results.py` checks them in [`runs/figures/targets.txt`](runs/figures/targets.txt). Target 1 (lose at most 2 points at half the frames) and target 2 (CfC at least 3 points above GRU + elapsed time) were not met. Target 3, confidence quality, is reported without a pass mark.

The encoder is small, so absolute scores sit well below published RUGD results such as GA-Nav's. The point of this study is the comparison between models under identical conditions. Every number, including calibration error and error-detection AUROC, is in [`runs/figures/summary.csv`](runs/figures/summary.csv), and the raw per-run results are in [`runs/results/`](runs/results).

![mIoU against the share of frames processed, for regular, random and burst frame loss](runs/figures/fig_budget.png)

![mIoU with degraded frames fed to the model, against degraded frames dropped at the gate](runs/figures/fig_faults.png)

## How to run

1. Install PyTorch and torchvision with CUDA from the [PyTorch selector](https://pytorch.org/get-started/locally/), then `pip install ncps numpy pillow matplotlib`. RTX 50-series cards need a recent PyTorch build.
2. Run the smoke test (about two minutes): `python smoke_test.py`. It builds tiny synthetic data, trains every model briefly and draws the figures. The last line should read `SMOKE TEST PASSED`; the numbers it prints mean nothing.
3. Download RUGD from [rugd.vision](http://rugd.vision/): the frames with annotations, and the annotations, which include the colour map. The dataset is not part of this repository.
4. Prepare the data (six groups, resized to 320 × 400):

       python prep_rugd.py --frames PATH/RUGD_frames-with-annotations --ann PATH/RUGD_annotations --colormap PATH/RUGD_annotations/RUGD_annotation-colormap.txt --out data

5. Train, evaluate and plot everything:

       python run_all.py --data data --seeds 0 1 2

   For each seed this trains the per-frame model (stage A), then each recurrent block on the frozen encoder (stage B), then evaluates. Finished steps are skipped, so a stopped run can be restarted. If the GPU runs out of memory, add `--bs 8 --clip_bs 2`.
6. Optional: `python demo_video.py --data data` draws the demo animation above.

## How the test works

- **Frames:** RUGD labels every fifth video frame. "All frames" means every labelled frame, and 50% means every second one for regular gaps.
- **Scoring:** mIoU over the six groups on every labelled test frame, including frames the model did not receive. `miou_seen` and `miou_unseen` split this into received and missed frames.
- **Missing frames:** `hold` reuses the last output. `advance`, for the elapsed-time models only, updates the state from the elapsed time without an image.
- **Same conditions for all:** every model and seed faces identical missing frames (fixed mask seed) and uses the same encoder.
- **Training:** stage B drops frames at random rates and patterns and degrades about 15% of the frames it keeps, identically for all four models.
- **Confidence:** temperature scaling is fitted on the validation split. `ece` is calibration error (lower is better), and `auroc` measures how well confidence separates right from wrong pixels (higher is better).
- **Splits:** sequence-level, so no drive appears in two splits ([`splits.json`](splits.json)). The class-to-group mapping is in [`groups.json`](groups.json).

## Repository layout

| Path | Contents |
|---|---|
| `ff_data.py`, `ff_models.py`, `ff_common.py` | Data loading, the four models, frame-loss patterns and shared settings |
| `prep_rugd.py` | Converts RUGD to six groups and resizes it |
| `train.py`, `evaluate.py`, `run_all.py` | Training stages A and B, evaluation and the full pipeline |
| `plot_results.py` | Figures, `summary.csv` and the target check |
| `demo_video.py` | The demo animation |
| `smoke_test.py` | End-to-end check on synthetic data |
| `runs/` | Results and figures from the three-seed run (checkpoints are not included) |

## References

- M. Wigness, S. Eum, J. G. Rogers, D. Han and H. Kwon, "A RUGD Dataset for Autonomous Navigation and Visual Perception in Unstructured Outdoor Environments," IROS 2019.
- T. Guan, D. Kothandaraman, R. Chandra, A. J. Sathyamoorthy, K. Weerakoon and D. Manocha, "GA-Nav: Efficient Terrain Segmentation for Robot Navigation in Unstructured Outdoor Environments," IEEE Robotics and Automation Letters, 2022.
- R. Hasani, M. Lechner, A. Amini, L. Liebenwein, A. Ray, M. Tschaikowski, G. Teschl and D. Rus, "Closed-form continuous-time neural networks," Nature Machine Intelligence, 2022.

## Licence

The code is released under the MIT licence (see [`LICENSE`](LICENSE)). RUGD is not included; follow the terms on its website.
