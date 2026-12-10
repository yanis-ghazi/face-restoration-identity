# Face restoration vs. identity

Generative face restoration makes degraded faces look better, but in a forensic setting (compressed CCTV footage) the question is whether the restored face still belongs to the same person. This project measures both on LFW, using only pre-trained models.

## Method

- **Data**: LFW deep-funneled, official `pairs.csv` (first 2 folds, 1200 pairs). Faces are aligned to the FFHQ 512×512 template with RetinaFace. The first image of each pair is the probe (degraded, then restored); the second stays clean, as a reference photo would.
- **Degradations**, 3 levels each, applied in the aligned 512×512 frame:

  | Type | Levels |
  |---|---|
  | Gaussian blur, sigma | 2, 4, 8 |
  | Downscale then bicubic upscale | x4, x8, x16 |
  | JPEG quality | 30, 20, 10 |
  | Gaussian noise, sigma | 15, 30, 50 |
  | CCTV chain: optical blur, downscale, sensor noise, JPEG | x4 / q50, x8 / q35, x16 / q20 |

- **Restoration**: CodeFormer with w ∈ {0, 0.25, 0.5, 0.75, 1}, GFPGAN v1.4, RestoreFormer++.
- **Quality**: PSNR, SSIM and LPIPS (AlexNet) against the aligned original.
- **Identity**: cosine similarity between original and output, with FaceNet (InceptionResnetV1, VGGFace2) and ArcFace (insightface `buffalo_l`). GFPGAN is trained with an ArcFace identity loss, so FaceNet is the more neutral evaluator.
- **Verification**: accuracy on the official pairs (threshold chosen by leave-one-fold-out), and TAR@FAR=1e-3 over all probe × reference comparisons, since 300 impostor pairs per fold are too few to estimate a 1e-3 operating point.

## Running

1. `notebooks/01_restore_and_embed.ipynb` on Kaggle with a T4, internet on, and the `jessicali9530/lfw-dataset` dataset attached. Set `LIMIT = 16` for a quick check. Each condition is saved as it finishes, so an interrupted run can resume.
2. `notebooks/02_analysis.ipynb` with the output of the first notebook attached. It writes `summary.csv`, `restoration_gain.csv` and the figures.
3. `notebooks/03_degraded_alignment.ipynb` with the same setup as the first notebook. It repeats the downscale and CCTV conditions with alignment on the degraded image (about 70 min on 2× T4).

## Results

1200 LFW pairs (934 probe images, 927 references), 2 h 40 on 2× T4. TAR@FAR=1e-3, FaceNet / ArcFace:

| Condition | No restoration | CodeFormer w=0 | CodeFormer w=0.5 | CodeFormer w=1 | GFPGAN | RestoreFormer++ |
|---|---|---|---|---|---|---|
| clean | 0.884 / 0.996 | 0.615 / 0.970 | 0.825 / 0.996 | 0.874 / 0.996 | 0.867 / 0.994 | 0.876 / 0.996 |
| blur σ=8 | 0.561 / 0.996 | 0.514 / 0.942 | 0.633 / 0.981 | 0.731 / 0.992 | 0.526 / 0.961 | 0.822 / 0.994 |
| downscale x8 | 0.851 / 0.996 | 0.619 / 0.968 | 0.798 / 0.996 | 0.860 / 0.996 | 0.832 / 0.994 | 0.860 / 0.996 |
| downscale x16 | 0.489 / 0.995 | 0.440 / 0.914 | 0.524 / 0.966 | 0.560 / 0.976 | 0.484 / 0.947 | 0.610 / 0.981 |
| JPEG q=10 | 0.845 / 0.996 | 0.601 / 0.963 | 0.786 / 0.995 | 0.851 / 0.996 | 0.837 / 0.994 | 0.855 / 0.996 |
| noise σ=50 | 0.733 / 0.995 | 0.589 / 0.961 | 0.745 / 0.993 | 0.822 / 0.996 | 0.804 / 0.996 | 0.852 / 0.995 |
| CCTV level 1 | 0.825 / 0.996 | 0.578 / 0.960 | 0.768 / 0.993 | 0.834 / 0.995 | 0.827 / 0.994 | 0.844 / 0.995 |
| CCTV level 2 | 0.272 / 0.985 | 0.355 / 0.814 | 0.435 / 0.900 | 0.471 / 0.932 | 0.385 / 0.875 | 0.464 / 0.921 |
| CCTV level 3 | 0.003 / 0.174 | 0.015 / 0.019 | 0.018 / 0.023 | 0.017 / 0.020 | 0.036 / 0.057 | 0.006 / 0.008 |

- **Restoration changes identity even when nothing is wrong.** On clean faces the FaceNet cosine to the original falls to 0.94 (RestoreFormer++, CodeFormer w=1), 0.92 (GFPGAN) and 0.75 (CodeFormer w=0), and FaceNet TAR drops from 0.884 to 0.615 with w=0.
- **For the stronger evaluator, restoration never helps.** ArcFace keeps TAR ≥ 0.985 on every degraded input except CCTV level 3. No restorer raises it by more than 0.001, and the strongest degradations make it drop: 0.985 → 0.81–0.93 at CCTV level 2, 0.174 → 0.06 or less at level 3.
- **For FaceNet, there is a narrow window where it helps.** With w=1 or RestoreFormer++, restoration recovers part of the loss once the input is strongly degraded (blur σ=8, x16, noise σ=50, CCTV level 2: 0.272 → 0.471). On mild degradations (x8, JPEG, CCTV level 1) the gain is within ±0.03, and lower-fidelity settings make things worse.
- **Below about 32 px of face, nothing works.** At CCTV level 3 the input is unrecognisable and the restorers invent detail that does not belong to the person: ArcFace TAR goes from 0.174 to 0.008–0.057.
- **The fidelity weight w matters more than the choice of model.** CodeFormer w=0 is the worst setting in almost every condition; w=1 comes close to RestoreFormer++.

![Verification vs. severity](results/figures/verification_vs_severity.png)

![Before / after](results/figures/examples_0.jpg)

At CCTV level 3 CodeFormer and RestoreFormer++ produce artifacts, and GFPGAN produces a clean face of a different person. The number on each image is its FaceNet cosine to the original.

![Identity drift](results/figures/identity_drift_cases.jpg)

Cases where restoration lowers LPIPS but the identity drifts: CodeFormer w=0 on noisy inputs brings FaceNet similarity from about 0.98 down to 0.45.

Full numbers are in `results/summary.csv` (every condition × method) and `results/restoration_gain.csv` (TAR gain over the unrestored input). The remaining figures are in `results/figures/`.

## Alignment on the degraded image

In notebooks 01–02 the face is aligned on the clean image before degradation. Notebook 03 instead degrades the whole LFW frame and runs RetinaFace and the alignment on the degraded frame, as would happen on real footage. The frame is first resized so the face has the same pixel size as above.

| Condition | Detection rate | Landmark error | No restoration | CodeFormer w=1 | GFPGAN | RestoreFormer++ |
|---|---|---|---|---|---|---|
| clean | 1.000 | 0.034 | 0.885 / 0.997 | 0.867 / 0.996 | 0.864 / 0.995 | 0.881 / 0.996 |
| downscale x16 | 1.000 | 0.047 | 0.482 / 0.995 | 0.552 / 0.973 | 0.507 / 0.962 | 0.597 / 0.981 |
| CCTV level 2 | 1.000 | 0.061 | 0.255 / 0.978 | 0.435 / 0.900 | 0.359 / 0.842 | 0.431 / 0.902 |
| CCTV level 3 | 0.976 | 0.158 | 0.001 / 0.118 | 0.005 / 0.009 | 0.018 / 0.039 | 0.004 / 0.008 |

TAR@FAR=1e-3 as FaceNet / ArcFace. Landmark error is the mean distance to the landmarks found on the clean frame, divided by the distance between the eyes.

- **The face is almost always found, but the landmarks drift.** RetinaFace detects 97.6 % of faces even at CCTV level 3, but the landmark error grows from 0.034 on clean frames to 0.061 at level 2 and 0.158 at level 3.
- **Up to x16 and CCTV level 1, nothing changes.** Results stay within about 0.02 TAR of the clean-alignment run.
- **At CCTV level 2, everything drops a little.** TAR goes down by up to 0.04 (ArcFace after restoration: 0.92–0.93 → 0.90). At level 3, ArcFace without restoration falls from 0.174 to 0.118.
- **The conclusions above hold.** Clean alignment is slightly optimistic on the hardest conditions, but it does not change any of them.

![Degraded alignment](results/figures/degraded_alignment.png)

Full numbers in `results/degraded_alignment.csv`.

## Takeaways for forensic use

- Run face recognition on the unrestored image. With ArcFace it is never worse than the restored one, and restoration can push a genuine match below the decision threshold.
- Use restoration only to help a person look at the face, label the output as generated, and keep fidelity high (CodeFormer w=1 or RestoreFormer++). Low-fidelity settings change the identity even on clean faces.
- Treat very low-resolution faces (CCTV level 3, about 32 px wide) as unidentifiable. Restoration still produces a convincing face there, which is exactly when it is most misleading.
- Report which recognition model was used to judge a restorer. FaceNet makes restoration look useful on strong degradations, ArcFace shows that it is not.

## Limitations

- The main experiment aligns faces on the clean image. Notebook 03 covers alignment on the degraded image for downscaling and the CCTV chain only, and still uses LFW frames, which are centred and frontal.
- LFW faces are about 110 px wide, so the 512×512 reference is itself an upsampled image; x4 downscaling is close to the native resolution and is a mild degradation here.
- LPIPS and PSNR are measured against that soft reference, so restorers that add sharp detail are penalised; quality scores should be read relative to each other.
- FaceNet sees a 160 px crop and ArcFace a 112 px crop, so the same degradation is milder for ArcFace. This explains part of the gap between the two evaluators.
- Degradations are synthetic. Real CCTV adds motion blur, interlacing, codec artifacts across frames and non-frontal poses.
- Only 2 of the 10 LFW folds are used to fit the Kaggle GPU budget, and LFW is a celebrity dataset with an uneven demographic distribution.
- Model weights keep their own licenses (CodeFormer: S-Lab License 1.0, non-commercial).
