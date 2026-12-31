# Publication-oriented experimental evidence (V6 development)

## Scope of the experiment

The new CPU experiments use 500 existing derived development episodes from 40 distinct parent trajectories (24 training and 16 validation parents), including historical and mixed-motion CARLA telemetry with controlled synthetic fault injection. The comparison uses 418,549 training and 359,569 validation recurrence targets, with a 20-frame prediction horizon. The same observations, target construction, group weights and histogram gradient boosting settings are used for the primary 69 vs 108-feature comparison. The 39 additional causal features encode joint fault fractions, asynchronous peer/target onsets, peer fault ages and quality/byte trends. The original 69 features are carried forward without modification. The supplemental restoration-oriented experiment defines a new action-risk target (active fault or onset in the next 20 frames). Its separate population consists of 475,404 training and 371,308 validation targets. Monte Carlo intervals resample whole parent trajectories within historical/mixed-motion domains. These are development results; prior validation results were available when the new experiments were designed.

## Table A. Controlled prediction comparison

All metrics are means across seeds 42, 43 and 44 on identical recurrence validation targets; SD is the sample SD across seeds, not uncertainty across unseen routes.

| Method | Train targets | AP | AP SD | AUROC | Brier ↓ |
|---|---:|---:|---:|---:|---:|
| Historical 69, equal budget | 241,396 | 0.3900 | 0.0016 | 0.6838 | 0.1403 |
| Mixed 69, equal budget | 241,396 | 0.4118 | 0.0018 | 0.6959 | 0.1364 |
| Target-local 55 | 418,549 | 0.4103 | 0.0016 | 0.6943 | 0.1366 |
| Original 69 | 418,549 | 0.4114 | 0.0014 | 0.6944 | 0.1365 |
| Shuffled-peer 108 | 418,549 | 0.4060 | 0.0017 | 0.6936 | 0.1371 |
| Proposed synchronized 108 | 418,549 | **0.4193** | 0.0019 | **0.7007** | **0.1355** |

Source: `Results/v6/controls/control_metrics.csv` and `equal_budget_counts.csv`. Figure: `Figures/prediction_controls.pdf`.

Paired parent-level AP differences (200 resamples, 16 development parents, three seeds, conditional on fitted models): mixed equal-budget vs historical +2.18 pp (95% CI +0.82 to +3.37); full-size original vs mixed equal-budget −0.05 pp (−0.16 to +0.07); synchronized 108 vs target-local 55 +0.90 pp (+0.64 to +1.14); synchronized 108 vs shuffled 108 +1.33 pp (+1.02 to +1.62). The original independently generated primary 69 vs 108 bootstrap within the feature run yielded +0.80 pp (+0.49 to +1.12). The repeated control bootstrap yielded +0.80 pp (+0.52 to +1.08); minor Monte Carlo differences are expected. Use the first primary interval in the summary, not whichever happens to be narrower. See `prediction_paired_ci.json` and `control_paired_ci.csv`.

The equal-target-budget control supports a contribution from data composition/diversity beyond row count. It does not isolate motion from parent diversity (12 vs 24 training parents). The synchronized-peer advantage supports use of peer histories, but the mismatched-peer negative control uses one deterministic cross-parent permutation and is not itself a fresh confirmatory test. The peer bootstrap may underrepresent donor-mapping variability. Training seeds are repeated, but a full two-way model/parent uncertainty analysis remains outstanding.

## Table B. Fault-family development analysis

| Fault family | Original 69 AP | Proposed 108 AP | Gain (pp) |
|---|---:|---:|---:|
| Progressive degradation | 0.5387 | 0.6459 | +10.72 |
| Correlated multi-sensor failure | 0.4417 | 0.4828 | +4.11 |
| Shared shocks | 0.2564 | 0.2869 | +3.05 |
| Correlated bursts | 0.3368 | 0.3641 | +2.73 |
| Persistent bursts | 0.2985 | 0.2784 | −2.01 |
| Jittered periodic | 0.5271 | 0.5081 | −1.91 |
| Intermittent failure | 0.8243 | 0.8160 | −0.83 |

Source: `Results/v6/development/prediction_metrics.csv`; complete family results are present in that file. These are descriptive subgroups from development, not independent common-shock results; do not conflate them with the prior V5 independent fault families. No uniform gain is established.

## Table C. Restoration-oriented action-risk prediction

Same action-risk validation labels for all models; raw scores and seed 42 only. The V4/V5 recurrence models were originally trained on a different label target and are used as comparators, not as identically trained action-risk models. The 69 vs 108 action-risk models are matched in training objective, rows, seed and settings.

| Predictor | AP | AUROC | Brier ↓ | Log loss ↓ |
|---|---:|---:|---:|---:|
| V4 recurrence | 0.4008 | 0.6992 | 0.1365 | 0.4363 |
| V5 recurrence | 0.4308 | 0.7107 | 0.1322 | 0.4256 |
| Action risk, 69 | 0.4409 | 0.7190 | 0.1306 | 0.4193 |
| Action risk, 108 | 0.4434 | 0.7229 | 0.1302 | 0.4182 |

Source: `Results/v6/action_risk/action_risk_metrics.csv`. The action-risk population has positive prevalence 0.1850. The AP gain over raw V5 is 1.26 pp; the gain over the matched 69-input action-risk control is 0.26 pp. No independent confidence interval supplied for this action-risk contrast; this is a single-seed development result. Out-of-fold sensor-specific calibration gives AP 0.4429, AUROC 0.7224, Brier 0.1301 for action risk 108. A separate four-way calibration screen for V5 recurrence failed its pooled/domain/AP criteria; do not claim universally successful calibration.

## Table D. Recovery replay (development)

224 episodes, 268,800 vehicle frames, 806,400 sensor-frames for each policy. Both action-risk and prior recurrence model replays use the same fault trace and an observable-fault override. Frozen V4 baseline was reproduced exactly. The new action-risk score is OOF calibrated on development parents. The 0.20 threshold and 5-frame dwell are from the predefined grid; the candidate is highlighted for descriptive aggregate performance, not approved for deployment.

| Metric | Frozen V4 | V6 108 recurrence candidate | V6 108 action risk candidate |
|---|---:|---:|---:|
| Normal availability (%) | 54.2965 | 57.2109 | 57.4609 |
| Fallback frames (%) | 13.7809 | 11.8333 | 12.0554 |
| Unsafe trusted sensor-frames | 3293 | 3289 | 3228 |
| Healthy withheld frames | 92469 | 78022 | 78308 |
| Premature restorations | 445 | 422 | 424 |
| Evaluable restorations | 2779 | 2803 | 2798 |
| Premature rate (%) | 16.0130 | 15.0553 | 15.1537 |
| Observable faulty frames trusted | 0 | 0 | 0 |
| Strict gate conditions passed | Reference | 8/10 | 8/10 |

Source: `Results/v6/development/recovery_summary.csv` and `Results/v6/action_risk/recovery_summary.csv`. Figure: `Figures/recovery_tradeoff.pdf`.

Action-risk candidate changes relative to frozen V4, paired 5,000 parent bootstrap draws: availability +3.16 pp (95% CI +1.93 to +4.69); fallback −1.73 pp (−3.07 to −0.82); healthy withheld −17.56 per 1,000 sensor-frames (−26.99 to −11.05); unsafe trust −0.081 per 1,000 (−0.216 to +0.061); premature restoration rate −0.86 pp (−2.35 to +0.55). The last two intervals include zero. The aggregate improvement does not establish safety non-inferiority. Parent-specific and fault-domain unsafe-trust conditions fail, and no tested candidate passes every original condition. These are sensor-replay decisions, not route completion, traffic interactions or collision results. A threshold sweep shows safety/availability tradeoffs; not all thresholds have comparable availability.

## Prior independent V5 evidence (separate population)

The original independent study on 270,433 recurrence targets from 30 parent trajectories found raw V5 AP 0.4179 vs frozen V4 0.4031 and short-history 0.3594, with V5–V4 +1.48 pp (95% CI +0.56 to +2.30). AUROC for V5 was 0.5953; its Brier 0.2280 was worse than a constant-prevalence predictor (~0.2250). The archived closed-loop comparison reported 168 trials, with frozen V4 route progress 32.10% vs short-history 70.38% in the specified matched analysis. These figures are historical evidence reproduced from summary CSVs in `Prior_V5_Context/`, not new V6 trials. No test observations or individual test labels were opened for V6 development.

## Suggested paper wording

> In a matched development study, extending the existing 69-feature recurrence predictor with 39 causal sensor-health interaction and quality-trend features increased mean average precision from 0.4114 to 0.4193 across three training seeds. Equal-target-budget and shuffled-peer controls provided complementary evidence that data composition and synchronized sensor histories contribute to prediction. A restoration-oriented risk head achieved AP 0.4434 on a separately defined action-risk target population. Exploratory replay showed improved availability and reduced fallback, but unsafe-trust non-inferiority at the parent and fault-domain levels was not established. These results support further independent validation of history-aware fault prediction and risk-based restoration under controlled fault injection, rather than a claim of established closed-loop safety superiority.

Do not report V6 as having been evaluated on the V5 independent test. Do not claim improved vehicle route completion, collisions, real-world safety, calibrated probabilities in every domain, or superiority over the published Dynamic Simplex architecture. The archived comparator is only Dynamic Simplex-inspired unless the original architecture has been faithfully reproduced and validated. A new independent matched experiment remains necessary for a strong paper with a recovery efficacy claim.
