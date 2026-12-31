# V6 CPU experimental evidence — 29 December 2026

**Project:** Multi-sensor Reliability Framework for Trustworthy Autonomous Vehicle Perception

This package contains actual results from newly executed, reproducible CPU experiments. It is a development research addendum, not an independent V6 test, not a finished deployment, and not a guarantee of publication. The original V5 archive remains unchanged. Training and validation observations and labels were checked against the supplied V5 Extended archive (1,011 source input hashes in `Audit/development_source_hashes.json`). Archive SHA-256: `fa8c4bc0246ceddd4c194297a0030cf49eed0a9c316b7721dd23cb0233e23ef0`. No prior independent test observations or targets were used in the new training, calibration or replay. The old test was already examined in earlier research; new development results cannot be called untouched confirmation.

## Contents

- `Results/v6/development/`: same-data 69 vs 108 feature models across seeds 42, 43 and 44; paired predictions, per-domain/sensor/fault-family metrics, confidence interval, 6 candidate recovery replays plus frozen V4, gates and checkpoints.
- `Results/v6/controls/`: equal-budget historical/mixed-motion models, target-local and shuffled-peer controls, parent pairing map, per-seed results, paired predictions and confidence intervals.
- `Results/v6/action_risk/`: action-risk target definition, two trained models, validation results and matched 12-policy replay, including five V4 threshold settings and seven new action-risk settings. Candidate probabilities for replay were calibrated out-of-fold using other development parents, not deployable frozen calibration.
- `Results/v6/step123_calibration/`: four calibration variants, out-of-fold scores, acceptance checks and verification from the earlier V6 calibration experiment. No variant met the screen.
- `Figures/`: editable vector PDF charts and PNG copies for the manuscript. Both describe development validation, not independent testing.
- `Scripts/`: executable experiments and postprocessing; `Audit/`: actual logs, source hashes and runtime; `Prior_V5_Context/`: prior, separate archived result summaries (not rerun as V6); `PAPER_RESULTS.md`: publication-oriented interpretation with exact values and limitations.

## Reproduction

Use a **fresh extracted copy** of the existing V5 Extended project with the original `Datasets`, `Models`, `Scripts`, and `Results/v5` folders. This evidence ZIP does not duplicate the CARLA or V5 datasets. It is not a replacement for the project archive. Save these new scripts in a separate directory, and choose a fresh output folder. On Bash/WSL or Linux, with Python 3.12 and the exact package versions in `requirements.txt`:

```bash
# Change these three paths to your actual locations.
V5=/path/to/Autonomous_Recovery_Research_V5_Extended_Final
E=/path/to/extracted_V6_CPU_Experimental_Evidence
R=/path/to/fresh_v6_results
python -m pip install -r "$E/requirements.txt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 LOKY_MAX_CPU_COUNT=4
python -u "$E/Scripts/run_v6_development.py" --root "$V5" --out "$R/development" --workers 4
python -u "$E/Scripts/run_v6_restoration_head.py" --root "$V5" --out "$R/action_risk" --workers 3
python -u "$E/Scripts/run_v6_controls.py" --root "$V5" --previous "$R/development" --out "$R/controls" --workers 4
python "$E/Scripts/recovery_uncertainty.py" --root "$R" --draws 5000
python "$E/Scripts/control_uncertainty.py" --root "$R/controls" --draws 200
python "$E/Scripts/make_figures.py" --root "$R" --out "$R/Figures"
# Calibration writes a new Results/v6/step123_calibration folder inside V5; run only in a fresh copy.
python "$E/Scripts/step123_calibration.py" --root "$V5"
```

Scripts refuse overwriting existing result directories. CPU RAM around 8–10 GB is recommended; use fewer workers if necessary. Archived V5 joblib models were generated with sklearn 1.6.1, whereas new fits used 1.8.0; the archived recurrence predictions were explicitly reproduced against the matched score file to rounding precision. New model-to-model comparisons use one common runtime. Load new joblib models only in a compatible environment and only from your trusted project package. A live V6 deployment pipeline, final calibrator and CARLA integration have **not** been implemented here. The new model files are research checkpoints, not deployable safety software.

## Experimental completion criteria

- Feature causality: extra-feature prefix unchanged when future observations are altered; 24 training and 16 validation parents disjoint. True and shuffled target-local features identical.
- Data-size control: both historical and mixed-composition training have 241,396 targets, same estimator and grouping weights. Historical has 12 parents, mixed has 24; this tests fixed target budget, not motion alone or fixed parent budget.
- Three seeds: the same target rows and model hyperparameters for each 69 vs 108 fit; seed variation reported. All scores are conditional on this archived development sample.
- Peer permutation: different parent, same split/corpus/fault family, time-aligned donor trajectories, same target trajectory. One fixed donor map; shuffled comparator introduces artificial data and dependencies. Its bootstrap is exploratory and conditional on that mapping.
- Action-risk: observable healthy with fault history, at least five healthy frames, a complete future horizon; positive if an injected fault is active now or an injected onset falls within next 20 frames. No future values used for model inputs. In contrast, the old recurrence target and eligibility are different.
- Recovery replay: all policies quarantine observable faults; exactly reproduced old baseline unsafe and fallback counts. The old replay metric counts future-onset premature restorations, while active-but-trusted frames are counted separately. 17 nonbaseline grid entries (including four alternative V4 settings) across two experiments; no new candidate met all ten recovery conditions. Compare against a matched benchmark, not just the most flattering threshold.
- The 200-draw AP intervals and 5,000-draw recovery intervals use domain-stratified paired parent bootstraps; they are exploratory and conditional on trained models. Training seed spread is separately measured, not fully integrated into population uncertainty. The prior independent V5 tests use different data; do not compare the new development AP directly to the old independent AP.

## Required fresh confirmation before a stronger recovery paper

1. Freeze the V6 feature implementation, prediction head, calibrator, thresholds and model selection rule **before** new test collection. Choose risk and non-inferiority margins with the guide independently of observed test outcomes. Do not weaken the gate merely to make a result positive.
2. Acquire new, parent-disjoint CARLA trajectories across unseen maps, weather, driving behavior and independently generated fault mechanisms; include simultaneous/cascading faults, persistent bursts and fault-free controls. Audit realistic actuator and sensor behavior. Keep all child fault variants from one parent on the same split.
3. Compare frozen V4, V5, V6 recurrence, V6 action-risk, no-history/short-history and a calibrated published-reference or transparently labeled Dynamic Simplex-inspired comparator on identical targets/routes/faults. Calibrate from development only; assess AP/AUROC, Brier against prevalence reference, ECE, lead time, fault-family results and paired parent CIs.
4. Implement online causal feature equivalence, sensor decision timestamps, and deterministic synchronization; verify replay/streaming equivalence and runtime latency. Run paired closed-loop trials under identical seeds, routes, traffic and injected disturbances. Measure collision counts/rates, route completion and route progress, unsafe trust, premature restoration, withheld time, fallback, decision latency. Report adverse outcomes; do not label replay improvements as closed-loop improvements.
5. Preserve full protocol and code/data checksums; prepare an anonymized reproducibility release that the institution and conference allow. No public deposition or DOI has been created here. Validate literature and IEEE format against the target conference, and report AI assistance according to its policy.
