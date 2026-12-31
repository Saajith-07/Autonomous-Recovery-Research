# Supplementary synthetic-fault stress test (30 December 2026)

## Scope and interpretation
This is a completed offline replay study, not a new closed-loop CARLA experiment. All 30 previously evaluated V5 final parent trajectories were reused, with newly generated synthetic fault schedules. Parent identities did not overlap the archived development parents. Fixed models and fixed recovery thresholds were used. The protocol and hashes were recorded before scoring. The evaluation is retrospective, not a new independent confirmatory test. The original Dynamic Simplex architecture was not reproduced.

## Results
120 episodes, 144,000 frame records, 432,000 sensor-frame records, 256,315 eligible prediction targets (positive prevalence 0.359175). Each parent is represented in all four stress regimes. The V5 predictor AP was 0.570150 vs 0.563195 for V4 and 0.465974 for the short-history baseline. The V5-V4 AP difference was 0.006955 (95% paired parent-bootstrap CI 0.001108 to 0.012498); the V5-short difference was 0.104176 (0.093014 to 0.115184). These are conditional on the archived fixed checkpoint(s) and reused parents. No inference about training-data causal attribution is made.
The matched three-seed 108-feature expansion decreased mean AP from 0.556437 to 0.543896 (mean paired difference -0.012541, 95% CI -0.014621 to -0.010364). V5 improved relative to V4 on rapid dropout and staggered shared disturbances, but decreased on long dropout and gradual degradation. The frozen V6 recovery policy had 24.866% normal-mode availability, 50.978% fallback, 15,283 active injected-fault sensor frames trusted and 346/2,448 premature restorations. V4 had 25.458%, 50.565%, 15,285 and 244/2,194 respectively. V6 did not establish improved available and safe restoration under this stress test. The policies' availability is not matched. Unsafe trust is an injected-fault proxy, not collisions or driving safety. The bootstrap is descriptive/inferential conditional on these reused trajectories; no safety non-inferiority claim is made.

## Reproduce
Use the user's V5/V6 archived standalone project (with original recorded data, Scripts, Configs, Models), and the already trained V6 development checkpoints directory. Run:
```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u run_stress.py --root /path/to/archive --v6models /path/to/v6/development --out /path/to/new_output
```
The run used Python 3.12 and scikit-learn 1.8.0. It checks original frozen model/calibrator hashes, all 30 telemetry and report hashes, split membership, feature causality and exact replay agreement with online supervisors on the first parent in each regime. No archive files are edited.

## Files
- protocol.json: fixed specification, input hashes and seed.
- verification.json: completed experiment checks.
- prediction_metrics.csv: pooled, per-regime and 29-parent sensitivity metric tables.
- prediction_paired_ci.csv: 1,000 paired parent-bootstrap AP difference intervals.
- replay_summary.csv: all fixed policies, pooled and per-regime metrics and sensitivity.
- replay_episode_results.csv and replay_paired_ci.csv: paired outcome counts and V6 comparisons.
- schedule_manifest.csv: source parent and regenerated fault schedule digests.
- predictions.csv.gz: actual target-level labels and fixed checkpoint probabilities; parent and family integer indices map to schedule_manifest.csv (family index order in protocol.json).
- run_stress.py: runnable analysis script.
- run.log: actual program output.

The 29-parent sensitivity excludes the preidentified collision-limited V5 parent; main results include every parent. Do not use this package as evidence of new real-world or closed-loop safety performance.
