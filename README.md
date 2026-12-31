# Multi-Sensor Reliability Framework for Trustworthy Autonomous Vehicle Perception

**Autonomous Recovery Research — V5 Extended and V6 research evidence**

This initial public repository contains the source and selected summary evidence for the simulation-based camera, LiDAR and radar recurrence-prediction and risk-aware restoration framework developed at Vignan's Lara Institute of Technology and Science, Vadlamudi, India.

## Research objective
Estimate the risk of recurrent faults after observable recovery, then use sensor-specific thresholds and healthy dwell intervals to control sensor readmission. The supervisor quarantines detected faults; the number of quarantined sensors determines normal, degraded or fallback operation. Models use current and historical observations only.

## Selected verified research findings

| Evaluation | Comparator | Proposed | Interpretation |
|---|---:|---:|---|
| Independent V5 prediction AP | V4: 0.4031 | V5: 0.4179 | +1.48 percentage points, paired 95% CI 0.56–2.30 |
| Independent V5 AUROC | V4: 0.5844 | V5: 0.5953 | Modest discrimination improvement |
| Retrospective synthetic stress replay AP | Short history: 0.4660 | V5: 0.5702 | Reuses the previously evaluated 30 V5 test parents |
| V6 development normal availability | V4: 54.30% | V6: 56.18% | Development-only replay |
| V6 development unsafe trusted sensor-frames | V4: 3,293 | V6: 3,170 | Injected-fault proxy, not driving safety |

V5 independent prediction uses 30 CARLA trajectories and 270,433 matched targets. V6 extends the 69-feature predictor to 108 inputs and investigates action risk, calibration and sensor-specific restoration. The larger feature set and V6 restoration policy perform worse on some stress outcomes. V6 independent final closed-loop results are not included or claimed. The original Dynamic Simplex system was not fully reproduced; the reference is a separately implemented inspired baseline.

## Scope of this initial GitHub release

This release includes research source, configuration, tests, recorded summary metrics, statistical intervals, the primary dashboard and the frozen V6 protocol. Large telemetry datasets, full prediction arrays, some historical checkpoints and raw frame-level traces are not yet hosted here. Reproducing training, stress replay or the complete simulator benchmark requires the corresponding archived datasets and checkpoints. The repository is not a complete reproduction archive. Original private archives and hashes have not been changed. The unpublished conference manuscript is intentionally excluded.

## Repository layout

- `Scripts/`, `Configs/`, `Tests/`: original training, preprocessing, recurrence and supervisor implementations, plus the frozen V6 live runner.
- `Datasets/`: scaler metadata required by the frozen protocol. Recorded telemetry and derived label arrays are not in this initial repository.
- `Models/`: selected checkpoint metadata and frozen runtime model files (other historical and CPU experiment checkpoints are not included).
- `Results/`: selected aggregate metrics and confidence intervals, protocols and V6 development/streaming verification.
- `Dashboard/`: Streamlit research interface. The public V5 Extended page omits private manuscript downloads; no prediction model has been changed.
- `Experiments/V6_CPU/`: V6 CPU control source and selected result tables.
- `Experiments/Synthetic_Stress/`: offline stress replay code, frozen protocol and summary metrics.
- `Experiments/Equal_Budget_Peer_Controls/`: V5 equal-budget, multiple-seed and shuffled-peer control code and evidence. These are post-hoc controls using previously evaluated parents.
- `README_V6_LIVE.md`: CARLA 0.9.10 verification and live-run protocol.

## Start the offline dashboard

From this repository root, use an isolated Python environment:

```bash
python -m pip install -r V5_Extended_Dashboard_Requirements.txt
python -m streamlit run Dashboard/v5_extension/app.py --server.port 8506
```

Open http://localhost:8506. No simulator is required for the recorded analytics view. The private manuscript is intentionally not included.

## Reproduce CPU stress evaluation (requires the separately archived dataset and model checkpoints)

Use Python 3.12 and the pinned requirements in `Experiments/V6_CPU/requirements.txt`. From the repository root:

```bash
python -m pip install -r Experiments/V6_CPU/requirements.txt
python Experiments/Synthetic_Stress/run_stress.py --root . --v6models Experiments/V6_CPU/Results/v6/development --out Results/stress_reproduction
```

See the experiment-specific README files for interpretation and source hashes. Preserve original evidence when rerunning. V5 equal-budget training expects a new output directory; run `python Experiments/Equal_Budget_Peer_Controls/run_controls.py --root . --out Results/equal_budget_reproduction`.

## Live CARLA experiments

Follow `README_V6_LIVE.md` to install the separate Python research and CARLA 0.9.10 environments. The archived V6 source and its frozen inputs are preserved. This package is not a record of the remaining Colab trials or subsequent runtime compatibility amendments. Retain any prior technical failures, freeze the final protocol before evaluation, and do not claim completed live comparisons until all results are verified.

## Publication scope and attribution

Research code and evidence are provided for inspection. The unpublished manuscript, copied third-party documentation, literature acquisition caches, environment logs and bulk older frame-level JSONL traces are not included in this public distribution. Some historical full-archive audits require those separate original archives; their prior reports do not establish that every source trace is present here. Do not interpret a development-only result as safety certification or guarantee of real-world safety. Third-party software, CARLA and cited methods remain subject to their own terms. No new software license is assigned without the authors' approval.

The public distribution also replaces a local-only Downloads path in the literature helper with the current user home directory.
