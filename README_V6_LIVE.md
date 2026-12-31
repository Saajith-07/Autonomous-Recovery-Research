# V6: development gate resolved; fresh matched CARLA trial preparation

## What was completed

The V6 action-risk model and sensor-specific recovery configuration have been tested using only the existing 224 development episodes (16 parent trajectories). A restricted per-sensor safety search found no candidate. An exhaustive search of 150 configurations for each of three sensors (3,375,000 combinations) applied the previously defined aggregate, parent-level, fault-domain and efficiency constraints without weakening them. 463 combinations met the additive safety/withholding/premature constraints, and 29 met the complete ten-condition gate. The final rule selected the qualifying candidate with the greatest reduction in fallback frames (then fewer premature restorations, fewer withheld frames, and higher normal availability). This selection is **exploratory development optimization, not preregistered independent evidence**. Do not tune on the new final test.

| Metric | Frozen V4 | V6 selected (OOF calibrated development) | V6 selected (full-development frozen calibrator, apparent performance) |
|---|---:|---:|---:|
| Normal availability (%) | 54.2965 | 56.1815 | 56.1670 |
| Fallback (%) | 13.7809 | 12.2039 | 12.1622 |
| Unsafe trusted sensor frames | 3293 | 3170 | 3169 |
| Healthy withheld frames | 92469 | 81975 | 81899 |
| Premature restorations | 445 | 445 | 445 |
| Evaluable restorations | 2779 | 2855 | 2859 |
| Premature restoration rate (%) | 16.0130 | 15.5867 | 15.5649 |
| All original ten recovery conditions | Reference | Passed | Passed |

The parent-level and fault-domain unsafe trust conditions are now met in this development replay. The premature restoration count is unchanged. The 5,000-draw paired parent bootstrap gives availability +1.89 pp [0.61, 3.47], fallback −1.58 pp [−2.92, −0.64], unsafe trust −0.153 per 1,000 sensor-frames [−0.229, −0.074], and premature rate −0.43 pp [−1.26, 0.41]. All intervals are exploratory and conditional on selected policies. The frozen full-development calibrator was fit to the same development set, so its apparent replay is not an independent test.

The online 108-feature implementation exactly matches batch features, raw probabilities and recovery decisions on 9,600 recorded development frames, eight episodes. CPU median 1.34 ms, p95 1.95 ms for feature computation and action model inference, excluding IPC, calibration and CARLA. All six comparison workers pass a 180-observation synthetic CPU technical smoke test each. All schedules and original artifact hashes are frozen. **No new live CARLA trials were executed here.** CARLA runtime and GPU unavailable in this environment. The obstacle layer and simulator API integration are prepared and syntax-checked, but remain unverified in live CARLA, so run the technical pilot on the GPU laptop first. Do not claim vehicle-level improvements from this package until live outcomes are available.

## Package folders

Merge `Scripts/v6_live`, `Configs/v6_live`, `Models/v6_live`, `Results/v6_live`, and `requirements_v6_live.txt` into a COPY of the latest V5 Extended project. Do not overwrite older study versions. The package includes the actual V6 model and its frozen configuration and calibrator. All new results remain under `Results/v6_live`. It does not duplicate the previous project's baseline checkpoints or datasets.

- `Results/v6_live/development_gate`: new optimization and paired CI evidence, selected policy and feasible candidate table; earlier restricted search explicitly labeled.
- `Results/v6_live/streaming_verification`: exact batch-stream parity results.
- `Results/v6_live/cpu_smoke.json`: all six workers tested on CPU.
- `Results/v6_live/protocol`: planned pilot (6 trials) and final (48 independent scenario seeds × 6 policies = 288 trials), frozen synthetic fault schedules and old/new protected hashes. 24 final scenarios include a stationary obstacle with a deterministic clearing step. Exact prior route hashes are excluded during route generation; new seeds and exact-route exclusions do not guarantee no geometric overlap. Fault families include healthy controls, isolated dropouts, recurrent degradation, asynchronous cascades, persistent degradation and mixed shared bursts. The simulator runner freezes route geometry at first trial of a scenario, and later arms must reproduce it. The comparators are fixed rule, short history, frozen V3 fallback-aware reference, frozen V4, a V5 calibrated recurrence threshold reference, and V6 sensor-specific policy. **V3 is a reference/inspired supervisory method, not the original Dynamic Simplex system.**
- All vehicle arms use a common waypoint controller and a common simple LiDAR/radar range-based hazard brake. This tests the supervisory framework under controlled simulated sensor corruption and a shared limited ranging controller; it does not demonstrate a full perception-based AV controller or safety certification. CARLA weather and physical simulation are used in new trials; quality corruption is injected via masking/scaling/thinning, not validated physical weather failure statistics. No public traffic simulation or pedestrian behavior is modeled in this protocol. The V6 comparison runner cannot establish original Dynamic Simplex superiority until original artifacts and a matched execution adapter are obtained and validated.

## GPU laptop execution — WSL Bash

Keep the original V5 Extended archive and results. Download this ZIP, extract it into a **copy** of the actual project root (the folder containing `Scripts`, `Models`, `Datasets` and `Configs`). Do not extract into a new empty project. For example, adapt the paths to your machine:

```bash
cd ~/Autonomous_Recovery_Research
# Use the actual Windows Downloads path for your GPU laptop, or a Linux path.
python -m zipfile -e /path/to/V6_Recovery_Live_Validation.zip .
# New research process isolated from CARLA's original Python 3.7 runtime:
micromamba create -n v6live -c conda-forge python=3.12 pip -y
micromamba run -n v6live python -m pip install -r requirements_v6_live.txt
export V6_RESEARCH_PYTHON="$(micromamba run -n v6live python -c 'import sys; print(sys.executable)')"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 LOKY_MAX_CPU_COUNT=2
# Verify checkpoint hashes and every comparison worker before running simulation.
"$V6_RESEARCH_PYTHON" Scripts/v6_live/smoke_cpu.py
```

The protected file checks deliberately stop if the older V5 artifacts do not match. Do not bypass the hash checks. Diagnose version mismatches. If the root differs but source files are equivalent, use a fresh pre-test copy and re-freeze the protocol **before** any live trials; do not regenerate or edit the protocol after seeing outcomes. Start CARLA 0.9.10 on the GPU laptop the established way and activate the existing working `carla37` environment. If present, your original `tools/activate_carla.sh` sets the project path, PYTHONPATH, library path and `WIN_HOST`. Otherwise use the established connection setup. Preserve the V6 research Python path exported above. Check connection:

```bash
source tools/activate_carla.sh
# If the GPU simulator uses a different host, set WIN_HOST to its reachable address.
python -c 'import carla,os; c=carla.Client(os.environ["WIN_HOST"],int(os.environ.get("CARLA_PORT","2000")));c.set_timeout(10);print(c.get_server_version());assert c.get_server_version()=="0.9.10"'
python -u Scripts/v6_live/run_trials.py --phase pilot
```

Send `Results/v6_live/trials/pilot_verification.json` and `pilot_summary.csv` for review. The pilot is a technical gate, not a study result. Do not change model thresholds after pilot outcomes. If a purely technical simulator bug needs correction, archive the original frozen protocol, document the amendment and create a new frozen pre-final protocol before any final evidence. The runner records collisions and poor route progress as outcomes, not as technical failures; failed technical runs are preserved and require investigation. After a successful technical pilot, run the fixed final plan (batch option allows pausing; all 288 planned trials required):

```bash
python -u Scripts/v6_live/run_trials.py --phase final --max-new-trials 12
# Resume the same command until all 288 are complete, or omit --max-new-trials.
"$V6_RESEARCH_PYTHON" Scripts/v6_live/analyze_trials.py
```

The analysis verifies completed matched traces, includes all technical successes irrespective of outcomes, computes paired parent-level intervals and exact paired collision tests, and evaluates action-risk prediction on identical new fixed-rule telemetry for all frozen heads. Select safety noninferiority margins and a multiplicity strategy with the guide *before* inspecting final trial results. Report all adverse outcomes. The study is intentionally not configured to automatically declare superiority. Live route progress, route completion, collisions, fallback, unsafe trust, premature restoration and communication latency are evaluated only after actual runs. Runtime depends on CARLA GPU and hardware; no time guarantee.

## Original Dynamic Simplex: separate reproducibility requirement

Official source: https://github.com/BaitingLuo/Dynamic_Simplex (Luo et al., ICCPS 2023, DOI 10.1145/3576841.3585934). Existing project source audit documented commit `cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb` and missing required LbC performance-controller checkpoint `epoch=24.ckpt` (the repo describes installing the weights as `model.ckpt`) and VAE checkpoint `VAE_Interpolation_1000_3.pth`. Latest source review did not resolve their accessibility. Do not substitute arbitrary similar checkpoints or call a heuristic reference the published original. The authors/authorized owner must provide or authenticate the exact weights, architecture/configuration, environment and compatibility. Use `Scripts/v6_live/audit_original_simplex.py --repo /path/to/original --lbc /path/to/checkpoint --vae /path/to/checkpoint` to record availability and hashes; the script never loads them. Then validate the original execution and construct a genuinely matched comparison (common CARLA version, route/task/fault criteria, and clear controller differences). This is separate from the frozen V6 supervisory benchmark. The full original Dynamic Simplex execution has not been established and is not in the six-policy trial runner. No claim of originality or superiority over it is valid yet.

Suggested author inquiry (send yourself to the verified corresponding author or official repository issue):

> We are reproducing the 2023 ICCPS Dynamic Simplex evaluation for an academic autonomous-vehicle sensor-recovery study. Could you please share an authorized download for the exact Learning by Cheating performance-controller checkpoint and VAE checkpoint used at commit cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb, and confirm their expected checksums, model locations and environment? We plan to cite the original paper and distinguish exact reproduction from adapted baselines. Thank you.

No message has been sent. If exact artifacts remain unavailable, the defensible paper claim is that V6 improves specified measured quantities over reproducible matched supervisory references, not that it beats the original Dynamic Simplex. A strong paper is still possible with a transparently scoped contribution.
