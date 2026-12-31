# Kinematic digital twin and CUSUM for drop-off and obstacle detection on a low-cost quadruped

Code, run plans and result tables for the term paper *Simulation-Based Kinematic Digital Twin Prototype and Sequential Change
Detection for Drop-Off and Obstacle Hazards of a Low-Cost Quadruped with a Single Time-of-Flight Sensor* (BLMU7620 Digital Twin
Systems, Istanbul University-Cerrahpaşa).

A walking 8-DOF quadruped looks at the ground ahead with one ToF beam tilted 45° down. A kinematic twin predicts the
reading from the commanded joint angles, a clipped CUSUM on the residual raises the alarm, and a height estimate decides
between stopping and stepping down or up. The "physical" robot is simulated in NVIDIA Isaac Sim 5.1.0; **no real robot is
in the loop**.

- Raw data (1349 time series, 476 MB): <https://www.kaggle.com/datasets/mahmutkucukakyuz/quadruped-tof-drop-off-detection-isaac-sim>

## Reproduce the tables (CPU only)

Needs Python 3.12 (tested with 3.12.10 on Windows 11), no GPU and no Isaac Sim.

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt     # Linux/macOS: .venv/bin/pip
```

Download the Kaggle dataset and copy its `data/P1_basamak_ts_*.csv` files into `data/`. The run tables
(`data/*_runs.csv`), `plans/` and `config/` are already in this repository. Then:

```bash
python scripts/reproduce.py                 # everything, about 95 min of run time in our test on a busy 16-thread desktop (runs one evaluation at a time)
python scripts/reproduce.py --only main     # Tables IV and V only
python scripts/reproduce.py --check-only    # compare an existing out/ again
```

New files go to `out/`. At the end the script compares `out/` value by value with `results/` (the files behind the paper)
and with numbers typed from the paper. The groups depend on each other: `terrain`, `closed` and `figures` need `main`;
`closed` also needs `obstacle`, `terrain` and `noise`; `figures` needs `obstacle` and `terrain`.

## Which script makes which table or figure

| Paper | Script (group of `reproduce.py`) | Output |
|---|---|---|
| Table I (parameters), Table II (rules) | constants in `scripts/isaac/scenarios3/P1_basamak.py`; thresholds from `p1_evaluate.py` (`main`) | `metrics.json` → `thresholds`, `cusum` |
| Table III (recorded runs) | `plans/*.json`, `data/*_runs.csv` | – |
| Table IV (stop decision), S1/S2 columns, McNemar tests | `p1_evaluate.py` (`main`) | `eval_fren_kin/table.md`, `metrics.json` |
| Zero-false-stop criterion | `p1_evaluate.py --thr-mode zfa` (`main`) | `eval_zfa_kin/` |
| Table V (descend-or-stop), height errors | `p1_evaluate.py` (`main`) | `eval_fren_kin/table_inis.md`, `inis.json` |
| Mounting-angle split | `p1_extra.py` (`main`) | `eval_fren_kin/sensitivity.md` |
| Table VI (raised blocks, S3) | `p1_evaluate.py --direction up` (`obstacle`) | `eval_up_kin/`, `eval_up_kin_zfa/` |
| Table VII (bumps, S4), ramps, residual spreads | `p1_evaluate.py --test-split …`, `p1_terrain_summary.py` (`terrain`) | `eval_zemin_*/`, `zemin_ozet.md` |
| Distance-dependent noise | `p1_noise_dist.py`, `p1_evaluate.py` (`noise`) | `eval_noised/` |
| Landing test, climbing limit | `p1_inis_analiz.py`, `p1_cikis_analiz.py` (`sweeps`) | `eval_inis/`, `eval_cikis/` |
| Closed-loop verification (133 + 480 + 20 runs) | `p1_validate*.py` (`closed`) | `validation_*.json`, `eval_*/validation*.json` |
| Fig. 3, Fig. 4 | `p1_paper_figs.py` (`figures`) | `figures/fig_example_run.png`, `fig_height_estimate.png` |
| Fig. 5, Fig. 6 | `p1_obstacle_fig.py`, `p1_terrain_fig.py` (`figures`) | `figures/fig_obstacle.png`, `fig_terrain.png` |
| Fig. 1 (Isaac Sim scenes) | not included: needs recorded frames and the robot model | – |
| Fig. 2 (pipeline), Table VIII (literature) | in the LaTeX source of the paper | – |
| Walking speed 15.7 mm/s | `scripts/isaac/walk_test.py` (Isaac Sim) | `results/isaac_walk.json` |

Rule names in the code and in the paper: `B_fw` firmware rule, `*_k2` two consecutive blocks, `CUSUM_B` / `CUSUM_D`
without / with the twin, `CUSUM_D_h` = CUSUM + height at the alarm, `CUSUM_*_h_bekle` = `CUSUM_*_h_wait` (one gait cycle
later), `CUSUM_A` the exploratory online re-alignment.

Code comments, file names and labels are partly Turkish. A glossary of the labels and a description of every data column is
in the README of the Kaggle dataset.

## Re-running the simulation

This part needs an NVIDIA RTX GPU, **Isaac Sim 5.1.0** (pip package `isaacsim`, Python 3.11, separate environment) and
the robot description. **The robot description (URDF, meshes, USD) is not in this repository**, so the simulation cannot be
re-run from it as is. Expected files: `urdf/quadruped.urdf` (with its meshes) or `usd/quadruped.usd`.

```bash
set OMNI_KIT_ACCEPT_EULA=YES                                   # only after reading NVIDIA's licence terms
python scripts/isaac/import_urdf.py                            # URDF -> usd/quadruped.usd
python -u scripts/isaac/walk_test.py --headless                # gait check
python -u scripts/isaac/scenarios3/P1_basamak.py --plan plans/plan_main.json --headless
python -I scripts/isaac/scenarios3/P1_basamak.py --selftest    # twin geometry only, no Isaac Sim needed
```

- Results go to `out/sim/`, a plan continues where it stopped, and only one Isaac Sim process should run at a time.
  Evaluate them with `p1_evaluate.py --runs out/sim/plan_main_runs.csv --plan plans/plan_main.json --ts-dir out/sim …`.
- Closed-loop plans need the detector parameters: `--params` with `results/eval_fren_kin/demo_params.json` and
  `--h-safe 23` for `plan_val3` and `plan_cl_noised20`; `results/eval_fren/demo_params.json` and `--h-safe 23` for `plan_val2`;
  `results/eval_up_kin/demo_params.json` and `--h-safe 12` for `plan_val4_up`;
  `results/eval_zemin_rough10s/demo_params.json` and `--h-safe 23` for `plan_cl_s4_all`. `plan_val` uses `--stop-mode anlik`.
- Terrain plans read `out/sim/P1_basamak_beam.json`; copy it from `data/` or run a flat plan first.
- The drop-off runs of 6 December used a noise sequence of 2840 frames; the current script uses 3679. To get the same
  corrupted readings, use `plans/plan_main_rear.json` (`nf_noise` = 2840), not `plan_main.json`.
- The scripts start Isaac Sim with Vulkan off (Direct3D 12) because the Vulkan backend crashed on the test machine.

After the paths were made relative, these simulation scripts were only syntax-checked (and `--selftest` was run); they were
not run again in Isaac Sim.

## Known limitations

- Simulation only. The robot and its twin share one geometry, so agreement between closed-loop runs and the offline
  evaluation shows consistency within the simulator, not with a real robot.
- The rate and form of the corrupted readings are assumptions. The noise levels follow values published for other sensors
  (Komarizadehasl et al., *Applied Sciences* 12(6), 3186, 2022, Table 3), not our own measurements.
- One gait, one speed (15.7 mm/s), one sensor pose. The twin assumes flat ground; on 10 mm bumps it loses most of its
  advantage.
- After a descend or climb decision the detector is not re-armed.
- The check of the URDF against 224 firmware foot positions (0.48 mm RMS) needs the URDF and the firmware and cannot be
  repeated from this repository.
- `config/gait_forward.csv` is the exported gait of the robot's firmware; the generator is not included.

## Folders

```
config/    gait (joint targets, 20 ms per row)
plans/     one JSON per experiment: seed, step height, start distance, noise, delay, mounting error, split
data/      *_runs.csv (one row per run); time series from Kaggle go here
results/   tables behind the paper, results/figures the plots
scripts/   reproduce.py, analysis/ (CPU), isaac/ (Isaac Sim)
```

## Third-party software

Nothing third-party is redistributed here. The analysis uses NumPy (BSD-3-Clause) and Matplotlib (Matplotlib licence,
BSD-compatible). Isaac Sim is installed separately under NVIDIA's own licence terms.

## Licence and citation

Licence: no licence has been chosen yet, so all rights are reserved.
Citation: please cite the term paper named above.
