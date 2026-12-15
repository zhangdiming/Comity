# Comity

Research code for **Comity: GPU Yielding and the Co-Tenant Cost of Host-Pipeline Placement on a Unified-Memory SoC**.

The experiments measure how image preprocessing and GPU yielding affect an inference service and a periodic or best-effort co-tenant on one Jetson Orin Nano Super. The repository contains source code. The companion dataset contains the measurements, experiment plans and reference outputs.

## Reproduce the R32 results offline

Use a fresh checkout on Linux with Python 3.11 or later and unzip. The verification path uses the Python standard library and runs on a CPU. Download `Comity-R32-data.zip` from the companion dataset and leave it outside the checkout. Run these commands in the directory containing `verify.py`, adjusting the archive path as needed.

```sh
unzip -q ../Comity-R32-data.zip
python3 -B verify.py
```

The archive adds `metadata/`, `code/results/`, logs, the two R32 trace directories and figure inputs. The verifier checks the source and data manifests, runs the R31 and R32 tests, and compares three regenerated JSON outputs byte for byte with their reference files.

| Output in code/results | What the check reconstructs |
| --- | --- |
| r32_choices.json | Static choices from earlier same-account runs |
| r32_sensitivity.json | Model and neighbour sensitivity from the admission records |
| r32_audit.json | Gate and transfer results from all 126 cross-account windows |

To check every trace digest and repeat the earlier admission analysis from the raw records, also download `Comity-R32-traces.zip`. Use a ZIP64-capable extractor.

```sh
unzip -q ../Comity-R32-traces.zip
python3 -B verify.py --full
```

The extended check compares the raw admission audit with `r31_audit.json` and the raw sensitivity analysis with `r32_sensitivity.json`. Read `metadata/README.txt` for field definitions and `code/results/r32_replication.txt` for the individual commands and table mapping. Run the checks before changing code or regenerating results. The manifests describe this release. Historical checksums in experiment plans refer to the measurement tree.

## Source guide

All paths in this table are relative to `code/`. Earlier scripts use EdgeAdaRT as the working name for Comity.

| Area | Entry points |
| --- | --- |
| Service and workload | `edgert.py`, `run.py`, `cotenant*.py`, `charac*.py` |
| Yielding and placement | `yieldrt11.py`, `busytrack.c`, `controllers_yield10.py`, `fixed_design.py` |
| Admission | `calib_r30.py`, `scenario_r30.py`, `audit_r30.py` |
| Separate accounts | `r32_neighbor.py`, `r32_followup.py`, `r32_transfer.py` |
| Analysis | `r32_select.py`, `r32_sensitivity.py`, `audit_r32.py`, `analyze_*.py` |
| Figures and tables | `paper_figures*.py`, `gen_*tables.py`, `../figures/src/*.tex` |

The optional `train/dl_cwd.py` script downloads and splits CottonWeedDet12. It uses Hugging Face Hub, NumPy and OpenCV. Model exports, hardware measurements and figure generation require additional software and inputs. The release excludes full image collections, trained weights, TensorRT engines and compiled libraries.

## Board experiments

The board ran Jetson Linux R39.2.1 or R39.2.2, Python 3.11, TensorRT 11.4, CUDA 13, CuPy 14.2, nvImageCodec 0.9 and OpenCV 5.0. The plans record the settings for each experiment. Build native components from the `code/` directory on the target board.

```sh
gcc -O2 -shared -fPIC -pthread busytrack.c -o libbusytrack.so -lm
gcc -O2 -pthread memhog.c -o memhog
```

Use a dedicated board and a separate working copy for new measurements. Review the original launchers first. They assume a local environment under `~/edgeadart`, specific account and service names, clock controls, local models and input files. Some queues stop processes, change services or overwrite results. The MPS fault demonstration intentionally triggers a GPU fault. Keep these launchers off shared machines. Offline verification runs none of them.

For the two-account protocol, consult `code/results/r32_plan.txt`, `r32_transfer_plan.txt` and `r32_replication.txt` in the same results directory. A rebuilt library can have a different hash from the original Jetson binary. Timing varies with workload and clock state.
