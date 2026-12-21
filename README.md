# Distributed training for direct preference optimisation

This benchmark compares five training configurations for TinyLlama on a dual-T4 system. The table reproduces the saved output of [Dpo.ipynb](Dpo.ipynb).

| Configuration | Peak allocated memory (GiB) | Elapsed time (s) | Samples/s |
|---|---:|---:|---:|
| STANDARD | 2.48 | 336.79 | 2.67 |
| FSDP | 2.91 | 517.47 | 1.74 |
| ZERO2 | 3.62 | 242.60 | 3.71 |
| ZERO2_OPTIM | 3.62 | 208.76 | 4.31 |
| ZERO3 | 4.20 | 1097.17 | 0.82 |

Tuned ZeRO-2 recorded 4.31 samples/s, compared with 2.67 for standard training. Peak allocated memory reported by the process increased from 2.48 to 3.62 GiB.

## Interpreting the comparison

The standard run used Python, FSDP used two Accelerate processes and DeepSpeed used a two-GPU launcher. ZeRO-3 also used a smaller per-device batch. These differences prevent attributing the throughput gap to sharding alone. The memory statistic comes from the reporting process and does not sum usage across devices.

## Inspecting and repeating the benchmark

Open the notebook and inspect the final table without executing the training cells. To repeat the benchmark, first review the package changes in the first cell. Use a disposable dual-GPU notebook environment with the expected Kaggle working directory. The notebook generates configuration files, launches each training run and summarises the measurements.

A follow-up comparison should record effective global batch size, memory on each rank and variation across repeated runs.
