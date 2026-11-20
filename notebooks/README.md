# Notebooks: JouleLedger

| File | Contents |
|---|---|
| `experiment.ipynb` | CPU edition: the full measured experiment with RAPL (33 cells) |
| `experiment_gpu.ipynb` | GPU edition: the same panel on CUDA with NVML board power (33 cells) |
| `GAI-001_JouleLedger_CPU_Research.ipynb` | Research notebook: walks through the CPU sessions, figures and statistics (33 cells) |

The notebooks call the package in [`src/jouleledger/`](../src/jouleledger/). Colab does not expose CPU energy counters, so a Colab CPU run reports energy as `NOT_MEASURED`; its time and FLOP results are still valid.

Part of [GAI-001](../README.md). Problem card: [GAI-001](../PROBLEM.md).
