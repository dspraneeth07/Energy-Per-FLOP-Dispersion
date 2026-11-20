# Colab CPU attempt 1, 2026-11-08

`experiment_executed_on_colab.ipynb` is the GAI-001 CPU notebook as it was executed on a Google Colab CPU runtime and saved back to the repository at 11:11 IST on 8 November 2026. It is kept exactly as saved.

## Outcome

The run stopped at hardware detection, in the second code cell, with:

```
FileNotFoundError: [Errno 2] No such file or directory: '/sys/class/power_supply'
```

Colab's Linux virtual machine has no `/sys/class/power_supply` folder, and `psutil.sensors_battery()` raises an error there instead of returning nothing. No measurement was attempted, so this attempt produced no data.

## Fix

`hardware.on_ac_power` now treats a missing power-supply folder as "not reported", and a test reproduces Colab's error to keep it that way. A Colab CPU run is still expected to report energy as `NOT_MEASURED`, because Colab does not expose RAPL. Its time and FLOP results are still valid.
