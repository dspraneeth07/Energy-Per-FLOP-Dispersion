# Results: JouleLedger

One folder per session. The primary session is `cpu-session-2`.

| Session | Summary |
|---|---|
| [`cpu-session-1`](cpu-session-1/) | CPU session 1: D_J = 93.6, reference CV 0.78, `INVALID_SESSION` |
| [`cpu-session-2`](cpu-session-2/) | CPU session 2, primary: D_J = 94.4, reference CV 0.16, `INVALID_SESSION` |
| [`gpu-session-1`](gpu-session-1/) | GPU session 1: D_J = 26, reference CV 0.25, `INVALID_SESSION` |
| [`colab-cpu-attempt-1`](colab-cpu-attempt-1/) | A Colab CPU run that stopped at hardware detection; no data |

All three measured sessions exceeded the preregistered 10% limit on the reference kernel's variation, so none gets a hypothesis decision. See [RESULTS.md](../RESULTS.md).

Each session records the commit its code ran from. Those identifiers were updated on 8 November 2026 when the repository history was consolidated; each still points to exactly the same source tree.

Part of [GAI-001](../README.md). Problem card: [GAI-001](../PROBLEM.md).
