# Amendment 1 (2026-12-14)

Written on 2026-12-14 and filed as an update to the OSF registration [osf.io/gx3zn](https://osf.io/gx3zn/) (version 2, approved 2026-12-15 04:10 UTC), before any replication data was collected. Version 1 stays visible on OSF for comparison.

1. **Turbo disabled.** The Balanced power plan is kept, with processor boost mode "Disabled" and maximum processor state 99% on AC. This departs from the original sessions, which ran with turbo on. The replication result is reported as obtained with turbo off.
2. **Frequency and temperature logged.** CPU frequency (Windows performance counters, 1 s) and CPU package temperature (HWiNFO64, 2 s) are logged for the whole attempt and aligned to the energy windows by timestamp. This is a diagnostic only. If the log shows the CPU running above base clock during measured blocks, the verdict block states "turbo not held". The verdict calculation, the 10% stability rule and the attempt rule are unchanged.
3. **Background activity paused.** Defender scheduled scans, Windows Search indexing and Windows Update are paused for each attempt, and their state is recorded. Real-time protection stays on.
4. **Reporting.** The DRAM domain reads zero on this platform, so memory-bound families (embeddings especially) may be undercounted, and this is flagged next to the results. A runtime + bytes model is added to the H2/H3 comparison as exploratory, not confirmatory.

Items 1 to 4 were suggested by Sebastian Kiss (independent AGI researcher) on 13 and 14 December 2026. No code, configuration or hypothesis changes: the pinned digests in [`OSF.md`](OSF.md) and in Section 11 of the protocol are unchanged.
