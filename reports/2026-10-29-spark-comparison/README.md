# Spark inference study: 29 October 2026

Open [dashboard.html](dashboard.html) in a normal browser. It works as a single offline file. GitHub shows source, so download the file first. The comparison contains 76 rounds from 24 source records across 13 approaches.

The default view compares the same eight different Hermes histories, fitted to complete message prefixes of about 114k–118k tokens. Each eight-request round reports 934489 API input tokens. Each request has an output limit of 256 tokens. The older full-history TensorFold comparison has a separate workload group and a 2048-token output limit.

| Measured condition | First token, median | Total, median | Prompt reuse |
|---|---:|---:|---:|
| Selected single GPU24, cached repeats | 2.78–2.81 s | 16.35–19.68 s | 99.27–100% |
| Two-node LMCache/SSD, cached repeat | 3.42 s | 22.73 s | 98.66% |
| Two-node LMCache/SSD, after restart | 4.84 s | 21.17 s | 98.66% |
| Previous single GPU10/CPU8/SSD, cached repeat | 5.89 s | 30.93 s | 98.19% |
| New single GPU20/CPU4/SSD, after restart | 126.20 s | 146.33 s | 71.52% |

The selected GPU24 mode does not retain conversation cache after unload. The tested cold round took 253.36 s to the first token and 351.84 s total. The two-node restart took another 420.19 s before the measured restore requests. These are different costs.

All 24 final GPU24 requests passed. Minimum available Spark01 RAM was 10.377 GiB. Spark02 retained over 114.76 GiB. The initial setup had a controlled RAM-floor stop, a contained configuration-helper OOM, and a PyTorch allocation-cap failure. The final benchmark had no host OOM increase or preemption. See [findings.md](findings.md) and the dashboard safety view for details.

`comparison.json` is the portable source for the dashboard. `comparison.csv` uses the same values. Missing counters remain null. Per-client records contain timings and counts, not prompt or answer text. `configurations.json` records exact model/image identities and the selected cache capacities.

To regenerate the HTML:

```sh
python3 -m sparkbench dashboard reports/2026-10-29-spark-comparison/comparison.json \
  --output reports/2026-10-29-spark-comparison/dashboard.html
```

To regenerate normalized metrics from the private raw archive, populate the ignored `raw/` paths in `study-manifest.example.json`, then run `sparkbench compare --manifest ... --output ...`. Raw files and prepared history hashes are not published in Git. Source-file hashes in the portable report identify the input records; they are not private-message hashes.

The script reuse review is in [docs/script-reuse.md](../../docs/script-reuse.md). Browser checks cover cache conditions, metrics, workload separation, individual requests, failed rounds, mobile widths, dark mode, and offline loading. Python checks cover privacy, corpus identity, missing versus zero counters, cache capacity, memory guard commands, and stage failures.
