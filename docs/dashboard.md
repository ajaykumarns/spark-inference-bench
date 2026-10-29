# Compare runs and open the dashboard

The dashboard is one HTML file. It works offline in a normal browser. It has no external images, scripts, fonts, or data requests. It does not send inference requests or control the devices.

Open the saved [29 October comparison](../reports/2026-10-29-spark-comparison/dashboard.html). GitHub shows HTML source; download the file and open it in a browser. A local preview also works:

```sh
python3 -m http.server 8871 --bind 127.0.0.1 --directory reports/2026-10-29-spark-comparison
# Open http://127.0.0.1:8871/dashboard.html
```

## Build another comparison

Copy `examples/comparison.example.json`. Set each source path relative to that manifest. Give each approach a label and recorded settings. Mark workload groups separately when inputs or output limits differ. All labels, notes, settings, and events in this manifest must be suitable for sharing.

```sh
python3 -m sparkbench compare --manifest study.local.json --output reports/my-study
python3 -m sparkbench dashboard reports/my-study/comparison.json --output my-dashboard.html
```

`compare` writes JSON, CSV, and HTML from the same normalized values. `dashboard` can rebuild the HTML from the portable JSON without the original private results. The JSON export button includes all rows, not only the filtered view.

Raw results stay outside Git. The normalizer exports measured timing fields, token counts, selected runtime settings, counter changes, and memory. It omits request/response text, private profile names, endpoint URLs, corpus hashes, cache salts, and arbitrary exception strings. It does not copy a profile or a private manifest. Review your source metadata and manifest before sharing any report. Unknown custom node labels can still be identifying.

## Label cache conditions correctly

A `first-pass` is not automatically cold. A run with `cache-mode=observed` can reuse earlier state. The default label is `initial`. Add an explicit mapping when evidence establishes the condition:

```json
"conditions": {
  "first-pass": "cold",
  "repeat-1": "cached",
  "after-engine-restart": "restored"
}
```

Use `restored` for the first saved round of a separate restart test. Keep startup time separate from request time. A GPU-only mode cannot restore conversation cache after unload. Missing restore rows for that mode do not mean zero delay.

`identity_group` compares the complete ordered list of prepared request hashes in memory. A mismatch refuses the comparison. The exported report contains only the successful-check flag, not the history hashes. This check is stricter than equal token counts. Equal token counts alone do not prove equal histories.

The older investigation importer accepts `format: legacy-investigation` with `legacy_engine`. It reads the aggregate report and preserves failed rounds. Missing per-client records and counts remain unknown. Do not invent a per-client view from aggregate medians.

## Read the views

- **Latency:** Select first token, first visible text, first text/tool output, total response time, or generation rate. Each bar starts at zero. A range covers different round medians. It is not a confidence interval.
- **Cache and memory:** Compare reuse and available RAM on each device. Expand node-local LMCache counters. GPU block eviction, RAM chunk eviction, disk deletion, and preemption have different units and meanings.
- **Round details:** Check each round, failures, maximum delays, sampled running/waiting requests, and per-client timing when available. Restart and disk snapshots are separate evidence.
- **Recipes and safety:** Check weights, image, cache budget, MTP, graph coverage, setup failures, and measurement limits.

“Not measured” is not zero. In particular, missing GPU eviction counters do not prove that nothing was evicted. LMCache read chunks on two ranks must not be summed as unique conversation tokens. Disk bytes can be unknown even when completed SSD loads prove disk reuse.

## Saved study

The report keeps four groups separate: matched long histories, synthetic short probes, mixed image jobs, and the earlier longer TensorFold/LMCache investigation. The first group is the closest single-versus-dual comparison. It changes checkpoint, MTP, cache policy, and memory budget together. It does not isolate any one of those effects.
