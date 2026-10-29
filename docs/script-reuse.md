# Script review and reuse

The investigation produced many small host-specific scripts. The reusable test and analysis steps now live in this package. The original scripts remain in the private evidence archive. They are not copied into the package with private paths or runtime keys.

| Investigation scripts / operation | Reusable implementation | What is configurable |
|---|---|---|
| `bench*.py`, `long_test.py`, `gpu_test.py`, `selected_ramp.py`, `smoke_ramp.py`, `wait_then_long.py` | `sparkbench run`, `sparkbench qualify` | Profile, context, target clients, prompt/output budgets, repeats, input corpus, cache mode |
| `functional.py`, correctness parts of `gpu_test.py` | `sparkbench check`, qualification correctness stage | Model and gateway in profile; exact text, arithmetic, and tool-schema checks |
| `prepare_matched.py`, identity and fit checks in `gpu_test.py` | `sparkbench.corpus`, `qualification.prepare` | Whole-message prefix fitting, distinct histories, unchanged-history requirement, cache-fit requirement |
| `bench-short-hermes*.py`, short probe scheduling | `examples/short_probes.py` | Separate short/long corpora, background clients, output limits, start delay, repeats |
| SSD restart drivers | `run --allow-restart`, `qualify --allow-restart` | Explicit argv restart commands in local profile; no automatic deployment changes |
| `compare.py`, `build-vllm-comparison.py`, repeated result summaries | `sparkbench compare` | Labeled source manifest, explicit cache conditions, workload groups, identity groups |
| Dashboard generation | `sparkbench dashboard` | Any exported comparison JSON; one offline HTML file |
| `guard.py`, experiment RAM monitor | `sparkbench guard`, existing telemetry monitor | RAM floor, emergency floor, sample interval, duration, exact stop commands |
| Read-only host probes and before/after memory checks | `sparkbench inspect`, `node_probe.py`, per-round telemetry | Nodes, containers, cache roots, model path, memory floor |
| Cache inventories and retention scripts | Existing `sparkbench cache` commands | One allowlisted device ledger, inactive owners, exact cleanup plan |
| Numeric result export and private evidence collection | Comparison JSON/CSV for sharing; original collectors in private archive | Shareable metrics use an allowlist. Raw collectors remain private because paths, logs, and host policy differ. |
| `trial.py`, model launch scripts, cutover, manager/lease fencing, driver/image setup, rollback | Deployment tooling, not the benchmark package | These are service-specific mutations. Use Sparky and reviewed deployment recipes. The suite only measures the selected runtime. |
| Weight download and full-file verification | Model acquisition tooling, not a benchmark step | Public checkpoint/revision/digests are recorded in the study metadata. |

## Repeat the long-history qualification

Prepare a local profile and an external corpus. Keep `*.local.json`, private data, and raw `runs/` ignored. Start the intended model with deployment tooling first. Run the independent RAM guard in a separate service or terminal before a load test.

```sh
python3 -m sparkbench inspect --profile profiles/single.local.json
python3 -m sparkbench qualify \
  --profile profiles/single.local.json \
  --corpus private/matched-histories.json \
  --clients 1,2,4,8 \
  --prompt-tokens 120000 --output-tokens 256 --repeats 2 \
  --require-unmodified-histories --require-cache-fit \
  --output runs/single-qualified
```

`qualify` checks actual topology, context, MTP, optional expected runtime flags, and the memory floor. It checks distinct fitted histories and measured cache capacity when requested. It then runs correctness checks, a short synthetic load increase, and the different long histories at the target concurrency. A failed stage prevents later stages. It never executes returned tools. Its summary stores no private message text.

Use `--require-cache-fit` when the purpose is to hold the entire selected corpus in GPU cache. Omit it for a deliberate cache-turnover or SSD-offload experiment. It is not a universal requirement for serving long contexts. Token capacity is read from live cache metrics; it is not estimated from GPU bytes.

Use the same corpus, budgets, cache policy, and source revision for a paired comparison. The short ramp uses different synthetic histories and cannot prove capacity for the long corpus. By default qualification uses a fresh namespace and preserves it across repeats. `--cache-mode observed` retains supplied salts; its initial pass can already be cached. The exact output limit remains an upper bound, not a guarantee of equal generated lengths.

For two nodes, change the profile and context. The default example context is 262144. Client count remains configurable. Use a common 120000 prompt budget for a comparison with the single-node 131072 context. A full 256k capacity test is a separate workload.

Add `--allow-restart` only when the profile has reviewed `restart_commands`. Those commands must restart the intended engine and RAM cache while keeping SSD data. Startup is timed separately. The suite does not choose or install an engine.

## Independent memory guard

The suite's telemetry stops later rounds when memory is unsafe. It cannot stop an in-flight GPU engine. The separate Linux guard can send an explicit stop command. Start it outside the model service's cgroup. Use a non-blocking stop command so the guard can continue checking the emergency threshold.

```sh
python3 -m sparkbench guard --stop-gib 5 --emergency-gib 3 \
  --stop-command '["systemctl","--user","stop","--no-block","my-test-engine.service"]' \
  --emergency-command '["systemctl","--user","kill","--signal=SIGKILL","my-test-engine.service"]' \
  --duration 3600 --interval 0.25 --output runs/guard.jsonl
```

The 5/3 GiB values record the user's choice for this Spark experiment. They are not general defaults. Replace the service and verify the command before use. The guard has no built-in SSH, Docker, wildcard kill, driver reset, or deployment logic. It refuses shell command strings and never overwrites earlier evidence. Stop the test guard after the test so it cannot affect another deployment.
