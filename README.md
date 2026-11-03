# Spark inference bench

Measure one or two DGX Sparks with the same test program. Keep model deployment separate from measurement.
The default target is **eight concurrent clients**. Client count, model context, input size, output limit, and repeats are configurable.
128k means 131,072 tokens. 256k means 262,144 tokens.

## Run

Use Python 3.11 or later. The suite uses the standard library. Run it on the head Spark so private histories and backend credentials can stay there.

```sh
python3 -m unittest discover -s tests -v
cp profiles/single.example.json profiles/single.local.json
cp profiles/dual.example.json profiles/dual.local.json
```

Edit the local copies for your hostnames, existing backend credential file, model directories, and container names.
The `*.local.json`, `private/`, `runs/`, and environment files are ignored by Git.
No credential values belong in profiles or results. The normal gateway can remain keyless.

```sh
python3 -m sparkbench inspect --profile profiles/single.local.json
python3 -m sparkbench check --profile profiles/single.local.json --output correctness.json
python3 -m sparkbench run --profile profiles/single.local.json \
  --context-tokens 131072 --clients 1,2,4,8 \
  --prompt-tokens 98304 --min-prompt-tokens 98240 \
  --output-tokens 512 --min-output-tokens 512 --repeats 2 \
  --output runs/single-short

python3 -m sparkbench run --profile profiles/dual.local.json \
  --context-tokens 262144 --clients 1,2,4,8 \
  --prompt-tokens 98304 --min-prompt-tokens 98240 \
  --output-tokens 512 --min-output-tokens 512 --repeats 2 \
  --output runs/dual-short

python3 -m sparkbench report runs/single-short/results.json \
  runs/dual-short/results.json --output comparison.csv
```

A profile describes the deployment you expect. It does not change the server.
The `check` command tests exact text, simple arithmetic, and parsed tool arguments twice. It never executes a tool.
These checks can detect a basic output or parser failure. They are not a model-quality evaluation.
The suite checks actual container image IDs, tensor-parallel size, context, sequence slots, and whether speculative decoding was configured.
Profiles expect MTP to be disabled by default. Set `"mtp_enabled": true` only for an explicit MTP comparison.
The suite rejects a mismatch in either direction. Results retain the MTP method and draft-token count from the container command.
It refuses a requested context larger than the running server supports.
Requesting eight clients does not prove eight engine slots ran at once. Results retain requested clients and sampled running/waiting requests separately.

## Workloads and cache conditions

Synthetic workloads use a fixed generator seed and different histories for every client. The tokenizer API calibrates input length.
`--prompt-tokens` is an input budget. `--output-tokens` is a separate generation limit.
Their sum must fit `--context-tokens`.

The default `fresh-namespace` mode assigns a new cache salt to each client for the first pass. Repeats use exactly the same bodies and salts.
It does not clear another client's cache or drop the operating system page cache.
`--cache-mode observed` preserves the existing cache namespace. A first pass can then be warm; check measured reuse.
A cache hit alone does not prove SSD reuse.

For a disk-restore test, define explicit argv arrays under `restart_commands` in the local profile.
Use `--allow-restart` only when a restart is authorized. The suite never restarts by default.
The restart duration is reported separately from request latency. Check secondary-tier read counters to prove disk restoration.
Use different cache namespaces for incompatible model revisions, tensor layouts, cache dtypes, and cache backends.
Do not create a new SSD directory for every test run. Cache salts distinguish test inputs inside the existing namespace.

For real threads, keep the private JSON payload list outside Git and outside the report directory:

```sh
python3 -m sparkbench run --profile profiles/single.local.json \
  --clients 8 --context-tokens 131072 --prompt-tokens 118000 \
  --output-tokens 512 --repeats 3 --corpus /private/path/eight-threads.json \
  --output runs/single-real
```

The suite rejects repeated histories. If a thread is too large, it keeps initial system instructions and the longest suffix that starts at a user message.
This preserves subsequent tool-call groups. It refuses a latest turn that cannot fit. It records how much history was removed.
If one user turn and its tool results already exceed the context, use `--history-fit prefix` explicitly.
This keeps an earlier complete point in each real conversation. It preserves whole messages and complete tool-call groups.
Results label this choice. It does not test the latest full thread or model-based summarization.
For a fair layout comparison, use the same input budget and the same private corpus in both profiles.
Run a separate full-context dual-device case if you want to measure its larger capacity.
Request timings cannot be compared as pure topology effects if the serving image or cache backend also changes.

For a foreground short-thread probe during eight long requests, prepare an external corpus with the eight long bodies first and the short body ninth.
Set `client_start_delays_s` to `{"9": 2}` in a local profile, then use `--clients 9`.
This means eight background clients plus one probe. The default target stays eight.
The probe starts two seconds after the common start signal. Its reported request latency excludes that deliberate delay.
The group wall time includes the delay. Results retain submission times so you can check overlap with engine samples.
The corpus can contain different input lengths. The input budget is a ceiling, not padding.
Set `client_output_token_limits` to `{"9": 1024}` if the probe needs a longer answer while each background request keeps the normal output limit.

The example runner prepares these groups in memory. It never writes private mixed corpora into results:

```sh
python3 -m examples.short_probes --profile profiles/single.local.json \
  --long-corpus /private/eight-long-threads.json --short-corpus /private/short-threads.json \
  --background-clients 8 --probe-delay 2 --probe-output 1024 \
  --output runs/single-real-short
```

## Measurements

Each run writes `results.json` and raw `samples.jsonl`. Reports include:

- First streamed token, including reasoning; first visible text; first text or tool call; total response time.
- Median, p90, p95, worst value, successes, failures, HTTP status, finish reason, and token counts.
- Estimated generation tokens/s and time per output token; aggregate output tokens per wall second.
- Stream-chunk gaps. These are not exact per-token gaps when a stream chunk contains several tokens.
- Token-weighted prompt reuse. Cache hit/miss, I/O, eviction, and allocation counters remain in raw metrics when the backend exposes them.
- Sampled engine running/waiting requests, preemptions, and all raw engine counters. Counter resets are marked.
- Per-device available RAM, swap activity, memory pressure, CPU/load, disk I/O counters, temperature, power, and GPU utilization.
- Container image IDs, startup times, sequence/cache/batch settings, cgroup memory, cache file counts, logical bytes, allocated bytes, and SSD free space.
- Container RAM limits, shared-memory namespace and size, approved memory environment options, and GPU driver version.

Available CPU RAM and GPU allocations can overlap on unified-memory hardware. Do not add them.
A sampled minimum is not a hardware guarantee. Missing node measurements or a memory-floor breach stop subsequent rounds.
The suite does not kill a shared engine. Deployment profiling needs its own engine-specific memory guard.
Private prompt bodies, response text, tool arguments, and authorization headers are not written to results.
Timings cover the request from this test client through the configured gateway. They exclude Hermes tool execution and message delivery.

Small samples do not establish reliable p95 or p99 latency. Use enough repetitions for your decision.
Output lengths can differ even at temperature zero. Compare token counts and generation rates along with response times.
Cold model startup, cold prefix processing, warm GPU reuse, and SSD restoration are different conditions.

## One cache ledger per device

Use `profiles/cache-registry.example.json` as the allowlist for existing paths. Do not move or copy caches just to register them.
Give each cache an ID, kind, exact path, owner services, data-file patterns, and root device/inode identity.
Use the same ledger in monitoring and cleanup. Inventory compiler caches separately from conversation caches.
Model weights are not cleanup candidates.
Use `kind: packed-model` for converted TensorFold weight files stored under a directory named `cache`.
These large files are model data. The cleanup command inventories them and never removes them.

```sh
python3 -m sparkbench cache inventory --registry caches.local.json
python3 -m sparkbench cache plan --registry caches.local.json --output cleanup-plan.json
# Review the exact files and byte counts first.
python3 -m sparkbench cache apply --registry caches.local.json --plan-file cleanup-plan.json
```

The example policy has a 512 GiB **total managed KV-cache budget per device**.
Cleanup starts at 80% of that cache budget and aims for 60%.
The separate 128 GiB filesystem-free reserve can also trigger cleanup.
Inactive files older than seven days are eligible even below the size threshold.
These percentages refer to managed cache bytes, not the whole SSD.

Cleanup skips every active or unknown owner. It never clears model weights or compiler caches.
Apply requires a recent exact plan, unchanged registry, unchanged files, and inactive owners.
Symlinks and paths outside registered roots are refused. Changed files abort before the first deletion.
The active LMCache backend has its own capacity policy. An inactive-only maintenance plan is not a hard quota for a running writer.
The built-in B12X filesystem tier needs an external retention policy; do not claim it has an engine-enforced size cap.
All unresolved pressure and skipped active caches remain visible in the plan.

For an authorized scheduled maintenance job, use:

```sh
python3 -m sparkbench cache maintain --registry caches.local.json --apply-inactive
```

Without `--apply-inactive`, `maintain` only reports. The same inactive-owner, path, and fingerprint checks apply.
Use one device-level maintenance timer rather than one timer per experiment.
The command cannot enforce a hard capacity bound on a writer that stays active. Its report exposes unresolved pressure.
Use a backend quota for active writers or schedule a controlled idle maintenance period.

See [the experiment protocol](docs/protocol.md) for load steps, matched comparisons, and mixed image tests.

## Scope

This repository does not install GPU drivers, change authentication, stop unrelated services, or automatically deploy a runtime.
Use separate deployment tools to drain requests and switch layouts. Record that transition and any rollback beside the run.

The `systemd/` folder contains optional device-level maintenance templates.
Replace the site paths and review the registry before installation.
The service needs permission to remove only the registered derived cache data.
It records inventory, planned bytes, removed bytes, and unresolved pressure in the system journal.
It uses a small CPU and memory budget. A stopped/unknown owner check is required for every deletion.
Do not enable overlapping cleanup timers for the same cache root.

## FP4-Local with MTP

`profiles/single-fp4-mtp.example.json` expects a single Spark with MTP enabled and a 128k context limit. It keeps the default target of eight clients. Edit the host paths before use. The 5 GiB available-RAM floor records an explicit user choice for this experiment. It is not a general safe-memory guarantee. The deployment must also have an independent stop guard; the benchmark monitor stops later rounds but does not kill a running engine.

MTP uses one query token plus the draft width for each request. With four drafts and eight requests, verify that the CUDA graph range covers 40 tokens. Explicit graph sizes do not automatically expand to cover MTP batches. Keep the draft method, cache backend, KV pool, RAM staging size, and graph sizes with every result.

## Dashboard and reusable qualification

Generate a local dashboard from your own result files. Generated dashboards and measurements are ignored by Git. The repository contains the reusable generator, example profiles, and documentation.

```sh
# Correctness, configurable short load increase, and real long-history repeats:
python3 -m sparkbench qualify --profile profiles/single.local.json \
  --corpus private/histories.json --clients 1,2,4,8 \
  --prompt-tokens 120000 --output-tokens 256 --repeats 2 \
  --require-unmodified-histories --require-cache-fit --output runs/qualified

# Build another offline dashboard from labeled raw result files:
python3 -m sparkbench compare --manifest study.local.json --output reports/my-study

# Rebuild a dashboard from the portable metrics without private raw files:
python3 -m sparkbench dashboard reports/my-study/comparison.json --output dashboard.html
```

Use `profiles/single-fp4-gpu.example.json` for the selected FP4-Local/MTP GPU-only case. An example is not a deployment script. `expected_runtime_flags` can refuse a different cache budget or recurrent checkpoint policy before generation. The CPU+SSD example is separate because it uses a different checkpoint policy and has different restoration behavior.

See [dashboard use and data rules](docs/dashboard.md) and the [script reuse review](docs/script-reuse.md). The review maps investigation scripts to reusable commands. Private host deployment, model acquisition, and rollback scripts remain outside this measurement package.

## Matched long-context comparisons

The `run` CLI now defaults to a 96K input budget, a synthetic code-review
workload, and 512 output tokens. The older number-list workload remains
available explicitly as `--synthetic-workload numbers`. No private histories
are needed for the code-review workload. Input sizes and seeds start with
different prefixes, including on servers that ignore `cache_salt`.

Use 96K (98,304), 128K (131,072), and 192K (196,608) input budgets within a
256K server window. A configured 256K window does not mean a request contains
256K input tokens. The CSV reports the requested input budget and the actual
minimum, median, and maximum input counts from server usage.

For a controlled test, run three independent seeds at each input size, with
`--repeats 1` for one immediate repeat per first pass. Use exactly the same
seeds and settings for both variants. Example for each deployed variant:

```sh
python3 -m sparkbench run --profile profiles/variant.local.json \
  --clients 1 --context-tokens 262144 --prompt-tokens 98304 \
  --min-prompt-tokens 98240 --output-tokens 512 --min-output-tokens 512 \
  --synthetic-workload code-review --cache-mode observed --seed 101 \
  --repeats 1 --output runs/variant-96k-seed101
```

Repeat with seeds 102 and 103, then with input budgets 131072 and 196608
and minimum input counts 131008 and 196544. Minimum checks apply both before
generation and to measured server usage. A short output or missing token count
marks the request invalid and stops later rounds. These gates prevent short
requests from being presented as long-context measurements.

Observed cache labels use measured token reuse: at most 1% is `cold`, at least
90% is `cached`, and intermediate reuse is `partial`. Missing reuse metadata is
`unknown`. A first pass, a cache salt, or a repeated request alone proves no
cache condition. CSV labels are independent of the requested phase name.

Profiles may set `request_options` for explicit temperature, top-p, top-k,
min-p, presence/repeat penalties, seed, and thinking controls. These are saved
with results. They cannot override the model, messages, stream, or output cap.
For llama.cpp, set `tokenizer_api` to `llama.cpp` and provide `template_endpoint`
and `tokenize_endpoint`; the suite uses the running server's own chat template
and tokenizer rather than a separate approximation.

The comparison manifest supports `identity_group` for exact prepared-input
fingerprints, including synthetic inputs, and `controls_group` for matching
context, budgets, clients, workload, and request options. A mismatch refuses
the comparison. Different tokenizers can produce different counts for the same
text. Do not claim both identical text and identical token counts unless the
recorded evidence establishes both.

Keep runtime/recipe provenance, changes, model deployment, and restoration
records beside results. The suite measures an already deployed endpoint; it
does not choose or alter a model recipe. Report cold and cached trial medians
and ranges separately. Three trials describe a first comparison; they do not
establish reliable tail percentiles. Never infer a topology, packing, or MTP
effect when the other runtime settings differ.
