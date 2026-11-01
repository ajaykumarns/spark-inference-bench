# Repeatable experiment protocol

Start with a read-only `inspect`. Record the image ID, model fingerprint, tensor-parallel layout, context, cache settings, batch limit, sequence slots, free RAM, disk use, and service startup times.
Set `mtp_enabled` explicitly in each profile. Compare MTP separately or state when the checkpoint and cache budget also change. Keep unrelated audio services loaded.

Use the same suite commit, private corpus, input budget, output limit, seed, and request parameters for comparisons.
Use a common input budget below 128k for a single-versus-dual comparison.
The 256k dual-device capacity test is a separate case.

Increase load in this order: one client, two clients, four clients, then the configured target.
Eight is the current target. It is not hardcoded as a limit.
The suite sends separate concurrent HTTP requests with different histories.
Read the actual running/waiting samples before claiming that every client ran on the GPU at once.

Measure short, medium, and long inputs. Example input budgets are 1k, 8k, 32k, and 118k tokens.
These are workload choices, not model context settings.
Keep output limits separate from prompt size. Use enough repeats before treating tail latency as stable.

Run the first pass and exact repeats. Report observed cache reuse even when a condition was intended to be cold.
Use fresh salts to create cold namespaces without deleting other users' cache entries.
Run an authorized engine restart with SSD files retained for a disk-restore case.
Prove disk reuse with storage-tier read counters. Report restart time separately.

Change one runtime parameter at a time after the first safe baseline.
Do not increase GPU cache while available host RAM is already close to the safety floor.
Record all failed startups and safety stops. They are not successful benchmarks or proof of device OOM.
Do not bypass a runtime's hybrid-cache compatibility check.

For image contention, set `image_command` and `image_endpoint` in the local profile.
The command must use the safe ComfyUI skill helper. It must honor `SPARKBENCH_IMAGE_REQUEST_ID`.
Then run the same case with and without `--with-image`.
The image and language clients start at the same barrier.
Language batch time and combined time are stored separately.
On a companion timeout, the suite cancels only its own preassigned image UUID.
Use one image per round. Start at 512 pixels. Increase only after memory measurements support it.

Choose a tested configuration only after all requests succeed, correctness checks pass, cache failures are absent, and memory stays above the chosen floor.
Then compare first-token delay, first visible response, total time, throughput, and resource use.
If one setting improves throughput but harms delay, report that tradeoff.
Do not call a setting globally optimal after a small sample.

Response lengths can differ. A change in total response time is not a fixed-output speed ratio.
Synthetic long text and real tool-bearing Hermes history are different workloads.
Changing the serving image or cache backend means the comparison covers more than tensor parallelism.

## Current profiles

- TensorFold example: GLM-5.3-Flash EXL3 with DFlash2, FP8 KV, cache sharding, context 262,144, and eight slots. The throughput profile disables reasoning per request. Use observed-cache mode and native TensorFold metrics.
- Dual: official vLLM 0.32.0 with LMCache 0.5.6. Context 262,144. Eight requested clients.
- Selected single: installed B12X runtime, FP4-Local, MTP4, disk PLE storage, 24 GiB GPU-only conversation cache. Context 131,072. Eight requested clients.
- Single SSD comparison: FP4-Local, MTP4, GPU20 + CPU4 staging + filesystem. Context 131,072. Eight requested clients.

Keep qualification evidence with local test results. An example profile alone is not evidence that another deployment passed.
Machine-specific settings belong in ignored local JSON files. Credentials and private histories remain outside Git.
