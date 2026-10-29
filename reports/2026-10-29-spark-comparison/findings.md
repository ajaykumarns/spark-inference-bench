# FP4-Local on one Spark: eight real long Hermes histories

Test date: 29 October 2026. Benchmark source: `77f42ab`. This report compares deployments. It does not isolate MTP from the checkpoint, cache policy, or memory budget.

The best tested single-Spark configuration used FP4-Local, four MTP drafts, a 24 GiB GPU conversation cache, and no SSD conversation cache. MTP lets the model propose several output tokens and check them together. It reduced cached request delay in this workload. It did not make the initial processing of eight long histories fast.

| Configuration | First token, median | Total time, median | Prompt reuse | Generation tokens/s, median per client |
|---|---:|---:|---:|---:|
| Previous single Spark, SSD cache, cached | 5.89 s | 30.93 s | 98.19% | 9.82 |
| Previous dual Spark, LMCache, cached | 3.42 s | 22.73 s | 98.66% | 13.20 |
| New single Spark, MTP4, SSD cache, two repeats | 12.48–13.72 s | 34.19–34.21 s | 95.46% | 10.25–10.41 |
| New single Spark, MTP4, GPU24, two repeats | 2.78–2.81 s | 16.35–19.68 s | 99.27–100% | 15.04–17.97 |

All eight histories ran concurrently in each round. They were different conversations. Each request contained about 114k–118k prepared input tokens. Every round reported 934,489 total API input tokens. Each request had a 256-token output limit. The long histories retained complete messages and tool groups. The original approved histories were matched to complete prefixes that fit the single-Spark context window.

All 24 requests passed in the final GPU24 test: one initial round and two repeats. The lowest available RAM was 10.377 GiB on Spark01. Spark02 retained at least 114.76 GiB. No engine preemption or host OOM counter increase occurred in these three rounds. Sampled active generation peaked at seven; eight callers were submitted together, with some waiting. Eight callers do not imply eight simultaneous decoding slots throughout every request.

## Cold requests and first visible output

With GPU24 and no conversation cache reuse, the median first-token time was 253.36 s. Median total time was 351.84 s. The slowest total was 451.33 s. Thus a new long conversation can still take several minutes. This test did not measure a full Hermes tool cycle.

An API token can contain hidden reasoning. In the two cached GPU24 repeats, median first text-or-tool output was 12.40 s across seven qualifying responses and 6.84 s across six. First visible text was 7.77 s across two responses and 4.06 s across one. Some responses used reasoning or tool calls without visible text before the output limit. These small subsets cannot establish the visible delay for all eight clients. The raw report retains counts and timings. Full Hermes rendering, tool execution, and delivery time are outside these API measurements.

## Why 24 GiB mattered

The 20 GiB GPU-only configuration exposed 815,545 cache tokens. That was smaller than the eight-history input. Reuse fell to 62.2–62.7%. Median total time rose to 144.33–164.62 s on repeats. No engine preemption was reported. This is cache turnover, with prompt work repeated, rather than proof of a process memory failure.

The 24 GiB pool exposed 978,604 cache tokens. That held this tested workload and its output allowance. Reuse reached 99.27% and then 100%. This does not guarantee room for eight completely full 131,072-token windows, which would require 1,048,576 input tokens before output and other state.

The GPU-only mode uses `request_boundaries` recurrent-state checkpoints. The supported native SSD connector in this image requires `aligned` checkpoints for this model. The modes therefore differ in both storage and checkpoint policy. A recurrent checkpoint stores the model's running state at a point in the conversation. GPU24 does not save conversation state to SSD. The model's disk-based PLE tables remain in use; they are model data, not conversation cache.

B12X did not expose a dedicated GPU eviction counter in the captured metrics. The reports leave that value null. Reuse, capacity, cache-read bytes, promotion failures, and preemption are reported separately. A missing eviction count does not mean zero eviction.

## SSD retention and restoration

The new native SSD mode used GPU20 plus a 4 GiB CPU staging area. After an engine and RAM-cache restart, it read 19.626 GiB from the filesystem. Reuse was 71.52%, with 22 promotion allocation failures. Median first-token time was 126.20 s and total time was 146.33 s.

The previous selected single-Spark mode used GPU10 plus 8 GiB CPU staging. It restored 85.84% of prompt tokens, with median first token 60.08 s and total 87.59 s. The different CPU staging budget prevents attribution of the new SSD result to MTP or new weights alone.

The previous dual-Spark LMCache mode restored 98.66% after both the engine and RAM cache restarted. Median first token was 4.84 s and total was 21.17 s. Its model startup took 420.19 s separately. LMCache loaded 302 chunks on each rank. Rank-local loaded tokens must not be summed as unique conversation tokens.

The SSD caches share an existing device ledger. Its total managed KV budget is 512 GiB, with cleanup trigger 80%, target 60%, a separate 128 GiB filesystem-free reserve, and seven-day inactive-file retention. Cleanup protects active or unknown owners. The native filesystem backend has no enforced active-writer quota in this deployment. The ledger is not a hard size cap while a writer remains active. Model weights and compiler caches are separate from conversation caches. No old cache or model was removed. Two abandoned partial weight downloads were removed after the complete weights passed verification, reclaiming 2.842 GiB.

## Exact tested configuration

- Image: `eugr/spark-vllm-b12x:nightly-20261015`, unchanged from the previous single-Spark tests.
- Manifest digest: `sha256:03a956544e9f9b4b7ba91690469fbe7848bdbef29a7d2e0f5788368467bb3595`.
- Checkpoint: `nvidia/Qwen3.8-Flash-Next-FP4-Local`, revision `b9ce18a6887e18c089fdea8509a33e63429a3300`. All 33 files passed pinned-manifest hash checks.
- Context: 131,072 tokens. Maximum sequences: eight. Batched token limit: 4,096.
- Four MTP drafts with standard rejection sampling. Real cached-history draft acceptance was 57.68–61.26% in the final GPU24 repeats.
- FP8 KV cache: 24 GiB. CPU conversation staging: zero. Request-boundary recurrent checkpoints, V2 model runner, `BLHNC` layout.
- Decode CUDA graphs: sizes `[1,2,4,5,8,10,20,40]`, maximum 40. Eight requests with four drafts need graph coverage for 40 query tokens.
- PyTorch per-process allocator fraction: 0.82. Container RAM limit: 108 GiB. Private IPC with 2 GiB shared memory. Disk PLE via `io_uring`.

The old model used about 74.9 GiB for GPU weights. The new model used 70.32 GiB, a reduction of about 4.58 GiB. The larger reduction in weight files on disk does not imply the same RAM saving because PLE data already used disk storage.

## Safety record

The initial 12 GiB RAM stop threshold caused a controlled stop at about 11.88 GiB. The previous model was restored. The user then approved a 5 GiB available-RAM stop threshold. The experiment used a separate 3 GiB emergency threshold for the test engine. The thresholds applied to available RAM, not unused RAM shown as Linux `free` memory.

A configuration-check helper hit its own 2 GiB container limit. It passed with a 3 GiB limit. That contained event increased the host-wide OOM kill counter by one; it was not a device RAM exhaustion event. During GPU24 setup, the inference engine also hit its PyTorch 0.8 allocation cap while the GPU reported 7.04 GiB free. Increasing that supported cap to 0.82 fixed the canary and final test. No code, image, driver, or GPU reset was needed. These setup failures are retained in the raw archive.

Spark01's four protected services retained the same process IDs and start times. The controller ended unfenced with no active request leases. Spark02 had no OOM counter increase, and its ComfyUI API was ready. Its two audio containers had different image IDs and start times at the final check; they were replaced during the test period. This report therefore does not claim that those containers were unchanged.

## Interpretation and limits

GPU24 is the fastest tested choice for eight already cached long histories on a single Spark. Its conversation cache disappears on model unload or restart. This is a material cost when switching Spark01 to another model. The dual-Spark LMCache configuration remains the stronger measured option for cache restoration after a restart, at the cost of using both devices.

The synthetic 8k single-client counting probe reached about 70 tokens/s with near-perfect draft acceptance. That is not the expected rate for real long Hermes conversations. The real eight-client cached rate was 15–18 tokens/s per client. The current test does not isolate whether MTP alone improves a fixed checkpoint and cache policy.

These are a few repeat rounds, not a stable latency guarantee. Engine-wide counters can include other callers. The table uses the benchmark requests' own times and token usage. Startup, first-time compilation, cold prompt processing, and cached generation are separate costs. Full raw results and scripts are retained in the private investigation archive. This repository contains aggregate results and public configuration metadata only.

Sources for configuration context: [NVIDIA FP4-Local model](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local), [Spark recipe](https://github.com/eugr/spark-vllm-docker/blob/main/recipes/qwen3.8-flash-next-nvfp4-solo.yaml), and [community single-Spark measurements](https://github.com/devopsfortunato/Qwen3.8-Flash-Next-FP4-Local-DGX-Spark). The measurements in this report come from our own tests.
