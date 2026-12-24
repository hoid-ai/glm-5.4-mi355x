# GLM-5.4 on eight AMD Instinct MI355X GPUs

> [!WARNING]
> **Disclaimer:** This repo is experimental, not heavily tested in production.

![AgentX subset on eight MI355X GPUs: output throughput per GPU against P90 interactivity, and P90 time to first token, for Hoid, TokenSpeed, vLLM and SGLang at 2, 4 and 8 users](assets/agentx.png)

*"Hoid" is this engine. This is our unofficial 15-minute run on 78 of the 393 AgentX sessions, with simulated draft acceptance for every engine. Most points are single runs. The 1.4× arrow compares interpolated lines at 150 tokens/s per user with TokenSpeed. The one-user results and all settings are in [How we measured](#how-we-measured).*

This research engine serves one official MXFP8 checkpoint with BF16 KV. It uses adaptive speculative decoding and verifies proposals against the target. It accepts text and token IDs. The total context limit is 128,000 tokens per request, including the answer. The checkpoint configuration allows 1,048,576 tokens, but this implementation supports only the shorter limit. The scheduler supports up to eight active requests.

With `E2_LOOKUP=1` in `settings.sh`, the default greedy path can match the latest 32 output tokens against this request’s prompt and propose up to 63 tokens that follow the match. The target verifies every proposal. Repetitive prompts can therefore run faster. Use a dedicated host with all eight GPUs visible and peer access between every pair.

## Build and run

Use a Linux host with a compatible ROCm driver, Docker and at least 800 GiB free for model files, in addition to image storage. A 64-core machine with 512 GiB of host memory is the reference configuration. Set WEIGHT_DIR to an absolute path for the model. The first run downloads the [pinned checkpoint](https://huggingface.co/zai-org/GLM-5.4/tree/e123c583d8cea643b7fec941d9b4b925a4ca4c2b). Review its [separate licence](https://huggingface.co/zai-org/GLM-5.4/blob/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/LICENSE) first.

```sh
docker build -t glm54-mi355x . && docker run --rm --network host --device=/dev/kfd --device=/dev/dri --group-add video --shm-size 32g -v "${WEIGHT_DIR:?set WEIGHT_DIR}:/weights" glm54-mi355x
```

The image pins its ROCm base by digest and builds the HIP code for gfx950. The compiler flags disable packed FP32 operations to avoid a rounding discrepancy. The build checks the device disassembly. On a host with Python 3.10 or later and a C++20 compiler, run `bash engine/server2/check.sh` for the CPU protocol, cache, scheduler and HTTP tests.

The pinned image uses `tokenizers` 0.23.3.
For text requests, `/generate` caches the token IDs of unchanged text between GLM’s added tokens.
It retains up to 200 million characters and 131,072 entries in host memory, evicting the least recently used pieces first.
With the server idle, a successful `POST /flush_cache` clears this cache along with the model’s prefix cache.
Requests with `input_ids` bypass text encoding.

**Nested Docker.** On one host, `rocminfo` listed eight GPUs outside Docker but failed inside the container with `HSA_STATUS_ERROR_OUT_OF_RESOURCES`. The container saw empty GPU topology files. If you see the same symptom on a dedicated host, add this read-only mount before the image name in `docker run`. It restored visibility of all eight GPUs in our test.

```sh
--mount type=bind,source=/sys/devices/virtual/kfd/kfd/topology,target=/sys/devices/virtual/kfd/kfd/topology,readonly
```

## Local APIs

Keep the two unauthenticated endpoints on loopback. The native API uses port 30000. The optional OpenAI-compatible chat adapter on port 8000 supports greedy text, streaming, reasoning and function calls. It only emits tool requests. The caller validates and executes them. To disable the adapter, add `-e OPENAI_PORT=0` to `docker run` before the image name.

```sh
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.4","messages":[{"role":"user","content":"Write a small Python unit test."}],"temperature":0,"stream":true}'
```

## Check one client

After both enabled endpoints are ready, run `python3 benchmark.py` on the host, then `python3 benchmark.py --no-spec` for the undrafted control. Use `--prompt` for your own raw continuation text. This local check has no external dataset. It reports the prompt and cache counts on every repetition because the prefix cache can accelerate later requests. The client uses normal stop handling with a 2,048-token cap. It refuses synthetic acceptance and any token after a stop token.

Time to first token includes prompt processing and HTTP latency. Decode speed divides output tokens after the first by time from the first to last nonempty token event. A single event has no measurable decode interval. This smoke test does not reproduce a multi-client benchmark. **The AgentX table below used simulated draft acceptance.** In this mode the server commits a preset number of tokens even when the target disagrees. Treat the generated text as invalid model output. The default launcher never enables this mode.

## How we measured

The [reproduction guide](reproduce/README.md) lists the session IDs, selection script, launch commands, settings for each cell and details we did not record. It includes no prompts, generated text or raw performance logs.

We ran a shortened **AgentX** replay across several hosts. Each run used one server with eight MI355X GPUs and the official GLM-5.4 MXFP8 weights. This is an unofficial experiment. We made no InferenceX submission.

AIPerf 0.15.0 used the `agentx` preset, the `semianalysis_cc_traces_weka_062126` dataset and seed 42. This engine stops at 128,000 tokens, so we applied that limit to every engine. **78 of 393 sessions qualified. We replayed parts of 19 distinct sessions** across the measurements below. We ran each point for 15 minutes instead of 60, then allowed up to 30 seconds for outstanding requests to finish.

For this engine, both the AgentX speed table and the time-to-first-token table were measured through `reproduce/adapter.py`.
That benchmark adapter renders the chat template, caches tokenized pieces and sends token IDs to `/generate`.
The Docker image’s `openai_front.py` sends rendered text to `/generate`, where the server now performs the same piece caching.
We did not rerun AgentX through the shipped chat path after this change.
The graph at the top shows the 2-, 4- and 8-user results.
The tables include all four user counts.

Each cell shows **P90 decode speed per user / output throughput per GPU**, both in tokens per second. For each request with at least two output tokens, we divided the time between the first and last tokens by the number of tokens after the first. Decode speed is the reciprocal of the 90th percentile of those intervals. It excludes the wait for the first token. Throughput counts all output tokens divided by elapsed time, including idle time and final completions, and by eight GPUs.

| Engine and version | KV cache | 1 user | 2 users | 4 users | 8 users |
|---|---|---:|---:|---:|---:|
| This engine, build `d6e649c3eabb` | BF16 | 204.11 / 19.15 | 272.65 / 18.34 | 171.68 / 25.14 | 125.51 / 34.18 |
| TokenSpeed, commit `5bd291b` | BF16 | 149.93 / 17.03 | 191.97 / 18.01 | 116.16 / 22.94 | 73.14 / 31.69 |
| vLLM, image `e9fdd248` | FP8 | 145.18 / 14.80 | 151.71 / 14.32 | 123.42 / 18.11 | 89.91 / 31.41 |
| SGLang, image `bb46c284` | FP8 | 100.95 / 12.92 | 95.95 / 10.36 | 86.27 / 17.04 | 62.08 / 28.23 |

The build ID is the SHA-256 prefix of the measured library. After renaming internal identifiers for release, we rebuilt the source and verified that all three gfx950 instruction sections matched byte for byte. The library hash changed because the binary metadata differs.

The one- and two-user runs replayed partly different conversations. Compare engines within a column. At two users we treat 18.34 and 18.01 tokens/s per GPU as a **throughput tie**. Both come from single runs. Only TokenSpeed at eight users and vLLM at four and eight users had two runs per selected setting. All other cells used one run.

We used these same traces for tuning and measurement. There was no held-out test set. The initial sweep tested three and seven drafts for this engine and vLLM, and one, three and seven for TokenSpeed. For SGLang the sweep had one setting (three drafts, FP8 KV, eight slots). We later ran seven drafts at one and four users only. Throughput was higher at both, so the tables use seven drafts there. We did not test seven drafts at two and eight users. Other SGLang settings may be faster. Each point uses the setting with the highest mean throughput we tried in that sweep for that engine and user count. We averaged repeats of the same setting. Lines in the original Pareto chart join each engine’s best points and can span different configurations. The table includes TokenSpeed at one user, which the chart omits because two users scored higher on both measures.

The comparison used these pinned container images.

- vLLM `vllm/vllm-openai-rocm:glm54@sha256:e9fdd2480f76e0c5649b1a61513564a1e3c92f8e604df9a0c70dc2667933152e`
- SGLang `lmsysorg/sglang-rocm:glm-5.4@sha256:bb46c284a6ae7d749b6e0e8df9220bd259dc9e4ad336e87d9114cc2d82ded40e`

The replay used synthetic prompts and recorded output lengths. We simulated draft acceptance with the same targets for every engine at each draft count. We set the target to 2.98 tokens per step for three drafts and 3.92 for seven. This engine used three drafts throughout the table. SGLang used seven at one and four users and three at two and eight. vLLM used seven. TokenSpeed used seven except at eight users, where it used three. The replay measures speed only. Our four table runs used `--drafts 3 --force-al 2.98 --al-seed 42` with `E2_FIXED_FUSED=1` and `E2_FIXED_PAIR=1`. The default launcher sets both switches to zero, verifies up to seven model drafts and enables prompt lookup. Its speed can differ. The local smoke test uses a different workload.

### Time to first token

Each cell gives the **90th percentile of the first-token wait in seconds**. Lower is better. For each profiling request, AIPerf measured the interval from request start to the first streamed response with content. We excluded warmup, computed the 90th percentile with linear interpolation within each run and averaged those percentiles when a setting had two runs. We kept the settings selected for throughput above, including the two SGLang settings.

| Engine | 1 user | 2 users | 4 users | 8 users |
|---|---:|---:|---:|---:|
| This engine | 0.274710 | 0.194074 | 0.380245 | 0.547160 |
| TokenSpeed | 0.587900 | 0.431437 | 0.715941 | 0.949391 |
| vLLM | 0.856848 | 0.331717 | 0.841486 | 0.842065 |
| SGLang | 1.109728 | 0.357257 | 1.067846 | 0.972586 |

These sessions reused cached prefixes. First-token wait includes queueing, prompt processing and streaming overhead. It can differ from a fresh prompt of the same length.

### Separate quality check

The default launcher and chat adapter use greedy decoding. We ran build `d6e649c3eabb` and SGLang (image `bb46c284`) on the same questions, with one greedy answer per question and no retries. Both used the official MXFP8 weights, BF16 KV and real draft acceptance. This engine used adaptive drafting with up to seven model drafts plus prompt lookup, which can propose more. SGLang used three drafts.

| Test | This engine | SGLang |
|---|---:|---:|
| HumanEval, Python functions | 161/164 | 159/164 |
| GSM8K, maths word problems | 1,286/1,319 | 1,289/1,319 |
| BFCL v3 subset, tool calls | 263/300 | 264/300 |
| Recall of a hidden code at roughly 32K, 64K and 100K tokens | 36/36 | 36/36 |

These are selected results, not every quality test we ran. The differences are small, but they do not establish equal quality. The build that produced the AgentX tables is the one tested here. AgentX itself used simulated draft acceptance, so its text says nothing about quality. Sampling is available only through the native `server.py` with `--enable-sampling`, and this table does not cover it.

## Directory map

- `engine/server2/` contains the native HTTP service, scheduler, prefix cache and HIP backend.
- `engine/m12/` contains shared layer definitions, weight packing and single-request kernel primitives.
- `engine/four/` specializes single-request verification for 4, 6, 7 or 8 rows. `engine/two/` handles two requests together. Each has its own `m4/` kernel headers.
- `engine/mega/` contains persistent kernel code. Headers directly under `engine/` implement batched operations and data movement across GPUs.
- The top level contains the build scripts, default settings, chat adapter and one-client benchmark.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the code licence and credits.
