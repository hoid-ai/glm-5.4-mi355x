# Replaying the README AgentX table

These commands reproduce the settings of the shortened benchmark on eight MI355X GPUs per run. All four engines use **simulated draft acceptance**. Generated text is invalid. Keep every endpoint isolated on loopback. The vLLM configuration enables development endpoints.

## Which sessions qualified

The shared local dataset cache records `semianalysisai/cc-traces-weka-062126`, revision `23f152f6f0f9399a85901b89a6458def0ef16729`. The SHA-256 of `traces.jsonl` is `29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276`. The recorded commands selected this public dataset by alias. The revision resolved independently in each run was not recorded. For a repeat, use an isolated cache containing this revision and the corresponding AIPerf dataset, and verify the file before running.

AIPerf 0.15.0 checks every ordinary and streaming request and every request inside a subagent entry. It uses the dataset's integer fields. A single request with `in + max(1, out) > 128000` excludes the entire session. Exactly 128,000 qualifies. The client specified no output cap. This test precedes synthetic prompt generation, chat templating and tokenization. The implementation is in `weka_trace.py`, functions `_trace_peak_context_length` and `_peak_output_tokens`.

Set `TRACES` to the snapshot file. Run `python3 eligible.py "$TRACES" | diff - eligible.txt` to check all 78 eligible IDs out of 393. This script checks eligibility only. Let AIPerf sample the full dataset with its own filter.

`replayed.tsv` lists the sorted distinct source session IDs observed in the profiling phase of each selected run. It uses `metadata.source_trace_id`, so child requests count toward the source session. Warmup is excluded. The 19 runs cover parts of 19 distinct sessions in total. A time limit means that a new replay can reach a different set even with seed 42.

## Launch matrix

Run the commands from this directory. Each row maps directly to `bash server.sh ENGINE USERS` and `bash client.sh ENGINE USERS`. Replace ENGINE with the first column and USERS with one listed count. Start the client only after the server and any adapter are ready. Use a fresh output directory and clear the prefix cache before each run. The scripts preserve the recorded arguments inside each engine environment, replacing machine-specific executables, addresses and file locations with variables. Container setup is separate.

| ENGINE | USERS | KV | Slots | Drafts | Simulated tokens per step | Runs per cell |
|---|---|---|---:|---:|---:|---:|
| native | 1, 2, 4, 8 | BF16 | 8 | 3 | 2.98 | 1 |
| tokenspeed | 1, 2 | BF16 | 4 | 7 | 3.92 | 1 |
| tokenspeed | 4 | BF16 | 16 | 7 | 3.92 | 1 |
| tokenspeed | 8 | BF16 | 16 | 3 | 2.98 | 2 |
| vllm | 1, 2 | FP8 | 16 | 7 | 3.92 | 1 |
| vllm | 4, 8 | FP8 | 16 | 7 | 3.92 | 2 |
| sglang | 1, 4 | FP8 | 8 | 7 | 3.92 | 1 |
| sglang | 2, 8 | FP8 | 8 | 3 | 2.98 | 1 |

## Running a cell

Use the pinned images and official GLM-5.4 MXFP8 weights from the main README. In the server environment export `WEIGHTS` for the weights directory, `BIND=127.0.0.1` for the standard IPv4 loopback address and `PORT` for a free server port. In the client environment export `ENGINE_URL` for the server base URL, `TOKENIZER` for the model tokenizer directory including its chat template, `OUT` for new artifacts, `HF_HOME` for the model and dataset cache and `AIPERF_DATASET_MMAP_CACHE_DIR` for a dedicated dataset cache. The recorded tokenizer JSON has SHA-256 `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d`.

- **native** uses the measured build `d6e649c3eabb`. For the release build see the main README's binary comparison. Set `SETTINGS` to the supplied `settings.sh` and `SERVER` to `server.py` beside the compiled library. The script overrides both fixed scheduling switches and passes `--force-al 2.98 --al-seed 42`. In a separate process run `bash adapter.sh` with the same loopback `BIND`, the client variables, `ADAPTER` pointing to the included `adapter.py`, a free `CHAT_PORT` and a fresh `FRONT_LOG`. It needs Python, Jinja2 and tokenizers. This benchmark adapter has the measured request handling with local defaults removed. Set `API_URL` to the adapter base URL.
- **tokenspeed** uses commit `5bd291b2c10361bcfef94fbd28df735171b046f5` in `lightseekorg/tokenspeed-runner-amd@sha256:25949b7a6306e9fbc0165091cc67d9bded9965ed1d664b55f9966e7df0b05e51`. The installed gateway version was not recorded. The script passes `--synthetic-acceptance-length`.
- **vllm** uses image `e9fdd248` and synthetic rejection sampling in `--speculative-config`. In a fresh container set `TABLES` to the AITER model configuration directory and run `python3 table.py "$TABLES"` once before launch. It adds the measured small-batch dispatch settings and adapts the shipped GLM-5 entries for 16 rows and above to 256 experts and eight picks. Both the base and resulting file are hash checked.
- **sglang** uses image `bb46c284` with its original tables. The script sets `SGLANG_SIMULATE_ACC_LEN`, `SGLANG_SIMULATE_ACC_METHOD=match-expected` and `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`.

For the three other engines export `API_URL="$ENGINE_URL"`. Clear the engine cache with a POST to `reset_prefix_cache` for vLLM or `flush_cache` for the other three, including the native engine. Confirm success before proceeding. Run the corresponding client command with AIPerf **0.15.0** on the executable search path. For example, the two four-user vLLM repeats each use `bash client.sh vllm 4` after their own reset. Average each metric across repeats after computing it separately for each run. The main README defines the three metrics. For each run, take the 90th percentile of the profiling requests’ `time_to_first_token` values, then convert milliseconds to seconds. Average these percentiles for repeated runs of one setting.
