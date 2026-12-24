#!/usr/bin/env python3
"""Measure one client over loopback. Each event contains the full answer so far."""
import argparse
import json
import statistics
import time
import urllib.request

EOS = {154820, 154827, 154829}


def measure(prompt, limit, port, no_spec):
    params = {'max_new_tokens': limit, 'temperature': 0, 'no_spec': no_spec}
    body = dict(text=prompt, stream=True, sampling_params=params)
    request = urllib.request.Request(
        f'http://127.0.0.1:{port}/generate', json.dumps(body).encode(),
        {'Content-Type': 'application/json'})
    start = time.perf_counter()
    first = last = None
    previous = []
    finish = None
    with urllib.request.urlopen(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            data = line[6:].strip()
            if data == b'[DONE]':
                break
            when = time.perf_counter()
            event = json.loads(data)
            meta = event['meta_info']
            ids = event['output_ids']
            if meta['synthetic_acceptance'] is not None:
                raise ValueError('Synthetic acceptance detected')
            if ids[:len(previous)] != previous or len(ids) != meta['completion_tokens']:
                raise ValueError('Inconsistent cumulative stream')
            if len(ids) > len(previous):
                if first is None:
                    first = when
                last = when
            previous = ids
            finish = meta['finish_reason']
    if not finish or not previous or len(previous) > limit or EOS.intersection(previous[:-1]):
        raise ValueError('Missing completion or tokens after a stop')
    n = len(previous)
    return dict(input_tokens=meta['prompt_tokens'], cached_tokens=meta['cached_tokens'],
                output_tokens=n, finish=finish['type'], ttft_ms=1000*(first-start),
                end_to_end_s=last-start, verify_steps=meta['spec_verify_ct'],
                decode_tokens_per_s=(n-1)/(last-first) if last > first else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompt', default='Write a Python function that merges sorted lists and show two tests.\n')
    parser.add_argument('--limit', type=int, default=2048)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--port', type=int, default=30000)
    parser.add_argument('--no-spec', action='store_true')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be positive')
    print(json.dumps(dict(kv='BF16', weights='MXFP8', drafts='off' if args.no_spec else 'adaptive')))
    rates = []
    for _ in range(args.runs):
        record = measure(args.prompt, args.limit, args.port, args.no_spec)
        print(json.dumps(record), flush=True)
        rate = record['decode_tokens_per_s']
        if rate is not None:
            rates.append(rate)
    if rates:
        print(json.dumps(dict(median=statistics.median(rates), low=min(rates), high=max(rates),
                              timed_runs=len(rates), unit='decode tokens/s', kv='BF16')))


if __name__ == '__main__':
    main()
