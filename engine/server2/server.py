#!/usr/bin/env python3
"""Greedy by default, optionally sampled /generate server for token IDs.
Only one thread calls HIP."""
import argparse
import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import e2_sampling
import e2_byte_decode
from piece_encoder import PieceEncoder
from core import Backend, GOLDEN, Request, Scheduler, VOCAB


class Service:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.commands = queue.Queue()
        self.error = None
        self.counters = {}
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        s = self.scheduler
        flush = None
        current = None
        try:
            while True:
                if flush is None:
                    # The first flush is a fence. Earlier admitted and queued
                    # requests finish before any following ones may begin.
                    for _ in range(128):
                        try:
                            current = self.commands.get(block=not (s.live or s.waiting))
                        except queue.Empty:
                            break
                        if isinstance(current, threading.Event):
                            flush = current
                            current = None
                            break
                        if current is None:
                            return
                        s.submit(current)
                        current = None
                if s.live or s.waiting:
                    s.tick()
                    self.counters = {**s.stats, **s.pool.stats, 'active':len(s.live),
                                     'waiting':len(s.waiting)}
                elif flush is not None:
                    s.pool.clear()
                    flush.set()
                    flush = None
        except Exception as exc:
            self.error = repr(exc)
            print('Backend failed', self.error, flush=True)
            for r in list(s.live)+list(s.waiting):
                r.response.put(exc)
            if current is not None:
                current.response.put(exc)
            if flush:
                flush.set()

    def stream(self, r):
        self.commands.put(r)
        try:
            while True:
                try:
                    item = r.response.get(timeout=1)
                except queue.Empty:
                    if self.error:
                        raise RuntimeError(self.error)
                    continue
                if isinstance(item, Exception):
                    raise item
                yield item
                if item[2]:
                    return
        finally:
            r.cancelled=True


def parse(body, encode, drafts, context, force, enable_sampling=False):
    if not isinstance(body,dict) or not isinstance(body.get('sampling_params',{}),dict):
        raise ValueError('expected request and sampling_params objects')
    sp=body.get('sampling_params',{})
    sampling=e2_sampling.stream(sp,enable_sampling,force)
    if any(type(sp.get(k,False)) is not bool for k in ('ignore_eos','no_spec')):
        raise ValueError('ignore_eos and no_spec must be boolean')
    if type(body.get('stream',False)) is not bool:
        raise ValueError('stream must be boolean')
    ids=body.get('input_ids')
    if ids is None and encode and isinstance(body.get('text'),str):
        ids=encode(body['text'])
    if not isinstance(ids,list) or not ids or any(type(t) is not int or not 0<=t<VOCAB for t in ids):
        raise ValueError('input_ids must be a nonempty list of token IDs')
    left=sp.get('max_new_tokens',128)
    if type(left) is not int or left<=0 or len(ids)+left>context:
        raise ValueError('prompt plus completion exceeds maximum context length')
    stop=sp.get('stop',[])
    if isinstance(stop,str):
        stop=[stop]
    if not isinstance(stop,list) or any(not isinstance(t,str) or not t for t in stop):
        raise ValueError('stop must contain nonempty strings')
    d=0 if sp.get('no_spec',False) else sp.get('drafts',drafts)
    if type(d) is not int or not 0<=d<=7:
        raise ValueError('drafts must be an integer from 0 through 7')
    if force is not None and (not sp.get('ignore_eos') or stop or d!=drafts):
        raise ValueError('synthetic AgentX requires ignore_eos, fixed drafts, no stop strings')
    return Request(ids,left,d,sp.get('ignore_eos',False),sampling=sampling,
                   adaptive='drafts' not in sp and not sp.get('no_spec',False)),stop


class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'

    def log_message(self,*_):
        pass

    def reply(self,status,obj):
        data=json.dumps(obj).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def flush_cache(self):
        event=threading.Event()
        self.server.engine.commands.put(event)
        if not event.wait(90) or self.server.engine.error:
            return self.reply(503,{'error':'cache flush unsuccessful'})
        if isinstance(self.server.encode, PieceEncoder):
            self.server.encode.clear()
        self.reply(200,{})

    def do_GET(self):
        e=self.server.engine
        if self.path=='/health':
            return self.reply(503 if e.error else 200,dict(ready=not e.error,dead=e.error,
                synthetic_acceptance=e.scheduler.force_al,**e.counters))
        if self.path=='/flush_cache':
            return self.flush_cache()
        self.reply(404,{'error':'not found'})

    def do_POST(self):
        length=self.headers.get('Content-Length','0')
        if not length.isdigit() or len(length)>9 or int(length)>1<<25:
            self.close_connection=True
            return self.reply(400,{'error':'invalid Content-Length'})
        raw=self.rfile.read(int(length))
        if self.path=='/flush_cache':
            return self.flush_cache()
        if self.path!='/generate':
            return self.reply(404,{'error':'not found'})
        e=self.server.engine
        if e.error:
            return self.reply(503,{'error':e.error})
        try:
            body=json.loads(raw)
            req,stop=parse(body,self.server.encode,self.server.drafts,
                           e.scheduler.pool.context,e.scheduler.force_al,self.server.enable_sampling)
        except (ValueError,TypeError,RecursionError) as exc:
            return self.reply(400,{'error':str(exc)})
        stream=body.get('stream',False)
        started=False
        t0=time.monotonic()
        out=[]
        # A stream owns its byte buffer. The ordinary one-shot path stays
        # on the existing tokenizer so large completions allocate no cache.
        decode=(e2_byte_decode.StreamWire(self.server.byte_table)
                if self.server.byte_table is not None and (stream or stop)
                else self.server.decode)
        gen=e.stream(req)
        try:
            for new,steps,fin,hit in gen:
                out.extend(new)
                if not (stream or stop or fin):
                    continue
                text=decode(out)
                if not fin:
                    text=text.rstrip('\ufffd')
                if stop:
                    end=min((text.index(s) for s in stop if s in text),default=-1)
                    if end>=0:
                        text=text[:end]
                        fin='stop'
                    elif stream and not fin:
                        hold=max((n for s in stop for n in range(1,len(s))
                                  if text.endswith(s[:n])),default=0)
                        if hold:
                            text=text[:-hold]
                meta=dict(prompt_tokens=len(req.ids),completion_tokens=len(out),
                          cached_tokens=hit,spec_verify_ct=max(0,steps-1),
                          finish_reason={'type':fin} if fin else None,
                          e2e_latency=time.monotonic()-t0,
                          synthetic_acceptance=e.scheduler.force_al)
                if req.sampling is not None:
                    meta.update(temperature=req.sampling.temperature, top_p=req.sampling.top_p,
                                sampling_seed=req.sampling.seed)
                msg=dict(text=text,output_ids=out,meta_info=meta)
                if stream:
                    if not started:
                        self.send_response(200)
                        self.send_header('Content-Type','text/event-stream')
                        self.send_header('Connection','close')
                        self.end_headers()
                        self.close_connection=True
                        started=True
                    if self.server.byte_table is not None:
                        self.wfile.write(decode.encode(msg))
                    else:
                        self.wfile.write(b'data: '+json.dumps(msg).encode()+b'\n\n')
                    self.wfile.flush()
                if fin:
                    break
            if stream:
                self.wfile.write(b'data: [DONE]\n\n')
            else:
                self.reply(200,msg)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection=True
        except Exception as exc:
            if started:
                self.wfile.write(b'data: '+json.dumps({'error':str(exc)}).encode()+b'\n\n')
            else:
                self.reply(500,{'error':str(exc)})
        finally:
            gen.close()


def httpd(host,port,scheduler,drafts,encode,decode,enable_sampling=False,byte_table=None):
    server=ThreadingHTTPServer((host,port),Handler)
    server.engine=Service(scheduler)
    server.drafts=drafts
    server.byte_table=byte_table
    server.enable_sampling=enable_sampling
    server.encode=encode
    server.decode=decode
    return server


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add=parser.add_argument
    add('--weights',required=True)
    add('--lib',default=str(Path(__file__).with_name('libe2.so')))
    add('--tokenizer')
    add('--host',default='127.0.0.1')
    add('--port',type=int,default=30000)
    add('--kv-len',type=int,default=1048576)
    add('--context',type=int,default=128000)
    add('--max-rows',type=int,default=8192)
    add('--chunk',type=int,default=1024)
    add('--active',type=int,default=8)
    add('--threads',type=int,default=min(64,os.cpu_count() or 8))
    add('--drafts',type=int,choices=range(8),default=3)
    add('--force-al',type=float,help='synthetic acceptance for AgentX only')
    add('--al-seed',type=int,default=42)
    add('--no-prefix-cache',action='store_true')
    add('--enable-sampling',action='store_true',help='allow temperature/top_p with optional sampling_seed')
    add('--byte-decode',action='store_true',help='use pinned GLM byte table for streaming text')
    args=parser.parse_args()
    if args.byte_decode and args.tokenizer=='none':
        parser.error('--byte-decode needs the pinned GLM tokenizer')
    byte_table=(e2_byte_decode.pieces(Path(args.tokenizer or args.weights)/'tokenizer.json')
                if args.byte_decode else None)
    if args.enable_sampling and args.force_al is not None:
        parser.error('sampling cannot use synthetic acceptance')
    if args.force_al is not None and GOLDEN.get(args.drafts)!=args.force_al:
        parser.error('force-al must equal the AgentX table for --drafts')
    sys.setswitchinterval(0.0002)
    if args.tokenizer=='none':
        encode=None
        decode=lambda ids:' '.join(map(str,ids))
    else:
        from tokenizers import Tokenizer
        tk=Tokenizer.from_file(str(Path(args.tokenizer or args.weights)/'tokenizer.json'))
        encode=PieceEncoder(tk)
        decode=lambda ids:tk.decode(ids,skip_special_tokens=True)
    print('Starting engine2 with BF16 KV, synthetic acceptance',args.force_al,flush=True)
    backend=Backend(args.lib,args.weights,args.kv_len,args.max_rows,args.context,args.threads)
    scheduler=Scheduler(backend,args.kv_len,args.context,args.max_rows,args.active,
                        args.chunk,not args.no_prefix_cache,args.force_al,args.al_seed)
    with httpd(args.host,args.port,scheduler,args.drafts,encode,decode,args.enable_sampling,byte_table) as server:
        print('Ready',server.server_address,flush=True)
        server.serve_forever()


if __name__=='__main__':
    main()
