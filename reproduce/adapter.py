"""Chat adapter for the synthetic AgentX benchmark. Use only on loopback."""
import argparse, collections, http.client, json, os, re, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--engine", required=True); A("--tokenizer", required=True, help="folder with tokenizer.json and chat_template.jinja"); A("--max-context", type=int, required=True)
A("--margin", type=int, default=16, help="rows the engine needs beyond prompt + answer"); A("--port", type=int, default=30100); A("--host", default=os.environ["BIND"]); A("--model", default="glm-5.4"); A("--log", default="")
a = ap.parse_args()
tk = Tokenizer.from_file(os.path.join(a.tokenizer, "tokenizer.json"))
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
def _raise(m): raise ValueError(m)
env.globals["raise_exception"] = _raise
template = env.from_string(open(os.path.join(a.tokenizer, "chat_template.jinja")).read())
# Text between two added tokens is encoded on its own by the tokenizer, so those pieces can be kept: a long session is not encoded again at every turn.
added = json.load(open(os.path.join(a.tokenizer, "tokenizer.json")))["added_tokens"]
assert not any(t["lstrip"] or t["rstrip"] or t["single_word"] or t["normalized"] for t in added), "an added token takes in its surroundings: pieces are not independent"
SPLIT = re.compile("(" + "|".join(re.escape(t["content"]) for t in sorted(added, key=lambda t: -len(t["content"]))) + ")"); ID = {t["content"]: t["id"] for t in added}
cache = collections.OrderedDict(); clock = threading.Lock(); held = 0
def piece(s):
    global held
    with clock:
        if s in cache: cache.move_to_end(s); return cache[s]
    ids = tk.encode(s, add_special_tokens=False).ids
    with clock:
        if s not in cache: cache[s] = ids; held += len(s)
        while held > 200_000_000: held -= len(cache.popitem(last=False)[0])
    return ids
def encode(text):
    out = []
    for s in SPLIT.split(text):
        if s: out += (ID[s],) if s in ID else piece(s)
    return out
class Bad(Exception): pass
def prepare(r):
    if not isinstance(r, dict) or not isinstance(r.get("messages"), list) or not r["messages"]: raise Bad("messages must be a non-empty list")
    t = r.get("temperature")
    if t not in (0, 0.0): raise Bad("this build is greedy only: send temperature 0")
    kw = r.get("chat_template_kwargs") or {}
    ids = encode(template.render(messages=r["messages"], tools=r.get("tools"), add_generation_prompt=True, **kw))
    n = r.get("max_completion_tokens"); n = r.get("max_tokens") if n is None else n; room = a.max_context - a.margin - len(ids)
    if n is None: n = room
    if isinstance(n, bool) or not isinstance(n, int) or n < 1: raise Bad("max_tokens must be a positive whole number") if room > 0 else Bad(f"This model's maximum context length is {a.max_context} tokens, the prompt has {len(ids)}")
    if n > room: raise Bad(f"This model's maximum context length is {a.max_context} tokens. You asked for {len(ids) + n} ({len(ids)} in the messages, {n} in the completion)")
    sp = dict(temperature=0, max_new_tokens=n, ignore_eos=bool(r.get("ignore_eos", False)))
    if r.get("stop"): sp["stop"] = r["stop"]
    return ids, sp
U = urllib.parse.urlparse(a.engine); num = 0; nlock = threading.Lock(); live = 0
flog = open(a.log, "a", buffering=1) if a.log else None
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_): pass
    def send(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def fail(self, code, m, kind="invalid_request_error"): self.send(code, {"error": dict(message=m, type=kind, code="context_length_exceeded" if "maximum context length" in m else None)})
    def do_GET(self):
        if self.path == "/v1/models": return self.send(200, dict(object="list", data=[dict(id=a.model, object="model", max_model_len=a.max_context)]))
        if self.path == "/health":
            try: c = http.client.HTTPConnection(U.hostname, U.port, timeout=10); c.request("GET", "/health"); x = c.getresponse(); x.read(); return self.send(x.status, {"engine": x.status})
            except OSError as e: return self.send(503, {"engine": str(e)})
        self.fail(404, "not found")
    def do_POST(self):
        global num, live
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0))); t0 = time.time()
        if self.path != "/v1/chat/completions": return self.fail(404, "not found")
        try: r = json.loads(raw); ids, sp = prepare(r)
        except (Bad, ValueError, TypeError, KeyError) as e: return self.fail(400, str(e) or "bad request")
        with nlock: num += 1; k = num; live += 1; n_live = live
        t1 = time.time(); first = None; msg = None; began = False; stream = bool(r.get("stream")); rid = f"chatcmpl-{k}"; made = int(t0)
        chunk = lambda d, fin=None: b"data: " + json.dumps(dict(id=rid, object="chat.completion.chunk", created=made, model=a.model, choices=[dict(index=0, delta=d, finish_reason=fin)])).encode() + b"\n\n"
        usage = lambda m: dict(prompt_tokens=len(ids), completion_tokens=m["meta_info"]["completion_tokens"], total_tokens=len(ids) + m["meta_info"]["completion_tokens"], prompt_tokens_details=dict(cached_tokens=m["meta_info"].get("cached_tokens", 0)))
        c = http.client.HTTPConnection(U.hostname, U.port, timeout=3600); err = None
        try:
            c.request("POST", "/generate", json.dumps(dict(input_ids=ids, sampling_params=sp, stream=True)), {"Content-Type": "application/json"}); x = c.getresponse()
            if x.status != 200: err = x.read().decode(errors="replace"); return self.fail(x.status, err, "engine_error")
            sent = 0
            while True:
                l = x.readline()
                if not l: err = "the engine closed the stream"; break
                if not l.startswith(b"data: ") or l.startswith(b"data: [DONE]"): continue
                m = json.loads(l[6:])
                if "error" in m: err = str(m["error"]); break
                msg = m; first = first or time.time(); fin = msg["meta_info"]["finish_reason"]
                if stream:
                    if not began: self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close"); self.end_headers(); self.wfile.write(chunk(dict(role="assistant", content=""))); began = True; self.close_connection = True
                    new = msg["text"][sent:]; sent = len(msg["text"])
                    if new: self.wfile.write(chunk(dict(content=new))); self.wfile.flush()
                if fin: break
            if stream and began:
                if err: self.wfile.write(b"data: " + json.dumps({"error": dict(message=err, type="engine_error")}).encode() + b"\n\n")
                else:
                    self.wfile.write(chunk({}, fin["type"]))
                    if (r.get("stream_options") or {}).get("include_usage"): self.wfile.write(b"data: " + json.dumps(dict(id=rid, object="chat.completion.chunk", created=made, model=a.model, choices=[], usage=usage(msg))).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            elif err: self.fail(500, err, "engine_error")
            else: self.send(200, dict(id=rid, object="chat.completion", created=made, model=a.model, choices=[dict(index=0, message=dict(role="assistant", content=msg["text"]), finish_reason=fin["type"])], usage=usage(msg)))
        except (BrokenPipeError, ConnectionResetError): err = "client gone"
        except OSError as e:
            err = "engine: " + repr(e)
            if not began: self.fail(502, err, "engine_error")
        finally:
            c.close()                                       # the engine frees the slot of a client that went away
            with nlock: live -= 1
            if flog:
                i = msg["meta_info"] if msg else {}
                flog.write(json.dumps(dict(n=k, t=round(t0, 3), live=n_live, prompt=len(ids), cached=i.get("cached_tokens"), out=i.get("completion_tokens"), want=sp["max_new_tokens"], steps=(i.get("spec_verify_ct") or 0) + 1, tok_ms=round((t1 - t0) * 1e3, 1), first_ms=round((first - t0) * 1e3, 1) if first else None, all_ms=round((time.time() - t0) * 1e3, 1), err=err)) + "\n")
class S(ThreadingHTTPServer): daemon_threads = True; request_queue_size = 256
print(f"front for {a.engine}, {a.max_context} tokens, port {a.port}", flush=True); S((a.host, a.port), H).serve_forever()
