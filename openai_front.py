#!/usr/bin/env python3
"""OpenAI-compatible front for the engine: POST /v1/chat/completions (streaming, tools, reasoning), GET /v1/models, GET /health.
  openai_front.py --engine http://127.0.0.1:30000 --tokenizer /weights --port 8000
The engine decodes greedily. A request that asks for sampling (temperature > 0) is refused unless --force-greedy is given."""
import argparse, http.client, json, time, urllib.parse, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from jinja2.sandbox import ImmutableSandboxedEnvironment
MODEL = "GLM-5.4"; TC, TCE = "<tool_call>", "</tool_call>"

class Bad(Exception): pass
def template(path):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, ensure_ascii=False, **k: json.dumps(x, ensure_ascii=ensure_ascii); return env.from_string(open(path + "/chat_template.jinja", encoding="utf-8").read())
def render(tpl, r):
    msgs = json.loads(json.dumps(r.get("messages") or []))
    if not msgs: raise Bad("messages is empty")
    for m in msgs:
        if m.get("role") == "developer": m["role"] = "system"
        if m.get("role") not in ("system", "user", "assistant", "tool"): raise Bad(f"unknown role {m.get('role')!r}")
        if isinstance(m.get("content"), list) and any(p.get("type") != "text" for p in m["content"] if isinstance(p, dict)): raise Bad("this engine reads text only")
        for t in m.get("tool_calls") or []:
            f = t.get("function", t)
            if isinstance(f.get("arguments"), str):
                try: f["arguments"] = json.loads(f["arguments"] or "{}")
                except ValueError: raise Bad("tool_calls[].function.arguments is not JSON")
            if not isinstance(f.get("arguments", {}), dict): raise Bad("tool arguments must be a JSON object")
            f.setdefault("arguments", {})
    kw = dict(r.get("chat_template_kwargs") or {})
    if r.get("reasoning_effort"): kw["reasoning_effort"] = r["reasoning_effort"]
    tools = None if r.get("tool_choice") == "none" else r.get("tools") or None
    return tpl.render(messages=msgs, tools=tools, add_generation_prompt=True, **kw)

def schema_type(tools, name, key):
    for t in tools or []:
        f = t.get("function", t)
        if f.get("name") == name: return ((f.get("parameters") or {}).get("properties") or {}).get(key, {}).get("type")
def parse_call(body, tools):
    """name<arg_key>k</arg_key><arg_value>v</arg_value>... -> (name, arguments as JSON text)"""
    name, *rest = body.split("<arg_key>"); name = name.strip(); args = {}
    for p in rest:
        k, _, v = p.partition("</arg_key>"); k = k.strip(); v = v.partition("<arg_value>")[2]; v = v[:v.rfind("</arg_value>")] if "</arg_value>" in v else v
        ty = schema_type(tools, name, k)
        if ty != "string":                             # numbers, booleans, objects, lists; a value that is not JSON stays text
            try: v = json.loads(v)
            except ValueError: pass
        args[k] = v
    return name, json.dumps(args, ensure_ascii=False)

class Split:
    """Cuts the growing answer text into ('reasoning_content' | 'content', text) and ('tool', (name, arguments)) events. The prompt ends with <think>."""
    def __init__(s, tools): s.tools, s.mode, s.pos, s.calls, s.lead = tools, "reasoning_content", 0, 0, True
    def feed(s, full, end=False):
        ev = []
        while True:
            t = full[s.pos:]
            if s.mode == "tool":
                i = t.find(TCE)
                if i < 0:
                    if end and t.strip(): ev.append(("content", TC + t)); s.pos = len(full)       # cut off in the middle of a call: hand it over as text
                    return ev
                ev.append(("tool", parse_call(t[:i], s.tools))); s.calls += 1; s.pos += i + len(TCE); s.mode = "content"; s.lead = True; continue
            marks = ["</think>", TC] if s.mode == "reasoning_content" else [TC]
            hits = [(t.find(m), m) for m in marks if t.find(m) >= 0]; i, m = min(hits) if hits else (len(t), None)
            if m is None and not end:                  # keep back what may be the start of a mark, or white space that may belong to one
                keep = max((n for q in marks for n in range(1, len(q)) if t.endswith(q[:n])), default=0); i -= keep
                i = len(t[:i].rstrip()) if s.mode == "content" else i
            x = t[:i]
            if s.mode == "content" and m == TC: x = x.rstrip()
            if s.lead and s.mode == "content": x = x.lstrip()
            if x: ev.append((s.mode, x)); s.lead = False
            s.pos += i
            if m is None: return ev
            s.pos += len(m); s.mode = "tool" if m == TC else "content"; s.lead = True

def engine_stream(url, text, sp):
    u = urllib.parse.urlparse(url); c = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
    try:
        c.request("POST", "/generate", json.dumps(dict(text=text, sampling_params=sp, stream=True)), {"Content-Type": "application/json"}); r = c.getresponse()
        if r.status != 200: raise (Bad if r.status == 400 else RuntimeError)(json.loads(r.read() or b"{}").get("error", f"engine status {r.status}"))
        for line in r:
            if not line.startswith(b"data: "): continue
            d = line[6:].strip()
            if d == b"[DONE]": return
            d = json.loads(d)
            if "error" in d: raise RuntimeError(d["error"])
            yield d
    finally: c.close()                                 # closing early makes the engine stop the request

def check(r):
    """Raises Bad for a body that is not a chat request."""
    def whole(k, hi=1 << 30):
        v = r.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= hi): raise Bad(f"{k} must be a whole number of at least 1")
    if not isinstance(r, dict): raise Bad("the request must be a JSON object")
    m = r.get("messages")
    if not isinstance(m, list) or not m: raise Bad("messages must be a non-empty list")
    for x in m:
        if not isinstance(x, dict) or not isinstance(x.get("role"), str): raise Bad("every message must be an object with a role")
        c = x.get("content")
        if not (c is None or isinstance(c, str) or isinstance(c, list) and all(isinstance(q, dict) for q in c)): raise Bad("content must be text or a list of parts")
        t = x.get("tool_calls")
        if t is not None and not (isinstance(t, list) and all(isinstance(q, dict) and isinstance(q.get("function"), dict) for q in t)): raise Bad("tool_calls must be a list of function calls")
    t = r.get("tools")
    if t is not None and not (isinstance(t, list) and all(isinstance(q, dict) and isinstance(q.get("function"), dict) and isinstance(q["function"].get("name"), str) for q in t)): raise Bad("tools must be a list of functions")
    if "ignore_eos" in r and type(r["ignore_eos"]) is not bool: raise Bad("ignore_eos must be a boolean")
    whole("max_tokens"); whole("max_completion_tokens"); v = r.get("temperature")
    if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))): raise Bad("temperature must be a number")
    for k in ("stream",):
        if not isinstance(r.get(k) or False, bool): raise Bad(f"{k} must be true or false")
    if not isinstance(r.get("stream_options") or {}, dict): raise Bad("stream_options must be an object")

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"; a = None; tpl = None
    def log_message(self, *_): pass
    def send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def fail(self, code, msg): self.send(code, dict(error=dict(message=msg, type="invalid_request_error" if code < 500 else "server_error")))
    def do_GET(self):
        if self.path == "/v1/models": return self.send(200, dict(object="list", data=[dict(id=MODEL, object="model", owned_by="zai-org")]))
        if self.path == "/health":
            try: u = urllib.parse.urlparse(self.a.engine); c = http.client.HTTPConnection(u.hostname, u.port, timeout=5); c.request("GET", "/health"); r = c.getresponse(); return self.send(r.status, json.loads(r.read()))
            except OSError as e: return self.fail(503, f"engine not reachable: {e}")
        self.fail(404, "not found")
    def do_POST(self):
        size = self.headers.get("Content-Length", "0")
        if not size.isdigit() or int(size) > 1 << 28: self.close_connection = True; return self.fail(400, "a Content-Length of at most 256 MB is needed")
        raw = self.rfile.read(int(size))
        if self.path != "/v1/chat/completions": return self.fail(404, "not found")
        try:
            r = json.loads(raw); check(r)
            if (r.get("temperature") or 0) > 0 and not self.a.force_greedy: raise Bad("this engine is greedy only: send temperature 0 (or start the front with --force-greedy)")
            if (r.get("n") or 1) != 1: raise Bad("n must be 1")
            if isinstance(r.get("tool_choice"), dict) or r.get("tool_choice") == "required": raise Bad("tool_choice can be 'auto' or 'none'")
            try: text = render(self.tpl, r); text.encode()
            except Bad: raise
            except Exception as e: raise Bad(f"the chat template refuses these messages: {e}")
        except (ValueError, RecursionError, Bad) as e: return self.fail(400, str(e) or "bad request")
        sp = dict(temperature=0, max_new_tokens=int(r.get("max_completion_tokens") or r.get("max_tokens") or self.a.max_tokens))
        if "ignore_eos" in r: sp["ignore_eos"] = r["ignore_eos"]
        if r.get("stop"): sp["stop"] = r["stop"]
        rid, now, stream = "chatcmpl-" + uuid.uuid4().hex, int(time.time()), bool(r.get("stream")); began = False; split = Split(r.get("tools")); acc = dict(reasoning_content="", content=""); calls = []; meta = {}; fin = None
        def chunk(delta, reason=None, usage=None):
            o = dict(id=rid, object="chat.completion.chunk", created=now, model=MODEL, choices=[] if usage else [dict(index=0, delta=delta, finish_reason=reason)])
            if usage: o["usage"] = usage
            self.wfile.write(b"data: " + json.dumps(o, ensure_ascii=False).encode() + b"\n\n"); self.wfile.flush()
        gen = engine_stream(self.a.engine, text, sp)
        try:
            for d in gen:
                if stream and not began:
                    self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.end_headers(); began = True; chunk(dict(role="assistant", content=""))
                meta = d["meta_info"]; fin = meta.get("finish_reason")
                for kind, x in split.feed(d["text"], bool(fin)):
                    if kind == "tool": c = dict(id="call_" + uuid.uuid4().hex[:24], type="function", function=dict(name=x[0], arguments=x[1])); calls.append(c); delta = dict(tool_calls=[dict(index=len(calls) - 1, **c)])
                    else: acc[kind] += x; delta = {kind: x}
                    if stream: chunk(delta)
            if not fin: raise RuntimeError("the engine ended the stream early")
            reason = "tool_calls" if calls and fin["type"] == "stop" else fin["type"]
            use = dict(prompt_tokens=meta["prompt_tokens"], completion_tokens=meta["completion_tokens"], total_tokens=meta["prompt_tokens"] + meta["completion_tokens"], prompt_tokens_details=dict(cached_tokens=meta.get("cached_tokens", 0)))
            if stream:
                chunk({}, reason)
                if (r.get("stream_options") or {}).get("include_usage"): chunk(None, usage=use)
                self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush(); self.close_connection = True
            else:
                m = dict(role="assistant", content=acc["content"] or None, reasoning_content=acc["reasoning_content"] or None)
                if calls: m["tool_calls"] = calls
                self.send(200, dict(id=rid, object="chat.completion", created=now, model=MODEL, choices=[dict(index=0, message=m, finish_reason=reason)], usage=use))
        except (BrokenPipeError, ConnectionResetError): self.close_connection = True
        except (Bad, RuntimeError, OSError) as e:
            if began: self.wfile.write(b"data: " + json.dumps(dict(error=dict(message=str(e)))).encode() + b"\n\n"); self.close_connection = True
            else: self.fail(400 if isinstance(e, Bad) else 502, str(e))
        finally: gen.close()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("--engine", default="http://127.0.0.1:30000"); A("--tokenizer", required=True, help="directory with chat_template.jinja"); A("--host", default="127.0.0.1"); A("--port", type=int, default=8000); A("--max-tokens", type=int, default=8192, help="when the request does not say")
    A("--force-greedy", action="store_true", help="answer requests that ask for sampling with greedy decoding"); H.a = ap.parse_args(); H.tpl = template(H.a.tokenizer); print("ready", flush=True); ThreadingHTTPServer((H.a.host, H.a.port), H).serve_forever()
