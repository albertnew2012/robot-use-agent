"""Between the agent harness and Ollama: writes every request the same way, so that the model can reuse its cache.

Claude Code sends the same earlier message once as a list of parts and once as plain text, and adds notes about its own
token budget. A local model then finds a difference near the start and reads the whole conversation again at every
step: 20 to 30 seconds for each call late in a run.
It also ends endless thinking: after THINK characters without an answer the model is asked again, with the end of its
own thoughts and thinking switched off, to say what it does next. THINK_CHARS=... sets another limit than 9000:
a lower one shortens the pauses between an agent's steps, 0 switches thinking off altogether.
It wakes Ollama up when that no longer answers.
And it leaves out all but the newest camera pictures and shortens the older answers of tools, so that a long run
does not outgrow the model.
Standard library only.

    python3 agent_proxy.py            # listens on 11500, passes on to Ollama on 11434
"""
import http.server
import json
import os
import socketserver
import sys
import time
import urllib.error
import urllib.request

OLLAMA = "http://localhost:11434"
THINK = int(os.environ.get("THINK_CHARS", 9000))  # characters of thinking before the model has to decide: 9000 are
# about 40 seconds, 1500 about 5. 0: no thinking at all
SILENCE = 120  # seconds without a word before the model is loaded anew
KEEP, STEP = 6, 6  # pictures: the newest 6 to 11 stay in the conversation
FULL, CUT = 16, 300  # tool answers: the newest 16 to 21 stay whole, older ones keep their first 300 characters


def plain(content):
    """Text parts joined to one string; anything with pictures or tools keeps its parts, without cache marks."""
    if isinstance(content, str):
        return content
    parts = [{k: v for k, v in p.items() if k != "cache_control"} for p in content]
    for p in parts:
        if p.get("type") == "tool_result" and isinstance(p.get("content"), list):
            p["content"] = [{k: v for k, v in c.items() if k != "cache_control"} for c in p["content"]]
    if all(p.get("type") == "text" for p in parts):
        return "\n".join(p["text"] for p in parts)
    return parts


def forget_pictures(messages):
    """Leave out all but the newest pictures. A long run collects more pictures than the model can hold; Ollama
    then drops the start of the conversation, the task with it, and answers with an error. Pictures go in groups
    of STEP, so that the conversation before them stays the same from one request to the next and can be reused."""
    spots = []
    for m in messages:
        if isinstance(m["content"], list):
            for i, p in enumerate(m["content"]):
                if p.get("type") == "image":
                    spots.append((m["content"], i))
                elif p.get("type") == "tool_result" and isinstance(p.get("content"), list):
                    spots += [(p["content"], k) for k, c in enumerate(p["content"]) if c.get("type") == "image"]
    for holder, i in spots[:max(0, (len(spots) - KEEP) // STEP * STEP)]:
        holder[i] = {"type": "text", "text": "[an older picture, no longer shown]"}


def shorten_answers(messages):
    """Cut the older answers of tools down to their beginning, and leave out the harness's notes on where it
    stored each picture. Pictures are not all that fills a long run: after 60 to 75 calls the conversation no
    longer fits the model (seen with GR00T as the policy, whose failed tries make runs long: four runs ended on
    Ollama's "no user query found in messages"). In groups, like the pictures, so that the cache stays usable."""
    answers = []
    for m in messages:
        if isinstance(m["content"], list):
            answers += [p for p in m["content"] if p.get("type") == "tool_result"]
    for p in answers:
        if isinstance(p.get("content"), list):
            p["content"] = [c for c in p["content"] if not (
                c.get("type") == "text" and c.get("text", "").startswith("[Image: source:"))] or p["content"][:1]
    for p in answers[:max(0, (len(answers) - FULL) // STEP * STEP)]:
        if isinstance(p.get("content"), str):
            if len(p["content"]) > CUT:
                p["content"] = p["content"][:CUT] + " ... [an older answer, shortened]"
        elif isinstance(p.get("content"), list):
            for c in p["content"]:
                if c.get("type") == "text" and len(c.get("text", "")) > CUT:
                    c["text"] = c["text"][:CUT] + " ... [an older answer, shortened]"


def forget_thoughts(messages):
    """Leave out the model's own thinking of all but its newest turns. In the fourth run that broke, the thinking
    of earlier turns was the largest part of the text in the conversation (95000 of 168000 characters), more
    than the answers of the tools. In groups, like the pictures."""
    turns = [m for m in messages if m["role"] == "assistant" and isinstance(m["content"], list)
             and any(p.get("type") in ("thinking", "redacted_thinking") for p in m["content"])]
    for m in turns[:max(0, (len(turns) - KEEP) // STEP * STEP)]:
        m["content"] = [p for p in m["content"] if p.get("type") not in ("thinking", "redacted_thinking")] or [
            {"type": "text", "text": "(thought, no longer shown)"}]


def tidy(body):
    if "messages" in body:
        messages = [dict(m, content=plain(m["content"])) for m in body["messages"]]
        forget_pictures(messages)
        shorten_answers(messages)
        forget_thoughts(messages)
        body["messages"] = [m for m in messages if not (
            m["role"] == "system" and isinstance(m["content"], str) and "<total_tokens>" in m["content"])]
    if isinstance(body.get("system"), list):
        body["system"] = [{k: v for k, v in p.items() if k != "cache_control"} for p in body["system"]
                          if "x-anthropic-billing-header" not in p.get("text", "")]
    for tool in body.get("tools", []):
        tool.pop("cache_control", None)
    return body


def decide_now(body, thoughts):
    """The same request, to be answered without more thinking."""
    last = body["messages"][-1]
    parts = [{"type": "text", "text": last["content"]}] if isinstance(last["content"], str) else list(last["content"])
    parts.append({"type": "text", "text": "You have thought about this for long enough. Your thoughts ended with:\n..." +
                  thoughts[-2500:] + "\n\nDecide now: one short line on what you do and why, then the tool call."})
    return dict(body, messages=body["messages"][:-1] + [dict(last, content=parts)], thinking={"type": "disabled"})


def ask(path, data, headers, model):
    """Sends a request to Ollama. Ollama can get stuck on a request that was broken off: loading the model anew helps."""
    request = urllib.request.Request(OLLAMA + path, data, headers)
    try:
        return urllib.request.urlopen(request, timeout=SILENCE)
    except TimeoutError:
        print(time.strftime("%H:%M:%S"), "STUCK: no answer for %d s, loading the model anew" % SILENCE, flush=True)
    unload = json.dumps({"model": model, "keep_alive": 0}).encode()
    urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/generate", unload), timeout=30).read()
    for _ in range(30):
        if not json.load(urllib.request.urlopen(OLLAMA + "/api/ps", timeout=30))["models"]:
            break
        time.sleep(1)
    return urllib.request.urlopen(request, timeout=600)


def events(answer):
    """Server-sent events, one at a time."""
    lines = []
    for line in answer:
        lines.append(line)
        if not line.strip():
            text = b"".join(lines)
            data = next((x[5:] for x in lines if x.startswith(b"data:")), b"{}")
            lines = []
            try:
                yield text, json.loads(data)
            except ValueError:
                yield text, {}


class Handler(http.server.BaseHTTPRequestHandler):
    def relay(self, answer, body, headers):
        """Pass an answer on as it comes, and cut thinking that does not end."""
        thoughts, answering = "", False
        for text, e in events(answer):
            self.wfile.write(text)
            self.wfile.flush()
            delta = e.get("delta") or {}
            thoughts += delta.get("thinking") or ""
            answering |= (e.get("content_block") or {}).get("type") in ("text", "tool_use")
            if THINK and len(thoughts) > THINK and not answering:
                break
        else:
            return
        answer.close()
        print(time.strftime("%H:%M:%S"), "cut after %d characters of thinking" % len(thoughts), flush=True)
        time.sleep(1)  # asked again at once, Ollama got stuck one time in about twenty
        index = e.get("index", 0)
        self.event("content_block_stop", {"type": "content_block_stop", "index": index})
        again = ask(self.path, json.dumps(decide_now(body, thoughts)).encode(), headers, body.get("model"))
        for _, e in events(again):
            if e.get("type") in (None, "message_start"):
                continue
            if "index" in e:
                e["index"] += index + 1
            self.event(e["type"], e)

    def event(self, name, data):
        self.wfile.write(("event: %s\ndata: %s\n\n" % (name, json.dumps(data))).encode())
        self.wfile.flush()

    def do_POST(self):
        data, body = self.rfile.read(int(self.headers.get("Content-Length", 0))), {}
        try:
            body = tidy(json.loads(data))
            if not THINK and body.get("messages"):
                body["thinking"] = {"type": "disabled"}
            data = json.dumps(body).encode()
        except ValueError:
            pass
        headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "accept-encoding")}
        try:
            answer = ask(self.path, data, headers, body.get("model"))
        except urllib.error.HTTPError as e:
            answer = e
        try:
            self.send_response(answer.status)
            for k, v in answer.headers.items():
                if k.lower() not in ("transfer-encoding", "connection"):
                    self.send_header(k, v)
            self.end_headers()
            if body.get("stream") and body.get("messages") and answer.status == 200:
                return self.relay(answer, body, headers)
            while True:
                chunk = answer.read1(8192)
                if not chunk:
                    break
                self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the harness gave up on this request

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    do_HEAD = do_GET

    def log_message(self, *args):
        pass


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = daemon_threads = True


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 11500
    print("agent proxy on http://127.0.0.1:%d, thinking: %s" % (port, "cut after %d characters" % THINK if THINK else "off"), flush=True)
    Server(("127.0.0.1", port), Handler).serve_forever()
