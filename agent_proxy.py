"""Between the agent harness and Ollama: writes every request the same way, so that the model can reuse its cache.

Claude Code sends the same earlier message once as a list of parts and once as plain text, and adds notes about its own
token budget. A local model then finds a difference near the start and reads the whole conversation again at every
step: 20 to 30 seconds for each call late in a run. Standard library only.

    python3 agent_proxy.py            # listens on 11500, passes on to Ollama on 11434
"""
import http.server
import json
import socketserver
import sys
import urllib.error
import urllib.request

OLLAMA = "http://localhost:11434"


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


def tidy(body):
    if "messages" in body:
        messages = [dict(m, content=plain(m["content"])) for m in body["messages"]]
        body["messages"] = [m for m in messages if not (
            m["role"] == "system" and isinstance(m["content"], str) and "<total_tokens>" in m["content"])]
    if isinstance(body.get("system"), list):
        body["system"] = [{k: v for k, v in p.items() if k != "cache_control"} for p in body["system"]
                          if "x-anthropic-billing-header" not in p.get("text", "")]
    for tool in body.get("tools", []):
        tool.pop("cache_control", None)
    return body


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            data = json.dumps(tidy(json.loads(data))).encode()
        except ValueError:
            pass
        headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "accept-encoding")}
        try:
            answer = urllib.request.urlopen(urllib.request.Request(OLLAMA + self.path, data, headers), timeout=600)
        except urllib.error.HTTPError as e:
            answer = e
        try:
            self.send_response(answer.status)
            for k, v in answer.headers.items():
                if k.lower() not in ("transfer-encoding", "connection"):
                    self.send_header(k, v)
            self.end_headers()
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
    print("agent proxy on http://127.0.0.1:%d" % port, flush=True)
    Server(("127.0.0.1", port), Handler).serve_forever()
