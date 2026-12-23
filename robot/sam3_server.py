"""Finds named things in camera pictures with SAM 3. A small HTTP server next to the policy server.

    .venv-sam3/bin/python robot/sam3_server.py            # needs the sam3 repo, by default ~/Desktop/sam3

POST {"image": <base64 PNG>, "prompts": ["ketchup bottle", ...]} returns, per prompt, the matches found, best first:
{"ketchup bottle": [{"score": 0.93, "box": [x0, y0, x1, y1], "mask": <base64 1-bit PNG>}, ...]}
"""
import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.expanduser(os.environ.get("SAM3", "~/Desktop/sam3")))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402
from sam3.model_builder import build_sam3_image_model  # noqa: E402


class Finder:
    def __init__(self, threshold):
        self.processor = Sam3Processor(build_sam3_image_model(), confidence_threshold=threshold)
        self.lock = threading.Lock()

    @torch.inference_mode()
    def find(self, image, prompts):
        out = {}
        with self.lock, torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.processor.set_image(image)
            for prompt in prompts:
                self.processor.reset_all_prompts(state)
                r = self.processor.set_text_prompt(state=state, prompt=prompt)
                masks = r["masks"].squeeze(1).cpu().numpy().astype(bool)
                scores, boxes = r["scores"].float().cpu().numpy(), r["boxes"].float().cpu().numpy()
                out[prompt] = []
                for i in np.argsort(-scores):
                    buf = io.BytesIO()
                    Image.fromarray(masks[i]).save(buf, "PNG")
                    out[prompt].append(dict(score=round(float(scores[i]), 3), box=boxes[i].round(1).tolist(),
                                            mask=base64.b64encode(buf.getvalue()).decode()))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--threshold", type=float, default=0.3)
    args = ap.parse_args()
    finder = Finder(args.threshold)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                image = Image.open(io.BytesIO(base64.b64decode(body["image"]))).convert("RGB")
                start = time.time()
                result, code = finder.find(image, body["prompts"]), 200
                print("%d prompts in %.2f s" % (len(body["prompts"]), time.time() - start), flush=True)
            except Exception as e:
                result, code = {"error": repr(e)}, 500
            data = json.dumps(result).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    print("sam3 server on http://127.0.0.1:%d" % args.port, flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
