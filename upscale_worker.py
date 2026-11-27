#!/usr/bin/env python3
"""Local CPU ONNX worker for automatic 4x image super-resolution."""
import io
import os
import sys
import warnings
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFile

MODEL_URL = "https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model.onnx"
MODEL_PATH = Path(os.getenv("UPSCALE_MODEL_PATH", "models/realesr-general-x4v3.onnx"))
HOST = "127.0.0.1"
PORT = int(os.getenv("UPSCALER_PORT", "8091"))
MAX_BODY = 15 * 1024 * 1024
MAX_PIXELS = int(os.getenv("MAX_INPUT_PIXELS", "1500000"))
TILE = int(os.getenv("UPSCALE_TILE", "128"))
OVERLAP = 8
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
warnings.simplefilter("ignore", Image.DecompressionBombWarning)
ImageFile.LOAD_TRUNCATED_IMAGES = False


def ensure_model():
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = MODEL_PATH.with_suffix(".download")
    request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Anikume-CDN/1.0"})
    print(f"Downloading 4x model to {MODEL_PATH} ...", flush=True)
    with urllib.request.urlopen(request, timeout=120) as response, open(temp_path, "wb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
    if temp_path.stat().st_size < 1_000_000:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError("Downloaded ONNX model is unexpectedly small")
    temp_path.replace(MODEL_PATH)
    print(f"Model downloaded ({MODEL_PATH.stat().st_size} bytes)", flush=True)


def tile_starts(length, tile, overlap):
    if length <= tile:
        return [0]
    step = max(1, tile - overlap)
    starts = list(range(0, max(1, length - tile + 1), step))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


class Upscaler:
    def __init__(self):
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = max(1, min(2, os.cpu_count() or 1))
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.lock = threading.Lock()
        print("ONNX model loaded on CPU", flush=True)

    def infer_tile(self, rgb):
        array = np.asarray(rgb, dtype=np.float32) / 255.0
        tensor = np.transpose(array, (2, 0, 1))[None, ...].copy()
        with self.lock:
            result = self.session.run([self.output_name], {self.input_name: tensor})[0]
        result = np.clip(result[0].transpose(1, 2, 0), 0.0, 1.0)
        return np.round(result * 255.0).astype(np.uint8)

    def upscale(self, raw):
        with Image.open(io.BytesIO(raw)) as source:
            source.load()
            # Do not destroy animation by converting an animated image to one frame.
            if getattr(source, "is_animated", False) and getattr(source, "n_frames", 1) > 1:
                return raw, Image.MIME.get(source.format, "application/octet-stream")

            width, height = source.size
            if width < 1 or height < 1 or width * height > MAX_PIXELS:
                raise ValueError(f"Image dimensions exceed limit ({MAX_PIXELS} input pixels)")

            has_alpha = "A" in source.getbands() or "transparency" in source.info
            rgba = source.convert("RGBA") if has_alpha else None
            rgb_image = source.convert("RGB")
            w, h = rgb_image.size
            pixels = np.asarray(rgb_image, dtype=np.uint8)
            output = np.empty((h * 4, w * 4, 3), dtype=np.uint8)

            xs = tile_starts(w, TILE, OVERLAP)
            ys = tile_starts(h, TILE, OVERLAP)
            for yi, y in enumerate(ys):
                y2 = min(y + TILE, h)
                for xi, x in enumerate(xs):
                    x2 = min(x + TILE, w)
                    patch = Image.fromarray(pixels[y:y2, x:x2], "RGB")
                    enlarged = self.infer_tile(patch)

                    crop_left = OVERLAP if xi > 0 else 0
                    crop_top = OVERLAP if yi > 0 else 0
                    crop_right = OVERLAP if xi < len(xs) - 1 else 0
                    crop_bottom = OVERLAP if yi < len(ys) - 1 else 0
                    sx1, sy1 = crop_left * 4, crop_top * 4
                    sx2 = enlarged.shape[1] - crop_right * 4
                    sy2 = enlarged.shape[0] - crop_bottom * 4
                    dx1, dy1 = (x + crop_left) * 4, (y + crop_top) * 4
                    dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)
                    output[dy1:dy2, dx1:dx2] = enlarged[sy1:sy2, sx1:sx2]

            result = Image.fromarray(output, "RGB")
            if rgba is not None:
                alpha = rgba.getchannel("A").resize((w * 4, h * 4), Image.Resampling.LANCZOS)
                result.putalpha(alpha)
            buffer = io.BytesIO()
            result.save(buffer, format="WEBP", quality=91, method=4)
            return buffer.getvalue(), "image/webp"


class Handler(BaseHTTPRequestHandler):
    server_version = "AnikumeUpscaler/1.0"

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"OK")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/upscale":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY:
                self.send_error(413, "Input image is empty or too large")
                return
            raw = self.rfile.read(length)
            data, content_type = self.server.upscaler.upscale(raw)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("X-Image-Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        except Exception as exc:
            message = str(exc).encode("utf-8", "replace")[:400]
            self.send_response(422)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(message)))
            self.end_headers()
            self.wfile.write(message)

    def log_message(self, fmt, *args):
        print("[upscaler] " + fmt % args, flush=True)


def main():
    ensure_model()
    if "--download-only" in sys.argv:
        return
    upscaler = Upscaler()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.upscaler = upscaler
    print(f"4x upscaler listening on {HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
