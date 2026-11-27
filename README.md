# Anikume CDN — automatic 4× AI upscaling

This package keeps the existing `/encode` URL codec and `/img/<code>.webp` route from the supplied `main.go`. It adds a persistent local Python ONNX worker using Real-ESRGAN General x4v3.

## Behaviour

- `/encode?url=...` keeps the same JSON response and the same URL encoding format.
- `/img/<code>.webp` automatically attempts 4× AI super-resolution and returns WebP for successfully processed still images.
- `?upscale=0` bypasses AI and returns the original upstream image.
- Animated images are passed through unchanged so animation is not discarded.
- Images above `MAX_INPUT_PIXELS` are passed through unchanged if the worker rejects them.
- Results are cached in RAM for seven days. The first request for a URL does the inference; cached requests are much faster.

## Render settings

Use the included `render.yaml`. If the existing Render dashboard has manual command overrides, set:

Build command:

```sh
python3 -m venv .venv && .venv/bin/pip install --no-cache-dir -r requirements.txt && .venv/bin/python upscale_worker.py --download-only && go build -trimpath -ldflags="-s -w" -o app .
```

Start command:

```sh
./app
```

Health check path: `/healthz`.

## Environment variables

- `MAX_CACHE_MB=150`: RAM cache limit.
- `MAX_INPUT_PIXELS=1500000`: maximum input image pixel count for AI processing.
- `UPSCALE_TILE=128`: ONNX tile size; smaller tiles reduce peak memory but can be slower.
- `SECRET_KEY`: optional existing URL-code secret. Keep the same value as the current service if you previously set one, or old encoded URLs will no longer decode.

## Important performance note

This is CPU ONNX inference. No universal one-second response time is guaranteed. First requests can take several seconds or longer depending on image dimensions and Render CPU. Repeat requests served from RAM cache are much faster. The 4× model creates four times the width and four times the height (16× the pixel count). For a large image, the configured pixel cap intentionally avoids excessive memory use.

The model is downloaded from the public Hugging Face mirror during the Render build. The model card describes the Real-ESRGAN General x4v3 checkpoint as 1.21M parameters and 4.65 MB. Model authors: xinntao/Real-ESRGAN. Model license: BSD-3-Clause.
