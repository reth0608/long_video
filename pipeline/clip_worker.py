"""Clip generation. Backends: replicate (real) and local (explicit test placeholder)."""
import argparse
import base64
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

from pipeline import video_processor as vp

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "minimax/video-01"
TRANSIENT = ("429", "500", "502", "503", "504", "timeout", "timed out", "connection", "throttled")


@dataclass
class ClipResult:
    success: bool
    video_path: Optional[str]
    duration: float
    backend_used: str
    generation_time: float = 0.0
    error: Optional[str] = None
    reused: bool = False


class ClipWorker:
    def __init__(self, output_dir="./output/clips", replicate_token: Optional[str] = None,
                 preferred_backend: str = "replicate", model: str = DEFAULT_MODEL,
                 default_duration: float = 6.0, resolution: int = 720,
                 max_retries: int = 3, retry_delay: float = 10.0, timeout: float = 900.0,
                 client=None):
        if preferred_backend not in ("replicate", "local"):
            raise ValueError(f"Unsupported backend '{preferred_backend}' (use replicate or local)")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.token = replicate_token or os.getenv("REPLICATE_API_TOKEN")
        self.backend = preferred_backend
        self.model = model
        self.default_duration = default_duration
        self.resolution = resolution
        self.max_retries = max(1, max_retries)
        self.retry_delay = retry_delay
        self.timeout = timeout
        self._client = client

    def cache_key(self, prompt: str) -> str:
        return hashlib.sha256(f"{self.backend}|{self.model}|{prompt}".encode()).hexdigest()

    def _paths(self, shot_id):
        return self.output_dir / f"shot_{shot_id}.mp4", self.output_dir / f"shot_{shot_id}.json"

    def _read_meta(self, shot_id, prompt) -> dict:
        try:
            meta = json.loads(self._paths(shot_id)[1].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return meta if meta.get("key") == self.cache_key(prompt) else {}

    def is_done(self, shot_id: str, prompt: str) -> bool:
        video = self._paths(shot_id)[0]
        return bool(self._read_meta(shot_id, prompt).get("done")) and vp.is_valid_video(video)

    def generate(self, prompt: str, shot_id: str, duration: Optional[float] = None,
                 input_image: Optional[str] = None) -> ClipResult:
        duration = duration or self.default_duration
        video, meta_path = self._paths(shot_id)
        start = time.time()
        if self.is_done(shot_id, prompt):
            return ClipResult(True, str(video), duration, self.backend, reused=True)
        meta = self._read_meta(shot_id, prompt)
        meta.update(key=self.cache_key(prompt), prompt=prompt, backend=self.backend,
                    model=self.model, done=False)

        def save():
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        part = video.with_suffix(".part.mp4")
        error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if self.backend == "local":
                    self._placeholder(part, duration, shot_id)
                else:
                    self._replicate(prompt, part, input_image, meta, save)
                if not vp.is_valid_video(part):
                    meta.pop("output_url", None)
                    raise RuntimeError("downloaded file is not a playable video")
                part.replace(video)
                meta["done"] = True
                save()
                return ClipResult(True, str(video), duration, self.backend, time.time() - start)
            except Exception as exc:  # provider SDKs raise many types
                error = f"{type(exc).__name__}: {exc}"
                logger.warning("Shot %s attempt %d failed: %s", shot_id, attempt, error)
                if attempt == self.max_retries or not any(t in error.lower() for t in TRANSIENT):
                    break
                time.sleep(self.retry_delay * attempt)
        part.unlink(missing_ok=True)
        return ClipResult(False, None, duration, self.backend, time.time() - start, error)

    def _replicate(self, prompt, dst, input_image, meta, save):
        """Create once, poll, download. The prediction id is saved so a rerun or retry
        picks up the paid-for job instead of buying another."""
        if self._client is None:
            if not self.token:
                raise RuntimeError("REPLICATE_API_TOKEN is not set")
            import replicate
            self._client = replicate.Client(api_token=self.token)
        if not meta.get("output_url"):
            if meta.get("prediction_id"):
                prediction = self._client.predictions.get(meta["prediction_id"])
            else:
                data = {"prompt": prompt[:2000]}
                if input_image:
                    encoded = base64.b64encode(Path(input_image).read_bytes()).decode()
                    data["first_frame_image"] = f"data:image/jpeg;base64,{encoded}"
                prediction = self._client.models.predictions.create(model=self.model, input=data)
                meta["prediction_id"] = prediction.id
                save()
            deadline = time.time() + self.timeout
            while prediction.status not in ("succeeded", "failed", "canceled"):
                if time.time() > deadline:
                    raise TimeoutError("prediction timed out; rerun to resume waiting for it")
                time.sleep(5)
                prediction.reload()
            if prediction.status != "succeeded":
                meta.pop("prediction_id", None)
                save()
                raise RuntimeError(f"prediction {prediction.status}: {prediction.error}")
            out = prediction.output
            out = out[0] if isinstance(out, list) else out
            meta["output_url"] = str(getattr(out, "url", out))
            save()
        with requests.get(meta["output_url"], stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with open(dst, "wb") as fh:
                for chunk in resp.iter_content(1 << 20):
                    fh.write(chunk)

    def _placeholder(self, dst, duration, shot_id):
        """FFmpeg test pattern, for checking the pipeline without spending money."""
        hue = int(hashlib.md5(str(shot_id).encode()).hexdigest()[:4], 16) % 360
        vp._run(["-f", "lavfi", "-i", f"testsrc2=s=640x360:r=25:d={duration:.3f}",
                 "-vf", f"hue=h={hue}", "-pix_fmt", "yuv420p", dst])


def main():
    parser = argparse.ArgumentParser(description="Generate one clip")
    parser.add_argument("prompt")
    parser.add_argument("--id", default="test")
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--backend", default="replicate", choices=["replicate", "local"])
    parser.add_argument("--image")
    parser.add_argument("--output-dir", default="./output/clips")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    worker = ClipWorker(args.output_dir, preferred_backend=args.backend)
    print(worker.generate(args.prompt, args.id, args.duration, args.image))


if __name__ == "__main__":
    main()
