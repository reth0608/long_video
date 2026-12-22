"""Offline end-to-end tests. Real FFmpeg; mocked LLM, Replicate and TTS."""
import json
import subprocess
from types import SimpleNamespace

import pytest

from pipeline import clip_worker, video_processor as vp
from pipeline.clip_worker import ClipWorker
from pipeline.orchestrator import PipelineConfig, VideoPipeline
from pipeline.scene_splitter import SceneSplitter


def tone(path, seconds):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"sine=d={seconds}", str(path)], check=True)
    return path


class FakeVoice:
    def __init__(self, folder):
        self.folder = folder

    def check(self):
        self.folder.mkdir(parents=True, exist_ok=True)

    def generate_narration(self, text, name):
        return tone(self.folder / f"{name}.wav", 2)


class FakeSplitter(SceneSplitter):
    def __init__(self):
        super().__init__("huggingface", api_token="x")

    def _call_chat(self, prompt):
        return "```json\n" + json.dumps({"scenes": [
            {"description": d, "duration": 30, "narration": f"This is {d}.",
             "characters": "none"} for d in ("a red boat", "a blue hill")]}) + "\n```"


def config(tmp_path, **kw):
    return PipelineConfig(output_dir=str(tmp_path), project_name="t", primary_backend="local",
                          **kw)


def test_full_video_with_audio_and_subtitles_and_resume(tmp_path):
    cfg = config(tmp_path, music_file=str(tone(tmp_path / "music.wav", 1)))
    make = lambda: VideoPipeline(cfg, splitter=FakeSplitter(),
                                 audio=FakeVoice(tmp_path / "voice"))
    result = make().run("boats", 0.2)
    assert result["success"], result
    assert result["video_info"]["streams"] == ["audio", "subtitle", "video"]
    assert result["video_info"]["duration"] == pytest.approx(12, abs=0.3)
    assert "red boat" in (tmp_path / "t" / "prompts.json").read_text()
    clip = next((tmp_path / "t" / "clips").glob("*.mp4"))
    before = clip.stat().st_mtime_ns
    assert make().run("boats", 0.2)["success"]
    assert clip.stat().st_mtime_ns == before


def test_long_scene_durations_add_up(tmp_path):
    result = VideoPipeline(config(tmp_path, dry_run=True)).run("a film", 12)
    plan = json.loads((tmp_path / "t" / "plan.json").read_text())
    assert result["success"]
    assert sum(s["duration"] for s in plan["shots"]) == pytest.approx(720)
    assert max(s["duration"] for s in plan["shots"]) <= 6.001


def test_missing_token_fails_instead_of_faking(tmp_path, monkeypatch):
    monkeypatch.delenv("REPLICATE_API_TOKEN", raising=False)
    cfg = config(tmp_path, offline=True, skip_audio=True)
    cfg.primary_backend = "replicate"
    result = VideoPipeline(cfg).run("boats", 0.2)
    assert not result["success"] and result["final_video"] is None
    assert not list((tmp_path / "t" / "clips").glob("*.mp4"))


def test_cost_cap_blocks_before_any_call(tmp_path):
    cfg = config(tmp_path, offline=True)
    cfg.primary_backend = "replicate"
    result = VideoPipeline(cfg).run("boats", 5)
    assert "cap" in result["error"] and "clips_generated" not in result


def test_replicate_retry_does_not_buy_twice(tmp_path, monkeypatch):
    source = tmp_path / "src.mp4"
    ClipWorker(tmp_path, preferred_backend="local")._placeholder(source, 1, "x")
    created, downloads = [], []
    prediction = SimpleNamespace(id="p1", status="succeeded", output="https://x/y.mp4", error=None)
    client = SimpleNamespace(models=SimpleNamespace(predictions=SimpleNamespace(
        create=lambda **kw: created.append(kw) or prediction)))

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            downloads.append(1)
            if len(downloads) == 1:
                raise ConnectionError("connection reset")

        def iter_content(self, n):
            yield source.read_bytes()

    monkeypatch.setattr(clip_worker.requests, "get", lambda *a, **k: Response())
    worker = ClipWorker(tmp_path / "c", client=client, retry_delay=0)
    result = worker.generate("p", "1.1", 1)
    assert result.success and len(created) == 1 and len(downloads) == 2
    assert vp.is_valid_video(result.video_path)


def test_bad_llm_reply_raises_instead_of_using_example_scenes():
    class Bad(FakeSplitter):
        def _call_chat(self, prompt):
            return "sorry"

    with pytest.raises(RuntimeError):
        Bad().split("boats", 0.2, max_retries=1)
