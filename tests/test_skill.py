import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).parent.parent / "scripts" / "skill.py"
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")


def run(*args):
    return subprocess.run([sys.executable, str(SKILL), *map(str, args)],
                          capture_output=True, text=True)


def clip(path, source):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source,
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def start(tmp_path, shots):
    (tmp_path / "s.json").write_text(json.dumps(shots))
    return run("init", tmp_path / "p", "--shots", tmp_path / "s.json")


def test_bad_duration_is_explained(tmp_path):
    out = start(tmp_path, [{"id": "a", "duration": "x", "prompt": "p"}])
    assert out.returncode and "must be a number" in out.stderr
    assert "Traceback" not in out.stderr


def test_short_clip_rejected_and_counted(tmp_path):
    start(tmp_path, [{"id": "a", "duration": 5, "prompt": "p"}])
    short = clip(tmp_path / "c.mp4", "color=red:d=2:s=320x180")
    assert run("record", tmp_path / "p", "--id", "a", "--clip", short).returncode
    shot = json.loads((tmp_path / "p" / "manifest.json").read_text())["shots"][0]
    assert (shot["status"], shot["attempts"]) == ("pending", 1)


def test_seam_frame_ignores_trimmed_footage(tmp_path):
    start(tmp_path, [{"id": "a", "duration": 2, "prompt": "p"},
                     {"id": "b", "duration": 2, "prompt": "p", "continuation": True}])
    # red for the planned 2 s, then blue that stitching throws away
    long = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:d=2:s=320x180",
                    "-f", "lavfi", "-i", "color=blue:d=2:s=320x180", "-filter_complex",
                    "concat=n=2:v=1:a=0", "-pix_fmt", "yuv420p", str(long)], check=True)
    assert run("record", tmp_path / "p", "--id", "a", "--clip", long).returncode == 0
    frame = json.loads(run("next", tmp_path / "p").stdout)["start_frame"]
    rgb = subprocess.run(["ffmpeg", "-v", "error", "-i", frame, "-vf", "scale=1:1", "-f",
                          "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    assert rgb[0] > 200 and rgb[2] < 60
