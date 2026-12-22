"""All FFmpeg/ffprobe work: validate, normalise, stitch, mix, subtitle."""
import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} not found on PATH. Install FFmpeg (see README).")


def _run(args: list, cwd: Optional[Path] = None) -> None:
    proc = subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], cwd=cwd,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode:
        raise RuntimeError(f"FFmpeg failed: {proc.stderr.strip()[-1500:]}")


def probe(path) -> dict:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode:
        raise RuntimeError(f"Unreadable media file: {path}")
    return json.loads(proc.stdout)


def duration_of(path) -> float:
    return float(probe(path)["format"]["duration"])


def is_valid_video(path) -> bool:
    try:
        info = probe(path)
        return (any(s["codec_type"] == "video" for s in info["streams"])
                and float(info["format"]["duration"]) > 0.5)
    except (RuntimeError, KeyError, ValueError, OSError):
        return False


def normalize_clip(src, dst, duration: float, resolution: int, fps: int,
                   fade_in: bool = False, fade_out: bool = False) -> None:
    """Same size/fps/codec and exact length: trims long clips, holds the last frame on short ones."""
    w, h = (1920, 1080) if resolution == 1080 else (1280, 720)
    vf = [f"scale={w}:{h}:force_original_aspect_ratio=decrease",
          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2", "setsar=1", f"fps={fps}",
          f"tpad=stop_mode=clone:stop_duration={duration:.3f}",
          f"trim=duration={duration:.3f}", "setpts=PTS-STARTPTS"]
    fade = min(0.5, duration / 4)
    if fade_in:
        vf.append(f"fade=t=in:st=0:d={fade:.3f}")
    if fade_out:
        vf.append(f"fade=t=out:st={duration - fade:.3f}:d={fade:.3f}")
    _run(["-i", src, "-vf", ",".join(vf), "-an", "-c:v", "libx264", "-preset", "medium",
          "-crf", "20", "-pix_fmt", "yuv420p", dst])


def concat(files: List[Path], dst: Path, list_path: Path) -> None:
    """Concatenate same-format files. Paths are made absolute: FFmpeg resolves them
    relative to the list file, which was the original stitching bug."""
    lines = []
    for f in files:
        p = Path(f).resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{p}'\n")
    list_path.write_text("".join(lines), encoding="utf-8")
    _run(["-f", "concat", "-safe", "0", "-i", list_path, "-c", "copy", dst])


def fit_audio(src: Optional[Path], dst: Path, duration: float) -> None:
    """Exactly `duration` seconds of 48 kHz stereo: speed up (max 1.3x), pad or cut."""
    if src is None:
        _run(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{duration:.3f}", dst])
        return
    tempo = min(max(duration_of(src) / duration, 1.0), 1.3)
    if duration_of(src) / tempo > duration + 0.1:
        logger.warning("Narration too long for its scene and will be cut: %s", src)
    _run(["-i", src, "-af", f"atempo={tempo:.4f},apad", "-t", f"{duration:.3f}",
          "-ar", "48000", "-ac", "2", dst])


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_srt(segments: list, path: Path) -> bool:
    """segments: (start, length, text). Time inside a segment is split by text length."""
    import textwrap
    cues = []
    for start, length, text in segments:
        parts = textwrap.wrap(" ".join(text.split()), 84)
        total = sum(map(len, parts))
        for part in parts:
            share = length * len(part) / total
            cues.append((start, start + share, "\n".join(textwrap.wrap(part, 42))))
            start += share
    path.write_text("".join(f"{i}\n{_srt_time(a)} --> {_srt_time(b)}\n{t}\n\n"
                            for i, (a, b, t) in enumerate(cues, 1)), encoding="utf-8")
    return bool(cues)


def mux(video: Path, dst: Path, narration: Optional[Path] = None,
        music: Optional[Path] = None, subtitles: Optional[Path] = None,
        music_volume: float = 0.2) -> None:
    length = duration_of(video)
    args = ["-i", video]
    audio_inputs = []
    if narration:
        audio_inputs.append(len(audio_inputs) + 1)
        args += ["-i", narration]
    if music:
        audio_inputs.append(len(audio_inputs) + 1)
        args += ["-stream_loop", "-1", "-i", music]
    sub_index = len(audio_inputs) + 1
    if subtitles:
        args += ["-i", subtitles]
    args += ["-map", "0:v:0"]
    if music:
        gain = f"[{audio_inputs[-1]}:a]volume={music_volume if narration else 0.6}"
        graph = (f"{gain}[m];[1:a][m]amix=inputs=2:duration=first:normalize=0,alimiter[a]"
                 if narration else f"{gain}[a]")
        args += ["-filter_complex", graph, "-map", "[a]"]
    elif narration:
        args += ["-map", "1:a:0"]
    if subtitles:
        args += ["-map", f"{sub_index}:0", "-c:s", "mov_text"]
    args += ["-c:v", "copy"]
    if narration or music:
        args += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    args += ["-t", f"{length:.3f}", "-movflags", "+faststart", dst]
    _run(args)


def validate_final(path, expected_seconds: float, need_audio: bool) -> dict:
    info = probe(path)
    streams = {s["codec_type"]: s for s in info["streams"]}
    length = float(info["format"]["duration"])
    if "video" not in streams or (need_audio and "audio" not in streams):
        raise RuntimeError(f"Final file is missing a stream: {list(streams)}")
    if abs(length - expected_seconds) > max(1.0, expected_seconds * 0.02):
        raise RuntimeError(f"Final duration {length:.1f}s, expected {expected_seconds:.1f}s")
    return {"duration": round(length, 2), "width": streams["video"]["width"],
            "height": streams["video"]["height"], "streams": sorted(streams)}
