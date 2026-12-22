"""File handling for the Agensi skill. The agent runs the models; this never calls an API."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import video_processor as vp  # imported directly: skips the package's heavier dependencies

MAX_ATTEMPTS = 3


def save(d, m):
    tmp = d / "manifest.tmp"
    tmp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    tmp.replace(d / "manifest.json")


def load(d):
    return json.loads((d / "manifest.json").read_text(encoding="utf-8"))


def init(d, a):
    if (d / "manifest.json").exists():
        sys.exit("Project already exists; use 'next' to resume.")
    try:
        shots = json.loads(Path(a.shots).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        sys.exit(f"Cannot read shot list: {exc}")
    if not isinstance(shots, list) or not shots or not all(isinstance(s, dict) for s in shots):
        sys.exit("Shot list must be a non-empty JSON list of objects.")
    seen = set()
    for i, s in enumerate(shots):
        sid = str(s.get("id", ""))
        if not sid.replace("_", "").replace("-", "").isalnum() or sid in seen:
            sys.exit(f"Shot {i}: id must be unique letters, digits, - or _")
        seen.add(sid)
        if not str(s.get("prompt", "")).strip():
            sys.exit(f"Shot {sid}: empty prompt")
        try:
            length = float(s.get("duration", 0))
        except (TypeError, ValueError):
            sys.exit(f"Shot {sid}: duration must be a number")
        if not 2 <= length <= a.max_clip:
            sys.exit(f"Shot {sid}: duration must be 2 to {a.max_clip} s")
        s.update(id=sid, status="pending", attempts=0, clip=None)
    d.mkdir(parents=True, exist_ok=True)
    save(d, {"shots": shots})
    print(json.dumps({"shots": len(shots), "seconds": sum(float(s["duration"]) for s in shots)}))


def next_shot(d, a):
    m, previous = load(d), None
    for s in m["shots"]:
        if s["status"] != "done":
            if s["attempts"] >= MAX_ATTEMPTS:
                sys.exit(f"Shot {s['id']} failed {MAX_ATTEMPTS} times. Ask the user.")
            out = dict(s)
            if s.get("continuation") and previous:
                frame = (d / f"{s['id']}_start.png").resolve()
                # Trim first, so the seam frame is the last one that survives stitching.
                trimmed = d / "seam.mp4"
                vp.normalize_clip(previous["clip"], trimmed, float(previous["duration"]),
                                  a.resolution, 24)
                vp._run(["-sseof", "-1", "-i", trimmed, "-update", "1", frame])
                out["start_frame"] = str(frame)
            print(json.dumps(out, indent=2))
            return
        previous = s
    print(json.dumps({"complete": True}))


def record(d, a):
    m = load(d)
    s = next((s for s in m["shots"] if s["id"] == a.id), None)
    if not s:
        sys.exit(f"Unknown shot {a.id}")
    s["attempts"] += 1
    if a.clip:
        if not vp.is_valid_video(a.clip):
            save(d, m)
            sys.exit(f"Not a usable video: {a.clip}")
        got = vp.duration_of(a.clip)
        if got < float(s["duration"]) - 0.25:
            save(d, m)
            sys.exit(f"Clip is {got:.1f}s but shot {s['id']} needs {s['duration']}s")
        s.update(status="done", clip=str(Path(a.clip).resolve()))
    save(d, m)
    print(json.dumps(s))


def stitch(d, a):
    m = load(d)
    missing = [s["id"] for s in m["shots"] if s["status"] != "done"]
    if missing:
        sys.exit(f"Shots not finished: {', '.join(missing)}")
    work = d / "work"
    work.mkdir(exist_ok=True)
    parts = []
    for i, s in enumerate(m["shots"]):
        parts.append(work / f"clip_{i:04d}.mp4")
        vp.normalize_clip(s["clip"], parts[-1], float(s["duration"]), a.resolution, 24)
    silent = work / "video.mp4"
    vp.concat(parts, silent, work / "list.txt")
    total = sum(float(s["duration"]) for s in m["shots"])
    narration = None
    if a.narration:
        narration = work / "narration.wav"
        vp.fit_audio(Path(a.narration), narration, total)
    final = d / "final.mp4"
    vp.mux(silent, final, narration, a.music)
    print(json.dumps(vp.validate_final(final, total, bool(narration or a.music))))
    print(final.resolve())


p = argparse.ArgumentParser()
p.add_argument("command", choices=["init", "next", "record", "stitch"])
p.add_argument("project", type=Path)
p.add_argument("--shots")
p.add_argument("--max-clip", type=float, default=15)
p.add_argument("--id")
p.add_argument("--clip", help="omit to record a failed or rejected attempt")
p.add_argument("--narration")
p.add_argument("--music")
p.add_argument("--resolution", type=int, default=720, choices=[720, 1080])
a = p.parse_args()
vp.require_ffmpeg()
{"init": init, "next": next_shot, "record": record, "stitch": stitch}[a.command](a.project, a)
