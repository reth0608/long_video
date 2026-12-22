"""Prompt -> scenes -> shots -> clips -> narration/music/subtitles -> validated MP4."""
import argparse
import json
import logging
import math
import re
import sys
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline import video_processor as vp
from pipeline.audio_pipeline import AudioPipeline
from pipeline.clip_worker import ClipWorker
from pipeline.continuity_manager import ContinuityManager
from pipeline.prompt_templates import Scene, Shot, SALT_FLATS_EXAMPLE, shot_to_video_prompt
from pipeline.scene_splitter import SceneSplitter
from pipeline.shot_planner import ShotPlanner

logger = logging.getLogger("pipeline")


@dataclass
class PipelineConfig:
    output_dir: str = "./output"
    project_name: str = ""          # default: derived from the prompt
    resolution: int = 720
    fps: int = 24
    default_clip_duration: float = 6.0
    primary_backend: str = "replicate"
    video_model: str = "minimax/video-01"
    llm_provider: str = "huggingface"
    llm_model: str = "meta-llama/Llama-3.1-8B-Instruct"
    tts_engine: str = "auto"
    tts_voice: str = "v2/en_speaker_6"
    max_retries: int = 3
    retry_delay: float = 10.0
    cost_per_clip: float = 0.50     # estimate only; check the model's current price
    max_cost: float = 5.0
    dry_run: bool = False
    offline: bool = False
    skip_audio: bool = False
    skip_narration: bool = False
    skip_music: bool = False
    music_file: Optional[str] = None
    subtitles: bool = True
    chain_frames: bool = False
    allow_partial: bool = False

    @classmethod
    def from_yaml(cls, path, **overrides) -> "PipelineConfig":
        data = {}
        if path and Path(path).exists():
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
            get = lambda *keys: _dig(raw, keys)
            data = {
                "output_dir": get("project", "output_dir"),
                "resolution": get("video", "resolution"), "fps": get("video", "fps"),
                "default_clip_duration": get("video", "default_clip_duration"),
                "primary_backend": get("backend", "primary"),
                "video_model": get("backend", "replicate", "model"),
                "llm_provider": get("llm", "provider"), "llm_model": get("llm", "model"),
                "tts_engine": get("audio", "tts", "engine"),
                "tts_voice": get("audio", "tts", "voice"),
                "max_retries": get("quality", "max_retries"),
                "retry_delay": get("quality", "retry_delay"),
                "cost_per_clip": get("budget", "cost_per_clip_usd"),
                "max_cost": get("budget", "max_cost_usd"),
            }
        data.update(overrides)
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names and v is not None})


def _dig(data, keys):
    for key in keys:
        data = data.get(key) if isinstance(data, dict) else None
    return data


class VideoPipeline:
    def __init__(self, config: Optional[PipelineConfig] = None, clip_worker=None,
                 splitter=None, audio=None):
        self.config = config or PipelineConfig()
        self._clip_worker, self._splitter, self._audio = clip_worker, splitter, audio

    # --- planning -----------------------------------------------------------
    def _plan(self, prompt, minutes, plan_path: Path):
        if plan_path.exists():
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if prompt and (plan["prompt"], plan["minutes"]) != (prompt, minutes):
                raise RuntimeError(f"{plan_path.parent} holds a different prompt or duration. "
                                   "Use another --project-name.")
            logger.info("Resuming from %s", plan_path)
            return ([Scene(**s) for s in plan["scenes"]], [Shot(**s) for s in plan["shots"]],
                    plan["prompt"], plan["minutes"])
        c = self.config
        if c.dry_run and prompt == SALT_FLATS_EXAMPLE["user_prompt"]:
            scenes = [Scene(**asdict(s)) for s in SALT_FLATS_EXAMPLE["example_scenes"]]
            SceneSplitter.fit_durations(scenes, minutes * 60)
        else:
            splitter = self._splitter or SceneSplitter(c.llm_provider, c.llm_model)
            scenes = splitter.split(prompt, minutes, offline_mode=c.offline or c.dry_run).scenes
        planner = ShotPlanner(default_shot_duration=c.default_clip_duration)
        shots = planner.plan_all_scenes(scenes).shots
        plan_path.write_text(json.dumps(
            {"prompt": prompt, "minutes": minutes, "scenes": [asdict(s) for s in scenes],
             "shots": [asdict(s) for s in shots]}, indent=2), encoding="utf-8")
        return scenes, shots, prompt, minutes

    # --- run ----------------------------------------------------------------
    def run(self, user_prompt: str, target_duration: float = 1.0,
            progress_callback: Optional[Callable] = None) -> dict:
        c = self.config
        name = c.project_name or (
            re.sub(r"[^a-z0-9]+", "-", user_prompt.lower()).strip("-")[:40] or "video")
        project = Path(c.output_dir) / name
        result = {"success": False, "final_video": None, "project_dir": str(project),
                  "errors": []}
        handler = None

        def progress(stage, current, total, message):
            if progress_callback:
                progress_callback(stage, current, total, message)
            logger.info("%s %d/%d %s", stage, current, total, message)

        try:
            if not math.isfinite(target_duration) or not 0.05 <= target_duration <= 30:
                raise ValueError("Duration must be between 0.05 and 30 minutes")
            project.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(project / "pipeline.log", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
            logging.getLogger().addHandler(handler)
            logger.setLevel(logging.INFO)

            progress("scene_splitting", 0, 1, "Planning scenes")
            scenes, shots, user_prompt, target_duration = self._plan(
                user_prompt, target_duration, project / "plan.json")
            by_id = {s.id: s for s in scenes}
            prompts = {s.id: shot_to_video_prompt(s, by_id[s.scene_id]) for s in shots}
            (project / "prompts.json").write_text(json.dumps(prompts, indent=2), encoding="utf-8")
            result.update(scenes=len(scenes), shots=len(shots))
            progress("shot_planning", len(scenes), len(scenes), f"{len(shots)} shots")

            worker = self._clip_worker or ClipWorker(
                project / "clips", preferred_backend=c.primary_backend, model=c.video_model,
                resolution=c.resolution, max_retries=c.max_retries, retry_delay=c.retry_delay)
            todo = sum(not worker.is_done(s.id, prompts[s.id]) for s in shots)
            cost = todo * c.cost_per_clip if c.primary_backend == "replicate" else 0.0
            result["estimated_cost_usd"] = round(cost, 2)
            progress("cost_estimate", todo, len(shots), f"about ${cost:.2f} for {todo} new clips")
            if c.dry_run:
                result["success"] = True
                return result

            # Everything that can fail for free is checked before money is spent.
            vp.require_ffmpeg()
            if cost > c.max_cost:
                raise RuntimeError(f"Estimated ${cost:.2f} exceeds the ${c.max_cost:.2f} cap. "
                                   "Raise --max-cost to proceed.")
            audio = self._audio or AudioPipeline(project / "audio", "none" if c.skip_audio
                                                 or c.skip_narration else c.tts_engine, c.tts_voice)
            narrate = not (c.skip_audio or c.skip_narration) and any(s.narration for s in scenes)
            if narrate:
                audio.check()
            if c.music_file and not Path(c.music_file).is_file():
                raise RuntimeError(f"Music file not found: {c.music_file}")

            clips, previous, failures = [], None, 0
            continuity = ContinuityManager(str(project / "frames"), use_vision_model=False)
            for i, shot in enumerate(shots, 1):
                progress("clip_generation", i - 1, len(shots), f"Shot {shot.id}")
                image = None
                if c.chain_frames and previous and shot.transition_in == "cut":
                    image = continuity.extract_last_frame(previous, shot.id)
                clip = worker.generate(prompts[shot.id], shot.id, shot.duration, image)
                if clip.success:
                    clips.append((shot, Path(clip.video_path)))
                    previous, failures = clip.video_path, 0
                else:
                    previous, failures = None, failures + 1
                    result["errors"].append(f"Shot {shot.id}: {clip.error}")
                    if not clips or failures >= 3:
                        break   # likely auth/billing/outage: stop instead of trying them all
            result["clips_generated"] = len(clips)
            if not clips or (len(clips) < len(shots) and not c.allow_partial):
                raise RuntimeError(f"Only {len(clips)}/{len(shots)} clips succeeded. Rerun the "
                                   "same command to retry just the missing ones.")

            progress("audio_generation", 0, 1, "Audio and subtitles")
            work = project / "work"
            work.mkdir(exist_ok=True)
            timeline, segments, voice_parts = 0.0, [], []
            for scene in scenes:
                length = sum(s.duration for s, _ in clips if s.scene_id == scene.id)
                if not length:
                    continue
                if scene.narration:
                    segments.append((timeline, length, scene.narration))
                if narrate:
                    raw = (audio.generate_narration(scene.narration, f"scene_{scene.id}")
                           if scene.narration else None)
                    part = work / f"voice_{scene.id}.wav"
                    vp.fit_audio(raw, part, length)
                    voice_parts.append(part)
                timeline += length
            narration = None
            if voice_parts:
                narration = work / "narration.wav"
                vp.concat(voice_parts, narration, work / "voice_list.txt")
            music = None
            if not (c.skip_audio or c.skip_music):
                music = c.music_file or audio.generate_music(
                    f"{scenes[0].mood} instrumental ambient background music")
            srt = project / "subtitles.srt"
            srt_ok = c.subtitles and vp.write_srt(segments, srt)

            progress("stitching", 0, 1, "Normalising and joining clips")
            normalised = []
            for i, (shot, path) in enumerate(clips):
                out = work / f"clip_{i:04d}.mp4"
                first = i == 0 or clips[i - 1][0].scene_id != shot.scene_id
                last = i == len(clips) - 1 or clips[i + 1][0].scene_id != shot.scene_id
                vp.normalize_clip(path, out, shot.duration, c.resolution, c.fps, first, last)
                normalised.append(out)
            silent = work / "video.mp4"
            vp.concat(normalised, silent, work / "clip_list.txt")
            final = project / "final.mp4"
            partial = work / "final.mp4"
            vp.mux(silent, partial, narration, music, srt if srt_ok else None)
            result["video_info"] = vp.validate_final(
                partial, sum(s.duration for s, _ in clips), bool(narration or music))
            partial.replace(final)
            for f in work.iterdir():
                f.unlink()
            result.update(success=True, final_video=str(final))
            progress("stitching", 1, 1, "Done")
        except Exception as exc:
            logger.error("Pipeline failed: %s", exc, exc_info=True)
            result["error"] = str(exc)
        finally:
            if handler:
                (project / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                logging.getLogger().removeHandler(handler)
                handler.close()
        return result


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles/pipes
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    p = argparse.ArgumentParser(description="AI video pipeline")
    p.add_argument("prompt", nargs="?")
    p.add_argument("--duration", "-d", type=float, default=1.0, help="minutes (default 1)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--project-name")
    p.add_argument("--output-dir", "-o")
    p.add_argument("--resolution", "-r", type=int, choices=[720, 1080])
    p.add_argument("--backend", "-b", dest="primary_backend", choices=["replicate", "local"])
    p.add_argument("--llm", dest="llm_provider", choices=["huggingface", "ollama", "openai"])
    p.add_argument("--llm-model")
    p.add_argument("--tts", dest="tts_engine", choices=AudioPipeline.ENGINES[:-1])
    p.add_argument("--music-file")
    p.add_argument("--max-cost", type=float)
    for flag in ("dry-run", "offline", "skip-audio", "skip-narration", "skip-music",
                 "chain-frames", "allow-partial"):
        p.add_argument(f"--{flag}", action="store_true", default=None)
    p.add_argument("--no-subtitles", dest="subtitles", action="store_false", default=None)
    p.add_argument("--example", action="store_true")
    p.add_argument("--continue-from", help="project folder (or its plan.json) to resume")
    args = vars(p.parse_args())
    prompt, minutes = args.pop("prompt"), args.pop("duration")
    config_path, resume = args.pop("config"), args.pop("continue_from")
    if args.pop("example"):
        prompt = SALT_FLATS_EXAMPLE["user_prompt"]
    config = PipelineConfig.from_yaml(config_path, **args)
    if resume:
        folder = Path(resume).resolve()
        folder = folder.parent if folder.is_file() else folder
        config.output_dir, config.project_name = str(folder.parent), folder.name
        prompt = ""
        if not (folder / "plan.json").exists():
            p.error(f"no plan.json in {folder}")
    elif not prompt:
        p.error("give a prompt, --example or --continue-from")
    logging.basicConfig(level=logging.WARNING)
    result = VideoPipeline(config).run(
        prompt, minutes,
        lambda s, c, t, m: print(f"[{s}] {c}/{t}: {m}", flush=True))
    print(json.dumps(result, indent=2))
    if result["success"] and result["final_video"]:
        print(f"Final video: {result['final_video']}")
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
