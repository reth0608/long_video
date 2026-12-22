"""Narration (per scene) and optional music. Never substitutes fake audio."""
import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class AudioPipeline:
    ENGINES = ("auto", "windows", "bark", "none")

    def __init__(self, output_dir="./output/audio", tts_engine: str = "auto",
                 voice: str = "v2/en_speaker_6"):
        if tts_engine not in self.ENGINES:
            raise ValueError(f"Unknown TTS engine '{tts_engine}', choose from {self.ENGINES}")
        if tts_engine == "auto":
            tts_engine = "windows" if sys.platform == "win32" else "bark"
        self.engine = tts_engine
        self.voice = voice
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def check(self) -> None:
        """Fail before any paid video call if narration cannot be produced."""
        if self.engine == "windows" and sys.platform != "win32":
            raise RuntimeError("The 'windows' voice only works on Windows")
        if self.engine == "bark":
            try:
                import bark, scipy  # noqa: F401
            except ImportError as exc:
                raise RuntimeError("Bark is not installed. Install it, use --tts windows, "
                                   "or use --skip-narration") from exc

    def generate_narration(self, text: str, name: str = "narration") -> Path:
        out = self.output_dir / f"{name}.wav"
        txt = self.output_dir / f"{name}.txt"
        if out.exists() and txt.exists() and txt.read_text(encoding="utf-8") == text:
            return out
        if self.engine == "windows":
            self._windows(text, out)
        else:
            self._bark(text, out)
        txt.write_text(text, encoding="utf-8")
        return out

    def _windows(self, text: str, out: Path) -> None:
        # Built-in Windows speech. Text goes through env vars so it cannot inject code.
        script = ("Add-Type -AssemblyName System.Speech;"
                  "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                  "$s.SetOutputToWaveFile($env:TTS_OUT); $s.Speak($env:TTS_TEXT); $s.Dispose()")
        env = dict(os.environ, TTS_TEXT=text, TTS_OUT=str(out.resolve()))
        subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env, check=True)

    def _bark(self, text: str, out: Path) -> None:
        import re
        import numpy as np
        from bark import SAMPLE_RATE, generate_audio, preload_models
        from scipy.io.wavfile import write
        preload_models()
        pause = np.zeros(int(SAMPLE_RATE * 0.25), dtype=np.float32)
        audio = []
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            audio += [generate_audio(sentence, history_prompt=self.voice).astype(np.float32), pause]
        write(str(out), SAMPLE_RATE, np.concatenate(audio))

    def generate_music(self, prompt: str, seconds: float = 30.0) -> Optional[Path]:
        """Local MusicGen if installed (looped later); otherwise no music."""
        try:
            from audiocraft.data.audio import audio_write
            from audiocraft.models import MusicGen
        except ImportError:
            logger.warning("No music: AudioCraft not installed. Pass --music-file to add a track.")
            return None
        model = MusicGen.get_pretrained("facebook/musicgen-small")
        model.set_generation_params(duration=min(seconds, 30))
        wav = model.generate([prompt])
        audio_write(str(self.output_dir / "background_music"), wav[0].cpu(),
                    model.sample_rate, strategy="loudness")
        return self.output_dir / "background_music.wav"


def main():
    parser = argparse.ArgumentParser(description="Generate narration")
    parser.add_argument("text")
    parser.add_argument("--engine", default="auto", choices=AudioPipeline.ENGINES[:-1])
    parser.add_argument("--output-dir", default="./output/audio")
    args = parser.parse_args()
    pipeline = AudioPipeline(args.output_dir, args.engine)
    pipeline.check()
    print(pipeline.generate_narration(args.text))


if __name__ == "__main__":
    main()
