# Long AI Video Generator

Prompt -> LLM scene plan -> shots -> video clips (Replicate) -> narration, music, subtitles -> FFmpeg -> MP4.

## Windows setup
Needs Python 3.12, Git and FFmpeg:

```powershell
winget install Python.Python.3.12 Git.Git Gyan.FFmpeg
git clone https://github.com/reth0608/Long_AI_Video_Generator
cd Long_AI_Video_Generator
powershell -ExecutionPolicy Bypass -File setup.ps1
```

Put `REPLICATE_API_TOKEN` and `HF_TOKEN` in `.env`. Both services may require paid credit.

## Run
```powershell
.\venv\Scripts\activate
# Free test, no keys: test-pattern clips through the real FFmpeg path
python -m pipeline.orchestrator "A calm ocean at dawn" -d 0.2 --offline --backend local --skip-audio
# Cost estimate only
python -m pipeline.orchestrator "A calm ocean at dawn" -d 0.3 --dry-run
# Real video (3 clips)
python -m pipeline.orchestrator "A calm ocean at dawn" -d 0.3 --max-cost 2
# Web UI on http://127.0.0.1:5000
python server.py
```

Output is in `output/<project>/`: `final.mp4`, `subtitles.srt`, `plan.json`, `prompts.json`,
`clips/`, `audio/`, `pipeline.log`, `result.json`.

Rerun the same command (or `--continue-from output/<project>`) to retry only missing clips.

## Limits
- Long videos are costly: 15 minutes is at least 150 clips. Raise `--max-cost` deliberately.
- Character consistency is prompt-based; `--chain-frames` also seeds each cut with the last frame.
- Music needs `--music-file track.mp3` or AudioCraft. Without either there is no music.
- Subtitle timing is estimated from text length within each scene.
- Transitions are cuts, with fades at scene boundaries.
