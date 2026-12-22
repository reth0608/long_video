---
name: long-ai-video
description: Make a multi-shot AI video longer than one model clip, with a cost approval step, resume, and last-frame continuity. Use when the user wants a long video from a concept.
---
# Long AI Video

Requires Python 3.10+, FFmpeg and ffprobe on PATH, and an Agensi account with credit.
Run commands from this skill's folder.

## Tools
Wan 3.0 image-to-video (default), Wan 3.0 text-to-video, Kling 3.0 Omni, Veo 3.1 Lite (drafts),
Nano Banana Pro (references), ElevenLabs TTS, Lyria 3.5.
Check each tool's inputs and allowed durations before planning.

## Workflow
1. Ask for the concept, total length and maximum clip length.
2. Write fixed character, location and style descriptions. Write shots.json, a list of
   `{"id": "s01", "duration": 5, "prompt": "...", "continuation": false}`.
   Repeat the fixed descriptions in every prompt.
3. Quote ALL planned generations (references, clips, audio) with quote_tool. Show the total,
   including possible retries, and wait for the user's approval.
4. Generate reference images and get them approved.
5. `python scripts/skill.py init PROJECT --shots shots.json --max-clip 15`
6. Repeat until `complete`:
   - `python scripts/skill.py next PROJECT`
   - If it returns `start_frame`, pass that image to the image-to-video tool. Otherwise make a
     keyframe from the references and animate that.
   - Download the result immediately (links expire).
   - Compare several frames with the references and the prompt.
   - Good: `record PROJECT --id s01 --clip file.mp4`. Bad or failed: `record PROJECT --id s01`.
   - Stop and ask if retries would exceed the approved total.
7. Make narration and music if wanted, then
   `python scripts/skill.py stitch PROJECT --narration n.mp3 --music m.mp3`
   (both optional). Model audio inside clips is dropped.
