"""
prompt_templates.py
===================
Jinja2-based prompt templates for all stages of the video generation pipeline.
Includes templates for scene splitting, shot planning, video generation, 
continuity injection, TTS, and music generation.
"""

from jinja2 import Template
from typing import Dict, Any, List, Optional
from dataclasses import dataclass


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class Scene:
    """Represents a single scene in the video."""
    id: int
    title: str
    description: str
    duration: float  # seconds
    mood: str
    characters: List[str]
    setting: str
    narration: str
    visual_style: str


@dataclass
class Shot:
    """Represents a single shot within a scene."""
    id: str  # format: "scene_id.shot_number" e.g., "3.2"
    scene_id: int
    description: str
    duration: float
    camera_angle: str
    subject: str
    movement: str
    transition_in: str
    transition_out: str
    continuity_notes: str


# =============================================================================
# SCENE SPLITTING PROMPT
# =============================================================================

SCENE_SPLIT_TEMPLATE = Template("""
You are a professional film editor and screenwriter. Your task is to break down a video concept into discrete scenes.

## INPUT VIDEO CONCEPT:
{{ user_prompt }}

## TARGET DURATION: {{ target_duration }} minutes

## INSTRUCTIONS:
1. Divide the concept into logical scenes that flow naturally
2. Each scene should be 15-60 seconds long
3. Ensure narrative continuity between scenes
4. Include specific visual and atmospheric details
5. Note any recurring characters or motifs

## OUTPUT FORMAT (JSON):
Return a JSON array of scenes, each with:
{
  "scenes": [
    {
      "id": 1,
      "title": "Scene title",
      "description": "Detailed visual description (2-3 sentences)",
      "duration": 30,
      "mood": "melancholic/tense/peaceful/etc",
      "characters": ["character names or 'none'"],
      "setting": "Location description",
      "narration": "Voiceover text for this scene (if any)",
      "visual_style": "Specific visual style notes"
    }
  ]
}

## IMPORTANT:
- Reply with JSON only
- Narration must be at most 2 words per second of scene duration
- Describe each recurring character identically (appearance, clothing) in every description
- Total scene durations should sum to approximately {{ target_duration }} minutes
- Be specific about visual details - these will be used for AI image generation
- Include color grading notes in visual_style
- Narration should be natural, podcast-style speech

Generate the scene breakdown now:
""".strip())


# =============================================================================
# SHOT PLANNING PROMPT
# =============================================================================

SHOT_PLAN_TEMPLATE = Template("""
You are a cinematographer planning shots for a scene. Break this scene into individual camera shots.

## SCENE INFORMATION:
- Title: {{ scene.title }}
- Description: {{ scene.description }}
- Duration: {{ scene.duration }} seconds
- Mood: {{ scene.mood }}
- Setting: {{ scene.setting }}
- Visual Style: {{ scene.visual_style }}
{% if scene.characters %}
- Characters Present: {{ scene.characters | join(', ') }}
{% endif %}

## TARGET: Generate {{ num_shots }} shots of {{ shot_duration }} seconds each

## SHOT TYPES TO CONSIDER:
- Establishing shot (wide)
- Medium shot
- Close-up
- Detail/insert shot
- POV shot
- Tracking/dolly shot
- Static contemplative shot

## OUTPUT FORMAT (JSON):
{
  "shots": [
    {
      "id": "{{ scene.id }}.1",
      "description": "Detailed shot description for AI generation",
      "duration": {{ shot_duration }},
      "camera_angle": "wide/medium/close-up/etc",
      "subject": "Main subject of the shot",
      "movement": "static/pan left/dolly forward/etc",
      "transition_in": "cut/fade/crossfade",
      "transition_out": "cut/fade/crossfade",
      "continuity_notes": "What to maintain from previous shot"
    }
  ]
}

Generate the shot breakdown:
""".strip())


# =============================================================================
# VIDEO GENERATION PROMPT
# =============================================================================

VIDEO_GEN_TEMPLATE = Template("""
{{ base_description }}

STYLE: {{ visual_style }}
MOOD: {{ mood }}
CAMERA: {{ camera_angle }}{% if movement != "static" %}, {{ movement }}{% endif %}

COLOR GRADE: {{ color_grade }}
LIGHTING: {{ lighting }}

{% if continuity_context %}
CONTINUITY FROM PREVIOUS SHOT:
{{ continuity_context }}
{% endif %}

{% if negative_prompt %}
Avoid: {{ negative_prompt }}
{% endif %}
""".strip())


# Default negative prompt for video generation
DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, distorted, deformed, ugly, bad anatomy, "
    "text, watermark, logo, signature, cropped, out of frame, "
    "worst quality, low resolution, duplicate, morbid, mutilated, "
    "poorly drawn, bad proportions, gross proportions, malformed limbs, "
    "missing arms, missing legs, extra arms, extra legs, fused fingers, "
    "too many fingers, long neck, amateur, poorly lit"
)


# =============================================================================
# CONTINUITY DESCRIPTOR PROMPT
# =============================================================================

CONTINUITY_TEMPLATE = Template("""
Analyze this frame from a video clip and provide a detailed visual descriptor 
that can be used to maintain continuity in the next generated clip.

Focus on:
1. Subject position and pose (if any people/characters)
2. Color palette and lighting conditions
3. Camera angle and framing
4. Key objects and their positions
5. Environmental details (weather, time of day, atmosphere)

Be specific and concise. This will be injected into the next shot's prompt.

Output format: A single paragraph of 2-3 sentences describing the visual state.
""".strip())


# =============================================================================
# TTS/NARRATION PROMPT
# =============================================================================

TTS_TEMPLATE = Template("""
{{ narration_text }}
""".strip())  # Keep it simple for TTS - just the text

# For preparing narration with timing markers
TIMED_NARRATION_TEMPLATE = Template("""
{% for segment in segments %}
[SEGMENT {{ segment.id }}] ({{ segment.start_time }}s - {{ segment.end_time }}s)
{{ segment.text }}

{% endfor %}
""".strip())


# =============================================================================
# MUSIC GENERATION PROMPT
# =============================================================================

MUSIC_GEN_TEMPLATE = Template("""
{{ genre }} music, {{ mood }} atmosphere, {{ tempo }} tempo.
{% if instruments %}Instruments: {{ instruments | join(', ') }}.{% endif %}
{% if style_notes %}Style: {{ style_notes }}.{% endif %}
Cinematic underscore suitable for {{ content_type }}.
{{ duration }} seconds duration.
""".strip())


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def render_scene_split_prompt(user_prompt: str, target_duration: float = 12.0) -> str:
    """Render the scene splitting prompt."""
    return SCENE_SPLIT_TEMPLATE.render(
        user_prompt=user_prompt,
        target_duration=target_duration
    )


def render_shot_plan_prompt(
    scene: Scene, 
    num_shots: int = 5, 
    shot_duration: float = 6.0
) -> str:
    """Render the shot planning prompt for a scene."""
    return SHOT_PLAN_TEMPLATE.render(
        scene=scene,
        num_shots=num_shots,
        shot_duration=shot_duration
    )


def render_video_prompt(
    base_description: str,
    visual_style: str = "cinematic",
    mood: str = "neutral",
    camera_angle: str = "medium shot",
    movement: str = "static",
    color_grade: str = "natural",
    lighting: str = "natural daylight",
    continuity_context: Optional[str] = None,
    negative_prompt: Optional[str] = None
) -> str:
    """Render a video generation prompt."""
    return VIDEO_GEN_TEMPLATE.render(
        base_description=base_description,
        visual_style=visual_style,
        mood=mood,
        camera_angle=camera_angle,
        movement=movement,
        color_grade=color_grade,
        lighting=lighting,
        continuity_context=continuity_context,
        negative_prompt=negative_prompt or DEFAULT_NEGATIVE_PROMPT
    )


def render_continuity_prompt() -> str:
    """Return the continuity analysis prompt."""
    return CONTINUITY_TEMPLATE.render()


def render_music_prompt(
    genre: str = "ambient",
    mood: str = "contemplative",
    tempo: str = "slow",
    instruments: Optional[List[str]] = None,
    style_notes: Optional[str] = None,
    content_type: str = "documentary",
    duration: int = 60
) -> str:
    """Render a music generation prompt."""
    return MUSIC_GEN_TEMPLATE.render(
        genre=genre,
        mood=mood,
        tempo=tempo,
        instruments=instruments,
        style_notes=style_notes,
        content_type=content_type,
        duration=duration
    )


# =============================================================================
# EXAMPLE PROMPTS FOR "GHOSTS OF THE SALT FLATS"
# =============================================================================

SALT_FLATS_EXAMPLE = {
    "user_prompt": (
        "A 12-minute documentary-style film titled 'Ghosts of the Salt Flats' — "
        "slow, melancholic, cinematic B-roll, voiceover narrator, desert landscapes, "
        "wind-blown salt, one recurring character (a silent traveler wearing a green coat), "
        "motifs of reflection and lost machines, warm dusk color grade."
    ),
    
    "example_scenes": [
        Scene(
            id=1,
            title="Opening - Empty Horizon",
            description="Vast white salt flat stretching to the horizon. Heat shimmer distorts distant mountains. Complete stillness broken only by wind.",
            duration=30,
            mood="melancholic, contemplative",
            characters=[],
            setting="Bonneville Salt Flats at dusk",
            narration="There are places where time forgets to move. Where the earth becomes sky, and the sky becomes memory.",
            visual_style="Wide anamorphic, warm orange/amber color grade, shallow depth of field on heat waves"
        ),
        Scene(
            id=2,
            title="First Glimpse - The Traveler",
            description="Distant silhouette of a figure in a green coat walking slowly across the white expanse. Their reflection visible below.",
            duration=25,
            mood="mysterious, lonely",
            characters=["The Traveler"],
            setting="Salt flats, golden hour",
            narration="They say a traveler walks these flats. Searching for something the wind took long ago.",
            visual_style="Long lens compression, silhouette against orange sky, dust particles in light"
        ),
        Scene(
            id=3,
            title="Lost Machine I",
            description="Rusted hulk of an old aircraft half-buried in salt. Metal skin peeling, empty cockpit window like a hollow eye.",
            duration=35,
            mood="haunting, nostalgic",
            characters=[],
            setting="Crashed vintage aircraft on salt flat",
            narration="The machines came here to die. Or perhaps to dream. It's hard to tell the difference anymore.",
            visual_style="Detail shots, warm patina, rust textures, shallow focus"
        ),
    ],
    
    "example_shots": [
        Shot(
            id="1.1",
            scene_id=1,
            description="Extreme wide establishing shot of endless white salt flat meeting orange dusk sky at horizon line. Heat shimmer visible.",
            duration=8,
            camera_angle="extreme wide",
            subject="landscape/horizon",
            movement="very slow zoom in",
            transition_in="fade from black",
            transition_out="cut",
            continuity_notes="Establish warm color temperature"
        ),
        Shot(
            id="1.2", 
            scene_id=1,
            description="Low angle close-up of cracked salt surface texture, shallow depth of field, warm light raking across surface.",
            duration=6,
            camera_angle="close-up, low angle",
            subject="salt texture",
            movement="static",
            transition_in="cut",
            transition_out="cut",
            continuity_notes="Maintain warm color grade from 1.1"
        ),
        Shot(
            id="1.3",
            scene_id=1,
            description="Wide shot of gentle wind carrying salt dust across frame left to right. Mountains visible in distant haze.",
            duration=8,
            camera_angle="wide",
            subject="wind/dust",
            movement="static",
            transition_in="cut", 
            transition_out="crossfade",
            continuity_notes="Same location, warm tones, dust particles"
        ),
        Shot(
            id="2.1",
            scene_id=2,
            description="Extreme long shot, silhouette of person in green coat walking slowly from right to left, reflection visible on wet salt surface.",
            duration=10,
            camera_angle="extreme wide, eye level",
            subject="The Traveler silhouette",
            movement="very slow pan following subject",
            transition_in="crossfade from 1.3",
            transition_out="cut",
            continuity_notes="Continue warm dusk lighting, maintain reflection motif"
        ),
        Shot(
            id="2.2",
            scene_id=2,
            description="Medium shot from behind of traveler in weathered green coat walking away from camera. Wind moves coat fabric.",
            duration=8,
            camera_angle="medium, behind subject",
            subject="The Traveler back",
            movement="dolly forward slowly",
            transition_in="cut",
            transition_out="cut",
            continuity_notes="Green coat visible, same warm lighting, character facing away"
        ),
        Shot(
            id="2.3",
            scene_id=2,
            description="Close-up of boots walking on salt crust, each step crunching into white surface, salt dust puffing up.",
            duration=7,
            camera_angle="close-up, low angle",
            subject="boots/footsteps",
            movement="tracking alongside",
            transition_in="cut",
            transition_out="crossfade",
            continuity_notes="Same character, maintain walking pace and direction"
        ),
    ],
    
    "music_prompt": render_music_prompt(
        genre="ambient/drone",
        mood="melancholic and vast",
        tempo="very slow, 50-60 BPM",
        instruments=["synthesizer pads", "distant piano", "wind samples", "bowed guitar"],
        style_notes="Brian Eno meets Godspeed You! Black Emperor, desert soundscape",
        content_type="contemplative documentary about abandoned places",
        duration=720
    )
}


# =============================================================================
# UTILITY: Generate prompt from Shot object
# =============================================================================

def shot_to_video_prompt(
    shot: Shot, 
    scene: Scene, 
    continuity_context: Optional[str] = None
) -> str:
    """Convert a Shot object to a video generation prompt."""
    # No "Avoid:" list: the video model takes no negative prompt and would read
    # those words as things to show.
    return VIDEO_GEN_TEMPLATE.render(
        base_description=shot.description,
        visual_style=scene.visual_style,
        mood=scene.mood,
        camera_angle=shot.camera_angle,
        movement=shot.movement,
        color_grade="warm dusk orange/amber" if "dusk" in scene.visual_style.lower() else "natural",
        lighting="golden hour / dusk" if "dusk" in scene.setting.lower() else "natural",
        continuity_context=continuity_context
    )

if __name__ == "__main__":
    # Demo: Print example prompts
    print("=" * 60)
    print("SCENE SPLIT PROMPT EXAMPLE")
    print("=" * 60)
    print(render_scene_split_prompt(SALT_FLATS_EXAMPLE["user_prompt"]))
    
    print("\n" + "=" * 60)
    print("SHOT PLAN PROMPT EXAMPLE")
    print("=" * 60)
    example_scene = SALT_FLATS_EXAMPLE["example_scenes"][0]
    print(render_shot_plan_prompt(example_scene, num_shots=4))
    
    print("\n" + "=" * 60)
    print("VIDEO GENERATION PROMPT EXAMPLE")
    print("=" * 60)
    example_shot = SALT_FLATS_EXAMPLE["example_shots"][0]
    print(shot_to_video_prompt(example_shot, example_scene))
    
    print("\n" + "=" * 60)
    print("MUSIC GENERATION PROMPT")
    print("=" * 60)
    print(SALT_FLATS_EXAMPLE["music_prompt"])
