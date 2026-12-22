"""
test_prompts.py
===============
Unit tests for the prompt templates module.
Verifies that all templates render correctly and produce valid outputs.
"""

import pytest
import json
from pipeline.prompt_templates import (
    Scene, Shot,
    render_scene_split_prompt,
    render_shot_plan_prompt,
    render_video_prompt,
    render_continuity_prompt,
    render_music_prompt,
    shot_to_video_prompt,
    SALT_FLATS_EXAMPLE,
    DEFAULT_NEGATIVE_PROMPT
)


class TestSceneSplitPrompt:
    """Tests for scene splitting prompt template."""
    
    def test_basic_render(self):
        """Test basic prompt rendering."""
        prompt = render_scene_split_prompt(
            "A short film about nature",
            target_duration=5.0
        )
        assert "A short film about nature" in prompt
        assert "5" in prompt  # Duration should appear
        assert "scenes" in prompt.lower()
    
    def test_salt_flats_example(self):
        """Test with the Salt Flats example prompt."""
        prompt = render_scene_split_prompt(
            SALT_FLATS_EXAMPLE["user_prompt"],
            target_duration=12.0
        )
        assert "Salt Flats" in prompt or "salt" in prompt.lower()
        assert "12" in prompt
        assert "JSON" in prompt  # Should request JSON output
    
    def test_includes_required_fields(self):
        """Test that prompt requests all required scene fields."""
        prompt = render_scene_split_prompt("Test", 10)
        required_fields = ["title", "description", "duration", "mood", 
                          "characters", "setting", "narration", "visual_style"]
        for field in required_fields:
            assert field in prompt.lower()


class TestShotPlanPrompt:
    """Tests for shot planning prompt template."""
    
    @pytest.fixture
    def sample_scene(self):
        """Create a sample scene for testing."""
        return Scene(
            id=1,
            title="Test Scene",
            description="A beautiful landscape",
            duration=30,
            mood="peaceful",
            characters=["Character A"],
            setting="Mountain valley",
            narration="This is the narration.",
            visual_style="Cinematic, warm colors"
        )
    
    def test_basic_render(self, sample_scene):
        """Test basic shot plan rendering."""
        prompt = render_shot_plan_prompt(sample_scene, num_shots=4)
        assert "Test Scene" in prompt
        assert "Mountain valley" in prompt
        assert "4" in prompt
    
    def test_includes_camera_info(self, sample_scene):
        """Test that prompt includes camera/shot information."""
        prompt = render_shot_plan_prompt(sample_scene)
        assert "camera" in prompt.lower() or "shot" in prompt.lower()
        assert "transition" in prompt.lower()
    
    def test_handles_no_characters(self):
        """Test scene with no characters."""
        scene = Scene(
            id=1, title="Empty Scene", description="Test",
            duration=20, mood="neutral", characters=[],
            setting="Void", narration="", visual_style="minimal"
        )
        prompt = render_shot_plan_prompt(scene)
        assert "Empty Scene" in prompt


class TestVideoPrompt:
    """Tests for video generation prompt template."""
    
    def test_basic_render(self):
        """Test basic video prompt rendering."""
        prompt = render_video_prompt(
            base_description="A sunset over the ocean",
            visual_style="cinematic",
            mood="peaceful"
        )
        assert "sunset" in prompt.lower()
        assert "cinematic" in prompt.lower()
        assert "peaceful" in prompt.lower()
    
    def test_with_continuity(self):
        """Test prompt with continuity context."""
        prompt = render_video_prompt(
            base_description="A person walking",
            continuity_context="Previous shot showed character from behind, warm lighting"
        )
        assert "Previous shot" in prompt
        assert "warm lighting" in prompt
    
    def test_with_negative_prompt(self):
        """Test prompt with custom negative prompt."""
        prompt = render_video_prompt(
            base_description="Test",
            negative_prompt="blurry, ugly"
        )
        assert "Avoid" in prompt
        assert "blurry" in prompt
    
    def test_default_negative_exists(self):
        """Test that default negative prompt is defined."""
        assert len(DEFAULT_NEGATIVE_PROMPT) > 50
        assert "blurry" in DEFAULT_NEGATIVE_PROMPT.lower()


class TestContinuityPrompt:
    """Tests for continuity analysis prompt."""
    
    def test_render(self):
        """Test continuity prompt rendering."""
        prompt = render_continuity_prompt()
        assert "frame" in prompt.lower() or "visual" in prompt.lower()
        assert "continuity" in prompt.lower()


class TestMusicPrompt:
    """Tests for music generation prompt."""
    
    def test_basic_render(self):
        """Test basic music prompt rendering."""
        prompt = render_music_prompt(
            genre="ambient",
            mood="peaceful",
            tempo="slow",
            duration=60
        )
        assert "ambient" in prompt.lower()
        assert "peaceful" in prompt.lower()
        assert "60" in prompt
    
    def test_with_instruments(self):
        """Test music prompt with instrument list."""
        prompt = render_music_prompt(
            genre="orchestral",
            instruments=["piano", "strings", "woodwinds"],
            duration=120
        )
        assert "piano" in prompt.lower()
        assert "strings" in prompt.lower()
    
    def test_salt_flats_music(self):
        """Test the Salt Flats example music prompt."""
        music_prompt = SALT_FLATS_EXAMPLE["music_prompt"]
        assert "ambient" in music_prompt.lower() or "drone" in music_prompt.lower()
        assert "melancholic" in music_prompt.lower()


class TestShotToVideoPrompt:
    """Tests for converting Shot objects to video prompts."""
    
    @pytest.fixture
    def sample_shot_and_scene(self):
        """Create sample shot and scene for testing."""
        scene = Scene(
            id=1, title="Test", description="Test desc",
            duration=30, mood="mysterious",
            characters=["Traveler"], setting="Desert at dusk",
            narration="Test narration", visual_style="warm dusk colors"
        )
        shot = Shot(
            id="1.1", scene_id=1,
            description="Wide shot of desert landscape",
            duration=6,
            camera_angle="wide",
            subject="landscape",
            movement="slow pan",
            transition_in="fade",
            transition_out="cut",
            continuity_notes="Establish scene"
        )
        return shot, scene
    
    def test_basic_conversion(self, sample_shot_and_scene):
        """Test basic shot to prompt conversion."""
        shot, scene = sample_shot_and_scene
        prompt = shot_to_video_prompt(shot, scene)
        
        assert "desert" in prompt.lower()
        assert "wide" in prompt.lower()
        assert "mysterious" in prompt.lower()
    
    def test_with_continuity(self, sample_shot_and_scene):
        """Test shot conversion with continuity context."""
        shot, scene = sample_shot_and_scene
        continuity = "Previous shot showed warm golden light"
        prompt = shot_to_video_prompt(shot, scene, continuity_context=continuity)
        
        assert "Previous shot" in prompt
        assert "golden light" in prompt


class TestSaltFlatsExample:
    """Tests for the Salt Flats example data."""
    
    def test_example_exists(self):
        """Test that example data is defined."""
        assert "user_prompt" in SALT_FLATS_EXAMPLE
        assert "example_scenes" in SALT_FLATS_EXAMPLE
        assert "example_shots" in SALT_FLATS_EXAMPLE
    
    def test_scenes_are_valid(self):
        """Test that example scenes are valid Scene objects."""
        for scene in SALT_FLATS_EXAMPLE["example_scenes"]:
            assert isinstance(scene, Scene)
            assert scene.id > 0
            assert len(scene.title) > 0
            assert scene.duration > 0
    
    def test_shots_are_valid(self):
        """Test that example shots are valid Shot objects."""
        for shot in SALT_FLATS_EXAMPLE["example_shots"]:
            assert isinstance(shot, Shot)
            assert "." in shot.id  # Format: scene.shot
            assert shot.duration > 0
            assert len(shot.description) > 10
    
    def test_shots_reference_valid_scenes(self):
        """Test that shots reference existing scenes."""
        scene_ids = {s.id for s in SALT_FLATS_EXAMPLE["example_scenes"]}
        for shot in SALT_FLATS_EXAMPLE["example_shots"]:
            assert shot.scene_id in scene_ids
    
    def test_music_prompt_exists(self):
        """Test that music prompt is defined."""
        assert "music_prompt" in SALT_FLATS_EXAMPLE
        assert len(SALT_FLATS_EXAMPLE["music_prompt"]) > 20


# =============================================================================
# RUN TESTS
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
