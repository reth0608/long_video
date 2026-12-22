"""
shot_planner.py
===============
Decomposes scenes into individual camera shots with timing, 
camera angles, and continuity requirements.
"""

import json
import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, asdict
import math

from pipeline.prompt_templates import (
    Scene, 
    Shot, 
    render_shot_plan_prompt,
    SALT_FLATS_EXAMPLE
)
from pipeline.scene_splitter import SceneSplitter

logger = logging.getLogger(__name__)


@dataclass
class ShotPlanResult:
    """Result of shot planning for all scenes."""
    shots: List[Shot]
    total_shots: int
    total_duration: float
    shots_by_scene: Dict[int, List[Shot]]


class ShotPlanner:
    """
    Plans individual camera shots for each scene.
    Uses LLM for intelligent shot breakdown or algorithmic fallback.
    """
    
    # Default camera angles for different shot types
    CAMERA_ANGLES = [
        "extreme wide", "wide", "medium wide", "medium", 
        "medium close-up", "close-up", "extreme close-up",
        "low angle", "high angle", "dutch angle", "POV"
    ]
    
    # Default camera movements
    MOVEMENTS = [
        "static", "slow pan left", "slow pan right",
        "slow tilt up", "slow tilt down", "dolly forward",
        "dolly backward", "tracking left", "tracking right",
        "slow zoom in", "slow zoom out", "crane up", "crane down"
    ]
    
    # Transition types
    TRANSITIONS = ["cut", "crossfade", "fade to black", "fade from black", "dissolve"]
    
    def __init__(
        self,
        default_shot_duration: float = 6.0,
        min_shot_duration: float = 3.0,
        max_shot_duration: float = 12.0,
        use_llm: bool = False,
        llm_provider: str = "huggingface",
        llm_model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    ):
        """
        Initialize the shot planner.
        
        Args:
            default_shot_duration: Default duration for each shot
            min_shot_duration: Minimum shot duration
            max_shot_duration: Maximum shot duration
            use_llm: Whether to use LLM for shot planning (optional)
            llm_provider: LLM provider if using LLM
            llm_model: LLM model if using LLM
        """
        self.default_shot_duration = default_shot_duration
        self.min_shot_duration = min_shot_duration
        self.max_shot_duration = max_shot_duration
        self.use_llm = use_llm
        
        if use_llm:
            self.scene_splitter = SceneSplitter(
                provider=llm_provider, 
                model=llm_model
            )
    
    def plan_all_scenes(self, scenes: List[Scene]) -> ShotPlanResult:
        """
        Generate shot plans for all scenes.
        
        Args:
            scenes: List of Scene objects
            
        Returns:
            ShotPlanResult containing all shots
        """
        all_shots = []
        shots_by_scene = {}
        
        for scene in scenes:
            scene_shots = self.plan_scene(scene)
            all_shots.extend(scene_shots)
            shots_by_scene[scene.id] = scene_shots
        
        return ShotPlanResult(
            shots=all_shots,
            total_shots=len(all_shots),
            total_duration=sum(s.duration for s in all_shots),
            shots_by_scene=shots_by_scene
        )
    
    def plan_scene(self, scene: Scene) -> List[Shot]:
        """
        Generate shots for a single scene.
        
        Args:
            scene: Scene to plan shots for
            
        Returns:
            List of Shot objects
        """
        num_shots = self._calculate_shot_count(scene.duration)
        shots = self._generate_shots_algorithmic(scene, num_shots)
        for shot in shots:
            shot.duration = scene.duration / num_shots
        logger.info(f"Planned {len(shots)} shots for Scene {scene.id}: {scene.title}")
        return shots

    def _calculate_shot_count(self, scene_duration: float) -> int:
        """Enough shots that none is longer than one generated clip."""
        return max(1, math.ceil(scene_duration / self.default_shot_duration - 1e-6))

    def _generate_shots_algorithmic(
        self, 
        scene: Scene, 
        num_shots: int
    ) -> List[Shot]:
        """Generate shots using algorithmic approach."""
        shots = []
        
        # Shot pattern: typically starts wide, gets closer, varies, ends with transition shot
        angle_pattern = self._get_camera_pattern(num_shots, scene.mood)
        
        for i in range(num_shots):
            shot_num = i + 1
            
            # Determine camera angle
            camera_angle = angle_pattern[i] if i < len(angle_pattern) else "medium"
            
            # Determine movement based on mood and position
            movement = self._get_movement(scene.mood, shot_num, num_shots)
            
            # Determine transitions
            if i == 0:
                transition_in = "crossfade" if scene.id > 1 else "fade from black"
            else:
                transition_in = "cut"
            
            if i == num_shots - 1:
                transition_out = "crossfade"
            else:
                transition_out = "cut"
            
            # Generate description based on scene and shot type
            description = self._generate_shot_description(
                scene, camera_angle, movement, shot_num, num_shots
            )
            
            # Determine subject
            subject = self._determine_subject(scene, camera_angle, shot_num)
            
            shot = Shot(
                id=f"{scene.id}.{shot_num}",
                scene_id=scene.id,
                description=description,
                duration=self.default_shot_duration,
                camera_angle=camera_angle,
                subject=subject,
                movement=movement,
                transition_in=transition_in,
                transition_out=transition_out,
                continuity_notes=self._generate_continuity_notes(scene, shot_num)
            )
            
            shots.append(shot)
        
        return shots
    
    def _get_camera_pattern(self, num_shots: int, mood: str) -> List[str]:
        """Get camera angle pattern based on number of shots and mood."""
        if num_shots <= 2:
            return ["wide", "medium"]
        elif num_shots <= 4:
            return ["extreme wide", "medium", "close-up", "wide"]
        else:
            # Varied pattern for longer scenes
            pattern = ["extreme wide"]  # Start wide
            
            inner_shots = num_shots - 2
            for i in range(inner_shots):
                if i % 3 == 0:
                    pattern.append("medium")
                elif i % 3 == 1:
                    pattern.append("close-up")
                else:
                    pattern.append("medium wide")
            
            pattern.append("wide")  # End wider for transition
            
            return pattern[:num_shots]
    
    def _get_movement(self, mood: str, shot_num: int, total_shots: int) -> str:
        """Determine camera movement based on mood and shot position."""
        mood_lower = mood.lower()
        
        # Slow movements for contemplative/melancholic moods
        if any(word in mood_lower for word in ["slow", "melancholic", "contemplative", "peaceful"]):
            slow_movements = ["static", "static", "slow pan left", "slow pan right", 
                              "slow zoom in", "static", "dolly forward"]
            return slow_movements[shot_num % len(slow_movements)]
        
        # More dynamic for action/tense moods
        elif any(word in mood_lower for word in ["tense", "action", "dynamic", "energetic"]):
            dynamic_movements = ["tracking left", "dolly forward", "pan right", 
                                 "crane up", "static", "tracking right"]
            return dynamic_movements[shot_num % len(dynamic_movements)]
        
        # Default: mostly static with occasional movement
        return "static" if shot_num % 3 != 0 else "slow zoom in"
    
    def _generate_shot_description(
        self,
        scene: Scene,
        camera_angle: str,
        movement: str,
        shot_num: int,
        total_shots: int
    ) -> str:
        """Generate a detailed shot description for video generation."""
        # Base on scene description
        base = scene.description
        
        # Build shot-specific description
        parts = []
        
        # Camera/framing
        parts.append(f"{camera_angle.title()} shot: {base.rstrip('. ')},")
        
        # Setting/atmosphere
        if scene.setting:
            parts.append(f"of {scene.setting}")
        
        # Visual style
        if scene.visual_style:
            parts.append(f"with {scene.visual_style}")
        
        # Character presence
        if scene.characters:
            char_desc = ", ".join(scene.characters)
            parts.append(f"featuring {char_desc}")
        
        # Movement
        if movement != "static":
            parts.append(f"camera {movement}")
        
        # Mood
        parts.append(f"{scene.mood} atmosphere")
        
        return " ".join(parts) + "."
    
    def _determine_subject(self, scene: Scene, camera_angle: str, shot_num: int) -> str:
        """Determine the main subject of the shot."""
        if scene.characters and shot_num > 1 and shot_num % 2 == 0:
            return scene.characters[0]
        
        if "close" in camera_angle.lower():
            return "detail/texture"
        elif "wide" in camera_angle.lower():
            return "landscape/environment"
        else:
            return "scene elements"
    
    def _generate_continuity_notes(self, scene: Scene, shot_num: int) -> str:
        """Generate continuity notes for the shot."""
        notes = []
        
        if shot_num == 1:
            notes.append("Establish scene color temperature and lighting")
        else:
            notes.append(f"Maintain {scene.mood} mood from previous shot")
        
        if scene.characters:
            notes.append(f"Character consistency: {', '.join(scene.characters)}")
        
        return ". ".join(notes)
    
    def to_dict(self, shots: List[Shot]) -> List[Dict[str, Any]]:
        """Convert shots to dictionary format."""
        return [asdict(shot) for shot in shots]
    
    def save_shots(self, shots: List[Shot], output_path: str):
        """Save shots to JSON file."""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({"shots": self.to_dict(shots)}, f, indent=2)
        logger.info(f"Saved {len(shots)} shots to {output_path}")


# =============================================================================
# CLI INTERFACE
# =============================================================================

def main():
    """CLI entry point for shot planning."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Plan shots for video scenes")
    parser.add_argument("--scenes", "-s", help="Input scenes JSON file")
    parser.add_argument("--output", "-o", help="Output shots JSON file")
    parser.add_argument("--duration", "-d", type=float, default=6.0,
                        help="Default shot duration in seconds")
    parser.add_argument("--example", action="store_true",
                        help="Use example Salt Flats scenes")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Load or create scenes
    if args.example:
        scenes = SALT_FLATS_EXAMPLE["example_scenes"]
    elif args.scenes:
        with open(args.scenes, 'r', encoding='utf-8') as f:
            data = json.load(f)
            scenes = [Scene(**s) for s in data.get("scenes", data)]
    else:
        print("Error: Provide --scenes file or --example")
        parser.print_help()
        return
    
    # Plan shots
    planner = ShotPlanner(default_shot_duration=args.duration)
    result = planner.plan_all_scenes(scenes)
    
    print(f"\n✓ Generated {result.total_shots} shots")
    print(f"✓ Total duration: {result.total_duration:.1f} seconds")
    
    # Print shots by scene
    print("\n" + "=" * 60)
    for scene_id, scene_shots in result.shots_by_scene.items():
        print(f"\nScene {scene_id}: {len(scene_shots)} shots")
        for shot in scene_shots:
            print(f"  [{shot.id}] {shot.camera_angle} | {shot.duration}s | {shot.movement}")
            print(f"         {shot.description[:60]}...")
    
    # Save if output specified
    if args.output:
        planner.save_shots(result.shots, args.output)
        print(f"\n✓ Saved to {args.output}")


if __name__ == "__main__":
    main()
