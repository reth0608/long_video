"""
continuity_manager.py
=====================
Enforces visual continuity between video clips by:
1. Extracting the last frame from each generated clip
2. Using vision models (BLIP-2/LLaVA) to generate visual descriptors
3. Injecting descriptors into the next clip's prompt
4. Tracking character/object positions across shots
"""

import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
import json

logger = logging.getLogger(__name__)


@dataclass
class VisualState:
    """Represents the visual state at the end of a clip."""
    shot_id: str
    frame_path: str
    descriptor: str
    color_palette: List[str] = field(default_factory=list)
    subjects: List[str] = field(default_factory=list)
    lighting: str = ""
    camera_position: str = ""


@dataclass 
class ContinuityContext:
    """Context passed to next clip for continuity."""
    previous_shot_id: str
    visual_descriptor: str
    color_notes: str
    subject_positions: Dict[str, str]
    transition_hint: str


class ContinuityManager:
    """
    Manages visual continuity between generated video clips.
    
    Uses vision-language models to analyze frames and generate
    descriptors that maintain consistency across shots.
    """
    
    def __init__(
        self,
        frames_dir: str = "./temp/frames",
        use_vision_model: bool = True,
        vision_model: str = "Salesforce/blip2-opt-2.7b",
        hf_token: Optional[str] = None,
        descriptor_max_length: int = 150
    ):
        """
        Initialize the continuity manager.
        
        Args:
            frames_dir: Directory to store extracted frames
            use_vision_model: Whether to use AI vision model for analysis
            vision_model: HuggingFace model for image captioning
            hf_token: HuggingFace API token
            descriptor_max_length: Maximum characters for descriptors
        """
        self.frames_dir = Path(frames_dir)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        
        self.use_vision_model = use_vision_model
        self.vision_model = vision_model
        self.hf_token = hf_token or os.getenv("HF_TOKEN")
        self.descriptor_max_length = descriptor_max_length
        
        # State tracking
        self.visual_states: Dict[str, VisualState] = {}
        self.character_tracker: Dict[str, Dict[str, Any]] = {}
    
    def extract_last_frame(self, video_path: str, shot_id: str) -> Optional[str]:
        """
        Extract the last frame from a video clip.
        
        Args:
            video_path: Path to video file
            shot_id: Shot identifier
            
        Returns:
            Path to extracted frame image
        """
        try:
            import cv2
        except ImportError:
            logger.error("OpenCV not installed. Run: pip install opencv-python")
            return None
        
        if not os.path.exists(video_path):
            logger.error(f"Video not found: {video_path}")
            return None
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            logger.error(f"Could not open video: {video_path}")
            return None
        
        # Get total frames and seek to last frame
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            logger.error(f"Could not read last frame from: {video_path}")
            return None
        
        # Save frame
        frame_path = self.frames_dir / f"last_frame_{shot_id}.jpg"
        cv2.imwrite(str(frame_path), frame)
        
        logger.info(f"Extracted last frame from {shot_id} to {frame_path}")
        return str(frame_path)
    
    def analyze_frame(self, frame_path: str, shot_id: str) -> VisualState:
        """
        Analyze a frame and generate visual descriptor.
        
        Args:
            frame_path: Path to frame image
            shot_id: Shot identifier
            
        Returns:
            VisualState with analysis results
        """
        if self.use_vision_model and self.hf_token:
            descriptor = self._analyze_with_vision_model(frame_path)
        else:
            descriptor = self._analyze_fallback(frame_path)
        
        # Extract color palette
        color_palette = self._extract_color_palette(frame_path)
        
        visual_state = VisualState(
            shot_id=shot_id,
            frame_path=frame_path,
            descriptor=descriptor[:self.descriptor_max_length],
            color_palette=color_palette,
            subjects=self._extract_subjects(descriptor),
            lighting=self._infer_lighting(descriptor),
            camera_position=self._infer_camera_position(descriptor)
        )
        
        # Store for tracking
        self.visual_states[shot_id] = visual_state
        
        return visual_state
    
    def _analyze_with_vision_model(self, frame_path: str) -> str:
        """Use HuggingFace vision model to analyze frame."""
        import requests
        
        api_url = f"https://api-inference.huggingface.co/models/{self.vision_model}"
        
        headers = {
            "Authorization": f"Bearer {self.hf_token}"
        }
        
        try:
            with open(frame_path, 'rb') as f:
                response = requests.post(api_url, headers=headers, data=f.read(), timeout=60)
            
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get("generated_text", "")
                return str(result)
            else:
                logger.warning(f"Vision API error: {response.status_code}")
                return self._analyze_fallback(frame_path)
                
        except Exception as e:
            logger.warning(f"Vision model failed: {e}")
            return self._analyze_fallback(frame_path)
    
    def _analyze_fallback(self, frame_path: str) -> str:
        """Fallback analysis without AI model."""
        # Basic color analysis and placeholder descriptor
        try:
            from PIL import Image
            import numpy as np
            
            img = Image.open(frame_path)
            img_array = np.array(img)
            
            # Get dominant colors
            avg_color = img_array.mean(axis=(0, 1))
            
            # Determine basic characteristics
            brightness = avg_color.mean()
            
            if brightness > 170:
                lighting = "bright, high-key lighting"
            elif brightness > 85:
                lighting = "natural, balanced lighting"
            else:
                lighting = "dark, low-key lighting"
            
            # Color temperature from red/blue ratio
            if len(avg_color) >= 3:
                if avg_color[0] > avg_color[2]:
                    temp = "warm color temperature"
                else:
                    temp = "cool color temperature"
            else:
                temp = "neutral tones"
            
            return f"Scene with {lighting}, {temp}. Continue this visual style."
            
        except Exception as e:
            logger.warning(f"Fallback analysis failed: {e}")
            return "Maintain visual continuity with previous shot."
    
    def _extract_color_palette(self, frame_path: str) -> List[str]:
        """Extract dominant colors from frame."""
        try:
            from PIL import Image
            import numpy as np
            
            img = Image.open(frame_path)
            img = img.resize((100, 100))  # Downsample for speed
            img_array = np.array(img)
            
            # Simple clustering for dominant colors
            pixels = img_array.reshape(-1, 3)
            
            # Get unique colors (simplified)
            colors = []
            for i in range(min(5, len(pixels))):
                sample = pixels[i * len(pixels) // 5]
                hex_color = '#{:02x}{:02x}{:02x}'.format(int(sample[0]), int(sample[1]), int(sample[2]))
                colors.append(hex_color)
            
            return colors
            
        except Exception:
            return []
    
    def _extract_subjects(self, descriptor: str) -> List[str]:
        """Extract subject mentions from descriptor."""
        # Simple keyword extraction
        subjects = []
        keywords = ["person", "man", "woman", "figure", "character", 
                   "landscape", "building", "vehicle", "animal"]
        
        desc_lower = descriptor.lower()
        for kw in keywords:
            if kw in desc_lower:
                subjects.append(kw)
        
        return subjects
    
    def _infer_lighting(self, descriptor: str) -> str:
        """Infer lighting conditions from descriptor."""
        desc_lower = descriptor.lower()
        
        if any(word in desc_lower for word in ["dark", "night", "shadow"]):
            return "low-key"
        elif any(word in desc_lower for word in ["bright", "sunny", "daylight"]):
            return "high-key"
        elif any(word in desc_lower for word in ["dusk", "dawn", "golden"]):
            return "golden hour"
        else:
            return "natural"
    
    def _infer_camera_position(self, descriptor: str) -> str:
        """Infer camera position from descriptor."""
        desc_lower = descriptor.lower()
        
        if any(word in desc_lower for word in ["wide", "panoramic", "landscape"]):
            return "wide shot"
        elif any(word in desc_lower for word in ["close", "detail", "face"]):
            return "close-up"
        else:
            return "medium shot"
    
    def get_continuity_context(
        self, 
        previous_shot_id: str,
        current_shot_transition: str = "cut"
    ) -> Optional[ContinuityContext]:
        """
        Get continuity context for the next shot.
        
        Args:
            previous_shot_id: ID of the previous shot
            current_shot_transition: Type of transition to this shot
            
        Returns:
            ContinuityContext to inject into next prompt
        """
        if previous_shot_id not in self.visual_states:
            return None
        
        prev_state = self.visual_states[previous_shot_id]
        
        # Build color notes
        if prev_state.color_palette:
            color_notes = f"Maintain color palette: {', '.join(prev_state.color_palette[:3])}"
        else:
            color_notes = "Maintain consistent color grading"
        
        # Subject positions (simplified tracking)
        subject_positions = {}
        for subject in prev_state.subjects:
            subject_positions[subject] = "present in frame"
        
        # Transition hint
        if current_shot_transition == "cut":
            transition_hint = "Direct cut - maintain exact visual continuity"
        elif current_shot_transition == "crossfade":
            transition_hint = "Crossfade transition - can shift slightly"
        else:
            transition_hint = "Smooth transition - maintain mood and colors"
        
        return ContinuityContext(
            previous_shot_id=previous_shot_id,
            visual_descriptor=prev_state.descriptor,
            color_notes=color_notes,
            subject_positions=subject_positions,
            transition_hint=transition_hint
        )
    
    def format_for_prompt(self, context: ContinuityContext) -> str:
        """Format continuity context for injection into video prompt."""
        parts = [
            f"PREVIOUS SHOT STATE: {context.visual_descriptor}",
            f"COLOR: {context.color_notes}",
            f"TRANSITION: {context.transition_hint}"
        ]
        
        if context.subject_positions:
            subjects = ", ".join(f"{k}: {v}" for k, v in context.subject_positions.items())
            parts.append(f"SUBJECTS: {subjects}")
        
        return "\n".join(parts)
    
    def process_clip(
        self,
        video_path: str,
        shot_id: str,
        previous_shot_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Full processing of a clip for continuity.
        
        Args:
            video_path: Path to generated video clip
            shot_id: Current shot ID
            previous_shot_id: Previous shot ID for context
            
        Returns:
            Dictionary with processing results
        """
        result = {
            "shot_id": shot_id,
            "success": False,
            "previous_context": None,
            "current_state": None
        }
        
        # Extract last frame
        frame_path = self.extract_last_frame(video_path, shot_id)
        if not frame_path:
            return result
        
        # Analyze frame
        visual_state = self.analyze_frame(frame_path, shot_id)
        result["current_state"] = {
            "descriptor": visual_state.descriptor,
            "colors": visual_state.color_palette,
            "lighting": visual_state.lighting
        }
        
        # Get previous context if applicable
        if previous_shot_id:
            context = self.get_continuity_context(previous_shot_id)
            if context:
                result["previous_context"] = self.format_for_prompt(context)
        
        result["success"] = True
        return result
    
    def save_state(self, output_path: str):
        """Save continuity state to JSON file."""
        state_data = {
            shot_id: {
                "descriptor": state.descriptor,
                "colors": state.color_palette,
                "subjects": state.subjects,
                "lighting": state.lighting
            }
            for shot_id, state in self.visual_states.items()
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(state_data, f, indent=2)
        
        logger.info(f"Saved continuity state to {output_path}")
    
    def load_state(self, input_path: str):
        """Load continuity state from JSON file."""
        with open(input_path, 'r', encoding='utf-8') as f:
            state_data = json.load(f)
        
        for shot_id, data in state_data.items():
            self.visual_states[shot_id] = VisualState(
                shot_id=shot_id,
                frame_path="",  # Not saved
                descriptor=data.get("descriptor", ""),
                color_palette=data.get("colors", []),
                subjects=data.get("subjects", []),
                lighting=data.get("lighting", "")
            )
        
        logger.info(f"Loaded continuity state from {input_path}")


# =============================================================================
# CLI INTERFACE
# =============================================================================

def main():
    """CLI entry point for continuity management."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Manage visual continuity between clips")
    parser.add_argument("video", nargs="?", help="Video file to analyze")
    parser.add_argument("--shot-id", "-i", default="1.1", help="Shot ID")
    parser.add_argument("--previous", "-p", help="Previous shot ID")
    parser.add_argument("--frames-dir", default="./temp/frames", help="Frames directory")
    parser.add_argument("--no-ai", action="store_true", help="Disable AI vision model")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    if not args.video:
        print("Error: Provide a video file path")
        parser.print_help()
        return
    
    manager = ContinuityManager(
        frames_dir=args.frames_dir,
        use_vision_model=not args.no_ai
    )
    
    print(f"Processing clip: {args.video}")
    result = manager.process_clip(
        video_path=args.video,
        shot_id=args.shot_id,
        previous_shot_id=args.previous
    )
    
    if result["success"]:
        print(f"\n✓ Analyzed shot {args.shot_id}")
        print(f"  Descriptor: {result['current_state']['descriptor']}")
        print(f"  Colors: {result['current_state']['colors']}")
        print(f"  Lighting: {result['current_state']['lighting']}")
        
        if result["previous_context"]:
            print(f"\n  Previous context:\n{result['previous_context']}")
    else:
        print("\n✗ Analysis failed")


if __name__ == "__main__":
    main()
