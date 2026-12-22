"""
scene_splitter.py
=================
Splits a user's video concept prompt into discrete scenes using an LLM.
Supports HuggingFace Inference API, Ollama (local), or OpenAI-compatible APIs.
"""

import json
import math
import os
import time
import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, asdict
import requests

from pipeline.prompt_templates import (
    Scene,
    render_scene_split_prompt,
    SALT_FLATS_EXAMPLE
)

logger = logging.getLogger(__name__)


@dataclass
class SceneSplitResult:
    """Result of scene splitting operation."""
    scenes: List[Scene]
    total_duration: float
    scene_count: int
    raw_response: str


class SceneSplitter:
    """
    Splits a video concept into discrete scenes using LLM inference.
    
    Supports multiple backends:
    - HuggingFace Inference API (free tier available)
    - Ollama (local, free)
    - OpenAI-compatible APIs
    """
    
    def __init__(
        self,
        provider: str = "huggingface",
        model: str = "meta-llama/Llama-3.1-8B-Instruct",
        api_token: Optional[str] = None,
        ollama_base_url: str = "http://localhost:11434"
    ):
        """
        Initialize the scene splitter.
        
        Args:
            provider: LLM provider ("huggingface", "ollama", or "openai")
            model: Model identifier
            api_token: API token (required for HuggingFace/OpenAI)
            ollama_base_url: Base URL for Ollama server
        """
        self.provider = provider
        self.model = model
        self.api_token = api_token or os.getenv("OPENAI_API_KEY" if provider == "openai" else "HF_TOKEN")
        self.ollama_base_url = ollama_base_url
        
        if provider not in ("huggingface", "ollama", "openai"):
            raise ValueError(f"Unsupported provider: {provider}")
    
    def split(
        self, 
        user_prompt: str, 
        target_duration: float = 12.0,
        max_retries: int = 3,
        offline_mode: bool = False
    ) -> SceneSplitResult:
        """
        Split a video concept into scenes.
        
        Args:
            user_prompt: The user's video concept description
            target_duration: Target video duration in minutes
            max_retries: Number of retries on failure
            offline_mode: If True, use fallback scenes without API calls
            
        Returns:
            SceneSplitResult with parsed scenes
        """
        if offline_mode:
            return self._create_fallback_scenes(user_prompt, target_duration)
        if self.provider != "ollama" and not self.api_token:
            raise RuntimeError("No LLM token (HF_TOKEN / OPENAI_API_KEY). Set one, "
                               "use --llm ollama, or use --offline for template scenes.")

        prompt = render_scene_split_prompt(user_prompt, target_duration)
        error = None
        for attempt in range(max_retries):
            try:
                response = (self._call_ollama(prompt) if self.provider == "ollama"
                            else self._call_chat(prompt))
                scenes = self._parse_response(response)
                self.fit_durations(scenes, target_duration * 60)
                return SceneSplitResult(scenes, sum(s.duration for s in scenes),
                                        len(scenes), response)
            except (requests.RequestException, ValueError, KeyError, TypeError) as e:
                error = e
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status in (400, 401, 402, 403, 404):
                    break
                if attempt < max_retries - 1:
                    time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Scene generation failed: {error}")

    @staticmethod
    def fit_durations(scenes: List[Scene], total: float) -> None:
        """Scale scene lengths so they add up to the requested video length."""
        current = sum(max(s.duration, 1) for s in scenes)
        for s in scenes:
            s.duration = max(s.duration, 1) * total / current

    def _create_fallback_scenes(self, user_prompt: str, target_duration: float) -> SceneSplitResult:
        """Create fallback scenes based on user prompt keywords."""
        # Calculate number of scenes needed
        num_scenes = max(1, math.ceil(target_duration * 60 / 30))  # ~30 seconds per scene
        scene_duration = (target_duration * 60) / num_scenes
        
        # Extract keywords from prompt for customization
        prompt_lower = user_prompt.lower()
        
        # Determine mood
        if any(word in prompt_lower for word in ["sad", "melancholic", "lonely", "dark"]):
            mood = "melancholic, contemplative"
        elif any(word in prompt_lower for word in ["happy", "bright", "cheerful", "joy"]):
            mood = "joyful, uplifting"
        elif any(word in prompt_lower for word in ["tense", "thriller", "suspense"]):
            mood = "tense, suspenseful"
        else:
            mood = "cinematic, atmospheric"
        
        # Determine setting
        if any(word in prompt_lower for word in ["ocean", "sea", "beach", "water"]):
            setting = "coastal shoreline"
        elif any(word in prompt_lower for word in ["mountain", "hill", "peak"]):
            setting = "mountain landscape"
        elif any(word in prompt_lower for word in ["city", "urban", "street"]):
            setting = "urban environment"
        elif any(word in prompt_lower for word in ["forest", "wood", "tree"]):
            setting = "forest environment"
        else:
            setting = "natural landscape"
        
        scenes = []
        for i in range(num_scenes):
            scene = Scene(
                id=i + 1,
                title=f"Scene {i + 1}",
                description=f"Cinematic view of {setting}. {user_prompt[:100]}",
                duration=scene_duration,
                mood=mood,
                characters=[],
                setting=setting,
                narration="",
                visual_style="cinematic, atmospheric, high quality"
            )
            scenes.append(scene)
        
        return SceneSplitResult(
            scenes=scenes,
            total_duration=sum(s.duration for s in scenes),
            scene_count=len(scenes),
            raw_response="[Offline fallback mode - generated from prompt keywords]"
        )

    
    def _call_chat(self, prompt: str) -> str:
        """OpenAI-compatible chat API (Hugging Face router or OpenAI)."""
        base = (os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
                if self.provider == "openai" else "https://router.huggingface.co/v1")
        response = requests.post(
            f"{base.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_token}"},
            json={"model": self.model, "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 8192},
            timeout=180)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def _call_ollama(self, prompt: str) -> str:
        """Call Ollama local server."""
        api_url = f"{self.ollama_base_url}/api/generate"
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": 4096
            }
        }
        
        response = requests.post(api_url, json=payload, timeout=300)
        response.raise_for_status()
        
        return response.json().get("response", "")
    
    def _parse_response(self, response: str) -> List[Scene]:
        """Parse LLM response into Scene objects."""
        # Try to extract JSON from the response
        json_str = self._extract_json(response)
        
        data = json.loads(json_str)   # ValueError is retried by split()
        scene_list = data if isinstance(data, list) else data.get("scenes", [])

        scenes = []
        for scene_data in scene_list:
            if not isinstance(scene_data, dict) or not scene_data.get("description"):
                continue
            people = scene_data.get("characters") or []
            people = [people] if isinstance(people, str) else people
            text = lambda key, default="": str(scene_data.get(key) or default)
            n = len(scenes) + 1
            scenes.append(Scene(
                id=n, title=text("title", f"Scene {n}"), description=text("description"),
                duration=float(scene_data.get("duration") or 30), mood=text("mood", "neutral"),
                characters=[str(p) for p in people if str(p).lower() != "none"],
                setting=text("setting"), narration=text("narration"),
                visual_style=text("visual_style", "cinematic")))

        if not scenes:
            raise ValueError("LLM response contained no usable scenes")
        return scenes

    def _extract_json(self, text: str) -> str:
        """Extract JSON from LLM response text."""
        # Try to find JSON block
        import re
        
        # Look for ```json ... ``` blocks
        json_match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
        if json_match:
            return json_match.group(1)
        
        # Look for ``` ... ``` blocks
        code_match = re.search(r'```\s*(.*?)\s*```', text, re.DOTALL)
        if code_match:
            return code_match.group(1)
        
        # Look for { ... } pattern
        brace_match = re.search(r'\{.*\}', text, re.DOTALL)
        if brace_match:
            return brace_match.group(0)
        
        # Look for [ ... ] pattern (JSON array)
        bracket_match = re.search(r'\[.*\]', text, re.DOTALL)
        if bracket_match:
            return bracket_match.group(0)
        
        # Return full text as fallback
        return text
    
    def to_dict(self, scenes: List[Scene]) -> List[Dict[str, Any]]:
        """Convert scenes to dictionary format for serialization."""
        return [asdict(scene) for scene in scenes]
    
    def save_scenes(self, scenes: List[Scene], output_path: str):
        """Save scenes to JSON file."""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({"scenes": self.to_dict(scenes)}, f, indent=2)
        logger.info(f"Saved {len(scenes)} scenes to {output_path}")


# =============================================================================
# CLI INTERFACE
# =============================================================================

def main():
    """CLI entry point for scene splitting."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Split video concept into scenes")
    parser.add_argument("prompt", nargs="?", help="Video concept prompt")
    parser.add_argument("--file", "-f", help="Read prompt from file")
    parser.add_argument("--duration", "-d", type=float, default=12.0,
                        help="Target video duration in minutes")
    parser.add_argument("--provider", "-p", default="huggingface",
                        choices=["huggingface", "ollama"],
                        help="LLM provider")
    parser.add_argument("--model", "-m", default="meta-llama/Llama-3.1-8B-Instruct",
                        help="Model identifier")
    parser.add_argument("--output", "-o", help="Output JSON file path")
    parser.add_argument("--example", action="store_true",
                        help="Use example 'Salt Flats' prompt")
    
    args = parser.parse_args()
    
    # Determine prompt source
    if args.example:
        prompt = SALT_FLATS_EXAMPLE["user_prompt"]
    elif args.file:
        with open(args.file, 'r', encoding='utf-8') as f:
            prompt = f.read().strip()
    elif args.prompt:
        prompt = args.prompt
    else:
        print("Error: Provide a prompt, --file, or --example")
        parser.print_help()
        return
    
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Split scenes
    splitter = SceneSplitter(provider=args.provider, model=args.model)
    
    print(f"Splitting prompt into scenes (target: {args.duration} minutes)...")
    result = splitter.split(prompt, target_duration=args.duration)
    
    print(f"\n✓ Generated {result.scene_count} scenes")
    print(f"✓ Total duration: {result.total_duration:.1f} seconds ({result.total_duration/60:.1f} minutes)")
    
    # Print scenes
    print("\n" + "=" * 60)
    for scene in result.scenes:
        print(f"\nScene {scene.id}: {scene.title}")
        print(f"  Duration: {scene.duration}s | Mood: {scene.mood}")
        print(f"  Setting: {scene.setting}")
        print(f"  Description: {scene.description[:100]}...")
        if scene.narration:
            print(f"  Narration: {scene.narration[:80]}...")
    
    # Save if output specified
    if args.output:
        splitter.save_scenes(result.scenes, args.output)
        print(f"\n✓ Saved to {args.output}")


if __name__ == "__main__":
    main()
