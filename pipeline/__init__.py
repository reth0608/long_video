"""
AI Video Pipeline
=================
Modular pipeline for generating long-form AI videos from text prompts.
"""

from pipeline.orchestrator import VideoPipeline
from pipeline.scene_splitter import SceneSplitter
from pipeline.shot_planner import ShotPlanner
from pipeline.clip_worker import ClipWorker
from pipeline.continuity_manager import ContinuityManager
from pipeline.audio_pipeline import AudioPipeline

__version__ = "1.0.0"
__all__ = [
    "VideoPipeline",
    "SceneSplitter", 
    "ShotPlanner",
    "ClipWorker",
    "ContinuityManager",
    "AudioPipeline",
]
