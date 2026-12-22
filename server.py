"""
Flask server for AI Video Pipeline Frontend
=============================================
Provides web interface for triggering video generation and viewing results.
"""

import os
import sys
import json
import subprocess
import threading
import uuid
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory, send_file

app = Flask(__name__, static_folder='static')

# Store active generation jobs
jobs = {}

# Base directories
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"


class GenerationJob:
    """Tracks a video generation job."""
    def __init__(self, job_id: str, prompt: str, duration: float):
        self.job_id = job_id
        self.prompt = prompt
        self.duration = duration
        self.status = "queued"
        self.stage = ""
        self.progress = 0
        self.total = 0
        self.message = ""
        self.started_at = datetime.now().isoformat()
        self.completed_at = None
        self.result = None
        self.error = None
        self.video_path = None
        self.process = None
    
    def to_dict(self):
        return {
            "job_id": self.job_id,
            "prompt": self.prompt[:100] + "..." if len(self.prompt) > 100 else self.prompt,
            "duration": self.duration,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "total": self.total,
            "message": self.message,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "video_path": self.video_path,
            "error": self.error
        }


def run_pipeline(job: GenerationJob, dry_run: bool = False):
    """Execute the video pipeline in a subprocess."""
    try:
        job.status = "running"
        job.stage = "initializing"
        job.message = "Starting pipeline..."
        
        # Build command
        cmd = [
            sys.executable, "-m", "pipeline.orchestrator",
            "--duration", str(job.duration),
            "--project-name", f"job-{job.job_id}",
        ]
        
        if dry_run:
            cmd.append("--dry-run")
        cmd += ["--", job.prompt]   # a prompt starting with "-" is not an option
        
        # Run subprocess
        job.process = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1
        )
        
        # Parse output for progress
        for line in job.process.stdout:
            line = line.strip()
            if line.startswith("["):
                # Parse progress line: [stage] current/total: message
                try:
                    parts = line.split("]", 1)
                    stage = parts[0][1:]
                    job.stage = stage
                    
                    if len(parts) > 1:
                        rest = parts[1].strip()
                        if "/" in rest:
                            progress_part = rest.split(":")[0].strip()
                            current, total = progress_part.split("/")
                            job.progress = int(current)
                            job.total = int(total)
                        if ":" in rest:
                            job.message = rest.split(":", 1)[1].strip()
                except:
                    pass
            elif "Final video:" in line or "Final Video:" in line:
                # Extract video path
                video_path = line.split(":", 1)[-1].strip()
                if os.path.exists(video_path):
                    job.video_path = video_path
        
        job.process.wait()
        
        if job.process.returncode == 0:
            job.status = "completed"
            job.message = "Video generation complete!"
            
        else:
            job.status = "failed"
            job.error = f"Pipeline exited with code {job.process.returncode}"
            try:
                report = OUTPUT_DIR / f"job-{job.job_id}" / "result.json"
                job.error = json.loads(report.read_text(encoding="utf-8"))["error"]
            except (OSError, KeyError, ValueError):
                pass
            
    except Exception as e:
        job.status = "failed"
        job.error = str(e)
    
    job.completed_at = datetime.now().isoformat()


# === ROUTES ===

@app.route('/')
def index():
    """Serve the main frontend."""
    return send_from_directory('static', 'index.html')


@app.route('/static/<path:filename>')
def static_files(filename):
    """Serve static files."""
    return send_from_directory('static', filename)


@app.route('/api/generate', methods=['POST'])
def generate():
    """Start a video generation job."""
    data = request.get_json()
    
    prompt = data.get('prompt', '').strip()
    duration = float(data.get('duration', 5))
    dry_run = data.get('dry_run', False)
    
    if not prompt:
        return jsonify({"error": "Prompt is required"}), 400
    
    # Create job
    job_id = str(uuid.uuid4())[:8]
    job = GenerationJob(job_id, prompt, duration)
    jobs[job_id] = job
    
    # Start generation in background thread
    thread = threading.Thread(target=run_pipeline, args=(job, dry_run))
    thread.daemon = True
    thread.start()
    
    return jsonify({
        "success": True,
        "job_id": job_id,
        "message": "Generation started"
    })


@app.route('/api/status/<job_id>')
def status(job_id):
    """Get status of a generation job."""
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    
    return jsonify(job.to_dict())


@app.route('/api/jobs')
def list_jobs():
    """List all jobs."""
    return jsonify({
        "jobs": [j.to_dict() for j in jobs.values()]
    })


@app.route('/api/video/<job_id>')
def get_video(job_id):
    """Stream the generated video."""
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    
    if not job.video_path or not os.path.exists(job.video_path):
        return jsonify({"error": "Video not available"}), 404
    
    return send_file(job.video_path, mimetype='video/mp4')


@app.route('/api/videos')
def list_videos():
    """List all generated videos in the final directory."""
    videos = []
    if OUTPUT_DIR.exists():
        for video_file in OUTPUT_DIR.glob("*/final.mp4"):
            stat = video_file.stat()
            videos.append({
                "name": video_file.parent.name,
                "path": str(video_file),
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "created": datetime.fromtimestamp(stat.st_mtime).isoformat()
            })
    
    return jsonify({"videos": sorted(videos, key=lambda x: x["created"], reverse=True)})


@app.route('/video/<filename>')
def serve_video(filename):
    """Serve a video file from the final directory."""
    return send_from_directory(str(OUTPUT_DIR), f"{filename}/final.mp4")


if __name__ == '__main__':
    # Ensure static directory exists
    static_dir = BASE_DIR / "static"
    static_dir.mkdir(exist_ok=True)
    
    print("\n" + "=" * 50)
    print("  AI Video Pipeline - Web Interface")
    print("=" * 50)
    print(f"  Open: http://localhost:5000")
    print("=" * 50 + "\n")
    
    app.run(debug=False, host='127.0.0.1', port=5000)
