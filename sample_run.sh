#!/bin/bash
set -e
cd "$(dirname "$0")"
python -m pipeline.orchestrator "A calm ocean at dawn" -d 0.2 --offline --backend local --skip-audio
