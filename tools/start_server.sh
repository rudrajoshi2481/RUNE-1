#!/bin/bash
cd "/home/rudra/Desktop/Deeplearning Model for runbook"
export RUNBOOK_CORPUS="data/share_runbooks/share_data_runbook:data/imported_9d61a5ea70d4c663/runbook"
export RUNBOOK_HUB_PACKAGES=data/hub_packages
export RUNBOOK_STORE=/tmp/stress_feedback.sqlite3
export RUNBOOK_PORT=${1:-8312}
export RUNBOOK_WORKERS=${2:-4}
exec .venv/bin/python trash/serve_multi.py
