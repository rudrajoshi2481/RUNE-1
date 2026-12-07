"""Production entrypoint for the runbook recommendation server.

Usage:
    .venv/bin/python src/serve.py

Configuration is entirely env-driven; see runbook_rec/server/config.py.
Example production invocation:

    RUNBOOK_CORPUS=data/share_runbooks/share_data_runbook \\
    RUNBOOK_HUB_PACKAGES=data/hub_packages \\
    RUNBOOK_STORE=/var/lib/sorcery/recommender/feedback.sqlite3 \\
    RUNBOOK_PORT=8300 \\
    .venv/bin/python src/serve.py
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent / "src"))
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn

from runbook_rec.server.app import create_app
from runbook_rec.server.config import ServerConfig


def main() -> None:
    config = ServerConfig.from_env()
    app = create_app(config)
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")


if __name__ == "__main__":
    main()
