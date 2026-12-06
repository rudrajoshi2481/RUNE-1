import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "runbook_rec.server.app:create_app",
        factory=True,
        host="0.0.0.0",
        port=int(os.environ.get("RUNBOOK_PORT", "8311")),
        workers=int(os.environ.get("RUNBOOK_WORKERS", "4")),
        log_level="warning",
        timeout_keep_alive=75,
    )
