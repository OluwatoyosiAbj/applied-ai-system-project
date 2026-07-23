"""
Structured logging for VibeFinder Agent.

Every agent run writes a timestamped JSONL trace to `logs/agent.log` (one JSON object
per event) and also exposes an in-memory trace so the CLI and the test harness can show
what the agent did. Logging every stage is part of the reliability requirement: when a
recommendation looks wrong, the log shows exactly which stage produced it.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
LOG_PATH = os.path.join(LOG_DIR, "agent.log")


class RunLogger:
    """Collects trace events for a single agent run and mirrors them to disk."""

    def __init__(self, run_id: str, to_disk: bool = True):
        self.run_id = run_id
        self.to_disk = to_disk
        self.events: List[Dict[str, Any]] = []

    def log(self, stage: str, message: str, **data: Any) -> None:
        event = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_id": self.run_id,
            "stage": stage,
            "message": message,
        }
        if data:
            event["data"] = data
        self.events.append(event)
        if self.to_disk:
            try:
                os.makedirs(LOG_DIR, exist_ok=True)
                with open(LOG_PATH, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event) + "\n")
            except OSError:
                # Logging must never crash the pipeline; degrade to in-memory only.
                self.to_disk = False

    def trace_lines(self) -> List[str]:
        """Human-readable one-line-per-event view for CLI display."""
        return [f"[{e['stage']}] {e['message']}" for e in self.events]
