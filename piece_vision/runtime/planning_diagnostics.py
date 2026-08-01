"""Small persistent records for comparing fixed-four planning runs."""

from __future__ import annotations

import json
import os
import threading
from collections import deque
from pathlib import Path
from typing import Mapping


class FixedPlanDiagnosticsStore:
    """Append numeric planning records and expose only the newest entries."""

    def __init__(
        self,
        path: str | Path,
        *,
        recent_limit: int = 5,
    ) -> None:
        if type(recent_limit) is not int or recent_limit <= 0:
            raise ValueError("recent_limit_must_be_positive_integer")
        self._path = Path(path)
        self._recent_limit = recent_limit
        self._lock = threading.RLock()
        self._recent = self._load_recent()

    def append(self, record: Mapping[str, object]) -> None:
        if not isinstance(record, Mapping):
            raise ValueError("diagnostic_record_must_be_mapping")
        normalized = _json_copy(record)
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                json.dump(
                    normalized,
                    handle,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._recent.append(normalized)

    def recent(self) -> list[dict[str, object]]:
        with self._lock:
            return [_json_copy(item) for item in self._recent]

    def _load_recent(self) -> deque[dict[str, object]]:
        recent: deque[dict[str, object]] = deque(
            maxlen=self._recent_limit
        )
        try:
            with self._path.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(item, dict):
                        recent.append(item)
        except FileNotFoundError:
            pass
        return recent


def _json_copy(value: object) -> dict[str, object]:
    try:
        copied = json.loads(
            json.dumps(value, ensure_ascii=False, allow_nan=False)
        )
    except (TypeError, ValueError) as error:
        raise ValueError("diagnostic_record_must_be_json_values") from error
    if not isinstance(copied, dict):
        raise ValueError("diagnostic_record_must_be_mapping")
    return copied
