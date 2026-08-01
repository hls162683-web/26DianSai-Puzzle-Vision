"""Thread-safe hot tuning for fixed-template Pick/Place corrections."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence, TextIO

from piece_vision.metric_types import FixedTemplatePoseCorrection


TEMPLATE_IDS = (1, 2, 3, 4)
TRANSLATION_LIMIT_MM = 20.0
THETA_LIMIT_DEG = 15.0


class RevisionConflictError(ValueError):
    """The browser attempted to overwrite a newer saved revision."""


@dataclass(frozen=True)
class TemplateCorrectionSnapshot:
    revision: int
    corrections: tuple[FixedTemplatePoseCorrection, ...]
    saved_at: str | None = None
    warning: str | None = None


def _ordered_corrections(
    corrections: Sequence[FixedTemplatePoseCorrection],
    *,
    require_complete: bool,
) -> tuple[FixedTemplatePoseCorrection, ...]:
    try:
        items = tuple(corrections)
    except TypeError as error:
        raise ValueError("template_corrections_must_be_sequence") from error
    if not all(
        isinstance(item, FixedTemplatePoseCorrection) for item in items
    ):
        raise ValueError(
            "template_corrections_must_be_FixedTemplatePoseCorrection"
        )
    by_id = {item.template_id: item for item in items}
    if len(by_id) != len(items) or not set(by_id).issubset(TEMPLATE_IDS):
        raise ValueError("template_ids_must_be_unique_1_to_4")
    if require_complete and set(by_id) != set(TEMPLATE_IDS):
        raise ValueError("template_ids_must_be_exactly_1_to_4")
    for item in items:
        x_mm, y_mm = item.translation_xy_mm
        if (
            abs(x_mm) > TRANSLATION_LIMIT_MM
            or abs(y_mm) > TRANSLATION_LIMIT_MM
        ):
            raise ValueError("template_translation_out_of_range")
        pick_x_mm, pick_y_mm = item.pick_translation_xy_mm
        if (
            abs(pick_x_mm) > TRANSLATION_LIMIT_MM
            or abs(pick_y_mm) > TRANSLATION_LIMIT_MM
        ):
            raise ValueError("template_pick_translation_out_of_range")
        if abs(item.theta_deg) > THETA_LIMIT_DEG:
            raise ValueError("template_theta_out_of_range")
    return tuple(
        by_id.get(
            template_id,
            FixedTemplatePoseCorrection(template_id=template_id),
        )
        for template_id in TEMPLATE_IDS
    )


def _payload(
    corrections: Sequence[FixedTemplatePoseCorrection],
) -> list[dict[str, object]]:
    return [
        {
            "template_id": item.template_id,
            "translation_xy_mm": list(item.translation_xy_mm),
            "theta_deg": item.theta_deg,
            "pick_translation_xy_mm": list(
                item.pick_translation_xy_mm
            ),
        }
        for item in corrections
    ]


class RuntimeTuningStore:
    """Own one persistent and thread-safe template-correction revision."""

    def __init__(
        self,
        *,
        config_path: str | Path,
        initial_corrections: Sequence[FixedTemplatePoseCorrection],
    ) -> None:
        self._config_path = Path(config_path).resolve()
        self._project_root = self._config_path.parent.parent
        self._lock = threading.RLock()
        self._snapshot = TemplateCorrectionSnapshot(
            revision=0,
            corrections=_ordered_corrections(
                initial_corrections,
                require_complete=False,
            ),
        )

    def snapshot(self) -> TemplateCorrectionSnapshot:
        with self._lock:
            return self._snapshot

    def update_template_corrections(
        self,
        corrections: Sequence[FixedTemplatePoseCorrection],
        *,
        expected_revision: int,
    ) -> TemplateCorrectionSnapshot:
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("expected_revision_must_be_nonnegative_integer")
        ordered = _ordered_corrections(
            corrections,
            require_complete=True,
        )
        with self._lock:
            previous = self._snapshot
            if expected_revision != previous.revision:
                raise RevisionConflictError("revision_conflict")
            saved_at = datetime.now().astimezone().isoformat(
                timespec="microseconds"
            )
            config_bytes = self._config_path.read_bytes()
            try:
                config_payload = json.loads(config_bytes)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError("runtime_config_invalid_json") from error
            try:
                fixed_puzzle = config_payload["fixed_puzzle"]
            except (KeyError, TypeError) as error:
                raise ValueError(
                    "runtime_config_missing_fixed_puzzle"
                ) from error
            if not isinstance(fixed_puzzle, dict):
                raise ValueError("runtime_config_fixed_puzzle_must_be_object")
            fixed_puzzle["template_pose_corrections"] = _payload(ordered)

            audit_path = (
                self._project_root
                / "logs"
                / "runtime_config_changes.jsonl"
            )
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_stream = audit_path.open("a", encoding="utf-8")
            backup_path = self._backup_path(saved_at)
            with audit_stream:
                backup_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self._config_path, backup_path)
                config_warning = self._atomic_write_config(config_payload)

                next_revision = previous.revision + 1
                event = {
                    "saved_at": saved_at,
                    "source": "web_dashboard",
                    "config_path": str(self._config_path),
                    "backup_path": str(backup_path),
                    "old_revision": previous.revision,
                    "new_revision": next_revision,
                    "old_corrections": _payload(previous.corrections),
                    "new_corrections": _payload(ordered),
                }
                audit_warning = self._append_audit(
                    event,
                    audit_stream,
                )
                warning = config_warning or audit_warning
                if (
                    config_warning is not None
                    and audit_warning is not None
                ):
                    warning = f"{config_warning};{audit_warning}"
                self._snapshot = TemplateCorrectionSnapshot(
                    revision=next_revision,
                    corrections=ordered,
                    saved_at=saved_at,
                    warning=warning,
                )
                return self._snapshot

    def _backup_path(self, saved_at: str) -> Path:
        compact = (
            saved_at.replace("-", "")
            .replace(":", "")
            .replace("+", "_")
            .replace(".", "-")
        )
        return (
            self._project_root
            / ".codex-backups"
            / "runtime-tuning"
            / f"{compact}-runtime_v1.json"
        )

    def _atomic_write_config(
        self,
        payload: dict[str, object],
    ) -> str | None:
        temporary_path: Path | None = None
        warning = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._config_path.parent,
                prefix=f".{self._config_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                json.dump(
                    payload,
                    stream,
                    ensure_ascii=False,
                    indent=2,
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            shutil.copymode(self._config_path, temporary_path)
            os.replace(temporary_path, self._config_path)
            temporary_path = None
            directory_fd = os.open(
                self._config_path.parent,
                os.O_RDONLY,
            )
            try:
                try:
                    os.fsync(directory_fd)
                except OSError:
                    warning = "config_directory_fsync_failed"
            finally:
                os.close(directory_fd)
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass
        return warning

    @staticmethod
    def _append_audit(
        event: dict[str, object],
        stream: TextIO,
    ) -> str | None:
        try:
            json.dump(event, stream, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except OSError:
            return "audit_log_write_failed"
        return None
