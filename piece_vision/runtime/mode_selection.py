"""Thread-safe selection between STM32 mode and a temporary web override."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from piece_vision.runtime.protocol import PuzzleMode


@dataclass(frozen=True)
class ModeSnapshot:
    stm32_mode: PuzzleMode | None
    web_override: PuzzleMode | None
    effective_mode: PuzzleMode | None


class ModeResolver:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stm32_mode: PuzzleMode | None = None
        self._web_override: PuzzleMode | None = None

    def set_stm32_mode(self, mode: PuzzleMode) -> None:
        if not isinstance(mode, PuzzleMode):
            raise ValueError("stm32_mode_must_be_PuzzleMode")
        with self._lock:
            self._stm32_mode = mode

    def set_web_override(self, mode: PuzzleMode | None) -> None:
        if mode is not None and not isinstance(mode, PuzzleMode):
            raise ValueError("web_override_must_be_PuzzleMode_or_None")
        with self._lock:
            self._web_override = mode

    def effective_mode(self, requested_mode: PuzzleMode) -> PuzzleMode:
        if not isinstance(requested_mode, PuzzleMode):
            raise ValueError("requested_mode_must_be_PuzzleMode")
        with self._lock:
            return self._web_override or requested_mode

    def snapshot(self) -> ModeSnapshot:
        with self._lock:
            effective = self._web_override or self._stm32_mode
            return ModeSnapshot(
                stm32_mode=self._stm32_mode,
                web_override=self._web_override,
                effective_mode=effective,
            )
