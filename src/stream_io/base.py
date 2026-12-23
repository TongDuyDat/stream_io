"""Shared OpenCV-style frame access for native capture adapters."""
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import cv2

from .timeline import CAP_PROP_NTP_MSEC

Frame = TypeVar("Frame")


class CaptureReader(ABC, Generic[Frame]):
    def __init__(self) -> None:
        self._width: float = 0.0
        self._height: float = 0.0
        self._fps: float = 0.0
        self._pos_ms: float = 0.0
        self._ntp_ms: float = 0.0

    @abstractmethod
    def isOpened(self) -> bool:
        """Report whether the backend is still open."""

    @abstractmethod
    def set(self, prop: int, value: float) -> bool:
        """Set a backend-supported capture property."""

    @abstractmethod
    def release(self) -> None:
        """Close the capture and release its buffers."""

    @abstractmethod
    def grab(self) -> bool:
        """Advance to the next decoded frame without converting it."""

    @abstractmethod
    def retrieve(self) -> tuple[bool, Frame | None]:
        """Return the current frame in the backend's public format."""

    def read(self) -> tuple[bool, Frame | None]:
        return self.retrieve() if self.grab() else (False, None)

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self._width
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self._height
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self._pos_ms
        if prop == CAP_PROP_NTP_MSEC:
            return self._ntp_ms
        return 0.0
