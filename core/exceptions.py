"""Structured exception hierarchy for the ``RoBMQ`` package."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.compatibility import CompatibilityReport


class MoEQuantError(Exception):
    """Base exception for all ``RoBMQ`` errors."""


class UnsupportedModelError(MoEQuantError):
    """Raised when a model checkpoint's architecture or layout cannot be quantized."""

    def __init__(
        self,
        message: str,
        *,
        report: CompatibilityReport | None = None,
        reasons: list[str] | None = None,
    ) -> None:
        self.report = report
        self.reasons: list[str] = list(reasons or (report.errors if report is not None else [message]))
        super().__init__(message)


class ConfigValidationError(MoEQuantError, ValueError):
    """Raised when user quantization settings are invalid or incompatible with the model."""


class CalibrationDataError(MoEQuantError, ValueError):
    """Raised when calibration corpus or activation dumps are missing or malformed."""


class DiskSpaceError(MoEQuantError, OSError):
    """Raised when the target output filesystem lacks sufficient free space."""
