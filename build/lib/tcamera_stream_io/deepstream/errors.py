"""Errors shared by the DeepStream pipeline and its NVMM bridge."""


class DeepStreamUnavailableError(RuntimeError):
    """Raised when DeepStream/NVDEC runtime or pipeline is unavailable."""
