"""DeepStream capture and CUDA surface access."""

from .capture import DeepStreamCapture as DeepStreamCapture
from .errors import DeepStreamUnavailableError as DeepStreamUnavailableError
from .nvmm import NvmmFrame as NvmmFrame
