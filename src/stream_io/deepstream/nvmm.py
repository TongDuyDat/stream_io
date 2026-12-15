"""Borrow DeepStream NVMM pixels on CUDA without copying the frame."""
from contextlib import contextmanager
from ctypes import c_char_p, c_void_p, py_object, pythonapi
from platform import machine

import numpy as np

from .errors import DeepStreamUnavailableError

_capsule_address = pythonapi.PyCapsule_GetPointer
_capsule_address.argtypes = (py_object, c_char_p)
_capsule_address.restype = c_void_p


def load_nvmm_reader():
    import torch

    if machine() != "x86_64" or not torch.cuda.is_available():
        raise DeepStreamUnavailableError("GPU motion capture requires an x86_64 NVIDIA GPU.")
    try:
        from pyds import get_nvds_buf_surface_gpu
    except ImportError as exc:
        raise DeepStreamUnavailableError("GPU motion capture requires matching DeepStream pyds bindings.") from exc
    return get_nvds_buf_surface_gpu


class _CudaSurface:
    def __init__(self, owner, shape, strides, address):
        self.owner = owner
        self.__cuda_array_interface__ = {
            "shape": shape, "strides": strides, "typestr": "|u1",
            "data": (address, False), "version": 3,
        }


class NvmmFrame:
    """Own one GstSample while consumers borrow its CUDA pixels."""

    def __init__(self, sample, surface_gpu, width, height):
        self._sample = sample
        self._surface_gpu = surface_gpu
        self.shape = (height, width, 4)

    @contextmanager
    def rgba(self):
        import torch

        gst_buffer = self._sample.get_buffer()
        dtype, shape, strides, capsule, size = self._surface_gpu(hash(gst_buffer), 0)
        if (dtype != np.uint8 or tuple(shape) != self.shape or len(strides) != 3 or tuple(strides[1:]) != (4, 1)
                or strides[0] < shape[1] * 4 or size < (shape[0] - 1) * strides[0] + shape[1] * 4):
            raise DeepStreamUnavailableError("Invalid pitched RGBA NVMM surface.")
        address = _capsule_address(capsule, None)
        if not address:
            raise DeepStreamUnavailableError("Empty CUDA NVMM surface.")

        # Match nvvideoconvert's gpu-id and NVIDIA's default-stream interop.
        stream = torch.cuda.default_stream(0)
        with torch.cuda.stream(stream):
            pixels = torch.as_tensor(_CudaSurface(gst_buffer, shape, strides, address), device="cuda:0")
            try:
                yield pixels
            finally:
                # Do not let Gst recycle the surface while CUDA kernels still use it.
                stream.synchronize()

    def to_bgr(self, *, preview=False):
        import torch

        with self.rgba() as rgba:
            if preview:
                h, w, _ = self.shape
                rgba = rgba[:h - h % 2:2, :w - w % 2:2]
            return torch.stack((rgba[..., 2], rgba[..., 1], rgba[..., 0]), dim=-1).cpu().numpy()
