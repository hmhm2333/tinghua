"""Graphite uses its own grain kernel with the shared float OpenCL host."""
from pathlib import Path

from ..opencl import OpenCL as Grain


class OpenCL(Grain):
    source = Path(__file__).with_name("grain.cl")
