"""A small quantum assembly language and a state-vector emulator that runs it. NumPy is the only dependency."""

from .assembler import AssemblyError, assemble
from .emulator import Emulator, ExecutionError, run_source

__all__ = ["AssemblyError", "Emulator", "ExecutionError", "assemble", "run_source"]
