# tifffile/__init__.py

from .tifffile import *
from .tifffile import __all__, __doc__, __version__, main

# constants and types are repeated for documentation

__version__ = __version__
"""Tifffile version string."""

ByteOrder = ByteOrder
"""Byte order."""

DecodeResult = DecodeResult
"""Decoded segment, its indices in image, and its shape."""

OutputType = OutputType
"""Destination for image data."""

TagTuple = TagTuple
"""TIFF tag (name, code, count, value, is_offset)."""
