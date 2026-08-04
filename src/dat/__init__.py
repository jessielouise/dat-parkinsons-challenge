"""DaT Parkinson's Challenge: shared library code.

Anything used by both training and inference lives here so the two paths cannot
drift apart. submission/main.py imports from this package (vendored into the
submission zip at build time by scripts/build_submission.py).
"""

__all__ = ["features", "validation"]
