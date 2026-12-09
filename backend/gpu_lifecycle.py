"""Process-wide lock for constructing and destroying native GPU models.

Qwen, BGE-M3, and the optional reranker share one CUDA device.  The lock
serializes all model allocation/release operations. Device placement is always
explicit; this lock never triggers automatic CPU fallback or model migration.
"""

from __future__ import annotations

import threading

GPU_LIFECYCLE_LOCK = threading.RLock()
