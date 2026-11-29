"""Compact JSON text of tool results."""

from __future__ import annotations

import json
from typing import Any


def dumps(value: Any) -> str:
    """Compact JSON with exact integers, member order kept and only required escapes."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
