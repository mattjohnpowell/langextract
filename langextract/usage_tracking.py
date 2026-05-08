# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Thread-safe token usage accumulator for LangExtract Gemini calls.

Usage::

    import langextract as lx
    from langextract.usage_tracking import reset_usage, get_usage

    reset_usage()
    result = lx.extract(...)
    usage = get_usage()
    # usage = {"prompt_token_count": 1234, "candidates_token_count": 56, "total_token_count": 1290}
"""

from __future__ import annotations

import threading
from typing import Any

_lock = threading.Lock()
_usage: dict[str, int] = {
    "prompt_token_count": 0,
    "candidates_token_count": 0,
    "total_token_count": 0,
    "cached_content_token_count": 0,
}


def accumulate(usage_metadata: Any) -> None:
    """Add token counts from a GenerateContentResponse.usage_metadata object."""
    if usage_metadata is None:
        return
    with _lock:
        for field in (
            "prompt_token_count",
            "candidates_token_count",
            "total_token_count",
            "cached_content_token_count",
        ):
            val = getattr(usage_metadata, field, None)
            if isinstance(val, int):
                _usage[field] += val


def reset_usage() -> None:
    """Zero out all counters. Call before each lx.extract() to get per-call stats."""
    with _lock:
        for key in _usage:
            _usage[key] = 0


def get_usage() -> dict[str, int]:
    """Return a copy of the current accumulated token counts."""
    with _lock:
        return dict(_usage)
