"""Retry helper for transient Groq rate limits (tokens/requests-per-minute), as distinct from
the hard daily token quota. Free-tier per-minute limits are tight (e.g. 8000 TPM for
gpt-oss-20b) -- a benchmark run firing dozens of calls back-to-back trips them routinely, and
Groq's error response includes a "try again in Xs" hint, so this is recoverable with a short
sleep+retry rather than a hard crash. A daily-quota exhaustion has no such hint (waiting a few
seconds won't help), so that case is deliberately NOT retried and re-raises immediately.
"""

from __future__ import annotations

import re
import time

from groq import RateLimitError

# Groq formats the wait hint as "Xs" for short (TPM) waits but "YmX.Zs" once minutes are
# involved (seen on TPD waits) -- match both, with the minutes group optional.
_RETRY_AFTER_PATTERN = re.compile(r"try again in (?:(\d+)m)?([\d.]+)s")
MAX_RETRIES = 8


def call_with_retry(fn, *args, **kwargs):
    for attempt in range(MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except RateLimitError as e:
            match = _RETRY_AFTER_PATTERN.search(str(e))
            if not match or attempt == MAX_RETRIES - 1:
                raise
            minutes = float(match.group(1)) if match.group(1) else 0.0
            seconds = float(match.group(2))
            time.sleep(minutes * 60 + seconds + 1.0)
    raise RuntimeError("unreachable")
