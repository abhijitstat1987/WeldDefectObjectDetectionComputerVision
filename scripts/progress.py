"""
progress.py
=============
Small wrappers around `tqdm` so every script shows progress in the same style.

Two flavours:

1) `pbar(iterable, total=None, desc=...)`
       Determinate progress for any iterable (file loops, label loops...).

2) `poll_progress(describe_fn, status_path, terminal_states, desc=..., poll=15)`
       Indeterminate "elapsed time" bar for async AWS jobs (training,
       processing, pipeline executions, endpoints). It calls `describe_fn()`
       every `poll` seconds, navigates the JSON via `status_path` (a list of
       keys) and stops when the status enters `terminal_states`.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Iterable, List, Optional

from tqdm import tqdm

# Common visual settings -- keeps every bar in the project consistent.
_BAR_FMT = "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"


# ---------------------------------------------------------------------------
# Determinate progress
# ---------------------------------------------------------------------------
def pbar(iterable: Iterable, total: Optional[int] = None, desc: str = "") -> Iterable:
    """Wrap any iterable with a tqdm progress bar."""
    return tqdm(
        iterable,
        total=total,
        desc=desc,
        bar_format=_BAR_FMT,
        ncols=90,
        leave=True,
        ascii=True,        # Windows console safe
    )


# ---------------------------------------------------------------------------
# Indeterminate (async-job) progress
# ---------------------------------------------------------------------------
def _drill(obj: Any, path: List[str]) -> Any:
    """Navigate nested dict keys; tolerate missing keys."""
    for k in path:
        if obj is None:
            return None
        obj = obj.get(k) if isinstance(obj, dict) else None
    return obj


def poll_progress(
    describe_fn: Callable[[], dict],
    status_path: List[str],
    terminal_states: Iterable[str],
    desc: str = "Job",
    poll_seconds: int = 15,
    success_states: Iterable[str] = ("Completed", "InService", "Succeeded"),
) -> str:
    """
    Poll an AWS Describe* call until status reaches `terminal_states`.

    Displays a spinner-like tqdm bar showing elapsed time + current status.

    Returns the final status string.
    """
    terminal_states = set(terminal_states)
    success_set     = set(success_states)
    start = time.time()
    last_status = ""

    with tqdm(
        desc=desc,
        bar_format="{desc} | elapsed: {elapsed} | {postfix}",
        ncols=90,
        leave=True,
        ascii=True,
    ) as bar:
        while True:
            try:
                info   = describe_fn()
                status = _drill(info, status_path) or "Unknown"
            except Exception as e:                                 # noqa: BLE001
                status = f"DescribeError: {e}"

            if status != last_status:
                bar.set_postfix_str(f"status={status}")
                last_status = status

            bar.update(0)  # refresh elapsed time

            if status in terminal_states:
                ok = status in success_set
                bar.set_postfix_str(f"status={status} ({'OK' if ok else 'FAILED'})")
                return status

            time.sleep(poll_seconds)
            # Hard safety cap to avoid runaway polling (30 days)
            if time.time() - start > 30 * 24 * 3600:
                bar.set_postfix_str("timed out")
                return last_status
