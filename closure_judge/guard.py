"""Tripwire against an entry reading reference data by mistake; not a sandbox."""
import contextlib
import os
import sys

_state = {"dirs": None, "hits": None}


def _hook(event, args):
    if event != "open" or _state["dirs"] is None:
        return
    p = args[0]
    if not isinstance(p, (str, bytes, os.PathLike)):
        return
    real = os.path.realpath(os.fsdecode(p))
    for d in _state["dirs"]:
        if real == d or real.startswith(d + os.sep):
            _state["hits"].append(real)
            raise PermissionError(f"entry code may not open reference data: {real}")


sys.addaudithook(_hook)


@contextlib.contextmanager
def on(dirs, hits):
    """Refuse opening anything in dirs inside the block; each refused path is appended to hits."""
    before = dict(_state)
    _state["dirs"] = [os.path.realpath(str(d)) for d in dirs]
    _state["hits"] = hits
    try:
        yield
    finally:
        _state.update(before)
