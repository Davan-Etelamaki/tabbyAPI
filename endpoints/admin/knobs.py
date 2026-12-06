"""Live tuning of whitelisted module globals for restart-free A/B.

GET /admin/knobs reports {name: {value, hot, scope}} for the whitelist.
POST /admin/knobs {"name", "value"} checks the name, type and range, then
sets the declared module global under common.model.load_lock — the same
serialization the loop-count seam uses — so a write lands between decode
rounds. Knobs whose consumers read them only at boot or patch-install are
hot: false, read-only through GET, and their POST answers 409 with the
reason. Unknown names get 400; no attribute outside the whitelist is
ever touched.
"""

import importlib
import os
import sys
from dataclasses import dataclass
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from common import model
from common.auth import check_admin_key
from common.model import load_lock
from common.networking import handle_request_error

router = APIRouter(
    prefix="/admin",
    tags=["Admin"],
    responses={404: {"description": "Not found."}},
)


@dataclass(frozen=True)
class Knob:
    scope: str                       # "engine" | "server"
    kind: str                        # "str" | "bool" | "int"
    hot: bool
    module: str = ""                 # holds the global mutated when hot
    attr: str = ""
    choices: tuple = ()              # allowed values for kind == "str"
    minimum: Optional[int] = None    # inclusive bound for kind == "int"
    maximum: Optional[int] = None
    env: str = ""                    # boot value source
    default: Any = None              # boot value when env unset
    reason: str = ""                 # why a frozen knob cannot be flipped live


KNOBS = {
    "GS_UNION": Knob(
        scope="server", kind="str", hot=True,
        module="backends.exllamav3.global_store", attr="_UNION_MODE",
        choices=("off", "on", "auto"), env="GS_UNION", default="off",
    ),
    "GS_MTP_UNION": Knob(
        scope="server", kind="str", hot=False,
        module="backends.exllamav3.global_store", attr="_MTP_UNION",
        choices=("off", "on"), env="GS_MTP_UNION", default="on",
        reason="GS_MTP_UNION is consulted only at bridge install "
               "(global_store.py:604); the installed patch does not re-read it",
    ),
    "GS_HYB": Knob(
        scope="server", kind="str", hot=False,
        choices=("0", "shadow", "1"), env="GS_HYB", default="0",
        reason="GS_HYB is read once into the monkey-patch closure at install "
               "(global_store.py:495); no module global mutates the closure",
    ),
    "REPLAY_MAX": Knob(
        scope="engine", kind="int", hot=False, minimum=0,
        reason="replay_max_tokens is GenerationContext init state "
               "(generator.py:355); max_draft_tokens and replay buffers are "
               "sized from it (generator.py:362), so a live change would "
               "desync verification geometry",
    ),
    "EXL3_REPLAY_HYST": Knob(
        scope="engine", kind="bool", hot=True,
        module="exllamav3.generator.generator", attr="_REPLAY_HYST",
        env="EXL3_REPLAY_HYST", default=False,
    ),
    "EXL3_SD_FASTSYNC": Knob(
        scope="engine", kind="bool", hot=True,
        module="exllamav3.generator.generator", attr="_SD_FASTSYNC",
        env="EXL3_SD_FASTSYNC", default=True,
    ),
    "EXL3_LOOPED_QWEN_PASSES": Knob(
        scope="engine", kind="int", hot=False, minimum=0,
        env="EXL3_LOOPED_QWEN_PASSES", default=0,
        reason="EXL3_LOOPED_QWEN_PASSES is read into the boot config "
               "(config.py:244, qwen4_exp_loop.py:194); change passes live "
               "through /admin/loop_count",
    ),
}


class KnobRequest(BaseModel):
    name: str
    value: Any


def _error(status: int, message: str):
    raise HTTPException(status, handle_request_error(message, exc_info=False).error.message)


def _boot_value(knob: Knob) -> Any:
    raw = os.environ.get(knob.env) if knob.env else None
    if raw is None:
        return knob.default
    if knob.kind == "int":
        try:
            return int(raw)
        except ValueError:
            return knob.default
    if knob.kind == "bool":
        return raw == "1"
    return raw


def _loaded_model():
    container = model.container
    if container is None or not getattr(container, "loaded", False):
        return None
    return container.model


def _current_value(name: str, knob: Knob) -> Any:
    if knob.hot or knob.attr:
        # An imported module holds the live value; before import the boot
        # value below is exactly what the first import will produce.
        if knob.module in sys.modules:
            return getattr(sys.modules[knob.module], knob.attr, None)
        return _boot_value(knob)
    if name == "REPLAY_MAX":
        loaded = _loaded_model()
        return getattr(loaded, "replay_max_tokens", None) if loaded is not None else None
    if name == "EXL3_LOOPED_QWEN_PASSES":
        from endpoints.admin.loop_count import _loop_target

        loaded = _loaded_model()
        target = _loop_target(loaded) if loaded is not None else None
        if target is not None and getattr(target, "config", None) is not None:
            return int(target.config.loop_passes)
        return _boot_value(knob)
    return _boot_value(knob)


def _validate(knob: Knob, value: Any):
    if knob.kind == "bool":
        if not isinstance(value, bool):
            _error(400, "knob value must be a boolean")
    elif knob.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            _error(400, "knob value must be an integer")
        if knob.minimum is not None and value < knob.minimum:
            _error(400, f"knob value must be >= {knob.minimum}")
        if knob.maximum is not None and value > knob.maximum:
            _error(400, f"knob value must be <= {knob.maximum}")
    else:
        if not isinstance(value, str) or value not in knob.choices:
            _error(400, f"knob value must be one of {list(knob.choices)}")


@router.get("/knobs", dependencies=[Depends(check_admin_key)])
async def get_knobs():
    """Current value, hotness and scope of every whitelisted knob."""
    knobs = {}
    for name, knob in KNOBS.items():
        try:
            value = _current_value(name, knob)
        except Exception:
            value = _boot_value(knob)
        knobs[name] = {"value": value, "hot": knob.hot, "scope": knob.scope}
    return {"knobs": knobs}


@router.post("/knobs", dependencies=[Depends(check_admin_key)])
async def set_knob(request: KnobRequest):
    """Set one hot knob live: {"name": ..., "value": ...}."""
    knob = KNOBS.get(request.name)
    if knob is None:
        _error(400, f"'{request.name}' is not a whitelisted knob")
    if not knob.hot:
        _error(409, knob.reason or f"{request.name} is not hot-mutable")
    _validate(knob, request.value)
    try:
        module = importlib.import_module(knob.module)
    except ImportError as exc:
        _error(409, f"module for {request.name} is unavailable: {exc}")
    if not hasattr(module, knob.attr):
        _error(409, f"{knob.module}.{knob.attr} is missing; engine drift?")

    async with load_lock:
        setattr(module, knob.attr, request.value)

    return {
        "name": request.name,
        "value": getattr(module, knob.attr),
        "hot": True,
        "scope": knob.scope,
    }
