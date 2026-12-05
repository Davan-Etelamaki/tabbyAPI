"""Live loop-pass control for looped (recurrent) models.

POST /admin/loop_count {"n": int} sets the number of recurrent passes the loaded
looped model runs per token; GET /admin/loop_count reports the current setting.
The mutation itself lives in the engine (exllamav3 LoopedQwen4Exp.set_loop_passes):
it validates against the trained loop_max_passes, rebuilds the layer layout the
same way the boot does, remounts the per-pass carrier overlay and bumps the
captured-graph epoch, so no graph captured under the old geometry can replay.
The mutation lands between generator rounds — the generator clears its
forward-graph store when it next sees the changed signature — never mid-graph.

Auth mirrors the existing admin routes (Depends(check_admin_key)); no new auth
class. The rebuild runs in a worker thread under common.model.load_lock so it
serializes against model loads/swaps without blocking the event loop.
"""

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from common import model
from common.auth import check_admin_key
from common.model import load_lock
from common.networking import handle_request_error

router = APIRouter(
    prefix="/admin",
    tags=["Admin"],
    responses={404: {"description": "Not found."}},
)


class LoopCountRequest(BaseModel):
    n: int = Field(ge=1, description="Recurrent passes to run per token.")


class LoopCountResponse(BaseModel):
    looped: bool
    changed: Optional[bool] = None
    previous: Optional[int] = None
    current: Optional[int] = None
    loop_max_passes: Optional[int] = None
    trained_passes: Optional[int] = None
    epoch: Optional[int] = None
    map_len: Optional[int] = None
    detail: Optional[str] = None


def _loop_target(loaded):
    """Unwrap the backend model to the engine object carrying set_loop_passes.
    container.model is the backend ExLlamaModel wrapper; set_loop_passes lives on
    the architecture model nested under it (wrapper .model -> engine Model ->
    generator/chain -> arch). A flat getattr on the wrapper always misses, which is
    what made a fully-looped boot report 'not a loop-enabled boot'. BFS over the
    known holder attributes, identity-guarded, depth-bounded."""
    seen = set()
    stack = [(loaded, 0)]
    while stack:
        obj, depth = stack.pop()
        if obj is None or id(obj) in seen or depth > 4:
            continue
        seen.add(id(obj))
        fn = getattr(type(obj), "set_loop_passes", None)
        if callable(fn):
            return obj
        for attr in ("model", "model_impl", "transformer", "generator"):
            try:
                nxt = getattr(obj, attr, None)
            except Exception:
                nxt = None
            if nxt is not None:
                stack.append((nxt, depth + 1))
    return None


def _loop_state(loaded_model, changed: Optional[bool] = None) -> LoopCountResponse:
    """Snapshot the loop control state off the live engine model object."""
    config = getattr(loaded_model, "config", None)
    if config is None or not getattr(config, "loop_enabled", False):
        return LoopCountResponse(
            looped=False,
            detail="loaded model is not a loop-enabled boot (EXL3_LOOPED_QWEN=0)",
        )
    return LoopCountResponse(
        looped=True,
        changed=changed,
        current=int(config.loop_passes),
        previous=int(getattr(loaded_model, "_loop_prev_passes", config.loop_passes)),
        loop_max_passes=int(config.loop_max_passes),
        trained_passes=int(config.loop_passes_train),
        epoch=int(getattr(loaded_model, "loop_graph_epoch", 0)),
        map_len=len(config.layer_map) if getattr(config, "layer_map", None) else None,
    )


@router.get(
    "/loop_count",
    response_model=LoopCountResponse,
    dependencies=[Depends(check_admin_key), Depends(model.check_model_container)],
)
async def get_loop_count():
    """Current loop-pass setting of the loaded model."""
    container = model.container
    if container is None or not getattr(container, "loaded", False):
        error_message = handle_request_error(
            "No model is loaded.", exc_info=False
        ).error.message
        raise HTTPException(409, error_message)
    target = _loop_target(container.model)
    if target is None:
        error_message = handle_request_error(
            "Loaded model does not support live loop-pass control "
            "(needs a loop-enabled boot on an engine carrying set_loop_passes).",
            exc_info=False,
        ).error.message
        raise HTTPException(409, error_message)
    return _loop_state(target)


@router.post(
    "/loop_count",
    response_model=LoopCountResponse,
    dependencies=[Depends(check_admin_key), Depends(model.check_model_container)],
)
async def set_loop_count(request: LoopCountRequest):
    """Set loop passes live: {"n": int}, bounded by the trained max_passes."""
    container = model.container
    if container is None or not getattr(container, "loaded", False):
        error_message = handle_request_error(
            "No model is loaded.", exc_info=False
        ).error.message
        raise HTTPException(409, error_message)
    loaded = _loop_target(container.model)
    if loaded is None:
        error_message = handle_request_error(
            "Loaded model does not support live loop-pass control "
            "(needs a loop-enabled boot on an engine carrying set_loop_passes).",
            exc_info=False,
        ).error.message
        raise HTTPException(409, error_message)

    async with load_lock:
        try:
            result = await asyncio.to_thread(loaded.set_loop_passes, request.n)
        except ValueError as exc:
            # validation mirror of the boot clamp: out-of-range N never mutates
            error_message = handle_request_error(str(exc), exc_info=False).error.message
            raise HTTPException(400, error_message)
        except RuntimeError as exc:
            error_message = handle_request_error(str(exc), exc_info=False).error.message
            raise HTTPException(409, error_message)

    loaded._loop_prev_passes = result["previous"]
    response = _loop_state(loaded, changed=result["changed"])
    response.detail = f"set_loop_passes: previous={result['previous']} current={result['current']} epoch={result['epoch']} map_len={result['map_len']}"
    return response