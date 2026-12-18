"""Moves saved stories from one browser to another on the same computer (for example from normal Chrome
to the StoryCraft app window). The copy is held in memory only, for 30 minutes, and is never written to disk."""
import time
from fastapi import APIRouter, HTTPException, Request

router = APIRouter()
_box = {"data": None, "at": 0.0}


@router.post("/handoff")
async def handoff_put(request: Request):
    body = await request.body()
    if len(body) > 400 * 1024 * 1024:
        raise HTTPException(413, "Too large")
    _box["data"], _box["at"] = body, time.time()
    return {"ok": True, "bytes": len(body)}


@router.get("/handoff")
def handoff_get():
    if not _box["data"] or time.time() - _box["at"] > 1800:
        _box["data"] = None
        raise HTTPException(404, "Nothing waiting")
    from fastapi.responses import Response
    return Response(_box["data"], media_type="application/json")


@router.delete("/handoff")
def handoff_del():
    _box["data"] = None
    return {"ok": True}
