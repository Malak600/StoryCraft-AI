"""Keeps the user's API keys in one file on this computer, so StoryCraft is connected every time it starts
and nobody has to type keys again (for example in front of an audience).
The file is <home>/StoryCraftData/keys.json, outside the StoryCraft folder, so a new copy of StoryCraft keeps it.
Keys are only accepted from this computer (127.0.0.1) and are never sent back to the page."""
import json
import os
from fastapi import APIRouter, HTTPException, Request

router = APIRouter()
HOME = os.environ.get("STORYCRAFT_DATA") or os.path.join(os.path.expanduser("~"), "StoryCraftData")
FILE = os.path.join(HOME, "keys.json")
ENV = {"cf_account": "CF_ACCOUNT_ID", "cf_token": "CF_API_TOKEN", "eleven": "ELEVENLABS_API_KEY", "gemini": "GEMINI_API_KEY",
       "pollinations": "POLLINATIONS_KEY", "pic_account": "CF_PIC_ACCOUNT_ID", "pic_token": "CF_PIC_API_TOKEN",
       "model_url": "MODEL_SERVER_URL", "model_key": "MODEL_SERVER_KEY"}


def _read():
    try:
        return json.load(open(FILE, encoding="utf-8"))
    except Exception:
        return {}


def load():
    """Called at start-up: puts the saved keys into the environment the services already read."""
    for k, v in _read().items():
        if k in ENV and v:
            os.environ[ENV[k]] = v


def status():
    d = _read()
    has = lambda k: bool(d.get(k) or os.environ.get(ENV[k]))
    return {"story": has("cf_account") and has("cf_token"), "voice": has("eleven"), "gemini": has("gemini"),
            "pollinations": has("pollinations"), "pictures_account": has("pic_account") and has("pic_token"),
            "model": has("model_url") and has("model_key"), "saved_file": os.path.exists(FILE), "folder": HOME}


def _local(request: Request):
    host = (request.client.host if request.client else "") or ""
    if host not in ("127.0.0.1", "::1", "localhost", "testclient"):
        raise HTTPException(403, "Keys can only be changed on the computer that runs StoryCraft.")


@router.get("/keys/status")
def keys_status():
    return status()


@router.post("/keys")
async def keys_save(request: Request):
    _local(request)
    try:
        body = json.loads(await request.body())
    except Exception:
        raise HTTPException(400, "Not JSON")
    d = _read()
    for k in ENV:
        v = (body.get(k) or "").strip()
        if v:
            d[k] = v
            os.environ[ENV[k]] = v
    os.makedirs(HOME, exist_ok=True)
    tmp = FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f)
    os.replace(tmp, FILE)
    try:
        import narrate_api
        narrate_api._cache.clear()
    except Exception:
        pass
    return status()


@router.delete("/keys")
def keys_delete(request: Request):
    _local(request)
    for k, v in _read().items():
        if k in ENV and os.environ.get(ENV[k]) == v:
            os.environ.pop(ENV[k], None)
    try:
        os.remove(FILE)
    except FileNotFoundError:
        pass
    return status()
