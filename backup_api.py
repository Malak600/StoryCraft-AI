"""A backup of the saved stories, the book and the pictures on this computer, so the history survives a new browser,
a new browser profile, cleared site data or a new copy of the StoryCraft folder.
Files go to <home>/StoryCraftData (outside the StoryCraft folder). Nothing is sent anywhere else."""
import json
import os
import re
import shutil
import time
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

router = APIRouter()
HOME = os.environ.get("STORYCRAFT_DATA") or os.path.join(os.path.expanduser("~"), "StoryCraftData")
MAIN = os.path.join(HOME, "stories.json")
PICS = os.path.join(HOME, "pictures")
DAYS = os.path.join(HOME, "daily")


def _count(d):
    try:
        book = json.loads(d.get("book") or "{}")
        chapters = [c for c in book.get("chapters", []) if c.get("recId") or re.sub(r"<[^>]*>", "", c.get("html") or "").strip()]
    except Exception:
        chapters = []
    return len(d.get("stories") or []), len(chapters)


@router.get("/backup")
def backup_get():
    if not os.path.exists(MAIN):
        raise HTTPException(404, "No backup yet")
    return Response(open(MAIN, "rb").read(), media_type="application/json")


@router.post("/backup")
async def backup_put(request: Request):
    try:
        d = json.loads(await request.body())
    except Exception:
        raise HTTPException(400, "Not JSON")
    os.makedirs(DAYS, exist_ok=True)
    new_s, new_c = _count(d)
    if os.path.exists(MAIN):
        try:
            old_s, old_c = _count(json.load(open(MAIN, encoding="utf-8")))
        except Exception:
            old_s, old_c = 0, 0
        if new_s == 0 and new_c == 0 and (old_s or old_c):     # never replace a real history with an empty one
            return {"ok": False, "kept": True, "reason": "empty state not saved over an existing backup"}
        shutil.copyfile(MAIN, MAIN + ".prev")
    d["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = MAIN + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False)
    os.replace(tmp, MAIN)
    shutil.copyfile(MAIN, os.path.join(DAYS, time.strftime("%Y-%m-%d") + ".json"))   # one copy per day as well
    return {"ok": True, "stories": new_s, "chapters": new_c, "folder": HOME}


def _pic_path(pid):
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(pid))[:120]
    return os.path.join(PICS, safe + ".json")


@router.get("/backup/pics")
def pics_list():
    if not os.path.isdir(PICS):
        return []
    return [f[:-5] for f in os.listdir(PICS) if f.endswith(".json")]


@router.get("/backup/pics/{pid}")
def pics_get(pid: str):
    p = _pic_path(pid)
    if not os.path.exists(p):
        raise HTTPException(404, "No such picture set")
    return Response(open(p, "rb").read(), media_type="application/json")


@router.post("/backup/pics/{pid}")
async def pics_put(pid: str, request: Request):
    body = await request.body()
    if len(body) > 80 * 1024 * 1024:
        raise HTTPException(413, "Too large")
    os.makedirs(PICS, exist_ok=True)
    tmp = _pic_path(pid) + ".tmp"
    open(tmp, "wb").write(body)
    os.replace(tmp, _pic_path(pid))
    return {"ok": True}
