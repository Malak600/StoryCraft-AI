"""
main.py: one server for StoryCraft.   Run:  uvicorn main:app --port 8000   then open http://127.0.0.1:8000
  GET  /          the web page (index.html)
  POST /generate  story from an idea        POST /narrate  one sentence -> mp3
  POST /illustrate/plan, /illustrate/image   pictures for the story parts (free FLUX model on Cloudflare)
  GET  /health    what is configured (never shows keys)
"""
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from generate_api import router as generate_router
from narrate_api import router as narrate_router
from compare_api import router as compare_router
from illustrate_api import router as illustrate_router
from video_api import router as video_router

HERE = os.path.dirname(os.path.abspath(__file__))
app = FastAPI(title="StoryCraft backend")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["X-Voice-Name", "X-Voice-Model", "X-Voice-Note", "X-Image-Seconds", "X-Image-Provider", "X-Image-Note"])
app.include_router(generate_router)
app.include_router(narrate_router)
app.include_router(compare_router)
app.include_router(illustrate_router)
app.include_router(video_router)
from handoff_api import router as handoff_router
app.include_router(handoff_router)
from backup_api import router as backup_router
app.include_router(backup_router)
import keys_store
keys_store.load()
app.include_router(keys_store.router)



BUILD = "30 Nov 2026 I"
print("StoryCraft build %s. Stories first: pictures stop before they use the part of the Cloudflare allowance that stories need." % BUILD, flush=True)

@app.get("/health")
def health():
    return {"ok": True, "build": BUILD, "illustrate_version": "v5-cloudflare-plan", "video_version": "v1-pexels",
            "env_story_keys": bool(os.environ.get("CF_ACCOUNT_ID") and os.environ.get("CF_API_TOKEN")),
            "env_voice_key": bool(os.environ.get("ELEVENLABS_API_KEY")), "free_voice": __import__("narrate_api").free_ok(), "saved_keys": __import__("keys_store").status()}


@app.get("/usage")
def usage_today():
    """About how much of Cloudflare's free daily allowance this app has used today: stories and pictures separately."""
    import usage
    return usage.snapshot()


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "index.html"), headers={"Cache-Control": "no-store, must-revalidate"})   # always the newest page after an update
