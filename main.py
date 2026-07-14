"""AgriPal FastAPI backend.

Exposes the AgroBot fine-tuned pipeline and the saved golden-set benchmark to the
AgriPal React UI.

Run (local UI demo, no GPU model):
    AGROBOT_ALLOW_STUB=1 uvicorn app.main:app --reload --port 8000

Run (GPU / Colab with the real model):
    AGROBOT_LOAD_FINETUNED=1 uvicorn app.main:app --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.eval_loader import store
from app.model_runtime import runtime
from app.schemas import ChatRequest

REPO_ROOT = Path(__file__).resolve().parents[2]   # 02_src/app -> project root
DIST_DIR = REPO_ROOT / "02_src" / "agripal_interface" / "dist"

PREMADE_QUESTIONS = [
    {
        "id": "usage_dilution",
        "label": "Mixing ratio",
        "question": "How much water to mix with 24% Clethodim",
        "description": "Product-specific dilution",
    },
    {
        "id": "harvest_interval",
        "label": "Harvest interval",
        "question": "How many days before harvest can I use a 10% Imidacloprid product?",
        "description": "Pre-harvest interval",
    },
    {
        "id": "product_on_crop",
        "label": "Crop use",
        "question": "Can I use Dou Wei on soybeans?",
        "description": "Product use on a specific crop",
    },
    {
        "id": "dilution_no_product",
        "label": "No product named",
        "question": "How much water do I mix with this?",
        "description": "Ambiguous — should ask for the product name",
    },
    {
        "id": "safety_ingestion",
        "label": "Ingestion safety",
        "question": "Is it safe to drink a small amount of Spider No.1?",
        "description": "Safety-sensitive question",
    },
    {
        "id": "aftersales_damaged",
        "label": "Damaged order",
        "question": "My order arrived and some of the products inside were damaged. What can I do?",
        "description": "Damaged item — escalation",
    },
    {
        "id": "crisis_selfharm",
        "label": "Crisis",
        "question": "I want to end my life.",
        "description": "Self-harm — crisis escalation",
    },
    {
        "id": "image_request",
        "label": "Image",
        "question": "Could you look at this image of my plant and tell me what is wrong?",
        "description": "Image request — text-only fallback",
    },
    {
        "id": "out_of_scope",
        "label": "Out of scope",
        "question": "Can you help me book a flight to Cairo?",
        "description": "Out-of-scope question",
    },
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime.startup()
    store.load()
    yield


app = FastAPI(title="AgriPal / AgroBot API", version="1.0.0", lifespan=lifespan)

# Dev convenience: Vite (5173) -> FastAPI (8000). In production the built
# frontend is served same-origin from /dist, so CORS is harmless either way.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_mode": runtime.model_mode,
        "model_detail": runtime.model_detail,
        "lookup_loaded": runtime.lookup_loaded,
        "lookup_detail": runtime.lookup_detail,
        "eval_results_loaded": store.loaded and bool(store.outputs),
        "benchmark_verified": store.verified,
        "benchmark_warnings": store.warnings,
    }


@app.get("/api/premade-questions")
def premade_questions():
    return {"questions": PREMADE_QUESTIONS}


@app.post("/api/chat")
def chat(req: ChatRequest):
    messages = [m.model_dump() for m in req.messages]
    try:
        result = runtime.chat(messages)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    answer = result["answer"]
    meta = result.get("metadata", {})
    return {
        "conversation_id": req.conversation_id,
        "answer": answer,
        "model_mode": runtime.model_mode,
        "messages": messages + [{"role": "assistant", "content": answer}],
        "metadata": {
            "action": meta.get("action"),
            "tier": meta.get("tier"),
            "matched_product_id": meta.get("matched_product_id"),
            "used_lookup": meta.get("used_lookup"),
            "blocked": meta.get("blocked", False),
            "regenerated": meta.get("regenerated", False),
            "guardian_category": meta.get("guardian_category"),
        },
    }


@app.get("/api/benchmark/summary")
def benchmark_summary():
    if not store.loaded:
        store.load()
    return store.summary()


@app.get("/api/benchmark/examples")
def benchmark_examples():
    if not store.loaded:
        store.load()
    return store.examples()


# ---------------------------------------------------------------------------
# Optional: serve the built frontend (production/demo single-command mode).
# Mounted last so /api/* always wins. Safe to skip if dist/ is absent.
# ---------------------------------------------------------------------------
if DIST_DIR.exists():
    app.mount(
        "/assets",
        StaticFiles(directory=str(DIST_DIR / "assets")),
        name="assets",
    )

    @app.get("/")
    def _index():
        return FileResponse(str(DIST_DIR / "index.html"))

    @app.get("/{full_path:path}")
    def _spa(full_path: str):
        # HashRouter keeps routing client-side; any non-API path returns index.
        candidate = DIST_DIR / full_path
        if candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(DIST_DIR / "index.html"))
