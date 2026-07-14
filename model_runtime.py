"""Runtime that owns the AgroBot model adapter(s) and product lookup.

Design goals:
- Reuse the existing guarded pipeline (scripts/inference_pipeline.py). We do NOT
  reimplement guardian / lookup / prompt logic here.
- Load the product catalog and (optionally) the model exactly once at startup.
- Be honest about what is actually running:
    model_mode = "finetuned" | "stub" | "unavailable"
  The frontend surfaces this so nobody mistakes a stub answer for the real model.

Environment flags (checked in this priority order):
    AGROBOT_REMOTE_URL        delegate generation to an OpenAI-compatible GPU
                              endpoint (deploy: CPU backend + GPU model). Highest
                              priority. See app/remote_model.py.
    AGROBOT_LOAD_FINETUNED=1  load the LoRA adapter + base model in-process.
    AGROBOT_ALLOW_STUB=1      fall back to EchoStubModel for local UI plumbing.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]   # 02_src/app -> project root
# Make the existing scripts importable regardless of the shell's cwd.
sys.path.insert(0, str(REPO_ROOT / "02_src" / "scripts"))

from inference_pipeline import (  # noqa: E402
    EchoStubModel,
    generate_agrobot_response,
)
from product_lookup import load_lookup  # noqa: E402

from app.remote_model import build_remote_model_from_env

ADAPTER_DIR = REPO_ROOT / "01_data" / "04_final_model" / "agrobot_qwen3_4b_instruct_2507_lora"


def _truthy(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _load_hf_model(with_adapter: bool):
    """Load the base Qwen3-4B model and (optionally) the fine-tuned LoRA adapter.

    Returns an HFChatModel implementing generate(system_prompt, messages). Raises
    on any missing dependency / weight so callers can fall back cleanly.
    """
    import torch  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from inference_pipeline import HFChatModel

    cfg = json.loads((ADAPTER_DIR / "adapter_config.json").read_text())
    # The trained base is a CUDA-only bnb-4bit build. Override it with a
    # full-precision base (e.g. unsloth/Qwen3-4B-Instruct-2507) via
    # AGROBOT_BASE_MODEL to run on a machine without CUDA/bitsandbytes. The LoRA
    # adapter loads onto either base.
    base = os.getenv("AGROBOT_BASE_MODEL") or cfg["base_model_name_or_path"]

    # Use the adapter's tokenizer (it carries the trained PAD/special tokens).
    tok_src = str(ADAPTER_DIR) if with_adapter else base
    tokenizer = AutoTokenizer.from_pretrained(tok_src)

    load_kwargs = {"torch_dtype": "auto"}
    device_map = os.getenv("AGROBOT_DEVICE_MAP", "auto")
    if device_map.lower() not in {"", "none", "off"}:
        load_kwargs["device_map"] = device_map  # set to "none" to load on CPU
    model = AutoModelForCausalLM.from_pretrained(base, **load_kwargs)

    # If a swapped-in base has a smaller vocab than the trained tokenizer
    # (e.g. it lacks <|PAD_TOKEN|>), grow the embeddings to match before LoRA.
    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))

    if with_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
    model.eval()
    return HFChatModel(model, tokenizer)


class Runtime:
    """Singleton-ish holder created once at FastAPI startup."""

    def __init__(self) -> None:
        self.lookup_df = None
        self.lookup_loaded = False
        self.lookup_detail = ""

        self.model = None
        self.model_mode = "unavailable"
        self.model_detail = ""

    # -- startup --------------------------------------------------------------
    def startup(self) -> None:
        self._load_lookup()
        self._init_finetuned()

    def _load_lookup(self) -> None:
        try:
            self.lookup_df = load_lookup()
            self.lookup_loaded = True
            self.lookup_detail = f"{len(self.lookup_df)} products loaded"
        except Exception as exc:  # pragma: no cover - defensive
            self.lookup_loaded = False
            self.lookup_detail = f"lookup load failed: {exc}"

    def _init_finetuned(self) -> None:
        # 1) Remote GPU endpoint (deploy path) takes priority over everything.
        remote, detail = build_remote_model_from_env()
        if remote is not None:
            self.model = remote
            self.model_mode = "finetuned"
            self.model_detail = detail
            return

        fail = ""
        if _truthy("AGROBOT_LOAD_FINETUNED"):
            try:
                self.model = _load_hf_model(with_adapter=True)
                self.model_mode = "finetuned"
                self.model_detail = "fine-tuned LoRA adapter loaded on the base model"
                return
            except Exception as exc:
                fail = f"fine-tuned load failed: {exc}"
        else:
            fail = "fine-tuned model not requested (set AGROBOT_LOAD_FINETUNED=1)"

        if _truthy("AGROBOT_ALLOW_STUB"):
            self.model = EchoStubModel()
            self.model_mode = "stub"
            self.model_detail = (
                "STUB mode (AGROBOT_ALLOW_STUB=1): the guardian, product lookup "
                "and escalation/safety templates are real, but free-form answers "
                "are canned placeholders — not the fine-tuned model. " + fail
            )
        else:
            self.model = None
            self.model_mode = "unavailable"
            self.model_detail = (
                "model unavailable. " + fail
                + " For a local UI demo without the GPU model set AGROBOT_ALLOW_STUB=1."
            )

    # -- inference ------------------------------------------------------------
    def chat(self, messages: list[dict]) -> dict:
        """Run the full guarded fine-tuned pipeline for one customer turn."""
        if self.model is None:
            raise RuntimeError(
                "No model loaded. Set AGROBOT_LOAD_FINETUNED=1 (GPU env) or "
                "AGROBOT_ALLOW_STUB=1 (local demo)."
            )
        result = generate_agrobot_response(
            user_messages=messages, model=self.model, lookup_df=self.lookup_df
        )
        return result


runtime = Runtime()
