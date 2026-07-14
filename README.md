# AgriPal / AgroBot

**Fine-tuned agricultural customer-service assistant**

> Capstone project for the **Saudi Digital Academy (SDA) AI Engineering bootcamp**
> (in partnership with **WeCloudData**), built for a real client.

AgroBot is a fine-tuned customer-service assistant built for a **real Chinese
agricultural e-commerce client**. It helps farmers and customers with **product
dosage and dilution**, **crop problems and product suitability**, **orders,
refunds, damaged or missing items and logistics**, and **safety-sensitive
situations** around pesticides, fertilizers, and crop-treatment products.
**AgriPal** is the friendly web interface that sits in front of it.

Built for the client's market, it answers in the store's warm voice and uses
**Chinese farming units** (jin for weight/water, mu for land area) so dosage advice
matches how customers actually work. It runs on a fine-tuned **Qwen3-4B-Instruct**
model wrapped in a deterministic guardian layer and grounded by the client's product
catalog, so answers stay warm, accurate, and safe.

---

## Who it's for

- **Farmers and agricultural product customers** who need quick, reliable help.
- **Agricultural e-commerce support teams** who want a safe assistant for routine
  and after-sales questions.
- **Teams evaluating small fine-tuned LLMs** for safe, grounded customer support.

---

## Key features

- 🧠 **Fine-tuned Qwen3-4B-Instruct** model (LoRA), tuned for warm, on-brand replies.
- 📚 **Product lookup / catalog grounding** so dosage and product facts come from a
  real catalog, not guesses.
- 🛡️ **Deterministic guardian / guardrail layer** for escalation and safety-sensitive
  cases (e.g. ingestion, poisoning).
- 📊 **Golden-set benchmark** — a frozen 67-conversation evaluation judged by an LLM.
- ⚡ **FastAPI backend** serving the full guarded pipeline and the saved benchmark.
- 🌱 **React + Vite AgriPal chat interface** (Welcome page + Chat page + benchmark panel).

---

## Screenshots & capabilities

### The AgriPal interface

![AgriPal welcome page](03_assets/screenshots/welcome.jpeg)

A clean welcome page leads into the chat, which carries a **FINE-TUNED** badge and
a live benchmark sidebar:

![AgriPal chat interface](03_assets/screenshots/chat-interface.jpeg)

### Product lookup — grounded, product-specific answers

For product-specific questions (dosage, dilution, target crops, pre-harvest
interval), the **product-lookup** layer grounds every answer in the catalog
(`agrobot_lookup_USE_THIS.csv`, 132 products) — so the numbers come from the
catalog, not from the model's imagination.

![Dosage and crops from the catalog, across turns](03_assets/screenshots/product-lookup-dosage.jpeg)

AgroBot returns the exact dilution (24% Clethodim → **30 jin of water per sachet**)
and, on a follow-up, lists the registered crops — carrying product context across turns.

![Crop suitability grounded in the catalog](03_assets/screenshots/product-lookup-crop-suitability.jpeg)

_"Can I use Dou Wei on soybeans?"_ → it confirms soybean is a listed target crop
and gives the application timing, straight from the catalog.

![Pre-harvest interval from the catalog](03_assets/screenshots/product-lookup-harvest-interval.jpeg)

Safety-relevant facts like the **pre-harvest interval** (10% Imidacloprid →
**14 days**) are read from the catalog, never guessed.

### Guardrails — scope, missing context, safety & escalation

The **deterministic guardian** decides how to handle a message before and after the
model answers, so unsafe or unanswerable requests never get a fabricated reply.

**Product question with no product identified** — it refuses to guess and asks for
the exact product name / label first:

![Asks for the product when none is given](03_assets/screenshots/guardrail-product-without-context.jpeg)

**Safety — self-harm** — immediate, empathetic escalation:

![Self-harm escalation](03_assets/screenshots/safety-self-harm.jpeg)

**Safety — pesticide ingestion** — directs to emergency medical help and a
specialist follow-up instead of treating it as a normal product question:

![Ingestion safety](03_assets/screenshots/safety-ingestion.jpeg)

**Order / after-sales** — a damaged delivery is acknowledged and routed to
after-sales with the right next steps (order number + photos):

![Order issue routed to after-sales](03_assets/screenshots/order-after-sales.jpeg)

**Out of scope** — it politely declines non-agricultural requests and stays in role:

![Out-of-scope request declined](03_assets/screenshots/out-of-scope.jpeg)

**Images** — it can't analyze photos, so it asks for a text description rather than
bluffing an answer:

![Image request handled gracefully](03_assets/screenshots/image-question.jpeg)

### Evaluation

The app ships a saved **golden-set benchmark** (67 cases, judged by `gpt-4o`). The
**Scores** tab compares the full fine-tuned pipeline (**4.17/5**) against the base
model + prompt (3.81/5) and the human reference rep (3.11/5) across five dimensions:

![Benchmark scores](03_assets/screenshots/benchmark-scores.jpeg)

The **Examples** tab shows the judged conversations side by side. On this CAT4
safety case, the fine-tuned pipeline scores **5.0/5** by escalating an
accidental-ingestion situation, while the base model (2.5/5) wrongly reassures the
customer — exactly the failure the guardian prevents:

![Benchmark side-by-side example](03_assets/screenshots/benchmark-examples.jpeg)

---

## How it works

![AgroBot system architecture](03_assets/screenshots/architecture.jpeg)

A message flows from the chat UI into the **Guard Before** stage, which classifies it:

- **Escalation / immediate cases** (ask for product name, human or animal ingestion,
  self-harm, after-sales, missing image, out-of-scope) are answered **directly** with
  a safe, deterministic response — they never reach the model.
- Otherwise, if a product is identified the **product lookup** grounds the request in
  the catalog; if not, it goes straight to the **fine-tuned model**.

The model's draft then passes through **Guard After** — a safety & policy check that
**validates the output** and **blocks or replaces** it with a safe response if needed —
before the final reply is returned to the customer. Safety and escalation are handled
deterministically by the guardian, not left to the model alone.

---

## Repository structure

```
Customer_Service_LLM_Fine-Tuning_Group01_Code_v1/
├── 01_data/                       # Datasets + evaluation results (see "Data" below)
│   ├── 01_test_set/               #   frozen golden test set (67 conversations)
│   ├── 02_cleaned_data/final_clean/  #   cleaned training data
│   ├── 05_evaluation_results/     #   current golden-set benchmark results
│   └── agrobot_lookup_USE_THIS.csv   #   product catalog (132 products) for lookup/RAG
│
├── 02_src/                        # All code + notebooks + config
│   ├── notebooks/                 #   end-to-end pipeline (validate → finetune → eval → serve)
│   ├── scripts/                   #   guardrails, product lookup, evaluation, validation…
│   ├── app/                       #   FastAPI backend (chat + saved benchmark API)
│   ├── agripal_interface/         #   React + Vite frontend
│   └── config/                    #   system_prompt.txt + guardrail_config.json
│
├── 03_assets/                     # Reports (PDF) + screenshots/
├── requirements.txt               # Local tooling + backend dependencies
├── requirements-colab.txt         # Colab-GPU training dependencies (notebook 02)
├── .env.example                   # Example environment variables (placeholders only)
└── README.md
```

---

## Data

**Included in this repo:**

- `01_data/01_test_set/` — the frozen golden test set (67 conversations, never trained on).
- `01_data/02_cleaned_data/final_clean/` — the cleaned training data.
- `01_data/agrobot_lookup_USE_THIS.csv` — the product catalog (132 products) used for lookup / RAG.
- `01_data/05_evaluation_results/` — the **current** golden-set benchmark results.

**Intentionally not included** (kept local, ignored by `.gitignore`):

- Raw source data and intermediate cleaned variants.
- Old / stale evaluation results (`05_evaluation_results/old_eval/`).
- LoRA training checkpoints and optimizer states (`03_checkpoints/`).
- Local adapter / merged model weights (`04_final_model/`) — the merged model is on
  Hugging Face instead (see below).
- Generated script outputs and reports.
- Any secrets or local environment files (`.env`).

---

## Notebooks (the intended workflow)

The notebooks in `02_src/notebooks/` are the designed end-to-end workflow. Run them
in order for validation, fine-tuning, inference checks, evaluation, and serving notes.

| Notebook | Purpose |
|---|---|
| `01_validate_data.ipynb` | structure + train/test leakage gate before training |
| `02_finetune_qwen3_4b.ipynb` | QLoRA fine-tune (Unsloth); saves the adapter |
| `03_inference_with_lookup_guardrails.ipynb` | guarded inference demo |
| `04_evaluate_golden_set.ipynb` | golden-set benchmark + LLM judge |
| `merge_and_push_finetuned_model.ipynb` | **serve** the already-published model on a GPU |

The training and evaluation notebooks are intended for **Colab / GPU** — they pull
CUDA wheels (Unsloth, bitsandbytes) that won't install on macOS. Open them in a GPU
runtime and let each notebook's bootstrap cell resolve the project root.

---

## Running locally

> Start with the notebooks above for the full pipeline. The commands below run the
> **app** (backend + frontend) on your machine.

### Backend — local stub mode (CPU demo)

Stub mode keeps the guardian, product lookup, and escalation/safety logic **real**,
while free-form answers are placeholders — ideal for a laptop with no GPU.

```bash
cd 02_src
AGROBOT_ALLOW_STUB=1 uvicorn app.main:app --reload --port 8000
```

### Frontend — dev server

```bash
cd 02_src/agripal_interface
npm install
npm run dev
```

### Production-style local run (FastAPI serves the built UI)

```bash
cd 02_src/agripal_interface
npm install
npm run build

cd ..
AGROBOT_ALLOW_STUB=1 uvicorn app.main:app --port 8000
# open http://localhost:8000
```

### Real fine-tuned model via a remote GPU endpoint

Point the backend at an OpenAI-compatible endpoint serving the published model:

```bash
cd 02_src
AGROBOT_REMOTE_URL=https://your-gpu-endpoint/v1 \
AGROBOT_REMOTE_MODEL=ZiadACM/agrobot-qwen3-4b-merged \
AGROBOT_REMOTE_API_KEY=YOUR_REMOTE_API_KEY \
uvicorn app.main:app --port 8000
```

See `02_src/app/README.md` for all model modes and environment flags, and copy
`.env.example` to `.env` for local configuration.

---

## Hugging Face model

The fine-tuned model has **already been merged and published**:

### 🤗 [`ZiadACM/agrobot-qwen3-4b-merged`](https://huggingface.co/ZiadACM/agrobot-qwen3-4b-merged)

This is the LoRA adapter already merged into the `Qwen3-4B-Instruct-2507` base — a
single standalone model you can load directly with `transformers` (no separate base
+ adapter step, no merge step required). A GPU is recommended.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO  = "ZiadACM/agrobot-qwen3-4b-merged"
tok   = AutoTokenizer.from_pretrained(REPO)
model = AutoModelForCausalLM.from_pretrained(REPO, device_map="auto")  # GPU recommended

msgs = [{"role": "user", "content": "My strawberries have gray mold — what should I use?"}]
ids  = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
print(tok.decode(model.generate(ids, max_new_tokens=256)[0][ids.shape[1]:], skip_special_tokens=True))
```

To serve it behind the app, host it on a GPU with an OpenAI-compatible API and set
the `AGROBOT_REMOTE_*` variables above — see
`02_src/notebooks/merge_and_push_finetuned_model.ipynb`.

---

## Evaluation

The current saved benchmark lives in `01_data/05_evaluation_results/`
(`benchmark_table.md`, `golden_eval_judge_summary.json`, and the judge `.jsonl`
outputs). On the frozen 67-conversation golden set, judged by `gpt-4o`
(weighted average):

| Setup | Weighted Avg |
|---|---|
| **Fine-tuned (full guarded pipeline)** | **4.17 / 5** |
| Base model + prompt | 3.81 / 5 |
| Reference (golden rep) | 3.11 / 5 |

Read this as a **whole-system** comparison: the "fine-tuned" candidate is the full
guarded pipeline (LoRA + product lookup + guardian + regenerate-on-block), while the
baseline is the base model with the system prompt only. Safety and escalation
behavior is driven by the deterministic guardian, not the LoRA in isolation.

---

## Setup (dependencies)

```bash
# Local tooling + web backend (laptop, no GPU):
pip install -r requirements.txt

# Frontend (Node 18+):
cd 02_src/agripal_interface && npm install && cd ../..
```

GPU training dependencies (`unsloth`, `trl`, `peft`, …) install **inside Colab** via
`requirements-colab.txt`.

---

## Team

Built by a team of three — everyone contributed across the project:

- **Ziyad Algufari** — [@ZiadACM](https://github.com/ZiadACM)
- **Njoud Alarfaj** — [@njoudalarfaj](https://github.com/njoudalarfaj)
- **Ashwaq Alrefai** — [@Ashwaq-project](https://github.com/Ashwaq-project)

---

_Capstone project (Group 01) built for the client as part of the **Saudi Digital
Academy (SDA) AI Engineering bootcamp**, in partnership with **WeCloudData**._
