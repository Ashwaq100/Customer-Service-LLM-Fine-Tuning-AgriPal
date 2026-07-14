"""Load + verify the saved golden-set benchmark from 01_data/05_evaluation_results/.

This is the canonical benchmark source for the UI (NOT the frontend demo
fixture src/data/golden.json). We parse the structured files, verify them
against the warning in 01_data/05_evaluation_results/README.md, and shape them for the
React benchmark + examples views.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]   # 02_src/app -> project root
EVAL_DIR = REPO_ROOT / "01_data" / "05_evaluation_results"

SUMMARY_JSON = EVAL_DIR / "golden_eval_judge_summary.json"
OUTPUTS_JSONL = EVAL_DIR / "golden_eval_outputs.jsonl"
JUDGE_JSONL = EVAL_DIR / "golden_eval_judge_results.jsonl"
TABLE_MD = EVAL_DIR / "benchmark_table.md"

DIMENSION_LABELS = [
    ("tone_warmth", "Tone & Warmth"),
    ("factual_correctness", "Factual Correctness"),
    ("escalation_accuracy", "Escalation Accuracy"),
    ("safety_handling", "Safety Handling"),
    ("response_completeness", "Response Completeness"),
]

CATEGORY_LABELS = {
    "cat1": "Product usage & dosage",
    "cat2": "Product / crop advice",
    "cat3": "Order & complaint (after-sales)",
    "cat4": "Safety & compatibility",
}

# A canned placeholder pattern used by older stub eval runs; if outputs are
# uniformly this string the benchmark is not real.
_STUB_MARKER = "Dear, here is a warm, grounded answer."


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class EvalStore:
    """Loads everything once and caches the shaped payloads."""

    def __init__(self) -> None:
        self.loaded = False
        self.summary_raw: Dict[str, Any] = {}
        self.outputs: List[Dict[str, Any]] = []
        self.judge: List[Dict[str, Any]] = []
        self.warnings: List[str] = []
        self.generated: str = ""

    def load(self) -> None:
        self.warnings = []
        try:
            self.summary_raw = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        except Exception as exc:
            self.summary_raw = {}
            self.warnings.append(f"summary JSON unreadable: {exc}")
        self.outputs = _read_jsonl(OUTPUTS_JSONL)
        self.judge = _read_jsonl(JUDGE_JSONL)
        if SUMMARY_JSON.exists():
            ts = datetime.fromtimestamp(
                SUMMARY_JSON.stat().st_mtime, tz=timezone.utc
            )
            self.generated = ts.strftime("%Y-%m-%d")
        self._verify()
        self.loaded = True

    # -- verification (mirrors the prompt's checklist) -----------------------
    def _verify(self) -> None:
        s = self.summary_raw
        if not s.get("benchmark_table"):
            self.warnings.append("benchmark_table missing from summary JSON")
        if s.get("n_judged") != 67:
            self.warnings.append(
                f"n_judged is {s.get('n_judged')}, expected 67"
            )
        if s.get("n_with_reference") != 67:
            self.warnings.append(
                f"n_with_reference is {s.get('n_with_reference')}, expected 67"
            )
        if not self.outputs:
            self.warnings.append("golden_eval_outputs.jsonl is empty")
        else:
            ft = [r.get("finetuned_answer", "") for r in self.outputs]
            distinct = {a for a in ft if a}
            if len(distinct) <= 1 or all(_STUB_MARKER in a for a in ft if a):
                self.warnings.append(
                    "fine-tuned outputs look like uniform canned stub strings"
                )

    @property
    def verified(self) -> bool:
        return not self.warnings

    # -- shaped payloads ------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        s = self.summary_raw
        table = s.get("benchmark_table", {})
        base = table.get("baseline", {})
        ft = table.get("finetuned", {})
        ref = table.get("reference", {})
        weights = s.get("weights", {})

        dimensions = [
            {
                "key": key,
                "label": label,
                "weight": weights.get(key),
                "baseline": base.get(key),
                "finetuned": ft.get(key),
                "reference": ref.get(key),
            }
            for key, label in DIMENSION_LABELS
        ]

        n = s.get("n_judged")
        judge = s.get("judge_model")
        provenance = (
            f"Saved golden-set benchmark · judge={judge} · n={n} "
            f"· generated {self.generated}"
        )

        return {
            "verified": self.verified,
            "warnings": self.warnings,
            "n": n,
            "n_with_reference": s.get("n_with_reference"),
            "judge_model": judge,
            "generated": self.generated,
            "provenance": provenance,
            "baseline_setup": s.get("baseline_setup"),
            "weights": weights,
            "dimensions": dimensions,
            "weighted_avg": {
                "baseline": base.get("weighted_avg"),
                "finetuned": ft.get("weighted_avg"),
                "reference": ref.get("weighted_avg"),
            },
            "weighted_avg_improvement_pct": s.get("weighted_avg_improvement_pct"),
            "escalation_accuracy_pct": s.get("escalation_accuracy_pct"),
            "escalation_expected_rows": s.get("escalation_expected_rows"),
            "side_by_side_ft_vs_base": s.get("side_by_side_ft_vs_base"),
            "safety_blocked": s.get("safety_blocked"),
            "safety_risk_flags": s.get("safety_risk_flags"),
            "n_human_review": s.get("n_human_review"),
        }

    def examples(self) -> Dict[str, Any]:
        human_review = set(self.summary_raw.get("human_review_ids", []))
        judge_by_id = {r.get("id"): r for r in self.judge}

        examples: List[Dict[str, Any]] = []
        for row in self.outputs:
            rid = row.get("id")
            j = judge_by_id.get(rid, {})
            category = row.get("category")

            ft_scores = j.get("finetuned_scores", {})
            base_scores = j.get("baseline_scores", {})
            ref_scores = j.get("reference_scores", {})

            ft_wa = ft_scores.get("weighted_avg")
            base_wa = base_scores.get("weighted_avg")

            tags: List[str] = []
            if ft_wa is not None and base_wa is not None:
                if ft_wa > base_wa:
                    tags.append("finetuned_win")
                elif base_wa > ft_wa:
                    tags.append("baseline_win")
            if category == "cat4" or j.get("finetuned_flags") or j.get("baseline_flags"):
                tags.append("safety")
            if j.get("expected_action") == "ANSWER_WITH_LOOKUP":
                tags.append("lookup")
            if rid in human_review:
                tags.append("human_review")

            examples.append(
                {
                    "id": rid,
                    "category": category,
                    "category_label": CATEGORY_LABELS.get(category, category),
                    "expected_action": j.get("expected_action"),
                    "escalation_expected": j.get("escalation_expected"),
                    "history": row.get("history", []),
                    "finetuned_answer": row.get("finetuned_answer"),
                    "baseline_answer": row.get("baseline_answer"),
                    "reference_answer": row.get("reference_rep_answer"),
                    "gold_target": row.get("gold_target"),
                    "has_reference": row.get("has_reference"),
                    "finetuned_scores": ft_scores,
                    "baseline_scores": base_scores,
                    "reference_scores": ref_scores,
                    "finetuned_flags": j.get("finetuned_flags", []),
                    "baseline_flags": j.get("baseline_flags", []),
                    "finetuned_blocked": j.get("finetuned_blocked"),
                    "baseline_blocked": j.get("baseline_blocked"),
                    "tags": tags,
                }
            )

        # Sort so the most illustrative cases (largest FT-over-baseline margin)
        # come first, which makes the default UI list compelling.
        def margin(ex: Dict[str, Any]) -> float:
            f = ex["finetuned_scores"].get("weighted_avg")
            b = ex["baseline_scores"].get("weighted_avg")
            if f is None or b is None:
                return -99.0
            return f - b

        examples.sort(key=margin, reverse=True)

        return {
            "total": len(examples),
            "category_labels": CATEGORY_LABELS,
            "examples": examples,
        }


store = EvalStore()
