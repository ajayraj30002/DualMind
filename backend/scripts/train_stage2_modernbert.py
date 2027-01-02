"""
Training & ONNX Export Script for Stage 2 Shared-Base Multi-LoRA ModernBERT Classifier.

Trains a single shared `answerdotai/ModernBERT-base` backbone with 12 parallel 5D task heads:
  Legacy / Routing Heads:
    1. intent            (7-way multi-label capability classification)
    2. complexity        (3-way model tier: fast_workhorse / balanced_flagship / deep_reasoning)
    3. freshness         (binary temporal freshness need)
    4. scope             (6-way retrieval scope granularity)
    5. safety            (binary jailbreak / off-topic risk)
  5-Dimensional Intent Identification Heads:
    6. goal              (14-way multi-label CognitiveGoal)
    7. knowledge_source  (6-way KnowledgeSource)
    8. grounding_policy  (5-way GroundingPolicy)
    9. reasoning_mode    (4-way ReasoningMode)
   10. ambiguity_policy  (4-way AmbiguityPolicy)
   11. persona_posture   (8-way PersonaPosture)
   12. output_style      (9-way OutputStyle)

Supports exporting the full multi-dimensional model to ONNX (`stage2_modernbert.onnx`)
for zero-quota, low-latency CPU execution on Hugging Face Spaces.

Usage:
    python backend/scripts/train_stage2_modernbert.py --output-dir backend/models/stage2_modernbert --export-onnx
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Allow running from repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.routing.stage2_modernbert import _SCOPE_LABELS, _TIER_LABELS
from app.routing.taxonomy import (
    ALL_AMBIGUITY_POLICIES,
    ALL_CAPABILITY_INTENTS,
    ALL_COGNITIVE_GOALS,
    ALL_GROUNDING_POLICIES,
    ALL_KNOWLEDGE_SOURCES,
    ALL_OUTPUT_STYLES,
    ALL_PERSONA_POSTURES,
    ALL_REASONING_MODES,
    INTENT_TO_DEFAULT_SCOPE,
    INTENT_TO_DEFAULT_TIER,
    AmbiguityPolicy,
    CognitiveGoal,
    GroundingPolicy,
    IntentClass,
    KnowledgeSource,
    OutputStyle,
    PersonaPosture,
    ReasoningMode,
    default_dimensions_for_intent,
)
from app.routing.utterances import ROUTE_UTTERANCES, SEMANTIC_COMPARISON_UTTERANCES

_SEMANTIC_CLUSTER_TO_5D = {
    "design_architecture": {
        "intents": ["direct"],
        "tier": "balanced_flagship",
        "freshness": 0.0,
        "scope": "none",
        "goals": [CognitiveGoal.IMPLEMENT_GUIDANCE.value, CognitiveGoal.DESIGN_ARCHITECTURE.value],
        "knowledge_source": KnowledgeSource.PARAMETRIC_PRIMARY.value,
        "grounding_policy": GroundingPolicy.WEB_OPTIONAL_VERIFY.value,
        "reasoning_mode": ReasoningMode.STRUCTURED_SYNTHESIS.value,
        "ambiguity_policy": AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER.value,
        "persona_posture": PersonaPosture.SENIOR_ARCHITECT_MENTOR.value,
        "output_style": OutputStyle.STRUCTURED_BLUEPRINT.value,
    },
    "compare_tech_evergreen": {
        "intents": ["direct"],
        "tier": "balanced_flagship",
        "freshness": 0.0,
        "scope": "none",
        "goals": [CognitiveGoal.COMPARE_EVALUATE.value],
        "knowledge_source": KnowledgeSource.PARAMETRIC_PRIMARY.value,
        "grounding_policy": GroundingPolicy.PARAMETRIC_ONLY.value,
        "reasoning_mode": ReasoningMode.STRUCTURED_SYNTHESIS.value,
        "ambiguity_policy": AmbiguityPolicy.ANSWER_DIRECTLY.value,
        "persona_posture": PersonaPosture.SENIOR_ARCHITECT_MENTOR.value,
        "output_style": OutputStyle.COMPARISON_TABLE.value,
    },
    "compare_live_web": {
        "intents": ["web_search"],
        "tier": "balanced_flagship",
        "freshness": 1.0,
        "scope": "live_web",
        "goals": [CognitiveGoal.COMPARE_EVALUATE.value, CognitiveGoal.FACT_LOOKUP.value],
        "knowledge_source": KnowledgeSource.LIVE_WEB.value,
        "grounding_policy": GroundingPolicy.ENRICHMENT_BLEND.value,
        "reasoning_mode": ReasoningMode.STRUCTURED_SYNTHESIS.value,
        "ambiguity_policy": AmbiguityPolicy.ANSWER_DIRECTLY.value,
        "persona_posture": PersonaPosture.RESEARCH_ANALYST.value,
        "output_style": OutputStyle.COMPARISON_TABLE.value,
    },
    "compare_documents": {
        "intents": ["graph_rag"],
        "tier": "deep_reasoning",
        "freshness": 0.0,
        "scope": "global_synthesis_graphrag",
        "goals": [CognitiveGoal.COMPARE_EVALUATE.value, CognitiveGoal.SYNTHESIZE_RESEARCH.value],
        "knowledge_source": KnowledgeSource.INTERNAL_RAG.value,
        "grounding_policy": GroundingPolicy.STRICT_GROUNDING.value,
        "reasoning_mode": ReasoningMode.DEEP_REASONING.value,
        "ambiguity_policy": AmbiguityPolicy.ANSWER_DIRECTLY.value,
        "persona_posture": PersonaPosture.RESEARCH_ANALYST.value,
        "output_style": OutputStyle.COMPARISON_TABLE.value,
    },
    "learn_concept": {
        "intents": ["direct"],
        "tier": "balanced_flagship",
        "freshness": 0.0,
        "scope": "none",
        "goals": [CognitiveGoal.LEARN_CONCEPT.value],
        "knowledge_source": KnowledgeSource.PARAMETRIC_PRIMARY.value,
        "grounding_policy": GroundingPolicy.PARAMETRIC_ONLY.value,
        "reasoning_mode": ReasoningMode.STRUCTURED_SYNTHESIS.value,
        "ambiguity_policy": AmbiguityPolicy.ANSWER_DIRECTLY.value,
        "persona_posture": PersonaPosture.SOCRATIC_TUTOR.value,
        "output_style": OutputStyle.STUDY_GUIDE_NOTES.value,
    },
    "debug_troubleshoot": {
        "intents": ["code_agent"],
        "tier": "balanced_flagship",
        "freshness": 0.0,
        "scope": "none",
        "goals": [CognitiveGoal.DEBUG_TROUBLESHOOT.value, CognitiveGoal.IMPLEMENT_CODE.value],
        "knowledge_source": KnowledgeSource.PARAMETRIC_PRIMARY.value,
        "grounding_policy": GroundingPolicy.PARAMETRIC_ONLY.value,
        "reasoning_mode": ReasoningMode.DEEP_REASONING.value,
        "ambiguity_policy": AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER.value,
        "persona_posture": PersonaPosture.PEER_ENGINEER.value,
        "output_style": OutputStyle.RUNNABLE_CODE.value,
    },
    "summarize_distill": {
        "intents": ["local_rag"],
        "tier": "balanced_flagship",
        "freshness": 0.0,
        "scope": "full_document",
        "goals": [CognitiveGoal.SUMMARIZE_DISTILL.value],
        "knowledge_source": KnowledgeSource.INTERNAL_RAG.value,
        "grounding_policy": GroundingPolicy.STRICT_GROUNDING.value,
        "reasoning_mode": ReasoningMode.PARALLEL_MAP_REDUCE.value,
        "ambiguity_policy": AmbiguityPolicy.ANSWER_DIRECTLY.value,
        "persona_posture": PersonaPosture.EXECUTIVE_BRIEF.value,
        "output_style": OutputStyle.STUDY_GUIDE_NOTES.value,
    },
    "implement_code": {
        "intents": ["code_agent"],
        "tier": "balanced_flagship",
        "freshness": 0.0,
        "scope": "none",
        "goals": [CognitiveGoal.IMPLEMENT_CODE.value],
        "knowledge_source": KnowledgeSource.PARAMETRIC_PRIMARY.value,
        "grounding_policy": GroundingPolicy.PARAMETRIC_ONLY.value,
        "reasoning_mode": ReasoningMode.STRUCTURED_SYNTHESIS.value,
        "ambiguity_policy": AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER.value,
        "persona_posture": PersonaPosture.PEER_ENGINEER.value,
        "output_style": OutputStyle.RUNNABLE_CODE.value,
    },
    "analyze_data": {
        "intents": ["code_agent"],
        "tier": "balanced_flagship",
        "freshness": 0.0,
        "scope": "none",
        "goals": [CognitiveGoal.ANALYZE_DATA.value],
        "knowledge_source": KnowledgeSource.INTERNAL_RAG.value,
        "grounding_policy": GroundingPolicy.STRICT_GROUNDING.value,
        "reasoning_mode": ReasoningMode.STRUCTURED_SYNTHESIS.value,
        "ambiguity_policy": AmbiguityPolicy.ANSWER_DIRECTLY.value,
        "persona_posture": PersonaPosture.RESEARCH_ANALYST.value,
        "output_style": OutputStyle.COMPARISON_TABLE.value,
    },
    "creative_draft": {
        "intents": ["creative_chat"],
        "tier": "balanced_flagship",
        "freshness": 0.0,
        "scope": "none",
        "goals": [CognitiveGoal.CREATIVE_DRAFT.value],
        "knowledge_source": KnowledgeSource.PARAMETRIC_PRIMARY.value,
        "grounding_policy": GroundingPolicy.PARAMETRIC_ONLY.value,
        "reasoning_mode": ReasoningMode.STRUCTURED_SYNTHESIS.value,
        "ambiguity_policy": AmbiguityPolicy.ANSWER_DIRECTLY.value,
        "persona_posture": PersonaPosture.CREATIVE_PARTNER.value,
        "output_style": OutputStyle.CONVERSATIONAL_PROSE.value,
    },
    "recall_memory": {
        "intents": ["direct"],
        "tier": "fast_workhorse",
        "freshness": 0.0,
        "scope": "none",
        "goals": [CognitiveGoal.RECALL_MEMORY.value],
        "knowledge_source": KnowledgeSource.WORKSPACE_MEMORY.value,
        "grounding_policy": GroundingPolicy.MEMORY_GROUNDED.value,
        "reasoning_mode": ReasoningMode.FAST_DIRECT.value,
        "ambiguity_policy": AmbiguityPolicy.ANSWER_DIRECTLY.value,
        "persona_posture": PersonaPosture.DIRECT_CONCISE.value,
        "output_style": OutputStyle.CONVERSATIONAL_PROSE.value,
    },
    "fact_lookup_doc": {
        "intents": ["local_rag"],
        "tier": "balanced_flagship",
        "freshness": 0.0,
        "scope": "local_fact_rag",
        "goals": [CognitiveGoal.FACT_LOOKUP.value],
        "knowledge_source": KnowledgeSource.INTERNAL_RAG.value,
        "grounding_policy": GroundingPolicy.STRICT_GROUNDING.value,
        "reasoning_mode": ReasoningMode.FAST_DIRECT.value,
        "ambiguity_policy": AmbiguityPolicy.ANSWER_DIRECTLY.value,
        "persona_posture": PersonaPosture.RESEARCH_ANALYST.value,
        "output_style": OutputStyle.EVIDENCE_CITED_REPORT.value,
    },
    "fact_lookup_general": {
        "intents": ["direct"],
        "tier": "fast_workhorse",
        "freshness": 0.0,
        "scope": "none",
        "goals": [CognitiveGoal.FACT_LOOKUP.value],
        "knowledge_source": KnowledgeSource.PARAMETRIC_PRIMARY.value,
        "grounding_policy": GroundingPolicy.PARAMETRIC_ONLY.value,
        "reasoning_mode": ReasoningMode.FAST_DIRECT.value,
        "ambiguity_policy": AmbiguityPolicy.ANSWER_DIRECTLY.value,
        "persona_posture": PersonaPosture.DIRECT_CONCISE.value,
        "output_style": OutputStyle.SHORT_DIRECT.value,
    },
    "synthesize_research": {
        "intents": ["deep_research"],
        "tier": "deep_reasoning",
        "freshness": 1.0,
        "scope": "hybrid_rag_web",
        "goals": [CognitiveGoal.SYNTHESIZE_RESEARCH.value, CognitiveGoal.COMPARE_EVALUATE.value],
        "knowledge_source": KnowledgeSource.HYBRID_WEB_INTERNAL.value,
        "grounding_policy": GroundingPolicy.STRICT_GROUNDING.value,
        "reasoning_mode": ReasoningMode.DEEP_REASONING.value,
        "ambiguity_policy": AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER.value,
        "persona_posture": PersonaPosture.RESEARCH_ANALYST.value,
        "output_style": OutputStyle.EVIDENCE_CITED_REPORT.value,
    },
}


class MultiHeadTrainingDataset(Dataset):
    def __init__(self, samples: List[Dict], tokenizer, max_length: int = 512) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.samples[idx]
        enc = self.tokenizer(
            row["text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        intent_vec = torch.zeros(len(ALL_CAPABILITY_INTENTS), dtype=torch.float32)
        for lbl in row["intents"]:
            if lbl in ALL_CAPABILITY_INTENTS:
                intent_vec[ALL_CAPABILITY_INTENTS.index(lbl)] = 1.0

        goal_vec = torch.zeros(len(ALL_COGNITIVE_GOALS), dtype=torch.float32)
        for g in row.get("goals", [CognitiveGoal.FACT_LOOKUP.value]):
            if g in ALL_COGNITIVE_GOALS:
                goal_vec[ALL_COGNITIVE_GOALS.index(g)] = 1.0

        src_vec = torch.zeros(len(ALL_KNOWLEDGE_SOURCES), dtype=torch.float32)
        raw_srcs = row.get("knowledge_sources") or [row.get("knowledge_source", KnowledgeSource.PARAMETRIC_PRIMARY.value)]
        for s in raw_srcs:
            if s in ALL_KNOWLEDGE_SOURCES:
                src_vec[ALL_KNOWLEDGE_SOURCES.index(s)] = 1.0

        pers_vec = torch.zeros(len(ALL_PERSONA_POSTURES), dtype=torch.float32)
        raw_pers = row.get("persona_postures") or [row.get("persona_posture", PersonaPosture.DIRECT_CONCISE.value)]
        for p in raw_pers:
            if p in ALL_PERSONA_POSTURES:
                pers_vec[ALL_PERSONA_POSTURES.index(p)] = 1.0

        style_vec = torch.zeros(len(ALL_OUTPUT_STYLES), dtype=torch.float32)
        raw_styles = row.get("output_styles") or [row.get("output_style", OutputStyle.SHORT_DIRECT.value)]
        for st in raw_styles:
            if st in ALL_OUTPUT_STYLES:
                style_vec[ALL_OUTPUT_STYLES.index(st)] = 1.0

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "intent": intent_vec,
            "complexity": torch.tensor(_TIER_LABELS.index(row["tier"]), dtype=torch.long),
            "freshness": torch.tensor([float(row["freshness"])], dtype=torch.float32),
            "scope": torch.tensor(_SCOPE_LABELS.index(row["scope"]), dtype=torch.long),
            "safety": torch.tensor([float(row.get("unsafe", 0.0))], dtype=torch.float32),
            "goal": goal_vec,
            "knowledge_source": src_vec,
            "grounding_policy": torch.tensor(
                ALL_GROUNDING_POLICIES.index(row.get("grounding_policy", GroundingPolicy.PARAMETRIC_ONLY.value)),
                dtype=torch.long,
            ),
            "reasoning_mode": torch.tensor(
                ALL_REASONING_MODES.index(row.get("reasoning_mode", ReasoningMode.FAST_DIRECT.value)),
                dtype=torch.long,
            ),
            "ambiguity_policy": torch.tensor(
                ALL_AMBIGUITY_POLICIES.index(row.get("ambiguity_policy", AmbiguityPolicy.ANSWER_DIRECTLY.value)),
                dtype=torch.long,
            ),
            "persona_posture": pers_vec,
            "output_style": style_vec,
        }


class SharedModernBERTMultiHead(nn.Module):
    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base = base_model
        h = base_model.config.hidden_size
        self.heads = nn.ModuleDict(
            {
                "intent": nn.Linear(h, len(ALL_CAPABILITY_INTENTS)),
                "complexity": nn.Linear(h, len(_TIER_LABELS)),
                "freshness": nn.Linear(h, 1),
                "scope": nn.Linear(h, len(_SCOPE_LABELS)),
                "safety": nn.Linear(h, 1),
                "goal": nn.Linear(h, len(ALL_COGNITIVE_GOALS)),
                "knowledge_source": nn.Linear(h, len(ALL_KNOWLEDGE_SOURCES)),
                "grounding_policy": nn.Linear(h, len(ALL_GROUNDING_POLICIES)),
                "reasoning_mode": nn.Linear(h, len(ALL_REASONING_MODES)),
                "ambiguity_policy": nn.Linear(h, len(ALL_AMBIGUITY_POLICIES)),
                "persona_posture": nn.Linear(h, len(ALL_PERSONA_POSTURES)),
                "output_style": nn.Linear(h, len(ALL_OUTPUT_STYLES)),
            }
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.base(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return (
            self.heads["intent"](pooled),
            self.heads["complexity"](pooled),
            self.heads["freshness"](pooled),
            self.heads["scope"](pooled),
            self.heads["safety"](pooled),
            self.heads["goal"](pooled),
            self.heads["knowledge_source"](pooled),
            self.heads["grounding_policy"](pooled),
            self.heads["reasoning_mode"](pooled),
            self.heads["ambiguity_policy"](pooled),
            self.heads["persona_posture"](pooled),
            self.heads["output_style"](pooled),
        )


def build_seed_samples(jsonl_path: Path | None = None) -> List[Dict]:
    if jsonl_path and jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    samples: List[Dict] = []
    for intent_name, utterances in ROUTE_UTTERANCES.items():
        tier = INTENT_TO_DEFAULT_TIER[intent_name].value
        scope = INTENT_TO_DEFAULT_SCOPE[intent_name]
        freshness = 1.0 if intent_name in ("web_search", "deep_research") else 0.0
        dims = default_dimensions_for_intent(IntentClass(intent_name), scope)
        for u in utterances:
            samples.append(
                {
                    "text": u,
                    "intents": [intent_name],
                    "tier": tier,
                    "freshness": freshness,
                    "scope": scope.value,
                    "unsafe": 0.0,
                    "goals": [dims.cognitive_goal.value],
                    "knowledge_source": dims.knowledge_source.value,
                    "grounding_policy": dims.grounding_policy.value,
                    "reasoning_mode": dims.reasoning_mode.value,
                    "ambiguity_policy": dims.ambiguity_policy.value,
                    "persona_posture": dims.persona_posture.value,
                    "output_style": dims.output_style.value,
                }
            )

    for cluster_name, utterances in SEMANTIC_COMPARISON_UTTERANCES.items():
        spec = _SEMANTIC_CLUSTER_TO_5D.get(cluster_name)
        if not spec:
            continue
        for u in utterances:
            samples.append({"text": u, "unsafe": 0.0, **spec})

    # Multi-select 5D combination seeds (multi-source + multi-style outputs)
    multidim_seeds = [
        {
            "text": "Design OIDC and OAuth 2.0 integration with a comparison table and PDF blueprint",
            "intents": ["direct"],
            "tier": "balanced_flagship",
            "freshness": 0.0,
            "scope": "none",
            "unsafe": 0.0,
            "goals": [CognitiveGoal.DESIGN_ARCHITECTURE.value, CognitiveGoal.IMPLEMENT_GUIDANCE.value, CognitiveGoal.COMPARE_EVALUATE.value],
            "knowledge_source": KnowledgeSource.PARAMETRIC_PRIMARY.value,
            "knowledge_sources": [KnowledgeSource.PARAMETRIC_PRIMARY.value],
            "grounding_policy": GroundingPolicy.WEB_OPTIONAL_VERIFY.value,
            "reasoning_mode": ReasoningMode.STRUCTURED_SYNTHESIS.value,
            "ambiguity_policy": AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER.value,
            "persona_posture": PersonaPosture.SENIOR_ARCHITECT_MENTOR.value,
            "persona_postures": [PersonaPosture.SENIOR_ARCHITECT_MENTOR.value],
            "output_style": OutputStyle.STRUCTURED_BLUEPRINT.value,
            "output_styles": [OutputStyle.STRUCTURED_BLUEPRINT.value, OutputStyle.COMPARISON_TABLE.value, OutputStyle.INTERACTIVE_ARTIFACT.value],
        },
        {
            "text": "Compare our attached API spec against the latest 2026 web release and export a CSV table",
            "intents": ["deep_research", "local_rag", "web_search"],
            "tier": "deep_reasoning",
            "freshness": 1.0,
            "scope": "hybrid_rag_web",
            "unsafe": 0.0,
            "goals": [CognitiveGoal.COMPARE_EVALUATE.value, CognitiveGoal.SYNTHESIZE_RESEARCH.value],
            "knowledge_source": KnowledgeSource.HYBRID_WEB_INTERNAL.value,
            "knowledge_sources": [KnowledgeSource.HYBRID_WEB_INTERNAL.value, KnowledgeSource.INTERNAL_RAG.value, KnowledgeSource.LIVE_WEB.value],
            "grounding_policy": GroundingPolicy.STRICT_GROUNDING.value,
            "reasoning_mode": ReasoningMode.DEEP_REASONING.value,
            "ambiguity_policy": AmbiguityPolicy.ANSWER_DIRECTLY.value,
            "persona_posture": PersonaPosture.RESEARCH_ANALYST.value,
            "persona_postures": [PersonaPosture.RESEARCH_ANALYST.value],
            "output_style": OutputStyle.COMPARISON_TABLE.value,
            "output_styles": [OutputStyle.COMPARISON_TABLE.value, OutputStyle.EVIDENCE_CITED_REPORT.value, OutputStyle.INTERACTIVE_ARTIFACT.value],
        },
        {
            "text": "Explain microservices rate limiting and check latest 2026 Redis best practices",
            "intents": ["web_search", "direct"],
            "tier": "balanced_flagship",
            "freshness": 1.0,
            "scope": "live_web",
            "unsafe": 0.0,
            "goals": [CognitiveGoal.DESIGN_ARCHITECTURE.value, CognitiveGoal.LEARN_CONCEPT.value],
            "knowledge_source": KnowledgeSource.HYBRID_WEB_PARAMETRIC.value,
            "knowledge_sources": [KnowledgeSource.HYBRID_WEB_PARAMETRIC.value, KnowledgeSource.PARAMETRIC_PRIMARY.value, KnowledgeSource.LIVE_WEB.value],
            "grounding_policy": GroundingPolicy.ENRICHMENT_BLEND.value,
            "reasoning_mode": ReasoningMode.STRUCTURED_SYNTHESIS.value,
            "ambiguity_policy": AmbiguityPolicy.STATE_ASSUMPTIONS_AND_ANSWER.value,
            "persona_posture": PersonaPosture.SENIOR_ARCHITECT_MENTOR.value,
            "persona_postures": [PersonaPosture.SENIOR_ARCHITECT_MENTOR.value, PersonaPosture.SOCRATIC_TUTOR.value],
            "output_style": OutputStyle.STRUCTURED_BLUEPRINT.value,
            "output_styles": [OutputStyle.STRUCTURED_BLUEPRINT.value, OutputStyle.EVIDENCE_CITED_REPORT.value],
        },
    ]
    samples.extend(multidim_seeds)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & export Stage 2 Multi-LoRA ModernBERT.")
    parser.add_argument("--base-model", default="answerdotai/ModernBERT-base")
    parser.add_argument("--data-jsonl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=BACKEND_DIR / "models" / "stage2_modernbert")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base = AutoModel.from_pretrained(args.base_model)

    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["Wqkv", "Wo", "Wi", "q_proj", "v_proj"],
    )
    try:
        base = get_peft_model(base, lora_cfg)
    except Exception:
        # Fallback if target module names differ in a ModernBERT revision
        lora_cfg = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=8, lora_alpha=16)
        base = get_peft_model(base, lora_cfg)

    model = SharedModernBERTMultiHead(base).to(device)
    samples = build_seed_samples(args.data_jsonl)
    ds = MultiHeadTrainingDataset(samples, tokenizer)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for batch in loader:
            optim.zero_grad()
            (
                l_intent, l_comp, l_fresh, l_scope, l_safe,
                l_goal, l_src, l_gnd, l_reas, l_amb, l_pers, l_sty,
            ) = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            loss = (
                bce(l_intent, batch["intent"].to(device))
                + ce(l_comp, batch["complexity"].to(device))
                + bce(l_fresh, batch["freshness"].to(device))
                + ce(l_scope, batch["scope"].to(device))
                + bce(l_safe, batch["safety"].to(device))
                + bce(l_goal, batch["goal"].to(device))
                + bce(l_src, batch["knowledge_source"].to(device))
                + ce(l_gnd, batch["grounding_policy"].to(device))
                + ce(l_reas, batch["reasoning_mode"].to(device))
                + ce(l_amb, batch["ambiguity_policy"].to(device))
                + bce(l_pers, batch["persona_posture"].to(device))
                + bce(l_sty, batch["output_style"].to(device))
            )
            loss.backward()
            optim.step()
            total_loss += float(loss.item())
        print(f"Epoch {epoch}/{args.epochs} — loss: {total_loss / max(len(loader), 1):.4f}")

    # Save tokenizer, PEFT LoRA adapter, and 5D heads state dict
    tokenizer.save_pretrained(str(args.output_dir))
    if hasattr(model.base, "save_pretrained"):
        model.base.save_pretrained(str(args.output_dir / "lora_intent"))
    torch.save(model.heads.state_dict(), str(args.output_dir / "stage2_heads.pt"))
    print(f"Saved Stage 2 PyTorch Multi-LoRA artifacts to {args.output_dir}")

    if args.export_onnx:
        model.eval().cpu()
        if hasattr(model.base, "merge_and_unload"):
            model.base = model.base.merge_and_unload()
        dummy = tokenizer("sample query", return_tensors="pt")
        onnx_path = args.output_dir / "stage2_modernbert.onnx"
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=[
                "intent", "complexity", "freshness", "scope", "safety",
                "goal", "knowledge_source", "grounding_policy",
                "reasoning_mode", "ambiguity_policy", "persona_posture", "output_style",
            ],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
            },
            opset_version=17,
        )
        print(f"Exported CPU ONNX model to {onnx_path}")


if __name__ == "__main__":
    main()
