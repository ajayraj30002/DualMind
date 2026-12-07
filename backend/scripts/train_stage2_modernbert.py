"""
Training & ONNX Export Script for Stage 2 Shared-Base Multi-LoRA ModernBERT Classifier.

Trains a single shared `answerdotai/ModernBERT-base` backbone with 5 parallel task heads:
  1. intent     (7-way multi-label capability classification, BCEWithLogitsLoss)
  2. complexity (3-way model tier: fast_workhorse / balanced_flagship / deep_reasoning)
  3. freshness  (binary temporal freshness need)
  4. scope      (6-way retrieval scope granularity)
  5. safety     (binary jailbreak / off-topic risk)

Supports exporting the trained multi-head model to ONNX (`stage2_modernbert.onnx`)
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
from app.routing.taxonomy import ALL_CAPABILITY_INTENTS, INTENT_TO_DEFAULT_SCOPE, INTENT_TO_DEFAULT_TIER
from app.routing.utterances import ROUTE_UTTERANCES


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

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "intent": intent_vec,
            "complexity": torch.tensor(_TIER_LABELS.index(row["tier"]), dtype=torch.long),
            "freshness": torch.tensor([float(row["freshness"])], dtype=torch.float32),
            "scope": torch.tensor(_SCOPE_LABELS.index(row["scope"]), dtype=torch.long),
            "safety": torch.tensor([float(row.get("unsafe", 0.0))], dtype=torch.float32),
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
        )


def build_seed_samples(jsonl_path: Path | None = None) -> List[Dict]:
    if jsonl_path and jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    samples: List[Dict] = []
    for intent_name, utterances in ROUTE_UTTERANCES.items():
        tier = INTENT_TO_DEFAULT_TIER[intent_name].value
        scope = INTENT_TO_DEFAULT_SCOPE[intent_name].value
        freshness = 1.0 if intent_name in ("web_search", "deep_research") else 0.0
        for u in utterances:
            samples.append(
                {
                    "text": u,
                    "intents": [intent_name],
                    "tier": tier,
                    "freshness": freshness,
                    "scope": scope,
                    "unsafe": 0.0,
                }
            )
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
            l_intent, l_comp, l_fresh, l_scope, l_safe = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            loss = (
                bce(l_intent, batch["intent"].to(device))
                + ce(l_comp, batch["complexity"].to(device))
                + bce(l_fresh, batch["freshness"].to(device))
                + ce(l_scope, batch["scope"].to(device))
                + bce(l_safe, batch["safety"].to(device))
            )
            loss.backward()
            optim.step()
            total_loss += float(loss.item())
        print(f"Epoch {epoch}/{args.epochs} — loss: {total_loss / max(len(loader), 1):.4f}")

    # Save tokenizer, PEFT LoRA adapter, and heads state dict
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
            output_names=["intent", "complexity", "freshness", "scope", "safety"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
            },
            opset_version=17,
        )
        print(f"Exported CPU ONNX model to {onnx_path}")


if __name__ == "__main__":
    main()
