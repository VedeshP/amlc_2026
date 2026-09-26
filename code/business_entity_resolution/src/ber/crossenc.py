"""Cross-encoder pair scorer (the 'Ditto' / Foursquare top-solution stage).

A pretrained multilingual transformer reads BOTH records as raw text,
    "<S1 name> ; <S1 address>"  [SEP]  "<pool name> ; <pool address>"
and outputs P(same business). It reads Indic scripts directly (no transliteration loss) and
judges edits (legal suffix, house number, renames) in context. It is only run on the pairs the
GBDT is unsure about (p between ~0.01 and 0.99: ~5% of pairs, ~96% of its errors).

Model: xlm-roberta-base (MIT licence, 278M parameters). Works on 1 or 2 GPUs (DataParallel).
"""
from __future__ import annotations

import os
import time

import numpy as np
import polars as pl

# BER_CE_MODEL overrides it (a tiny random model for local smoke tests)
MODEL_NAME = os.environ.get("BER_CE_MODEL", "FacebookAI/xlm-roberta-base")
MAX_LEN = 96


def pair_texts(pairs: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame) -> pl.DataFrame:
    """pairs (source1_entity_id, cand_id, ...) -> + text_a, text_b from the RAW fields."""
    txt = lambda df: df.select(pl.col("entity_id"), pl.concat_str(
        [pl.col("business_name").fill_null(""), pl.col("business_address").fill_null("")], separator=" ; ").alias("t"))
    return (pairs.join(txt(s1).rename({"entity_id": "source1_entity_id", "t": "text_a"}), on="source1_entity_id", how="left")
                 .join(txt(pool).rename({"entity_id": "cand_id", "t": "text_b"}), on="cand_id", how="left")
                 .with_columns(pl.col("text_a").fill_null(""), pl.col("text_b").fill_null("")))


def _devices():
    import torch
    n = torch.cuda.device_count()
    return (torch.device("cuda"), n) if n else (torch.device("cpu"), 0)


def load_model(path_or_name: str = MODEL_NAME):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path_or_name)
    model = AutoModelForSequenceClassification.from_pretrained(path_or_name, num_labels=1)
    dev, n = _devices()
    model.to(dev)
    if n > 1:
        model = torch.nn.DataParallel(model)
    return tok, model, dev


def _batches(tok, a, b, idx, bs, max_len):
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield j, tok([a[k] for k in j], [b[k] for k in j], truncation=True, max_length=max_len,
                     padding=True, return_tensors="pt")


def train(df: pl.DataFrame, out_dir, model_name: str = MODEL_NAME, epochs: int = 1, bs: int = 64,
          lr: float = 3e-5, max_len: int = MAX_LEN, valid: pl.DataFrame | None = None, seed: int = 42,
          log_every: int = 500, time_budget_s: float | None = None):
    """df: text_a, text_b, label. Saves the fine-tuned model + tokenizer to out_dir."""
    import torch
    from transformers import get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    tok, model, dev = load_model(model_name)
    a, b, y = df["text_a"].to_list(), df["text_b"].to_list(), df["label"].to_numpy().astype(np.float32)
    rng = np.random.default_rng(seed)
    steps = epochs * ((len(a) + bs - 1) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
    lossf = torch.nn.BCEWithLogitsLoss()
    model.train()
    t0, step, run = time.time(), 0, 0.0
    for ep in range(epochs):
        order = rng.permutation(len(a))
        for j, enc in _batches(tok, a, b, order, bs, max_len):
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = model(**enc).logits.squeeze(-1)
            loss = lossf(logits.float(), torch.from_numpy(y[j]).to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            step += 1
            run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
            if step % log_every == 0:
                el = time.time() - t0
                print(f"  step {step:,}/{steps:,}  loss {run:.4f}  {step * bs / el:,.0f} pairs/s  {el / 60:.1f} min", flush=True)
            if time_budget_s and time.time() - t0 > time_budget_s:
                print(f"time budget reached at step {step:,}")
                break
    m = model.module if hasattr(model, "module") else model
    m.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"saved -> {out_dir} ({(time.time() - t0) / 60:.1f} min)")
    if valid is not None:
        p = predict(valid, (tok, model, dev), max_len=max_len)
        from sklearn.metrics import log_loss, roc_auc_score
        yv = valid["label"].to_numpy()
        print(f"valid: {len(yv):,} pairs  logloss {log_loss(yv, p, labels=[0, 1]):.4f}  AUC {roc_auc_score(yv, p):.4f}")
    return tok, model, dev


def predict(df: pl.DataFrame, loaded, bs: int = 512, max_len: int = MAX_LEN, log_every: int = 200) -> np.ndarray:
    """P(match) for df (text_a, text_b). Pairs are sorted by length for fast padding."""
    import torch
    tok, model, dev = loaded
    model.eval()
    a, b = df["text_a"].to_list(), df["text_b"].to_list()
    order = np.argsort([len(x) + len(z) for x, z in zip(a, b)], kind="stable")
    out = np.empty(len(a), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for n, (j, enc) in enumerate(_batches(tok, a, b, order, bs, max_len)):
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = model(**enc).logits.squeeze(-1).float()
            out[j] = torch.sigmoid(logits).cpu().numpy()
            if log_every and n % log_every == 0 and n:
                print(f"  {(n + 1) * bs:,}/{len(a):,} pairs  {(n + 1) * bs / (time.time() - t0):,.0f} pairs/s", flush=True)
    return out
