"""Cross-encoder pair scorer (the 'Ditto' / Foursquare top-solution stage).

A pretrained multilingual transformer reads BOTH records as raw text,
    "<S1 name> ; <S1 address>"  [SEP]  "<pool name> ; <pool address>"
and outputs P(same business). It reads Indic scripts directly (no transliteration loss) and
judges edits (legal suffix, house number, renames) in context. It is only run on the pairs the
GBDT is unsure about (p between ~0.01 and 0.99: ~5% of pairs, ~96% of its errors).

Model: xlm-roberta-base (MIT licence, 278M parameters). Works on 1 or 2 GPUs (DataParallel).
"""
from __future__ import annotations

import json
import os
import re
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


# ---- input formats. "plain": "name ; address" (notebook 16). "v2": field labels + the address numbers
# listed explicitly (house numbers separate typos from decoys). Stored in <model dir>/ber_ce.json.
_NUM = re.compile(r"\d+")


def _fmt_v2(t: str) -> str:
    name, _, addr = t.partition(" ; ")
    return f"name: {name} | address: {addr} | numbers: {' '.join(_NUM.findall(addr))}"


def format_texts(a: list, b: list, fmt: str) -> tuple:
    if fmt == "v2":
        return [_fmt_v2(x) for x in a], [_fmt_v2(x) for x in b]
    return a, b


def _devices():
    import torch
    n = torch.cuda.device_count()
    return (torch.device("cuda"), n) if n else (torch.device("cpu"), 0)


def load_model(path_or_name: str = MODEL_NAME):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path_or_name)
    model = AutoModelForSequenceClassification.from_pretrained(path_or_name, num_labels=1)
    meta = os.path.join(str(path_or_name), "ber_ce.json")
    tok.ber_fmt = json.load(open(meta))["fmt"] if os.path.exists(meta) else "plain"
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
    fmt = getattr(tok, "ber_fmt", "plain")
    a, b = format_texts(df["text_a"].to_list(), df["text_b"].to_list(), fmt)
    if fmt == "v2":
        max_len = max(max_len, 128)   # field labels + number list make v2 texts longer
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


def train_v2(df: pl.DataFrame, out_dir, init: str, epochs: int = 1, bs: int = 64, lr: float = 2e-5,
             max_len: int = 128, valid: pl.DataFrame | None = None, seed: int = 42, log_every: int = 500,
             time_budget_s: float | None = None, swap: float = 0.5):
    """Fine-tune `init` (a model dir or hub name) in format v2, faster than train():
    texts are tokenised once up front and batches are built from length-sorted buckets
    (little padding); A/B order is swapped for `swap` of the pairs (the relation is symmetric)."""
    import torch
    from transformers import get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok, model, dev = load_model(init)
    tok.ber_fmt = "v2"
    a, b = format_texts(df["text_a"].to_list(), df["text_b"].to_list(), "v2")
    flip = rng.random(len(a)) < swap
    a2 = [y if f else x for x, y, f in zip(a, b, flip)]
    b2 = [x if f else y for x, y, f in zip(a, b, flip)]
    t0 = time.time()
    enc = tok(a2, b2, truncation=True, max_length=max_len)
    ids, att = enc["input_ids"], enc["attention_mask"]
    y = df["label"].to_numpy().astype(np.float32)
    print(f"tokenised {len(ids):,} pairs in {time.time() - t0:.0f}s", flush=True)
    order = np.argsort([len(x) for x in ids], kind="stable")
    buckets = [order[i:i + bs] for i in range(0, len(order), bs)]
    steps = epochs * len(buckets)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
    lossf = torch.nn.BCEWithLogitsLoss()
    model.train()
    t0, step, run, done = time.time(), 0, 0.0, False
    for ep in range(epochs):
        for bi in rng.permutation(len(buckets)):
            j = buckets[bi]
            batch = tok.pad({"input_ids": [ids[k] for k in j], "attention_mask": [att[k] for k in j]}, return_tensors="pt")
            batch = {k: v.to(dev) for k, v in batch.items()}
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = model(**batch).logits.squeeze(-1)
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
                done = True
                break
        if done:
            break
    m = model.module if hasattr(model, "module") else model
    m.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    json.dump({"fmt": "v2"}, open(os.path.join(str(out_dir), "ber_ce.json"), "w"))
    print(f"saved -> {out_dir} ({(time.time() - t0) / 60:.1f} min)")
    if valid is not None:
        p = predict(valid, (tok, model, dev), max_len=max_len)
        from sklearn.metrics import log_loss, roc_auc_score
        yv = valid["label"].to_numpy()
        print(f"valid: {len(yv):,} pairs  logloss {log_loss(yv, p, labels=[0, 1]):.4f}  AUC {roc_auc_score(yv, p):.4f}")
    return tok, model, dev
