"""
train_scaling.py (v2) -- one point on the data-scaling curve, hard-label
condition. IDENTICAL to the version that ran the SNLI sweep, with ONE
addition: a --dataset flag so the same script runs the MNLI arm.

    --dataset snli  (default) -> trains on SNLI,  evaluate vs chaosNLI_snli.jsonl
    --dataset mnli            -> trains on MNLI,  evaluate vs chaosNLI_mnli_m.jsonl

What changes with the flag: the training corpus, the recorded dataset name,
and the registered floors written into each record (SNLI: CE 0.553 / 0-1
0.245; MNLI: CE 0.743 / 0-1 0.349). Everything else -- hyperparameters,
holdout, evaluation -- is unchanged, so SNLI results from the old version
remain valid and comparable.

Fixed hyperparameters (PREREGISTRATION.md section 3 -- frozen for all runs):
    lr 3e-4 | batch 64 | max 50 epochs | early stopping patience 3 | max_len 128

MNLI pool note: MNLI train has 392,702 labeled pairs; minus the 5,000
early-stopping holdout the pool is ~387,700, so the MNLI top size is 387000
(the same "full pool" convention as SNLI's 544000).
"""

import argparse, json, random
import numpy as np
import torch
from datasets import load_dataset
from transformers import (AutoTokenizer, BertForSequenceClassification,
                          EarlyStoppingCallback, Trainer, TrainingArguments)

MODEL = "prajjwal1/bert-tiny"
VAL_HOLDOUT = 5000    # last 5k of the train split: early stopping ONLY,
                      # never trained on (no peeking at the dev-item population)
MAXLEN = 128

# Per-dataset settings: HuggingFace corpus name + registered floors.
DATASETS = {
    "snli": dict(hf="stanfordnlp/snli", floor_ce=0.553, floor_01=0.245),
    "mnli": dict(hf="nyu-mll/multi_nli", floor_ce=0.743, floor_01=0.349),
}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_chaosnli(path):
    # ChaosNLI jsonl -> sentence pairs + human label distributions,
    # fixed class order [e, n, c] = (entailment=0, neutral=1, contradiction=2).
    prem, hyp, dists = [], [], []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            ex = r.get("example", r)
            prem.append(ex["premise"]); hyp.append(ex["hypothesis"])
            c = r["label_counter"]
            v = np.array([c.get("e", 0), c.get("n", 0), c.get("c", 0)], float)
            dists.append(v / v.sum())
    P = np.stack(dists)
    return prem, hyp, P, P.argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--chaosnli", required=True)
    ap.add_argument("--dataset", choices=["snli", "mnli"], default="snli")
    ap.add_argument("--out", default="runs.jsonl")
    a = ap.parse_args()
    set_seed(a.seed)
    cfg = DATASETS[a.dataset]

    # Tokenizer from bert-base-uncased: identical vocabulary to bert-tiny,
    # shipped in the modern format (verified by the assert below).
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")

    # ---- training corpus: drop unlabeled items, carve off the holdout
    corpus = load_dataset(cfg["hf"], split="train")
    corpus = corpus.filter(lambda x: x["label"] != -1)
    n_total = len(corpus)
    val = corpus.select(range(n_total - VAL_HOLDOUT, n_total))
    pool = corpus.select(range(n_total - VAL_HOLDOUT))
    assert a.n_train <= len(pool), f"n_train > available pool ({len(pool)})"
    idx = np.random.default_rng(a.seed).permutation(len(pool))[: a.n_train]
    train = pool.select(idx)

    def tok_fn(b):
        return tok(b["premise"], b["hypothesis"], truncation=True,
                   max_length=MAXLEN)
    train = train.map(tok_fn, batched=True)
    val = val.map(tok_fn, batched=True)

    # Architecture named explicitly (the legacy repo's config predates
    # auto-detection); fresh 3-class head.
    model = BertForSequenceClassification.from_pretrained(
        MODEL, num_labels=3)
    assert model.config.vocab_size == tok.vocab_size, \
        f"vocab mismatch: {model.config.vocab_size} vs {tok.vocab_size}"

    args = TrainingArguments(
        output_dir=f"ckpt_{a.dataset}_n{a.n_train}_s{a.seed}",
        learning_rate=3e-4, per_device_train_batch_size=64,
        per_device_eval_batch_size=256, num_train_epochs=50,
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        save_total_limit=1, seed=a.seed, logging_steps=50,
        report_to="none", fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=args, train_dataset=train,
                      eval_dataset=val, processing_class=tok,
                      callbacks=[EarlyStoppingCallback(3)])
    trainer.train()

    # ---- evaluate against the human distributions
    prem, hyp, P, maj = load_chaosnli(a.chaosnli)
    model.eval(); device = next(model.parameters()).device
    logits = []
    with torch.no_grad():
        for i in range(0, len(prem), 256):
            enc = tok(prem[i:i+256], hyp[i:i+256], truncation=True,
                      max_length=MAXLEN, padding=True, return_tensors="pt"
                      ).to(device)
            logits.append(model(**enc).logits.cpu())
    logq = torch.log_softmax(torch.cat(logits), dim=1).numpy()
    pred = logq.argmax(1)

    ce_vs_human = float(-(P * logq).sum(1).mean())
    err01 = float(1 - P[np.arange(len(P)), pred].mean())
    ce_vs_majority = float(-logq[np.arange(len(P)), maj].mean())
    acc_vs_majority = float((pred == maj).mean())

    # Per-item outputs for the stratified (H1/H2/H3) analysis:
    np.savez_compressed(
        f"peritem_{a.dataset}_n{a.n_train}_s{a.seed}.npz",
        logq=logq, per_item_ce=-(P * logq).sum(1), p_human=P)

    rec = dict(dataset=a.dataset, condition="hard_label", n_train=a.n_train,
               seed=a.seed, ce_vs_human_nats=ce_vs_human,
               err01_vs_new_annotator=err01,
               ce_vs_majority_nats=ce_vs_majority,
               acc_vs_majority=acc_vs_majority,
               epochs_trained=trainer.state.epoch,
               registered_floor_ce=cfg["floor_ce"],
               registered_floor_01=cfg["floor_01"])
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=2))
    print("\n*** Make sure this run got banked to Drive (the sweep cell "
          "does it automatically). ***")


if __name__ == "__main__":
    main()
