"""
train_soft.py -- the SOFT-LABEL condition (the decisive experiment).

Plain idea: instead of teaching the model "the answer is Entailment" (one
hard label), we teach it "60% of people said Entailment, 30% Neutral, 10%
Contradiction" (the full human distribution). The registered sharp
prediction: trained this way, the cross-entropy curve descends INTO the
floor interval [0.542, 0.565] nats. Hard-label training never improved CE
vs humans at any scale; this condition tests whether matching the target
fixes that.

Protocol (5-fold cross-fitting -- finalized design, flagged for mentor
sign-off): the only items with human distributions are ChaosNLI's own
1,514, so training and evaluation must share them WITHOUT leaking. We
split items into 5 fixed folds; for each fold, a model trains on the
OTHER ~1,211 items' distributions and predicts the held-out fold. After
all 5 folds, every item has a prediction from a model that never saw its
distribution. Metrics are computed over all 1,514 exactly as in the
hard-label script, so the two conditions are directly comparable.

The scaling axis here is small by necessity (max ~1,000 training items --
that's all the distribution-labeled data that exists), which is itself a
point for the paper: distribution-labeled data is scarce.

Hyperparameters: identical to the registered hard-label settings
(lr 3e-4, batch 64, max 50 epochs, early stopping patience 3, max_len 128).
Early stopping validates on 15% of each fold's TRAINING sample -- never on
the held-out fold.

One run of this script = one (size, seed) pair = 5 small trainings.
Appends one line to runs_soft.jsonl and saves peritem_soft_n{n}_s{s}.npz.

Usage:
    python train_soft.py --n-train 300 --seed 0 --chaosnli chaosNLI_snli.jsonl
    (n-train 1200 means "use the full training pool of each fold")
"""

import argparse, json, random, shutil
import numpy as np
import torch
from datasets import Dataset
from transformers import (AutoTokenizer, BertForSequenceClassification,
                          EarlyStoppingCallback, Trainer, TrainingArguments,
                          default_data_collator)

MODEL = "prajjwal1/bert-tiny"
MAXLEN = 128
N_FOLDS = 5
FOLD_SEED = 42        # fold assignment is FIXED (same folds for every run),
                      # so sizes and seeds are compared on identical splits
VAL_FRAC = 0.15       # slice of each fold's training sample used for early
                      # stopping; the held-out fold itself is never touched

# Registered floors for ChaosNLI-SNLI (PREREGISTRATION.md section 6):
FLOOR_CE, FLOOR_01 = 0.553, 0.245


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_chaosnli(path):
    # Same loader as the hard-label script: fixed class order [e, n, c].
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


class SoftTrainer(Trainer):
    """Trainer whose loss is soft cross-entropy against the human
    distribution: loss = mean over items of -sum_k p_k * log q_k.
    This is the same quantity we evaluate with -- the model is trained on
    exactly the metric that carries the sharp prediction."""
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        soft = inputs.pop("soft_targets")           # (batch, 3) human dists
        outputs = model(**inputs)
        logq = torch.log_softmax(outputs.logits, dim=-1)
        loss = -(soft * logq).sum(-1).mean()
        return (loss, outputs) if return_outputs else loss


def make_dataset(tok, prem, hyp, P, idx):
    # Tokenize with fixed-length padding so the default collator can stack
    # everything (simple and robust; these datasets are tiny).
    enc = tok([prem[i] for i in idx], [hyp[i] for i in idx],
              truncation=True, max_length=MAXLEN, padding="max_length")
    enc["soft_targets"] = [P[i].astype(np.float32) for i in idx]
    return Dataset.from_dict(enc).with_format("torch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, required=True,
                    help="training items per fold (1200 = full pool)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--chaosnli", required=True)
    ap.add_argument("--out", default="runs_soft.jsonl")
    a = ap.parse_args()
    set_seed(a.seed)

    tok = AutoTokenizer.from_pretrained("bert-base-uncased")  # same swap as
    # the hard-label script: identical vocabulary, modern format.

    prem, hyp, P, maj = load_chaosnli(a.chaosnli)
    n_items = len(prem)

    # ---- fixed fold assignment (identical across all runs)
    perm = np.random.default_rng(FOLD_SEED).permutation(n_items)
    folds = np.array_split(perm, N_FOLDS)

    # logq for every item, filled fold by fold by that fold's held-out model
    logq_all = np.zeros((n_items, 3))
    epochs_used = []

    for f, test_idx in enumerate(folds):
        print(f"\n---- fold {f+1}/{N_FOLDS} ----")
        pool = np.setdiff1d(perm, test_idx)         # all items NOT in this fold
        rng = np.random.default_rng(1000 * a.seed + f)
        take = min(a.n_train, len(pool))
        chosen = rng.permutation(pool)[:take]
        n_val = max(20, int(VAL_FRAC * take))       # early-stop slice
        val_idx, tr_idx = chosen[:n_val], chosen[n_val:]

        train_ds = make_dataset(tok, prem, hyp, P, tr_idx)
        val_ds   = make_dataset(tok, prem, hyp, P, val_idx)

        model = BertForSequenceClassification.from_pretrained(
            MODEL, num_labels=3)
        assert model.config.vocab_size == tok.vocab_size

        args = TrainingArguments(
            output_dir="ckpt_soft_tmp",             # reused + deleted per fold
            learning_rate=3e-4, per_device_train_batch_size=64,
            per_device_eval_batch_size=256, num_train_epochs=50,
            eval_strategy="epoch", save_strategy="epoch",
            load_best_model_at_end=True, metric_for_best_model="eval_loss",
            save_total_limit=1, seed=a.seed, logging_steps=50,
            report_to="none", fp16=torch.cuda.is_available(),
            remove_unused_columns=False,            # keep soft_targets column
            # BUGFIX: declare soft_targets as the label column. Without this
            # the Trainer thinks eval batches have no labels, computes no
            # eval_loss, and early stopping crashes with KeyError 'eval_loss'.
            label_names=["soft_targets"],
        )
        trainer = SoftTrainer(model=model, args=args, train_dataset=train_ds,
                              eval_dataset=val_ds, processing_class=tok,
                              data_collator=default_data_collator,
                              callbacks=[EarlyStoppingCallback(3)])
        trainer.train()
        epochs_used.append(trainer.state.epoch)

        # predict this fold's held-out items
        model.eval(); device = next(model.parameters()).device
        with torch.no_grad():
            for i in range(0, len(test_idx), 256):
                idx = test_idx[i:i+256]
                enc = tok([prem[j] for j in idx], [hyp[j] for j in idx],
                          truncation=True, max_length=MAXLEN, padding=True,
                          return_tensors="pt").to(device)
                lq = torch.log_softmax(model(**enc).logits, dim=1).cpu().numpy()
                logq_all[idx] = lq
        shutil.rmtree("ckpt_soft_tmp", ignore_errors=True)  # free disk

    # ---- metrics over ALL items, each predicted by its held-out model
    pred = logq_all.argmax(1)
    ce_vs_human = float(-(P * logq_all).sum(1).mean())
    err01 = float(1 - P[np.arange(n_items), pred].mean())
    ce_vs_majority = float(-logq_all[np.arange(n_items), maj].mean())
    acc_vs_majority = float((pred == maj).mean())

    np.savez_compressed(f"peritem_soft_n{a.n_train}_s{a.seed}.npz",
                        logq=logq_all, per_item_ce=-(P * logq_all).sum(1),
                        p_human=P)

    rec = dict(dataset="chaosnli_snli", condition="soft_label",
               n_train=a.n_train, seed=a.seed,
               ce_vs_human_nats=ce_vs_human,
               err01_vs_new_annotator=err01,
               ce_vs_majority_nats=ce_vs_majority,
               acc_vs_majority=acc_vs_majority,
               mean_epochs=float(np.mean(epochs_used)),
               registered_floor_ce=FLOOR_CE, registered_floor_01=FLOOR_01)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
