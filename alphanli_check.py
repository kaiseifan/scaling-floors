"""
alphanli_check.py -- the registered binary-reduction check (prereg section 3).

Plain idea: our floor estimators were built for K >= 3 classes. For K = 2,
an established estimator exists: the direct binary Bayes-error identity
E[min(p, 1-p)] of Ishida et al. (ICLR 2023), refined by Ushio et al.
(ICLR 2026). This script runs BOTH on ChaosNLI's two-class abductive-NLI
items (1,532 items, 100 annotations each) and verifies they agree:
our multiclass form 1 - E[max_k p_k] must equal E[min(p, 1-p)] at K = 2,
item by item, because min(p, 1-p) = 1 - max(p, 1-p) algebraically.
Agreement certifies the CODE's reduction, not just the algebra.

It also certifies the entropy floor by computing the binary entropy
H(p) = -p ln p - (1-p) ln(1-p) directly and via the general K-class
formula used throughout the project.

Usage:
    python alphanli_check.py path/to/chaosNLI_alphanli.jsonl
"""

import json
import sys

import numpy as np


def load_alphanli(path):
    # alphaNLI schema differs from SNLI/MNLI: label_counter keys are "1"/"2".
    dists = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            c = r["label_counter"]
            v = np.array([c.get("1", 0), c.get("2", 0)], float)
            dists.append(v / v.sum())
    return np.stack(dists)          # (items, 2)


def main():
    P = load_alphanli(sys.argv[1])
    n, K = P.shape
    assert K == 2
    p1 = P[:, 0]                     # probability of hypothesis 1

    # --- 0-1 floor, our general multiclass form (as used project-wide)
    ours_item = 1.0 - P.max(axis=1)
    # --- 0-1 floor, established binary identity (Ishida et al. 2023)
    binary_item = np.minimum(p1, 1.0 - p1)

    # --- CE floor, general K-class entropy (project-wide form)
    with np.errstate(divide="ignore", invalid="ignore"):
        ours_H = -np.where(P > 0, P * np.log(P), 0.0).sum(axis=1)
    # --- CE floor, explicit binary entropy
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(p1 > 0, p1 * np.log(p1), 0.0)
        t2 = np.where(p1 < 1, (1 - p1) * np.log(1 - p1), 0.0)
    binary_H = -(t1 + t2)

    # --- item-level bootstrap CI on the dataset floors (2,000 resamples)
    rng = np.random.default_rng(0)
    boots_01 = [ours_item[rng.integers(0, n, n)].mean() for _ in range(2000)]
    boots_ce = [ours_H[rng.integers(0, n, n)].mean() for _ in range(2000)]

    print(f"alphaNLI: {n} items, K={K}, mean annotations/item = 100")
    print(f"0-1 floor  (multiclass form): {ours_item.mean():.6f}  "
          f"95% CI [{np.quantile(boots_01, .025):.4f}, {np.quantile(boots_01, .975):.4f}]")
    print(f"0-1 floor  (binary identity): {binary_item.mean():.6f}")
    print(f"  max |per-item difference| = {np.abs(ours_item - binary_item).max():.2e}")
    print(f"CE floor   (K-class formula): {ours_H.mean():.6f} nats  "
          f"95% CI [{np.quantile(boots_ce, .025):.4f}, {np.quantile(boots_ce, .975):.4f}]")
    print(f"CE floor   (binary entropy) : {binary_H.mean():.6f} nats")
    print(f"  max |per-item difference| = {np.abs(ours_H - binary_H).max():.2e}")
    ok = (np.abs(ours_item - binary_item).max() < 1e-12 and
          np.abs(ours_H - binary_H).max() < 1e-12)
    print(f"\nREDUCTION CHECK: {'PASSED (exact agreement)' if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
