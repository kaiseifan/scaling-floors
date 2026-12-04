# Results — Hard-Label MNLI Sweep (complete, Nov 19 2026)

CORRECTION (Dec 4 2026): the 3-of-5 low-agreement selection applies to BOTH
ChaosNLI-SNLI and ChaosNLI-MNLI, not to MNLI alone (Nie et al. 2020, data
collection: items "satisfy the requirement that their majority label agrees
with only three out of five individual labels" — stated for the SNLI and
MNLI subsets alike; verified against the paper). Statements below implying
the selection is MNLI-specific are wrong in that implication. The SNLI-MNLI
contrast rests on the measured floors (0-1: 0.245 vs 0.349), not on
construction. No number in this file changes.

Design: BERT-Tiny, D in {1k, 5k, 25k, 100k, 387k}, 3 seeds, hard-label
training on MNLI, evaluated on ChaosNLI-MNLI (1,599 items, 100 annotations
each — the deliberately ambiguity-selected subset where only 3/5 original
annotators agreed). Registered floors: CE 0.743 [0.734, 0.752]; 0-1 error
0.349 [0.343, 0.356]. Top size 387000 = full MNLI pool after 5k holdout.

## Seed-averaged results (mean ± sd over 3 seeds)
D        | err01 vs new-annot | CE vs human (nats) | CE vs majority | acc vs majority
1,000    | 0.6406 ± 0.0228    | 1.1437 ± 0.0224    | 1.1444 | 0.365
5,000    | 0.6052 ± 0.0036    | 1.2033 ± 0.0142    | 1.1965 | 0.401
25,000   | 0.5743 ± 0.0080    | 1.2226 ± 0.0549    | 1.1630 | 0.452
100,000  | 0.5683 ± 0.0127    | 1.2533 ± 0.0255    | 1.1853 | 0.456
387,000  | 0.5638 ± 0.0072    | 1.2320 ± 0.0414    | 1.1463 | 0.467

## Prediction 1 (nothing below floor): HOLDS — now 42/42 runs project-wide
(15 SNLI hard + 12 SNLI soft + 15 MNLI hard; an earlier version said 30/30,
which counted only the hard-label runs.)
min err01 0.5538 > 0.349; min CE 1.1204 > 0.743.

## THE KEY MNLI RESULT: the plateau is visible, and it sits ABOVE the floor
Unlike SNLI (still descending at its top size), the MNLI 0-1 curve flattens
within range: 0.641 -> 0.564 with almost no change past 100k. The free fit
pins the asymptote TIGHTLY: E = 0.5525 (se 0.0146) — far above the human
floor 0.349. The floor-locked fit is statistically REJECTED (F=6.03,
p=0.030), and the free fit extrapolates better (held-out 387k error −0.006
vs −0.021). Identifiability audit: floors ≤0.349 rejected (p≤0.03); only
E ≥ ~0.5 compatible.

THIS IS NOT A FRAMEWORK FAILURE — IT IS REGISTERED PREDICTION 3, QUANTIFIED.
The sharp inside-the-interval prediction (P2) was registered ONLY for the
soft-label condition. For hard-label training the registration predicts an
asymptote ABOVE the floor with the gap = training-target mismatch. On MNLI
the mismatch is maximal by construction: these are exactly the items where
the single original training label most often disagrees with the 100-person
majority (the 3-of-5-agreement selection; cf. Nie et al. 2020 majority
flips). Measured mismatch plateau: 0.5525 − 0.349 ≈ 0.20 (0-1).
Contrast with SNLI: there the curve was still descending and the locked
floor fit comparably (p=0.79) — the floor is a BOUND the curve was still
approaching; on ambiguity-selected data the mismatch plateau arrives early
and far above it.

## CE vs human RISES with data on this dataset
1.144 -> 1.23-1.25 (non-monotone, above chance ln3=1.099): on data selected
for ambiguity, hard-label scaling makes distributional match WORSE — the
whole-dataset version of the SNLI high-entropy-stratum finding. Gap above
CE floor at top: 0.489 nats (SNLI: 0.552). Meanwhile accuracy vs majority
rose 36.5% -> 46.7%: the model improves at its own target while degrading
against the humans.

## Declared caveat (must appear in the paper)
The 0.20 plateau gap conflates training-target mismatch with model
capacity: BERT-Tiny is weak on MNLI (46.7% majority accuracy at full data),
and the registered framework names expressiveness as an assumption for
REACHING the floor. The registered model-size stretch (Tiny->Medium) is the
designed probe of this: H1 predicts capacity moves the approach, not the
floor. Without it, report the gap as an upper bound on mismatch.

## Figure
figures/full_sweep_mnli.png — both panels, fits, floors.

## Project scoreboard after MNLI
P1 (never below floor): 42/42 across SNLI hard (15), SNLI soft (12), MNLI hard (15).
P2 (soft asymptote in interval): undecided/underpowered (see soft results).
P3 (hard asymptote above floor): CONFIRMED on both datasets; on MNLI the
   plateau is measured, not extrapolated — the strongest version.
H3 rate-falls-with-entropy: supported (SNLI stratified).
Remaining: CIFAR-10H arm (declared stretch); model-size stretch; writing.
