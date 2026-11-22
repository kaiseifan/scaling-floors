# Results — Hard-Label SNLI Sweep (complete, Nov 18 2026)

Design: BERT-Tiny, D in {1k, 5k, 25k, 100k, 544k}, 3 seeds, hard-label training,
evaluated on ChaosNLI-SNLI human distributions (1,514 items, 100 annotations each).
Registered floors (Sept 4 2026): CE 0.553 [0.542, 0.565] nats; 0-1 error 0.245 [0.238, 0.253].
Top size note: 544k = full SNLI train pool after the reserved 5k early-stopping holdout
("550k" in the registration was shorthand for all of SNLI — declared deviation).

## Seed-averaged results (mean ± sd over 3 seeds)
D        | err01 vs new-annot | CE vs human (nats) | CE vs majority | acc vs majority
1,000    | 0.5756 ± 0.0038    | 1.1231 ± 0.0454    | 1.0978 ± 0.0460 | 0.431
5,000    | 0.5175 ± 0.0216    | 1.1438 ± 0.0551    | 1.0907 ± 0.0684 | 0.504
25,000   | 0.4670 ± 0.0238    | 1.0795 ± 0.0607    | 0.9700 ± 0.0632 | 0.572
100,000  | 0.4495 ± 0.0013    | 1.0634 ± 0.0227    | 0.9352 ± 0.0123 | 0.600
544,000  | 0.4048 ± 0.0059    | 1.1048 ± 0.0165    | 0.8963 ± 0.0224 | 0.656

## Registered prediction 1 (nothing below floor): HOLDS, 15/15 runs
min err01 = 0.3981 (> 0.245); min CE = 1.0401 (> 0.553).

## Nested fits, 0-1 error, L(D) = E + A·D^-beta (all 15 points)
E free:   E = 0.2806 (se 0.1063), A = 0.733, beta = 0.132, AIC = -124.2
E locked at 0.245: A = 0.714, beta = 0.112, AIC = -126.1 (AIC prefers locked)
F-test for locking: F = 0.08, p = 0.786 (no detectable penalty)
Free-E 95% CI [0.072, 0.489] contains the registered floor.
Extrapolation (fit D<=100k, predict 544k; observed 0.4048):
  locked predicts 0.4086 (err +0.0038); free predicts 0.4264 (err +0.0216).
  -> The floor-locked model extrapolates better.

## CE vs human: non-monotone (flat) under hard labels
Range 1.063–1.144 nats across all sizes (chance = ln 3 = 1.099).
Gap above floor at 544k: 0.552 nats = measured training-target mismatch (KL term).
Meanwhile CE vs majority fell 1.098 -> 0.896 and accuracy rose 43.1% -> 65.6%:
the model improves at its training target while flat against the human target
(registered prediction 3, confirmed).

## Stratified analysis (entropy terciles; registered H1/H2/H3 test)
Strata (per-item entropy terciles): low H=0.285 (0-1 floor 0.081, 503 items);
mid H=0.583 (floor 0.244, 506); high H=0.790 (floor 0.410, 505).

CE by stratum: LOW descends 1.031 -> 0.662 (toward floor 0.285);
HIGH RISES 1.217 -> 1.459 (away from floor 0.790); mid ~flat.
The flat aggregate CE is a falling and a rising curve canceling.
(Scaling-level analogue of Steele 2026's "un-learning" on contested items.)

0-1 model comparison (45 points):
  H1 (floors differ, shared rate): AIC -365.9
  H2 (shared floor, rates differ): AIC -368.8  <- AIC winner, BUT its fitted
     shared floor (0.111) is arithmetically impossible for mid/high strata
     (true stratum floors 0.244/0.410 are hard lower bounds by construction).
  H3 (both differ): AIC -364.8 (degenerate, mimics H2)
  FLOORS LOCKED at arithmetic values (A_k, b_k free): AIC -370.4 — best of all,
     and best per-stratum extrapolation (errors +0.005/+0.007/+0.008 vs
     +0.032/+0.012/+0.019 for free-E fits).
  Betas with floors locked: 0.174 / 0.085 / 0.059 (low/mid/high)
  -> rate falls with entropy (registered rate prediction supported).

Interpretation for the paper: free curve-fitting selected an impossible floor —
demonstrating the E-vs-beta degeneracy the registration's roadblocks predicted —
while the human-derived floors, imposed, gave the best predictive fits.
This is the project's thesis shown empirically: floors should come from
annotations, not from curve fits.

## Remaining registered work
Soft-label condition (sharp CE prediction: asymptote inside [0.542, 0.565]);
MNLI sweep (floors 0.743 / 0.349); CIFAR-10H arm (predictions 1 & 3 only).
