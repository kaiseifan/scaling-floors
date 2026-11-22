# Results — Soft-Label Condition, SNLI (complete, Nov 18 2026)

Design: BERT-Tiny trained directly on ChaosNLI-SNLI human label distributions
(soft cross-entropy), 5-fold cross-fitting over the 1,514 items so every item
is evaluated by a model that never saw its distribution. Sizes 100/300/600/1200
training items per fold x 3 seeds. Hyperparameters identical to hard-label arm.
Registered sharp prediction (prereg §6.2): fitted CE asymptote lands inside
[0.542, 0.565] nats.

## Seed-averaged CE vs human (nats)
D=100: 1.0446 ± 0.0086 | D=300: 1.0322 ± 0.0070 | D=600: 1.0264 ± 0.0052 | D=1200: 1.0045 ± 0.0076
Monotone decreasing across all seeds. err01 ~flat at ≈0.50 (expected at this
data scale). Prediction 1 (nothing below floor): HOLDS — now 27/27 runs
across both conditions.

## Verdict on the sharp prediction: INCONCLUSIVE (underpowered), not passed
Nested fit with E locked at 0.553 fits as well as E free (F=0.11, p=0.75) —
BUT an identifiability audit shows the data cannot reject ANY floor from
0.00 to 0.95 (all p > 0.30). The free fit returns E = 0.000 with se ≈ 33:
the asymptote is simply not identified by a curve spanning only 100→1,200
items with slope ~0.03/decade. The honest report is that the sharp test
could not be decided at this data scale — NOT that it was passed. This must
be written up as an underpowered test, with the identifiability audit shown.

## What the condition DID establish
1. MECHANISM CONFIRMED DIRECTIONALLY: soft-label CE descends monotonically
   at every seed, where hard-label CE was flat overall and RISING on
   contested items. Matching the training target makes the distributional
   loss learnable; mismatching it makes scale useless or harmful.
2. DATA-EFFICIENCY HEADLINE: soft training with 1,200 examples reaches
   CE 1.0045 — better than hard-label training at ANY size, including
   544,000 examples (best 1.0634 at 100k; 1.1048 at 544k). Matching the
   target with ~450x less data beats scale with the wrong target.
3. THE BINDING CONSTRAINT IS DATA SCARCITY: only ~1,200 distribution-
   labeled training items exist in the world for this task. The sharp
   prediction likely needs either far more distribution-labeled data or a
   hybrid protocol (hard pretrain -> soft fine-tune, NOT registered; would
   be declared exploratory) to be decided. This scarcity is itself a
   finding for the discussion: the field cannot currently test
   distributional floors because it does not collect distributional labels
   at scale.

## Figure
figures/softlabel_result.png — soft curve (with error bars) vs hard-label
points, floor interval band, floor-locked fit.

## Status of registered predictions after this condition
P1 (nothing below floor): HOLDS, 27/27.
P2 (soft asymptote inside interval): UNDECIDED — underpowered, see audit.
P3 (hard asymptote above floor, gap = mismatch): CONFIRMED (gap 0.55 nats).
H3 stratified (rate falls with entropy): supported in hard-label arm.
Remaining registered work: MNLI hard-label sweep; CIFAR-10H arm (stretch).
