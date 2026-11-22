# Binary-reduction check — alphaNLI (registered; executed Nov 22 2026)

The registration reserved ChaosNLI's two-class abductive-NLI items for
validating that the project's K-class floor estimators reduce to the
established binary estimator (Ishida et al. ICLR 2023; Ushio et al. ICLR
2026) at K = 2.

Data: 1,532 items, 100 annotations each (label_counter keys "1"/"2").
Script: alphanli_check.py (repo root).

Result: EXACT agreement, item by item, to machine precision.
  0-1 floor, multiclass form 1 - E[max p]: 0.118825
  0-1 floor, binary identity E[min(p,1-p)]: 0.118825   (max |diff| 5.6e-17)
  CE floor, K-class entropy formula: 0.287179 nats
  CE floor, explicit binary entropy: 0.287179 nats     (max |diff| 1.1e-16)
  Bootstrap 95% CIs (2,000 item resamples): 0-1 [0.112, 0.126]; CE [0.276, 0.298] nats.

Note: at K = 2 the two 0-1 forms are algebraically identical
(min(p, 1-p) = 1 - max(p, 1-p)), so this check certifies the
implementation rather than the mathematics — which is its registered
purpose. With this check executed, the methods section's declared
deviations drop from five to four.
