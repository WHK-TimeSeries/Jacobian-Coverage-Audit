# Lorenz-96 study design

Scientific specification extracted from the original protocol. We compared partial and total readouts on the same predictors across five realizations.

## Frozen Design

- generator: frozen Lorenz-96, `F=40`, `d=10`, `T=500`, nominal lag `K=1`;
- formal data seeds:
  `26073111, 26073123, 26073137, 26073151, 26073167`;
- train seeds: `26073201, 26073219`;
- methods: baseline JRNGC and frozen legacy Mamba concat x-only;
- formal runs: `5 x 2 x 2 = 20`;
- training: 2,000 iterations, Adam `1e-3`, gradient clipping `1.0`;
- checkpoint: restored minimum checked total regularized objective;
- evaluation: 32 deterministic common windows, H=32/64/128,
  primary bounded audit H=64;
- graph object: total raw-chain nominal-lag score at K=1;
- statistical unit: data seed after averaging the two train seeds.

The seed identifiers had no matches in the searched text-based repository,
review-package filenames, or worklog records before freeze. This is a bounded
search statement, not a universal proof of historical non-use. The formal
namespace does not use Phase 7 Stage 1b seed identifiers 4--8.

## Aggregate Gates

All gates use the five data-seed-level records obtained after averaging the
two train seeds.

Strong baseline:

- mean baseline total nominal AUROC at least 0.85;
- at least 4/5 data seeds have baseline AUROC at least 0.80.

Concat route-coverage signature:

- missing-route magnitude mean at least 0.20 and at least 4/5 seeds at least
  0.20;
- fixed-target `mask_c` MSE delta mean at least 0.05 and at least 4/5 seeds at
  least 0.05;
- at least 4/5 seeds satisfy partial/total Pearson at most 0.90 or exact-top-k
  Jaccard at most 0.80;
- at least 4/5 seeds have coordinate-entropy median at least 0.75;
- at least 4/5 seeds have temporal-tail median at least 0.05;
- all 5 seeds have H64/H128 off-diagonal mass ratio at least 0.95;
- all 5 seeds have nominal H64/H128 maximum absolute difference at most
  `1e-7`.

Prediction adequacy:

- mean concat-versus-baseline relative fixed-target MSE is at most 0.10;
- at least 4/5 data seeds have relative MSE at most 0.15.

All 20 runs must be complete, finite, deterministic, and bound to the exact
release source manifest. Per-run gates are diagnostics; only this aggregate
rule determines evidence eligibility.

