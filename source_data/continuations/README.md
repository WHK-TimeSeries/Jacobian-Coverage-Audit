# Matched histories and future observations

Each row of [design.csv](design.csv) identifies a prediction model, training and data seeds, and a continuation seed. The 138 evaluations comprise 88 models fitted previously (`reuse`) and 50 additional fits (`train`). Entries sharing a data seed use identical future observations. Each continuation has 200 one-step targets. Weights stay fixed and the model receives observed history up to, but not including, the current target.

| Group | Evaluations | Comparison |
| --- | ---: | --- |
| G1 | 93 | Auxiliary capacity and width-matched baseline (35), coefficient fidelity (10), and regularization strengths and comparators (48) |
| G2 | 12 | Original JRNGC-JF and JRNGC-JL1 on the three regularization systems |
| G3 | 15 | Five three-lag systems, three architectures per system |
| G4 | 18 | The same three regularization systems after changing variable units and refitting |

## Arrays and scores

Each `arrays/<task>.npz` is numeric, readable with `numpy.load(..., allow_pickle=False)`. Coefficients and binary truth are indexed by target, source, then lag starting at one. For each of `train` and `test`, the array suffixes are:

- `targets_u`: zero-based target times, starting at K or T.
- `prediction`, `target`: rows in chronological order, columns in original measurement units.
- `partial`, `total`: window means of absolute derivatives for each target, source and nominal lag. For an auxiliary input, the partial derivative holds it fixed. The total derivative includes its dependence on the original observations.

The graph score takes the largest of those lag means. Diagonal entries are dropped at evaluation. VAR(3) reports both the union graph and each lag graph. VAR(1) coefficient correlation uses absolute off-diagonal coefficients. All relative MSE changes are fractions unless marked as percentages.

## Numerical tables

- [runs.csv](runs.csv): training and continuation metrics. Empty cells denote metrics specific to the other lag order.
- [system_effects.csv](system_effects.csv): differences within systems, after averaging repeated fits. High-capacity contrasts average dimensions 4, 8 and 16 before comparing with the reference.
- [paired_effects.csv](paired_effects.csv): means, sample standard deviations and direction counts across independent systems. The strict positive count and counts with a 1e-12 tie tolerance are separate. Each metric is a row, not a new observation.
- [Lorenz_paired_effects.csv](Lorenz_paired_effects.csv): two fits per trajectory. The readout contrast compares total and partial scores of the same predictor. The model contrast compares the two total scores. MSE is in-sample.
- [MoCap_salsa_scores.csv](MoCap_salsa_scores.csv): all 34 × 33 ordered pairs from two TCN fits on the same segment and 32 target times. The indices are zero-based, with target in the row and source in the column of each score matrix. For each fit, subtract the partial nominal score from the total nominal score. Rank the pairs by the mean of these two signed differences, largest first, breaking exact ties by target and then source index.
- [MoCap_salsa_example.csv](MoCap_salsa_example.csv): scores for the highest-ranked pair, from right to left tibial rotation. The `results` command reconstructs the ranking from the full table and checks this example. The scores describe the fitted predictor's sensitivity.
- [alignment_checks.csv](alignment_checks.csv): 22 settings, each with two readouts. The relation compares the score and penalty supports. Equal partial supports can both omit an auxiliary route. The numerical errors refer to the fitted models.

- [ssm_dimensions.csv](ssm_dimensions.csv): selective projection dimensions and convolution counts for 104 fitted SSM instances. The width parameter is a multiplier, not a convolution kernel.
- [derivative_checks.csv](derivative_checks.csv): chain and future-perturbation residuals at 22 representative targets, objective-gradient comparisons for 20 settings, and the counts and maximum finite-difference errors for two full-prefix models.
- [penalty_checks.csv](penalty_checks.csv): four terms per fitted full-prefix model, all evaluated at the final weights with the three initial schedule entries and the last entry. These are not training trajectories.

[Reproduction instructions](../../REPRODUCE.md) · [Metric implementation](../../code/experiments/continuations/analysis.py)
