# Supplementary Protocol S1: Coordinate-Preserving Filter Control

Appendix C asks whether a learned filter that preserves the identity of each variable improves graph recovery. This protocol describes the independent control study and its original decision criteria.

## Study design and unit of analysis

We compared baseline JRNGC with a trainable depthwise filter that preserves variable identity (CP-depthwise), a fixed three-tap finite impulse response filter (FixedFIR3) and fixed exponential smoothing (FixedEMA). Crossing stationarity with linearity gave four conditions: Stat+Linear, Stat+Nonlinear, NS+Linear and NS+Nonlinear.

Each series had d=10 variables, T=600 observations and nominal lag K=3. We crossed data seeds 1, 2 and 3 with training seeds 0 and 1. This gave 4 conditions x 4 methods x 3 series x 2 fits = 96 runs. We evaluated all methods at iteration 500. We averaged the results of the two fits for each series before comparing methods across the three series in each condition.

For baseline JRNGC, CP-depthwise and FixedFIR3, we traced derivatives back H=32 steps and scored edges using the K=3 nominal lags of the raw observations. For FixedEMA, we used H=64 for both training and evaluation. Its reference score used all 64 lags.

## Data generation

We included each off-diagonal edge with probability 0.2 and assigned it to one lag chosen uniformly at random. We drew coefficient magnitudes uniformly from [0.12, 0.40] and assigned either sign with equal probability. In the nonstationary conditions, only active coefficients varied. We added a Gaussian random walk with increment standard deviation 0.08/sqrt(600) and smoothed the drift from max(0,t-20) through t, inclusive.

Let p_t = sum_{k=1}^{3} A_{t,k} x_{t-k}. The linear systems used p_t directly. The nonlinear systems applied the following function to each coordinate:

```text
g(p_t) = 0.5 p_t + 0.5 (0.075) tanh(p_t / 0.075).
```

Independent innovations had standard deviation 0.15. We left the series on their original scale. The reference graph contained the links specified by the nonzero coefficients.

## Training and scoring

Each predictor had one residual block of width 16. We trained in float32 with Adam at a learning rate of 0.001 and clipped the global gradient norm at 1. We calculated prediction MSE against the original observations at the same target indices u=64,...,599 for all methods.

At each step, we sampled two windows and two output rows for the Jacobian penalty on the raw inputs. We divided the sum of absolute derivatives by the product of the sampled window count, output count, source dimension d and nominal lag K. The denominator stayed fixed as the attribution horizon increased. The penalty weight was lambda_J=0.01.

CP-depthwise used a causal kernel of width 3 for each variable, initialized at zero. The residual gain was 0.1 and the weight on deviation from the identity was 0.05. For FixedEMA, alpha=0.9 and z_0=x_0. We computed exact graph scores over all common windows, accumulating in float64.

## Pre-specified decision criteria

We calculated paired differences as CP-depthwise minus the comparator. Against baseline JRNGC, at least two conditions had to qualify, including one nonstationary condition. Each had to satisfy all four requirements:

- Mean Delta AUROC >= 0.03.
- Positive Delta AUROC in at least two of three data seeds.
- Mean Delta AUPRC >= -0.02.
- Mean Delta MCC >= -0.05.

In at least one of those conditions, CP-depthwise also had to meet all four requirements against FixedFIR3:

- Mean Delta AUROC >= 0.02.
- Positive Delta AUROC in at least two of three data seeds.
- Mean Delta AUPRC >= -0.02.
- Mean Delta MCC >= -0.05.

For the EMA stopping rule, we subtracted CP-depthwise from FixedEMA. We used the reference score over 64 lags for FixedEMA. Mean Delta AUROC had to be >= 0 in all four conditions and >= 0.02 in at least two. In every condition, mean Delta AUPRC had to be >= -0.02 and mean Delta MCC >= -0.05. All these requirements had to hold together.

## Results

All checks on score interpretation passed. CP-depthwise met neither the performance criterion against baseline nor the criterion against FixedFIR3. The EMA stopping rule was not triggered. FixedFIR3 achieved a higher mean AUROC than CP-depthwise in each of the four conditions, though not for every data seed (Table C.1).

The checks on variable identity and temporal support address a different question from performance. The small AUROC differences in the stationary systems did not establish an advantage for the learned filter.
