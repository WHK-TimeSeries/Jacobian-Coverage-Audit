<h1 align="center">Jacobian Coverage Audits<br><sup>for Reliable Neural Granger&nbsp;Causality in&nbsp;Multivariate&nbsp;Time&nbsp;Series</sup></h1>

<p align="center">
  <a href="#the-audit"><strong>Audit</strong></a> &nbsp;·&nbsp;
  <a href="#key-findings"><strong>Results</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start"><strong>Quick start</strong></a> &nbsp;·&nbsp;
  <a href="#figures-and-source-data"><strong>Figures and data</strong></a> &nbsp;·&nbsp;
  <a href="REPRODUCE.md"><strong>Reproduction guide</strong></a>
</p>

**Can two graphs disagree even when the forecasts are identical?** A predictor may use a variable twice: directly and through a feature constructed from its history. Differentiating with the feature held fixed measures just the first contribution. This repository provides the audit, experiments and numerical source data for the paper.

<p align="center">
  <img src="manuscript_figures/Figure_1/Figure_1.png" width="930" alt="Direct and auxiliary paths from time series to predictions, with partial and total derivatives">
</p>

<details>
<summary><strong>Abstract</strong></summary>

In Jacobian-based neural Granger causality, the derivatives of a predictor determine the edges of a directed graph. If a variable also enters the predictor through a transformed history, the reported derivative can miss part of its influence. We introduce a Jacobian coverage audit to trace the paths from each source to each prediction and compare them with those used for graph scoring and regularization. The audit combines the chain rule with interventions that remove one input route at a time while keeping the prediction target fixed. In Lorenz-96, accounting for the auxiliary route improved the ranking of known couplings in all five trajectories without changing the forecasts. In three-lag autoregressive systems, the same change reduced agreement with the generating graph. These contrasting results distinguish the dependencies a predictor learns from the direct links that generated the data. We also used the audit to guide training. At the strongest penalty tested, regularizing both paths over the full history improved the area under the precision–recall curve and lowered one-step prediction error relative to a raw-input baseline. Both gains held on unseen continuations of all three first-order autoregressive systems.

</details>

## The audit

For a fixed predictor, compare the partial derivative with the total derivative through the auxiliary feature. Then remove one input route at a time, keeping the target unchanged. The first comparison asks which dependencies the score represents; the second asks how the predictor uses each route.

<p align="center">
  <img src="manuscript_figures/Figure_2/Figure_2.png" width="890" alt="Jacobian coverage audit for predictive paths, original variables and lag support">
</p>

[Audit implementation](code/src/jacobian_coverage_audit.py) · [Numerical checks](code/tests/test_continuations.py) · [Scoring conventions](SCORING_PROTOCOL.md)

## Key findings

| Question | Evidence | What changed? |
| --- | --- | --- |
| What does the readout miss? | [Lorenz-96, five trajectories](source_data/continuations/Lorenz_paired_effects.csv) | Including the auxiliary path raised mean AUROC by 0.0557 and AUPRC by 0.0761 without changing predictions. |
| Does the total derivative always recover direct links better? | [VAR(3), five systems](source_data/continuations/runs.csv) | At fixed predictions, mean held-out AUROC for the union of direct links fell from 0.872 to 0.517. |
| How does training change the result? | [VAR(1), three systems](source_data/continuations/paired_effects.csv) | At λ = 0.01, full-prefix regularization raised held-out AUPRC by 0.0224 and lowered one-step MSE by 7.18% on average versus the study baseline. |

The last comparison uses unseen continuations. The [original training-series criteria](source_data/phase9_repair_gate_table/gate_matrix.csv) are reported separately: no tested strength met every criterion.

<p align="center">
  <img src="manuscript_figures/Figure_5/Figure_5.png" width="860" alt="Graph recovery and prediction error across regularization strengths, on training and held-out observations">
</p>

## Quick start

Use Python 3.10 in a clean environment. From the repository root on Windows:

```powershell
python -m venv ../kbs-cpu
../kbs-cpu/Scripts/python.exe -m pip install pip==25.2
../kbs-cpu/Scripts/python.exe -m pip install -r environment/requirements-cpu.lock
../kbs-cpu/Scripts/python.exe -B reproduce.py results --output ../kbs-out-results
```

This reconstructs the **138 model evaluations** on **18 VAR systems** and **39 paired comparisons** from the supplied predictions, targets and derivative scores. It needs neither a GPU nor a Git checkout. Look in the new output directory for the CSV tables and `validation.json`. Use a fresh output name on each invocation.

[All commands and dependencies](REPRODUCE.md) · [Experiment design](source_data/continuations/design.csv) · [Data dictionary](source_data/continuations/README.md) · [Optional training](code/experiments/continuations/)

## Figures and source data

| Paper | Source | Contents |
| --- | --- | --- |
| Figs. 1 and 2 | [Graph readouts](manuscript_figures/Figure_1/) · [Audit](manuscript_figures/Figure_2/) | Editable diagrams and illustrative matrices |
| Fig. 3 | [Controlled systems](manuscript_figures/Figure_3/) | Matched capacity, fixed-target interventions and coefficients |
| Fig. 4 | [NetSim and MoCap](manuscript_figures/Figure_4/) | Route use by series and architecture |
| Fig. 5 | [Regularization](manuscript_figures/Figure_5/) | Training and continuation results, including JRNGC-JF and JRNGC-JL1 |
| Fig. D.1 | [Score diagnostics](manuscript_figures/Supplementary_Figure_E1/) | Transformed versus original input coordinates |
| Tables 3–5 and Appendix E | [Numerical records](source_data/continuations/) · [Criteria](source_data/phase9_repair_gate_table/) | Paired effects, scale sensitivity, lag recovery and alignment checks |

The [external data guide](THIRD_PARTY_DATA.md) explains how to obtain NetSim and MoCap. Their raw recordings are not distributed here. [Supplementary Protocol S1](protocols/Supplementary_Protocol_S1.pdf) describes the separate filter comparison in Appendix C.

## Attribution

The included [JRNGC modules](third_party/JRNGC/PROVENANCE.md) retain their [MIT license](third_party/JRNGC/LICENSE). See the [authors' notice](NOTICE.txt) for the remaining code.
