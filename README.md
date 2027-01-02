<h1 align="center">Jacobian Coverage Audits<br><sup>for Reliable Neural Granger&nbsp;Causality in&nbsp;Multivariate&nbsp;Time&nbsp;Series</sup></h1>

<p align="center">
  <a href="https://github.com/WHK-TimeSeries/Jacobian-Coverage-Audit/releases/download/v1.0.0/Code_and_Source_Data.zip"><strong>Download v1.0.0</strong></a> &nbsp;·&nbsp; Code and source data (ZIP, 13 MB)
</p>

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

Directed graphs inferred by neural Granger causality models are used to interpret dependencies in multivariate time series. However, the derivatives used to score graph edges may overlook predictive paths through auxiliary inputs or transformed histories. As a result, the inferred graph may misrepresent the dependencies a model relies on, even when its forecasts are accurate. We introduce a Jacobian coverage audit to investigate this prediction–knowledge decoupling. The audit examines whether the derivatives used for graph scoring and regularization capture the relevant predictive paths, source variables, and lags. It combines chain-rule analysis with fixed-target interventions to assess how individual paths contribute to prediction and graph inference. Across architectures and data domains, we found that accounting for omitted paths in the graph score could substantially alter edge rankings without changing the model’s predictions. The effect on graph recovery varied across systems. In controlled first-order autoregressive systems, extending the training penalty to the auxiliary path improved both graph recovery and forecast accuracy on held-out data. The Jacobian coverage audit provides a systematic basis for assessing how model architecture affects the reliability and interpretation of neural Granger graphs. Code and source data are available at <https://github.com/WHK-TimeSeries/Jacobian-Coverage-Audit>.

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
| What does the partial derivative miss? | [Lorenz-96, five trajectories](source_data/continuations/Lorenz_paired_effects.csv) | Including the auxiliary path raised mean AUROC by 0.0557 and AUPRC by 0.0761 without changing predictions. |
| Does the total derivative always recover direct links better? | [VAR(3), five systems](source_data/continuations/runs.csv) | For the same forecasts, adding the indirect derivative lowered mean held-out AUROC for the union of direct links from 0.872 to 0.517. |
| How does training change the result? | [VAR(1), three systems](source_data/continuations/paired_effects.csv) | At λ = 0.01, full-prefix regularization raised held-out AUPRC by 0.0224 and lowered one-step MSE by 7.18% on average versus the study baseline. |

The last comparison concerns forecasts on unseen observations. On the training series, none of the four penalty strengths met all the [original criteria](source_data/phase9_repair_gate_table/gate_matrix.csv).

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

The same command ranks [all 1,122 directed pairs in the salsa recording](source_data/continuations/MoCap_salsa_scores.csv) by the mean change from partial to total score across two TCN fits. The largest increase is for right-to-left tibial rotation. See `MoCap_salsa_ranking.csv` in the output directory for the full ranking.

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
