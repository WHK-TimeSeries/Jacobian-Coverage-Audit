<h1 align="center">Jacobian Coverage Audits<br><sup>for Reliable Neural Granger&nbsp;Causality in&nbsp;Multivariate&nbsp;Time&nbsp;Series</sup></h1>

<p align="center">
  <a href="#the-audit"><strong>Audit</strong></a> &nbsp;·&nbsp;
  <a href="#key-findings"><strong>Results</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start"><strong>Quick&nbsp;start</strong></a> &nbsp;·&nbsp;
  <a href="#figures-and-source-data"><strong>Figures</strong></a> &nbsp;·&nbsp;
  <a href="source_data/"><strong>Data</strong></a>
</p>

**How can one predictor yield two different Granger graphs?** A model can use the same history twice: directly and through a learned feature. Holding that feature fixed when scoring edges can hide the second route.

[![Figure 1. Raw history reaches a shared predictor directly and through an auxiliary transformation. The partial and total Jacobians give different graphs.](manuscript_figures/fig1_route_coverage_framework/fig1_route_coverage_framework.png)](manuscript_figures/fig1_route_coverage_framework/fig1_route_coverage_framework.pdf)

**Figure 1.** For edge **2 → 1**, the direct (+1) and auxiliary (−1) contributions cancel. Including the auxiliary route removes this edge and adds **3 → 2**, without changing a single prediction.

<details>
<summary><strong>Abstract</strong></summary>

Directed graphs recovered by neural Granger-causality models are used to interpret relationships among time-series variables. Yet a graph score may overlook predictive information carried by auxiliary inputs or transformed histories, even when the model fits the data well. We investigate this prediction–knowledge decoupling through a Jacobian coverage audit, which checks whether the derivatives used for graph scoring and regularization represent the relevant predictive routes, source variables, and lags. The audit combines chain-rule comparisons with fixed-target interventions. In controlled concat studies, increasing auxiliary capacity improved predictive fit while weakening graph and coefficient recovery; expanding auxiliary-coordinate regularization recovered much of the lost graph signal. Tests across two preprocessors and two data domains identified omitted predictive routes and differences between graph scores. In Lorenz-96, partial and total nominal-lag scores differed even when the baseline recovered the dynamical coupling graph well. Full-prefix raw-chain regularization improved graph recovery at increasing prediction cost. The audit helps researchers assess how model architecture affects the interpretation of a neural Granger graph. Code and source data are available at <https://github.com/WHK-TimeSeries/Jacobian-Coverage-Audit>.

</details>

## The audit

The **Jacobian coverage audit** checks the graph score and the training penalty separately. In the example below, both differentiate with respect to the same variables at the same lags, yet both overlook the auxiliary route.

[![Figure 2. A worked audit traces the direct and auxiliary inputs, checks the score and penalty, and compares predictions at a fixed target.](manuscript_figures/fig2_coverage_audit_framework/fig2_coverage_audit_framework.png)](manuscript_figures/fig2_coverage_audit_framework/fig2_coverage_audit_framework.pdf)

**Figure 2.** [Masking the auxiliary input](code/src/phase8_coverage.py#L1066) while holding the raw history and target fixed tests whether the predictor uses that input. The [chain rule](code/src/phase9_audit_generalization.py#L231) reveals what the partial derivative omits. The audit also checks which original variables and lags the score represents.

[Report implementation](code/src/jacobian_coverage_audit.py) · [Illustrative report](code/paper-data/docs/phase9_stageb_manuscript/example_audit/concat_x_only_audit.json) · [Five-part profile](code/paper-data/docs/phase9_stageb_manuscript/example_audit/concat_x_only_profile.csv) · [Scoring protocol](SCORING_PROTOCOL.md)

## Key findings

**Better predictions can come with a less faithful graph.** In the [VAR(1) capacity study](manuscript_figures/fig2_controlled_decoupling/data/capacity_replication.csv), increasing the auxiliary dimension from 0 to 16 reduced mean one-step prediction MSE by **74.5%**, while edge AUROC under partial scoring fell from **0.877 to 0.460**.

[![Figure 3. The capacity sweep, coefficient recovery study, and fixed-target interventions show how predictive fit and graph fidelity can diverge.](manuscript_figures/fig2_controlled_decoupling/fig2_controlled_decoupling.png)](manuscript_figures/fig2_controlled_decoupling/fig2_controlled_decoupling.pdf)

**Figure 3.** Three studies with five paired runs each: (a) auxiliary capacity, (b) edge and coefficient recovery, and (c) masking and shuffling. Prediction error is measured on the fitted series with the target fixed and the training penalty excluded.

| Study | What the audit revealed |
| :--- | :--- |
| [NetSim and motion capture](manuscript_figures/fig3_heldout_audit_generality/data/stageb_architecture_summary.csv) | Masking the auxiliary route increased prediction error for both Mamba and the causal TCN on all four NetSim subjects and both motion segments. |
| [Lorenz-96](source_data/phase9_lorenz_formal_confirmation/table_summary.csv) | Including the auxiliary route at lag one raised mean coupling-graph AUROC from **0.803** to **0.859** without retraining. The increase held across all five data seeds. |
| [Full-prefix regularization](manuscript_figures/fig4_graph_prediction_frontier/data/repair_tradeoff.csv) | At the strongest setting, mean AUROC increased by **0.190** and prediction MSE by **105.4%** relative to the x-only penalty. No tested strength met the [joint criteria](source_data/phase9_repair_gate_table/gate_matrix.csv). |

## Quick start

From the repository root, use **Python 3.10** to verify the files and collect the published CSV tables. These two commands use the standard library and require no training, GPU, or external datasets.

```bash
python reproduce.py verify --output ../run
python reproduce.py tables --output ../csv
```

Use new output directories outside the repository on each run. Open `../csv/frozen_table_inputs.json` for the source tables, or browse the [Lorenz-96 results by seed](source_data/phase9_lorenz_formal_confirmation/data_seed_level_metrics.csv) directly.

- **Run the CPU example or tests:** follow the [reproduction guide](REPRODUCE.md). Run the full test suite from an extracted [repository ZIP](https://github.com/WHK-TimeSeries/Jacobian-Coverage-Audit/archive/refs/heads/main.zip) without a `.git` directory.
- **Recreate the plots:** use the [figure environment](environment/requirements-figures.lock) and [regeneration instructions](REPRODUCE.md#3-numerical-figures).
- **Rerun the studies:** the [experiment guide](REPRODUCE.md#4-optional-expensive-independent-training) covers Lorenz-96 and the cross-domain audit. Lorenz-96 is generated locally. Obtain [NetSim and CMU Motion Capture](THIRD_PARTY_DATA.md) separately.

## Figures and source data

| PDF | Subject | Source | Data |
| :--- | :--- | :--- | :--- |
| [1](manuscript_figures/fig1_route_coverage_framework/fig1_route_coverage_framework.pdf) | Partial and total scores | [draw.io](manuscript_figures/fig1_route_coverage_framework/fig1_route_coverage_framework.drawio) | [Matrices](manuscript_figures/fig1_route_coverage_framework/data/schematic_jacobians.json) |
| [2](manuscript_figures/fig2_coverage_audit_framework/fig2_coverage_audit_framework.pdf) | Coverage audit | [draw.io](manuscript_figures/fig2_coverage_audit_framework/fig2_coverage_audit_framework.drawio) | [Illustration](manuscript_figures/fig2_coverage_audit_framework/data/illustrative_matrices.json) |
| [3](manuscript_figures/fig2_controlled_decoupling/fig2_controlled_decoupling.pdf) | Controlled studies | [Python](manuscript_figures/fig2_controlled_decoupling/scripts/plot_figure.py) | [CSV](manuscript_figures/fig2_controlled_decoupling/data/) |
| [4](manuscript_figures/fig3_heldout_audit_generality/fig3_heldout_audit_generality.pdf) | Cross-domain audit | [Python](manuscript_figures/fig3_heldout_audit_generality/scripts/plot_figure.py) | [CSV & JSON](manuscript_figures/fig3_heldout_audit_generality/data/) |
| [5](manuscript_figures/fig4_graph_prediction_frontier/fig4_graph_prediction_frontier.pdf) | Prediction cost | [Python](manuscript_figures/fig4_graph_prediction_frontier/scripts/plot_figure.py) | [CSV](manuscript_figures/fig4_graph_prediction_frontier/data/repair_tradeoff.csv) |
| [D.1](manuscript_figures/figE1_score_semantics/figE1_score_semantics.pdf) | Score definitions | [Python](manuscript_figures/figE1_score_semantics/scripts/plot_figure.py) | [CSV](manuscript_figures/figE1_score_semantics/data/semantic_audit.csv) |

The links follow the paper's figure numbers. Figures 1 and 2 are schematic. The [table sources](source_data/) include aggregate results, not training checkpoints or complete run directories.

<details>
<summary><strong>Supplementary materials and provenance</strong></summary>

- [Supplementary Protocol S1](protocols/Supplementary_Protocol_S1.pdf) describes the independent filter comparison in Appendix C.
- [Model and audit code](code/src/) · [Study scripts](code/experiments/) · [Configurations](code/configs/) · [Environments](environment/)
- [Research snapshots](PROVENANCE_COMMITS.txt) · [Source mapping](PUBLICATION_SOURCE_MAP.json) · [File inventory](CHECKSUMS.txt)

</details>

## Attribution

The bundled [JRNGC metrics](third_party/JRNGC/PROVENANCE.md) retain their [MIT license](third_party/JRNGC/LICENSE). See the [authors' notice](REVIEW_USE_NOTICE.txt) for the remaining code.
