# JRNGC reference implementation

The files in `tgc/model`, `tgc/metrics`, `tgc/runcase` and `model_params.py` supply the original JRNGC-JF and JRNGC-JL1 estimators and their dependencies. They were copied from the same source snapshot used for the reference fits. The [file inventory](../../CHECKSUMS.txt) records the distributed bytes. The source also supplies the evaluation metrics used in the earlier comparisons.

Original work: Wanqi Zhou et al., *Jacobian Regularizer-based Neural Granger
Causality*, ICML 2024, https://proceedings.mlr.press/v235/zhou24a.html.
Copyright (c) 2024 Wanqi_Zhou. See the unmodified MIT `LICENSE` alongside
this notice. The metric implementation is not replaced by a similarly named
PyPI package or by a different AUROC/AUPRC routine.
