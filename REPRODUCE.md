# Reproduction Guide

## 1. CPU installation

Use 64-bit Python 3.10. The clean Windows validation used Python 3.10.19;
the archived Linux GPU runs used 3.10.20. Internet access is needed for the
initial PyPI/PyTorch installation, not for the quick checks below. Do not
install into another project's environment. No Git executable, checkout,
release token, adjacent JRNGC folder, or host PYTHONPATH is required.

Open a terminal in the extracted `KBS_Supplementary_Code` directory. Create
the environments and all outputs OUTSIDE it. In PowerShell:

```powershell
python -m venv ../kbs-cpu
../kbs-cpu/Scripts/python.exe -m pip install pip==25.2
../kbs-cpu/Scripts/python.exe -m pip install -r environment/requirements-cpu.lock
../kbs-cpu/Scripts/python.exe -m pip check
```

On Linux/macOS, the corresponding interpreter path is `../kbs-cpu/bin/python`.
The CPU lock is validated on Windows x86-64 only; availability on other
platforms is not a tested claim. It explicitly installs `torch==2.11.0+cpu`,
not the original CUDA wheel. The complete captured formal environments remain
in `environment/phase9_*`; CPU validation does not promise bitwise equality
with a CUDA training run.

## 2. Documented quick checks

Run these commands with the CPU interpreter. Each output must be a NEW
directory. Commands locate their inputs relative to `reproduce.py`, so they
also work when invoked by absolute path from an unrelated working directory.

```powershell
../kbs-cpu/Scripts/python.exe -B reproduce.py verify --output ../kbs-out-verify
../kbs-cpu/Scripts/python.exe -B reproduce.py results --output ../kbs-out-results
../kbs-cpu/Scripts/python.exe -B reproduce.py tests --output ../kbs-out-tests
../kbs-cpu/Scripts/python.exe -B reproduce.py example --output ../kbs-out-example
../kbs-cpu/Scripts/python.exe -B reproduce.py tables --output ../kbs-out-tables
../kbs-cpu/Scripts/python.exe -B reproduce.py experiment --protocol lorenz --output ../kbs-plan-lorenz
../kbs-cpu/Scripts/python.exe -B reproduce.py experiment --protocol stageb --output ../kbs-plan-stageb
```

- `verify`: checks the distributed files, required dependencies, and unexpected
  Python modules. A changed/missing source file is a hard failure.
- `results`: regenerates the VAR histories with the recorded coefficients and
  random innovations. It checks the training and test targets, recomputes the
  run metrics, then averages fits within each system before taking paired
  differences. It also checks the inputs to Figures 3 and 5, recalculates the
  Lorenz contrasts from trajectory summaries and ranks all 1,122 off-diagonal
  MoCap pairs. It verifies the selected direction and both scores for each fit
  against the published example, checks alignment and summarizes the derivative and
  parameter checks. It does not retrain or derive new Jacobians
  from the archived networks.
- `tests`: exercises the audit, model implementations and portable entry, including
  native comparator parity, chain decomposition, finite differences, frozen
  matrix validation, and checkpoint-selection parity. JUnit XML is saved.
- `example`: trains baseline, Mamba-concat, and TCN-concat on a small synthetic
  Lorenz fixture for 20 iterations, twice each. Checks CPU determinism and
  baseline partial/total agreement. These six toy runs are not paper evidence.
- `tables`: parses and exports the distributed CSV inputs to one JSON index.
  This is source-table reconstruction, not independent reaggregation from
  unbundled original checkpoints.
- `experiment` without `--execute`: validates and lists the frozen 20-row
  Lorenz or 36-row Stage B matrix. It does not train or load external arrays.

Every command writes `validation.json` and `command.log`, exits nonzero on
failure, and verifies the archive again after successful execution. The
archive is never used as an output/cache directory.

## 3. Numerical figures

Use a separate environment to retain the accepted plotting versions:

```powershell
python -m venv ../kbs-figures
../kbs-figures/Scripts/python.exe -m pip install pip==25.2
../kbs-figures/Scripts/python.exe -m pip install -r environment/requirements-figures.lock
../kbs-figures/Scripts/python.exe -m pip check
../kbs-figures/Scripts/python.exe -B reproduce.py figures --output ../kbs-out-figures
```

The command copies Figure 3, Figure 4, Figure 5, and Figure D.1 directories
to the output, removes only the copied exports, and runs the plotting scripts.
It checks new PDF/PNG/SVG outputs, nonblank pixels,
and unchanged input CSVs. Figures 1 and 2 are conceptual; their editable sources
are included but are not numerical regeneration targets. The README figure map
relates the stable source-directory names to current manuscript numbers.

The six PNGs are supplied at 1200 dpi. Figures 1 and 2 were exported from
draw.io. The other four PNGs were rendered from the corresponding vector PDFs
with `pdftocairo -png -singlefile -r 1200 input.pdf output`. The plotting
scripts also write 1200 dpi PNGs directly. Fonts, antialiasing and pixel
dimensions can differ slightly between renderers even with identical data.

## 4. Optional, expensive independent training

The Lorenz and NetSim/MoCap workflows use the model, data loader, training and checkpoint-selection rules in the supplied code. New outputs are independent runs.

After inspecting a saved plan, execute one selected, 1-based matrix row:

```powershell
../kbs-cpu/Scripts/python.exe -B reproduce.py experiment --protocol lorenz --execute --row 1 --output ../kbs-lorenz-row1
../kbs-cpu/Scripts/python.exe -B reproduce.py experiment --protocol stageb --execute --row 1 --data-root ../external-data --output ../kbs-stageb-row1
```

These commands have NO reduced-budget default: they use the frozen row's
training budget and checkpoint policy, and can be slow on CPU. Use the plan to check data and computing requirements first.
Repeat with new output directories for the other matrix rows as needed.
Stage B requires the exact external NPZ files described in
`THIRD_PARTY_DATA.md`; hashes are checked before loading arrays. A CUDA rerun
requires a separately prepared environment consistent with the captured
formal stack and explicit `--device cuda`; no silent CPU/GPU fallback exists.
The CPU lock must not be used as a CUDA environment.

## 5. VAR continuations and individual fits

Run `results` for the published measurements. The output contains a table of
run metrics, one row per paired system and metric, a summary table, and the
Lorenz contrasts. The first row of `MoCap_salsa_ranking.csv` gives the selected
direction in Section 6.1. The packaged VAR coefficients are used for reconstruction:
single-precision eigenvalue calculations for the VAR(1) generator can differ
between numerical libraries. The program reports the native coefficient
difference separately, requires identical edge support, and checks that the
reconstructed targets equal the stored float32 targets. Recalculated scalar
metrics are compared with an absolute tolerance of 1e-12. See the
[data dictionary](source_data/continuations/README.md) for direction counts.

For **new training**, use a CUDA-enabled environment with the recorded
dependencies, including PyTorch and tqdm. Do not install the CPU wheel into
that environment. Select one task from `source_data/continuations/design.csv`,
for example:

```powershell
python -B reproduce.py refit --task G1-matched-1 --output ../new-matched-fit
```

The command fits the selected method on its prefix, then evaluates the
training and continuation time points. It writes a new `observations.npz` and
reports metrics in `validation.json`. A row marked `reuse` indicates how
the published analysis used a previously fitted predictor; `refit` instead
trains that model from its design. The supplied arrays, not a new fit, are
the reference for the published scores. CUDA training is separate from the
CPU checks and can be costly.

The [JRNGC dependency](third_party/JRNGC/PROVENANCE.md) is included. External
recordings and original model weights are not distributed. For tables based
on previously aggregated studies, the supplied reconstruction starts at the
recorded level of aggregation. See [scoring conventions](SCORING_PROTOCOL.md)
and [external data](THIRD_PARTY_DATA.md).
