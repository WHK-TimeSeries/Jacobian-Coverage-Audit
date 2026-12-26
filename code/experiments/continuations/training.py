"""Original training entry points, without any access to future observations."""

import time
from types import SimpleNamespace
import numpy as np
import torch
from .design import check
from .readout import Reference
from .design import MATCH, BASE, CONCAT, REPAIR, SCHEDULE_HASH


def make_handle(ctx, row, device):
    cfg = ctx.coverage.Phase8ModelConfig(
        d=8,
        lag=row["K"],
        hidden=row["hidden"],
        layers=3,
        d_cond=row["d_cond"],
        d_state=4,
        d_conv=4,
        expand=2,
        jacobian_lam=row["reg"],
        dropout=0.0,
    )
    factories = {
        BASE: ctx.coverage.make_legacy_baseline,
        MATCH: ctx.coverage.make_legacy_baseline,
        CONCAT: ctx.coverage.make_legacy_concat,
        REPAIR: ctx.coverage.CoverageAlignedRawChainJRNGC,
    }
    method = row["method"]
    if method in ("full_aux_equal_lambda", "full_aux_lc10"):
        h = ctx.coverage.make_legacy_full_aux(cfg, "lc10" if method.endswith("10") else "equal")
    else:
        h = factories[CONCAT if method.startswith("concat_dcond_") else method](cfg)
    return ctx.runner.move_handle(h, device)


def verify_parameters(h, row):
    net = getattr(h, "model", h)
    count = sum(p.numel() for name, p in net.named_parameters() if "weight_head" not in name)
    check(count == row["prediction_params"], f"parameters {count} vs {row['prediction_params']}")
    check(all(torch.isfinite(p).all() for p in net.parameters()), "nonfinite weights")


def train_reference(row, x, device, steps):
    from tgc.model.jrngc import JRNGC

    # Upstream logs divide MSE by d. Recompute prediction errors externally.
    result = JRNGC.from_train(
        d=8,
        lag=1,
        layers=3,
        hidden=32,
        dropout=0.0,
        jacobian_lam=0.01,
        struct_loss_choice=row["method"],
        JFn=1,
        x=x,
        x_eval=x,
        lr=0.001,
        seed=row["model_seed"],
        device=device,
        min_iter=max(2000, steps),
        max_iter=steps,
        check_first=min(50, steps),
        check_every=100,
        lookback=10,
        verbose=False,
        relu=False,
    )
    model, it, total, fit, monitor, *_ = result
    check(
        it[-1] + 1 == steps and np.isfinite([total, fit, monitor]).all(), "upstream training trace"
    )
    return Reference(model), dict(
        steps=steps,
        selected_iteration=it[-1],
        gating_checkpoint="final",
        amp=True,
        monitor="training_prefix",
        jacobian_input="unfolded_pairs_both_states",
        trace_indices=it,
        upstream_total_div_d=total,
        upstream_fit_div_d=fit,
    )


def train(ctx, row, x, device):
    check(device.type == "cuda", "CPU training disabled")
    steps = row["steps"]
    check(x.shape == (8, row["T"]), "prefix-only training")
    ctx.runner.configure_determinism(row["model_seed"], device)
    torch.cuda.synchronize()
    start = time.monotonic()
    if row["group"] == "G2":
        h, meta = train_reference(row, x, device, steps)
    else:
        h = make_handle(ctx, row, device)
        verify_parameters(h, row)
        schedule = None
        if row["method"] == REPAIR:
            schedule = ctx.coverage.build_stratified_lag_schedule(
                T=row["T"], lag=1, d_out=8, max_iter=2000, seed=32001
            )
            check(ctx.coverage.schedule_sha256(schedule) == SCHEDULE_HASH, "repair schedule parity")
            schedule = schedule[:steps]
        trace = []
        md = ctx.runner.train_with_frozen_checkpoint_policy(
            h,
            x,
            max_iter=steps,
            checkpoint_policy=row["policy"],
            schedule=schedule,
            learning_rate=0.001,
            weight_decay=0.0,
            gradient_clip_norm=1.0,
            check_every=50,
            lookback=10,
            objective_trace=trace,
        )
        meta = md.as_dict()
        meta.update(
            objective_trace=trace,
            schedule_hash=SCHEDULE_HASH if schedule else None,
        )
        check(len(trace) == md.iterations_completed and np.isfinite(trace).all(), "training trace")
        if md.gating_checkpoint == "final":
            check(
                md.iterations_completed == steps and md.selected_iteration == steps - 1,
                "final checkpoint",
            )
    net = getattr(h, "model", h)
    net.eval()
    verify_parameters(h, row)
    torch.cuda.synchronize()
    meta["training_seconds"] = time.monotonic() - start
    return h, meta


def fit_one(data, output, task):
    """Independent fit of the selected design, including originally reused conditions."""
    import phase8_coverage
    import phase8_gpu_runner
    from .design import records, SCALES
    from .series import from_coefficients, continuation
    from .readout import measure

    row = next((r for r in records(data) if r["task"] == task), None)
    check(row is not None, "Select a task identifier from design.csv")
    device = torch.device("cuda")
    check(torch.cuda.is_available(), "An independent fit requires a CUDA build of PyTorch")
    ctx = SimpleNamespace(coverage=phase8_coverage, runner=phase8_gpu_runner)
    with np.load(data / "arrays" / (task + ".npz"), allow_pickle=False) as ref:
        system = from_coefficients(row, ref["coefficients"])
    scale = SCALES if row["group"] == "G4" else (1.0,) * 8
    x = system.prefix if row["group"] != "G4" else np.asarray(scale)[:, None] * system.prefix
    h, meta = train(ctx, row, x, device)
    arrays = dict(truth=system.truth, coefficients=system.coefficients)
    for split in ("train", "test"):
        series = system.prefix if split == "train" else continuation(
            system, row["future_seed"], row["test_n"])
        idx = np.arange(row["K"] if split == "train" else row["T"], series.shape[1])
        arrays[split + "_targets_u"] = idx
        values = measure(h, series, idx, scale, device)
        arrays.update({split + "_" + k: v for k, v in values.items()})
    np.savez_compressed(output / "observations.npz", **arrays)
    from .analysis import evaluate
    metrics = {}
    for split in ("train", "test"):
        metrics.update(evaluate(arrays, split, arrays["truth"], arrays["coefficients"]))
    return {"passed": True, "task": task, "training": meta, "metrics": metrics}
