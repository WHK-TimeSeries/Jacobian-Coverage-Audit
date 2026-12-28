"""Numerical checks of route coverage, penalty gradients and lag orientation."""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import phase8_coverage as coverage
import phase8_gpu_runner as runner
from experiments.continuations.analysis import rows, salsa_example, salsa_ranking
from experiments.continuations.design import check, records, REPAIR, SCALES, SCHEDULE_HASH
from experiments.continuations.training import make_handle, verify_parameters
from experiments.continuations.readout import measure, Reference, lag_jacobians
from experiments.continuations.series import original, continuation

DATA = Path(__file__).resolve().parents[2] / "source_data/continuations"
DESIGN = records(DATA)
CTX = SimpleNamespace(coverage=coverage, runner=runner)


def test_salsa_direction_and_mean_change():
    scores = rows(DATA / "MoCap_salsa_scores.csv")
    example = rows(DATA / "MoCap_salsa_example.csv")
    ranked = salsa_example(scores[::-1], example, [])
    assert len(ranked) == 1122
    top = ranked[0]
    assert (top["source"], top["target"]) == ("rtibia_rx", "ltibia_rx")
    assert top["mean_increase"] == pytest.approx(0.2869008436327931, abs=1e-12)
    assert top["mean_increase"] > ranked[1]["mean_increase"]
    # A large decrease must not win. A larger increase must change the selection.
    scores[0].update(partial_fit1="2", total_fit1="0")
    assert salsa_ranking(scores)[0] == top
    scores[0].update(partial_fit1="0", total_fit1="2")
    with pytest.raises(ValueError, match="Salsa selection"):
        salsa_example(scores, example, [])


def test_salsa_requires_complete_directed_pairs():
    scores = rows(DATA / "MoCap_salsa_scores.csv")
    with pytest.raises(ValueError, match="Incomplete salsa"):
        salsa_ranking(scores[:-1])
    with pytest.raises(ValueError, match="Duplicate salsa"):
        salsa_ranking(scores[:-1] + [scores[0]])
    scores[0]["partial_fit2"] = "nan"
    with pytest.raises(ValueError, match="Invalid salsa score"):
        salsa_ranking(scores)


def compare(report, key, a, b, atol, rtol):
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol, err_msg=key)
    report[key] = float(np.abs(a - b).max())


def array(t):
    return t.detach().cpu().numpy()


def jac_rows(y, x, graph=False):
    # For window-local predictor rows, different batch entries are independent.
    return torch.stack(
        [
            torch.autograd.grad(y[:, j].sum(), x, retain_graph=True, create_graph=graph)[0]
            for j in range(y.shape[1])
        ],
        1,
    )


def parameter_gradients(value, model):
    names, params = zip(*model.named_parameters())
    grads = torch.autograd.grad(value, params, allow_unused=True, retain_graph=True)
    return {n: v for n, v in zip(names, grads) if v is not None}


def group_norm(grads, prefix):
    return float(
        sum(
            (v.double().square().sum() for k, v in grads.items() if k.startswith(prefix)),
            torch.zeros((), dtype=torch.float64),
        ).sqrt()
    )


def coordinate_penalty(h, model, x, raw, r):
    # Compare *the optimization entry point* against an independent complete
    # [X,C] Jacobian. X-only must match a projection of it, not its full norm.
    k, d = h.lag, h.d
    aux = hasattr(h, "condition_sequence")
    n = raw.size(-1) - k
    z = torch.cat([raw, h.condition_sequence(raw).transpose(1, 2)], 1) if aux else raw
    values = z[0, :, :-1].unfold(1, k, 1).transpose(0, 1).contiguous()
    inputs = values[:100].detach().requires_grad_()
    pred = model(inputs.flatten(1) if aux else inputs)
    jac = jac_rows(pred, inputs, True)
    raw_mean = jac[:, :, :d].abs().mean()
    cond_mean = jac[:, :, d:].abs().mean() if aux else raw_mean.new_zeros(())
    lam_x = 0.01
    lam_c = {"full_aux_equal_lambda": 0.01, "full_aux_lc10": 0.1}.get(r["method"], 0)
    reference = lam_x * raw_mean + lam_c * cond_mean
    direct = model.compute_loss(x)
    fit = (model(values.flatten(1) if aux else values) - raw[0, :, k:].T).square().mean()
    compare(r, "objective_error", array(direct), array(fit + reference), 1e-7, 1e-6)
    if aux:
        actual = model.compute_jacobian_loss(z[0].unfold(1, k + 1, 1).transpose(0, 1)[:100])
        compare(r, "penalty_error", array(actual), array(reference), 1e-7, 1e-6)
        check(float(cond_mean.detach()) > 0, "missing auxiliary response")
        check(
            float(abs((actual - (lam_x * raw_mean + (0 if lam_c else lam_x) * cond_mean)).detach()))
            > 1e-8,
            "wrong block mask cannot be detected",
        )
        check(
            all(not name.startswith("preprocessor") for name in parameter_gradients(actual, model)),
            "detached coordinate regularizer passed into condition encoder",
        )
        r["auxiliary_prediction_gradient_norm"] = group_norm(
            parameter_gradients(fit, model), "preprocessor."
        )
        check(r["auxiliary_prediction_gradient_norm"] > 0, "no auxiliary predictive gradient")
    obs, ref = parameter_gradients(direct, model), parameter_gradients(fit + reference, model)
    check(obs.keys() == ref.keys(), "objective gradient keys")
    compare(
        r,
        "objective_parameter_error",
        np.concatenate([array(v).ravel() for v in obs.values()]),
        np.concatenate([array(ref[k]).ravel() for k in obs]),
        1e-6,
        1e-5,
    )
    r.update(
        lam_x=lam_x,
        lam_c=lam_c,
        penalty_windows=min(100, n),
        eligible_windows=n,
        mean_abs_jx=float(raw_mean.detach()),
        mean_abs_jc=float(cond_mean.detach()),
    )
    check(
        group_norm(parameter_gradients(reference, model), "inputgate.") > 0,
        "predictor penalty inactive",
    )


def raw_penalty(h, raw, entries, lam, r):
    check(len(entries) == 2000 and h.lag == 1 and raw.size(-1) == 500, "budget")
    check({q["lags"][1] for q in entries} == set(range(2, 500)), "lag schedule")
    strata = {"B1": (2, 32), "B2": (33, 128), "B3": (129, 499)}
    for q in entries:
        lags, windows = q["lags"], q["eligible_windows"]
        lo, hi = strata[q["historical_stratum"]]
        check(
            lags[0] == 1
            and len(lags) == len(windows) == 2
            and lo <= lags[1] <= hi
            and all(lag <= u < 500 for lag, u in zip(lags, windows)),
            "window support",
        )
        check(
            len(set(q["output_targets"])) == 2
            and min(q["output_targets"]) >= 0
            and max(q["output_targets"]) < h.d
            and q["historical_importance_weight"] == 3 * (hi - lo + 1),
            "output/importance weight",
        )
    r["full_schedule_checked"] = len(entries)
    r["penalty_probes"] = []
    # Check one draw from each stratum and the final step at the same weights.
    for q in (entries[0], entries[1], entries[2], entries[-1]):
        raw = raw.detach().clone().requires_grad_()
        actual = h.loss_components(raw, q)
        values = []
        for u, lag in zip(q["eligible_windows"], q["lags"]):
            y = h.predict_from_raw(raw, [u])
            grad = jac_rows(y[:, q["output_targets"]], raw, True)[0]
            values.append(grad[:, :, u - lag].abs().sum() / (h.d * 2 * h.lag))
        lo, hi = strata[q["historical_stratum"]]
        expected = lam * (values[0] + 3 * (hi - lo + 1) * values[1])
        info = {"lag": q["lags"][1], "lambda": lam, "history": float(values[1].detach())}
        compare(
            info,
            "raw_penalty_error",
            array(actual["jacobian_penalty"]),
            array(expected),
            1e-8,
            1e-5,
        )
        compare(
            info,
            "nominal_error",
            array(actual["nominal_jacobian_penalty"]),
            array(lam * values[0]),
            1e-8,
            1e-5,
        )
        g = parameter_gradients(actual["jacobian_penalty"], h)
        for prefix in ("inputgate.", "preprocessor."):
            norm = group_norm(g, prefix)
            check(np.isfinite(norm) and norm > 0, "penalty second order")
            info[prefix[:-1] + "_norm"] = norm
        r["penalty_probes"].append(info)


def route_check(h, model, raw, r):
    k, d = h.lag, h.d
    aux = hasattr(h, "condition_sequence")
    # Hold the measurement units fixed at a target with a long prefix.
    u = raw.size(-1) - 9
    raw = raw.detach().clone().requires_grad_()
    z = h.condition_sequence(raw) if aux else None
    y = h.predict_from_raw(raw, [u])
    independent = h.predict_from_raw(raw, [u], auxiliary_override=z.detach() if aux else None)
    direct = jac_rows(independent, raw)[0]
    total = jac_rows(y, raw)[0]
    via = (
        jac_rows(h.predict_from_raw(raw.detach(), [u], auxiliary_override=z), raw)[0]
        if aux
        else torch.zeros_like(direct)
    )
    compare(r, "chain_error", array(total), array(direct + via), 1e-6, 1e-5)
    check(torch.count_nonzero(total[:, :, u:]) == 0, "target/future gradient")
    check(torch.count_nonzero(direct[:, :, : u - k]) == 0, "partial outside K")
    r["indirect_abs_max"] = float(via.abs().max())
    check((r["indirect_abs_max"] > 0) == aux, "route activation")
    r["pre_K_mass"] = float(total[:, :, : u - k].abs().sum())
    if r.get("tcn"):
        check(torch.count_nonzero(total[:, :, : u - (k + 4)]) == 0, "finite support")
    if aux:
        check(r["pre_K_mass"] > 0, "no history beyond K")
    perturbed = raw.detach().clone()
    perturbed[:, :, u:] += 5
    with torch.no_grad():
        compare(r, "future_error", array(y), array(h.predict_from_raw(perturbed, [u])), 0, 0)
        if aux:
            compare(
                r,
                "prefix_error",
                array(z[:, :u]),
                array(h.condition_sequence(perturbed)[:, :u]),
                0,
                0,
            )
    partial = coverage.partial_raw_chain_at_target(h, array(raw[0]), u)
    compare(
        r,
        "partial_support_error",
        array(partial),
        array(direct[:, :, u - k : u].flip(-1)),
        1e-6,
        1e-5,
    )
    for H in (k, 32, 64, 128):
        sliced = coverage.total_raw_chain_at_target(h, array(raw[0]), u, h_max=H)
        compare(
            r,
            f"no_reset_H{H}_error",
            array(sliced),
            array(total[:, :, u - H : u].flip(-1)),
            1e-6,
            1e-5,
        )
    if aux:
        check(
            not torch.allclose(partial, total[:, :, u - k : u].flip(-1), atol=1e-7, rtol=1e-6),
            "detached route undetected",
        )
    r["lag"] = k
    r["point"] = u



def finite_difference(model, x, r):
    # Test a nonzero recurrent branch, not a fresh identity initialization.
    probe = copy.deepcopy(model).double().eval()
    raw = torch.tensor(x[:, :55], dtype=torch.float64)[None].requires_grad_(True)
    u = 51
    out = probe.predict_from_raw(raw, [u])
    auto = jac_rows(out, raw)[0]
    errors = []
    for lag in (1, 2, 4, 16, 32):
        jac = auto[:2, :, u - lag]
        for source in sorted({0, 1, int(jac.abs().max(0).values.argmax())}):
            with torch.no_grad():
                plus, minus = raw.clone(), raw.clone()
                plus[0, source, u - lag] += 1e-6
                minus[0, source, u - lag] -= 1e-6
                fd = (probe.predict_from_raw(plus, [u]) - probe.predict_from_raw(minus, [u]))[
                    0, :2
                ] / 2e-6
            tol = 1e-5 + 1e-3 * torch.maximum(fd.abs(), jac[:, source].abs())
            diff = (fd - jac[:, source]).abs()
            check(bool((diff <= tol).all()), "finite difference")
            errors.extend(diff.tolist())
    r.update(fd_count=len(errors), fd_max_error=max(errors))


def test_parameter_counts_and_projection_width():
    for i, row in enumerate({(x["method"], x["K"]): x for x in DESIGN}.values()):
        torch.manual_seed(i)
        if row["method"] in ("JF", "JL1"):
            from tgc.model.jrngc import JRNGC
            h = Reference(JRNGC(8, 1, 3, 32, 0.0, 0.01, row["method"], 1))
        else:
            h = make_handle(CTX, row, torch.device("cpu"))
        verify_parameters(h, row)
        net = getattr(h, "model", h)
        if row["d_cond"]:
            ssm = net.preprocessor.mamba.ssm
            assert ssm.d_conv == 4
            assert ssm.dt_proj.in_features == 4 * 16
            assert ssm.x_proj.out_features == 4 * 16 + 2 * 4
            assert not any(isinstance(layer, torch.nn.Conv1d) for layer in net.modules())


@pytest.mark.parametrize("name", ["baseline_jrngc", "concat_x_only", "full_aux_equal_lambda",
                                   "full_aux_lc10", REPAIR])
def test_objective_against_explicit_derivatives(name):
    row = next(x for x in DESIGN if x["method"] == name and x["data_seed"] == 12001)
    torch.manual_seed(row["model_seed"])
    h = make_handle(CTX, row, torch.device("cpu"))
    net = getattr(h, "model", h).eval()
    x = original(row, runner).prefix
    raw = torch.tensor(x, dtype=torch.float32)[None]
    if row["d_cond"]:
        # Initialization suppresses the recurrent path. Exercise a nonzero
        # projection explicitly in this test fixture, not in the fitted models.
        block = net.preprocessor.mamba
        projections = (block.out_proj.weight, block.ssm.out_proj.weight)
        assert all(not torch.count_nonzero(p) for p in projections)
        at_init = raw.detach().clone().requires_grad_()
        grad = jac_rows(h.predict_from_raw(at_init, [491]), at_init)
        assert not torch.count_nonzero(grad[..., :490])
        with torch.no_grad():
            for p in projections:
                p.copy_(torch.eye(*p.shape) * 0.1)
    info = {"method": name}
    route_check(h, net, raw, info)
    if name == REPAIR:
        entries = coverage.build_stratified_lag_schedule(T=500, lag=1, d_out=8,
                                                        max_iter=2000, seed=32001)
        assert coverage.schedule_sha256(entries) == SCHEDULE_HASH
        raw_penalty(h, raw, entries, row["reg"], info)
        finite_difference(net, x, info)
    else:
        coordinate_penalty(h, net, x, raw, info)


def test_continuation_unscaling_and_lag_order():
    row = next(x for x in DESIGN if x["group"] == "G3" and x["method"] == "concat_x_only")
    torch.manual_seed(row["model_seed"])
    system = original(row, runner)
    x = continuation(system, row["future_seed"], 3)
    np.testing.assert_array_equal(x[:, :-3], system.prefix)
    h = make_handle(CTX, row, torch.device("cpu"))
    h.model.eval()
    idx = list(range(row["T"], row["T"] + 3))
    result = measure(h, x, idx, SCALES, torch.device("cpu"))
    unscaled = torch.tensor(x, dtype=torch.float32)[None].requires_grad_()
    units = torch.tensor(SCALES)
    y = h.predict_from_raw(unscaled * units[None, :, None], idx) / units
    expected = lag_jacobians(y, unscaled, idx, 3).abs().double().mean(0)
    np.testing.assert_allclose(result["total"], array(expected), atol=1e-6, rtol=1e-5)
    np.testing.assert_array_equal(result["target"], x[:, idx].T.astype("float32"))
    assert np.max(abs(result["total"] - result["partial"])) > 1e-6
