"""Common chronological, fixed-target evaluation in original observation units."""

import numpy as np
import torch
from .design import check


class Reference:
    """Read the upstream network with the same target indices as the other methods."""

    def __init__(self, model):
        self.model, self.d, self.lag = model, model.d, model.lag

    def predict_from_raw(self, x, indices):
        histories = torch.stack([x[0, :, u - self.lag : u] for u in indices])
        return self.model(histories)


def lag_jacobians(y, x, indices, k):
    # The preprocessor always sees the whole prefix. Slice only AFTER differentiating.
    rows = []
    for n, u in enumerate(indices):
        jac = []
        for j in range(y.shape[1]):
            g = torch.autograd.grad(y[n, j], x, retain_graph=True)[0][0]
            jac.append(g[:, u - k : u].flip(1))
        rows.append(torch.stack(jac))
    return torch.stack(rows)


def unscale(jac, scale):
    return jac * (scale[None, :, None] / scale[:, None, None])


def partial_by_window(net, windows, d):
    """Match the archived single-window partial forward, holding auxiliary inputs fixed."""
    # A batched GEMM can switch the sign of a near-zero ReLU preactivation.
    # Reuse the frozen histories, not the activation masks of the total pass.
    rows = []
    for window in windows.detach():
        history = window[:d].clone().requires_grad_()
        features = torch.cat((history, window[d:]), dim=0)
        pred = net(features.unsqueeze(0).flatten(1))[0]
        rows.append(
            torch.stack(
                [
                    torch.autograd.grad(pred[j], history, retain_graph=j + 1 < d)[0]
                    for j in range(d)
                ]
            )
        )
    return torch.stack(rows).flip(-1)


def model_readout(handle, z, indices):
    """One predictor row per target. No summation across recurrent input gradients."""
    k, d = handle.lag, handle.d
    first, stop = int(indices[0]), int(indices[-1]) + 1
    check(list(indices) == list(range(first, stop)), "chronological evaluation")
    raw_windows = torch.stack([z[0, :, first - l : stop - l].T for l in range(k, 0, -1)], dim=-1)
    aux = hasattr(handle, "condition_sequence")
    if aux:
        states = handle.condition_sequence(z)[0]
        cond = torch.stack([states[first - l : stop - l] for l in range(k, 0, -1)], dim=-1)
        windows = torch.cat([raw_windows, cond], dim=1)
    else:
        windows = raw_windows
    net = getattr(handle, "model", handle)
    y = net(windows.flatten(1) if aux else windows)
    with torch.no_grad():
        reference = handle.predict_from_raw(z.detach(), indices)
        torch.testing.assert_close(y, reference, atol=1e-6, rtol=1e-6)
    if aux:
        return y, lag_jacobians(y, z, indices, k), partial_by_window(net, windows, d)
    # Without auxiliary inputs the two derivative objects are identical.
    direct = torch.stack(
        [
            torch.autograd.grad(y[:, j].sum(), windows, retain_graph=True)[0][:, :d]
            for j in range(d)
        ],
        dim=1,
    ).flip(-1)
    return y, direct, direct


def measure(handle, series, indices, scale, device):
    k = handle.lag
    check(len(indices) > 0 and min(indices) >= k and max(indices) < series.shape[1], "target range")
    check(list(indices) == sorted(set(indices)), "nonunique or unordered windows")
    s = torch.as_tensor(scale, dtype=torch.float32, device=device)
    check(s.shape == (handle.d,) and bool(torch.all(torch.isfinite(s) & (s > 0))), "source scales")
    x = torch.as_tensor(series, dtype=torch.float32, device=device)[None]
    z = (x * s[None, :, None]).detach().requires_grad_()
    if hasattr(handle, "model") or isinstance(handle, torch.nn.Module):
        y, total, partial = model_readout(handle, z, indices)
    else:
        y = handle.predict_from_raw(z, indices)
        total = lag_jacobians(y, z, indices, k)
        partial = total
        if hasattr(handle, "condition_sequence"):
            c = handle.condition_sequence(z).detach()
            yp = handle.predict_from_raw(z, indices, auxiliary_override=c)
            torch.testing.assert_close(y, yp, atol=1e-7, rtol=1e-6)
            partial = lag_jacobians(yp, z, indices, k)
    check(y.shape == (len(indices), handle.d), "prediction shape")
    pred = y.detach() / s
    target = x[0].T[list(indices)]
    outputs = {
        "prediction": pred,
        "target": target,
        "total": unscale(total, s).abs().double().mean(0),
        "partial": unscale(partial, s).abs().double().mean(0),
    }
    check(all(torch.isfinite(v).all().item() for v in outputs.values()), "nonfinite readout")
    return {name: v.cpu().numpy() for name, v in outputs.items()}
