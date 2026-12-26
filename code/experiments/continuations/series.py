"""Training prefixes and independent future innovations."""

import hashlib
from dataclasses import dataclass

import numpy as np

from .design import check
from .design import FULL, SHORT, VAR3


def fingerprint(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class System:
    prefix: np.ndarray
    coefficients: np.ndarray  # target, source, h-1
    truth: np.ndarray
    noise: float

    def fingerprints(self):
        return {
            name: fingerprint(getattr(self, name)) for name in ("prefix", "coefficients", "truth")
        }


def extend(x, A, innovations):
    d, _, k = A.shape
    t = x.shape[1]
    check(x.shape == (d, t) and t >= k and innovations.shape[0] == d, "lag support")
    z = np.empty((d, t + innovations.shape[1]), dtype=np.float64)
    z[:, :t] = x
    matrices = [np.ascontiguousarray(A[:, :, h]) for h in range(k)]
    for u in range(t, z.shape[1]):
        y = matrices[0] @ z[:, u - 1]
        for h in range(1, k):
            y += matrices[h] @ z[:, u - h - 1]
        z[:, u] = y + innovations[:, u - t]
    check(np.isfinite(z).all(), "nonfinite VAR")
    return z


def var3(data_seed, T, burn=300):
    d, k = 8, 3
    rng = np.random.default_rng(data_seed)
    A = np.zeros((d, d, k))
    lags = rng.permutation(np.arange(2 * d) % k)
    for j in range(d):
        sources = rng.choice(np.delete(np.arange(d), j), 2, replace=False)
        A[j, sources, lags[2 * j : 2 * j + 2]] = rng.choice([-0.4, 0.4], 2)
    companion = np.vstack(
        [np.concatenate([A[:, :, h] for h in range(k)], axis=1), np.eye(d * (k - 1), d * k)]
    )
    check(max(abs(np.linalg.eigvals(companion))) < 1, "unstable VAR(3)")
    eps = rng.standard_normal((T + burn, d)).T * 0.1
    x = extend(np.zeros((d, k)), A, eps)[:, -T:].copy()
    return System(x, A, (A != 0).astype(int), 0.1)


def original(row, runner):
    if row["generator"] == VAR3:
        return var3(row["data_seed"], row["T"])
    check(row["generator"] in (SHORT, FULL), "unexpected generator")
    record = dict(
        d=8,
        T=row["T"],
        data_seed=row["data_seed"],
        K=1,
        block=(
            "repair_pilot"
            if row["generator"] == FULL
            else "capacity_replication" if row["T"] == 300 else "coefficient_replication"
        ),
    )
    x, gt, A, meta = runner.generate_record_data(record)
    check(meta["generator"] == row["generator"] and meta["noise_scale"] == 0.1, "generator drift")
    check(meta["noise_seed"] == row["data_seed"] + int(row["generator"] == FULL), "prefix RNG")
    check(np.array_equal(gt, abs(A) > 0.01), "frozen edge definition")
    return System(x, A[:, :, None], gt[:, :, None], meta["noise_scale"])


def continuation(system, future_seed, count):
    innovations = (
        np.random.default_rng(future_seed).standard_normal((count, len(system.prefix))).T
        * system.noise
    )
    return extend(system.prefix, system.coefficients, innovations)


def from_coefficients(row, coefficients):
    """Replay innovations with the published coefficients, independent of BLAS eigenvalues."""
    if row["generator"] == VAR3:
        model = var3(row["data_seed"], row["T"])
        np.testing.assert_array_equal(model.coefficients, coefficients)
        return model
    seed = row["data_seed"] + int(row["generator"] == FULL)
    rng = np.random.RandomState(seed)
    noise = rng.randn(row["T"], 8).T * 0.1
    series = extend(noise[:, :1], coefficients, noise[:, 1:])
    return System(series, coefficients, (np.abs(coefficients) > .01).astype(int), 0.1)
