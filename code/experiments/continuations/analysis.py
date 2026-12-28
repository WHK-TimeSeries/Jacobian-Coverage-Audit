"""Recompute scores and paired effects directly from the supplied arrays."""

import csv
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import auc, f1_score, matthews_corrcoef, precision_recall_curve, roc_auc_score

from .design import check as verify, records
from .series import original, continuation, from_coefficients

OFF = ~np.eye(8, dtype=bool)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, items):
    with path.open("w", encoding="utf-8", newline="") as stream:
        keys = list(dict.fromkeys(k for item in items for k in item))
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(items)


def metrics(truth, graph):
    # Row-major stable tie order corresponds to (target, source).
    y, score = truth[OFF].astype(int), graph[OFF]
    hit = np.zeros_like(y)
    hit[np.argsort(-score, kind="stable")[: y.sum()]] = 1
    precision, recall, _ = precision_recall_curve(y, score)
    return dict(
        auroc=roc_auc_score(y, score),
        auprc=auc(recall, precision),
        f1_exact_topk=f1_score(y, hit),
        mcc_exact_topk=matthews_corrcoef(y, hit),
    )


def evaluate(array, split, truth, a):
    diff = array[split + "_prediction"].astype(float) - array[split + "_target"]
    out = {"mse": np.mean(diff**2)}
    for obj in ("partial", "total"):
        j = array[split + "_" + obj]
        verify(j.shape == truth.shape and (j >= 0).all(), "score support")
        union = truth.any(-1)
        scores = metrics(union, j.max(-1))
        if truth.shape[2] == 1:
            scores["coefficient_r"] = np.corrcoef(abs(a[:, :, 0])[OFF], j[:, :, 0][OFF])[0, 1]
        else:
            edges = union & OFF
            scores["lag_accuracy"] = np.mean(
                j[edges].argmax(-1) == truth[edges].argmax(-1)
            )
            for h in range(truth.shape[2]):
                m = metrics(truth[:, :, h], j[:, :, h])
                scores.update({f"h{h + 1}_{k}": v for k, v in m.items()})
        out.update({obj + "_" + k: v for k, v in scores.items()})
    for key in list(out):
        if key.startswith("total_") and not key.startswith("total_h"):
            suffix = key[6:]
            out["total_minus_partial_" + suffix] = out[key] - out["partial_" + suffix]
    distance = array[split + "_partial"].max(-1) - array[split + "_total"].max(-1)
    out["score_distance"] = np.mean(np.abs(distance[OFF]))
    return {split + "_" + k: float(v) for k, v in out.items()}


def method_name(row):
    name = row["method"]
    if name == "coverage_aligned_raw_chain":
        name += ":" + str(float(row["reg"]))
    return name + (":rescaled" if row["group"] == "G4" else "")


def average(items):
    return {k: mean(x[k] for x in items) for k in items[0]}


def check_difference(actual, reference, errors):
    verify(actual.keys() == reference.keys(), actual.keys() ^ reference.keys())
    for key, x in actual.items():
        err = abs(x - reference[key])
        verify(err < 1e-12, (key, x, reference[key]))
        errors.append(err)


def contrast_spec(label):
    base, match = "baseline_jrngc", "baseline_width37"
    if label.startswith("capacity_high_"):
        return [f"concat_dcond_{d}" for d in (4, 8, 16)], match if label.endswith("matched") else base
    if label.startswith("concat_dcond_"):
        return [label.split("_vs_")[0]], match
    if label == "coefficient_vs_baseline":
        return ["concat_x_only"], base
    if label.startswith("multilag_vs_"):
        return ["concat_x_only"], label.split("_vs_")[1]
    if label.startswith("repair_"):
        lam, ref = label[7:].split("_vs_")
        return ["coverage_aligned_raw_chain:" + lam], ref
    if label.endswith("_scale_change"):
        ref = label.removesuffix("_scale_change")
        return [ref + ":rescaled"], ref
    verify(label.startswith("rescaled_repair_vs_"), label)
    return ["coverage_aligned_raw_chain:0.01:rescaled"], label.split("_vs_")[1] + ":rescaled"


def compare_effects(data, systems, errors, output):
    expected = defaultdict(dict)
    for row in rows(data / "system_effects.csv"):
        expected[(row["stage"], row["contrast"], row["data_seed"])][row["metric"]] = float(row["effect"])
    values = defaultdict(list)
    regenerated = []
    for (stage, label, seed), ref in expected.items():
        names, base = contrast_spec(label)
        methods = systems[seed]
        left, right = average([methods[m] for m in names]), methods[base]
        delta = {k: left[k] - right[k] for k in left}
        for k in ("train_mse", "test_mse"):
            delta[k + "_relative"] = left[k] / right[k] - 1
        check_difference(delta, ref, errors)
        for k, v in delta.items():
            values[stage, label, k].append((v, ref[k]))
            regenerated.append(dict(stage=stage, contrast=label, data_seed=seed, metric=k, effect=v))
    save(output / "system_effects.csv", regenerated)
    summary = []
    for line in rows(data / "paired_effects.csv"):
        key = (line["stage"], line["contrast"], line["metric"])
        v, stored = zip(*values.pop(key))
        verify(len(v) == int(line["systems"]) and len(v) in (3, 5), key)
        # The legacy strict count can change at a rounding tie. Report both
        # the independently recomputed count and a common tolerance-based count.
        verify(sum(y > 0 for y in stored) == int(line["positive"]), key)
        stats = dict(mean=mean(v), sample_sd=stdev(v),
                     positive_above_1e_12=sum(x > 1e-12 for x in v),
                     ties_within_1e_12=sum(abs(x) <= 1e-12 for x in v))
        check_difference(stats, {k: float(line[k]) for k in stats}, errors)
        summary.append({**line, **stats, "positive": sum(x > 0 for x in v)})
    verify(not values and len(summary) == 1539, "Incomplete paired table")
    save(output / "paired_effects.csv", summary)
    return len({x["contrast"] for x in summary}), len(summary)


def validate_diagnostics(data, checks):
    from jacobian_coverage_audit import (AlignmentEvidence, CoverageDeclaration,
                                         PredictiveRoute, alignment_relation)

    structures = rows(data / "ssm_dimensions.csv")
    verify(len({r["run"] for r in structures}) == 104, "SSM sample")
    for s in structures:
        verify(int(s["conv_count"]) == 0 and int(s["delta_width"]) == 4 * int(s["inner"]), s)
    probes = rows(data / "penalty_checks.csv")
    verify(len({(x["run"], x["step"]) for x in probes}) == len(probes) == 96, "Penalty terms")
    verify(len({x["run"] for x in probes}) == 24, "Full-prefix fits")
    verify(all(int(x["schedule_length"]) == 2000 for x in probes), "Schedule length")
    derivatives = {r["run"]: r for r in rows(data / "derivative_checks.csv")}
    verify(len(derivatives) == 22, "Derivative settings")
    for row in checks:
        observed = derivatives[row["run"]]
        verify(row["point"] == observed["point"], "Different derivative target")
        verify(float(row["chain_max_error"]) == float(observed["chain_error"]), row["run"])
        ev = AlignmentEvidence(
            **{k: tuple(row[k].split(";")) for k in
               ("score_columns", "penalty_columns", "score_routes", "penalty_routes")},
            **{k: tuple(map(int, row[k].split(";"))) for k in ("score_lags", "penalty_lags")},
            chain_max_error=float(row["chain_max_error"]),
            penalty_max_error=float(row["penalty_max_error"]),
            declared_penalty_superset=row["declared_penalty_superset"] == "True")
        method = observed["method"]
        aux = not method.startswith("baseline")
        through = row["readout"] == "total"
        both = method.startswith("full_aux") or method == "coverage_aligned_raw_chain"
        routes = [PredictiveRoute("x", "Raw input", True, True, True, True)]
        if aux:
            routes.append(PredictiveRoute("c", "Auxiliary input", True, True, through, both))
        decl = CoverageDeclaration(
            architecture=method, graph_claim="Nominal graph", score_variables=ev.score_columns,
            penalty_variables=ev.penalty_columns, predictive_routes=tuple(routes),
            coordinate_mapping="Raw observations", coordinate_identity_valid=True,
            primary_score_horizon=int(observed["lag"]), attribution_horizon=max(ev.penalty_lags),
            required_support_horizon=None, omitted_mass_beyond_horizon_assessed=False,
            score_penalty_coordinate_compatible=ev.score_columns == ev.penalty_columns,
            score_penalty_horizon_relation="See reported lag sets")
        verify(alignment_relation(decl, ev) == row["relation"], (row["run"], row["readout"]))
    derivatives = list(derivatives.values())
    fd_n = sum(int(x["fd_count"] or 0) for x in derivatives)
    param = [float(x["objective_parameter_error"]) for x in derivatives if x["objective_parameter_error"]]
    verify(fd_n == 58 and len(param) == 20, "Derivative checks")
    return dict(ssm_instances=len(structures), derivative_settings=len(derivatives),
                finite_differences=fd_n, max_fd_error=max(float(x["fd_max_error"] or 0) for x in derivatives),
                objective_checks=len(param), max_gradient_error=max(param),
                penalty_terms=len(probes), max_penalty_error=max(float(x["raw_penalty_error"]) for x in probes))


def salsa_ranking(scores):
    """Rank ordered pairs by the signed score increase, averaged over the two TCN fits."""
    channels, seen, ranked = {}, set(), []
    for row in scores:
        target, source = int(row["target_index"]), int(row["source_index"])
        pair = target, source
        verify(0 <= target < 34 and 0 <= source < 34 and target != source, pair)
        verify(pair not in seen, "Duplicate salsa pair")
        seen.add(pair)
        for index, label in ((target, row["target"]), (source, row["source"])):
            verify(label and channels.setdefault(index, label) == label, "Channel mismatch")
        changes = []
        for fit in (1, 2):
            partial, total = (float(row[f"{key}_fit{fit}"]) for key in ("partial", "total"))
            verify(all(np.isfinite(x) and x >= 0 for x in (partial, total)), "Invalid salsa score")
            changes.append(total - partial)
        ranked.append(dict(**row, mean_increase=mean(changes)))
    verify(len(seen) == 34 * 33 and len(set(channels.values())) == 34, "Incomplete salsa scores")
    return sorted(ranked, key=lambda r: (-r["mean_increase"], int(r["target_index"]),
                                         int(r["source_index"])))


def salsa_example(scores, example, errors):
    ranked = salsa_ranking(scores)
    top = ranked[0]
    verify(len(example) == 2 and {r["fit"] for r in example} == {"1", "2"}, "Salsa fits")
    for r in example:
        verify((r["source"], r["target"]) == (top["source"], top["target"]), "Salsa selection")
        fit = r["fit"]
        values = {key: float(top[f"{key}_fit{fit}"]) for key in ("partial", "total")}
        values["difference"] = values["total"] - values["partial"]
        check_difference(values, {key: float(r[key]) for key in values}, errors)
    return ranked


def supporting_examples(root, data, output, errors):
    records = rows(root / "source_data/phase9_lorenz_formal_confirmation/data_seed_level_metrics.csv")
    expected = {x.pop("data_seed"): x for x in rows(data / "Lorenz_paired_effects.csv")}
    result = []
    for r in records:
        seed, stats = r["data_seed"], {}
        for m in ("auroc", "auprc"):
            baseline = float(r["baseline_total_nominal_" + m])
            total = float(r["mamba_concat_total_nominal_" + m])
            partial = float(r["mamba_concat_partial_nominal_" + m])
            for field, value in [("baseline", baseline), ("concat_partial", partial),
                                 ("concat_total", total), ("total_minus_partial", total - partial),
                                 ("total_minus_baseline", total - baseline)]:
                stats[field + "_" + m] = value
        stats["concat_vs_baseline_mse_change_pct"] = float(r["concat_vs_baseline_relative_mse"]) * 100
        check_difference(stats, {k: float(v) for k, v in expected.pop(seed).items()}, errors)
        result.append({"data_seed": seed, **stats})
    verify(not expected and len(result) == 5, "Lorenz systems")
    save(output / "Lorenz_paired_effects.csv", result)
    example = rows(data / "MoCap_salsa_example.csv")
    ranked = salsa_example(rows(data / "MoCap_salsa_scores.csv"), example, errors)
    save(output / "MoCap_salsa_ranking.csv", ranked)
    checks = rows(data / "alignment_checks.csv")
    seen = {(r["run"], r["point"], r["readout"]) for r in checks}
    verify(len(seen) == len(checks) == 44 and len(example) == 2, "Supporting tables")
    for r in checks:
        verify(all(np.isfinite(float(r[k])) for k in ("penalty_max_error", "chain_max_error")), r)
        for obj in ("total", "partial"):
            verify((r["run"], r["point"], obj) in seen, r)
    return {"lorenz_systems": len(result), "mocap_score_pairs": len(example),
            "mocap_candidates": len(ranked), "mocap_selected": ranked[0],
            "reported_alignment_rows": len(checks), **validate_diagnostics(data, checks)}


def reproduce(root, output):
    import phase8_gpu_runner as runner
    data = root / "source_data/continuations"
    design = records(data)
    reference = {r.pop("task"): r for r in rows(data / "runs.csv")}
    errors, detail, systems, by_run = [], [], {}, {}
    native_errors = []
    groups = defaultdict(lambda: defaultdict(dict))
    for r in design:
        task, seed, name = r["task"], str(r["data_seed"]), method_name(r)
        k, t = r["K"], r["T"]
        if seed not in systems:
            native = original(r, runner)
            with np.load(data / "arrays" / (task + ".npz"), allow_pickle=False) as z:
                model = from_coefficients(r, z["coefficients"])
            np.testing.assert_array_equal(native.truth, model.truth)
            native_errors.append(float(np.max(abs(native.coefficients - model.coefficients))))
            systems[seed] = (model, continuation(model, r["future_seed"], r["test_n"]))
        model, series = systems[seed]
        verify(r["test_n"] == 200 and series.shape == (8, t + 200), task)
        with np.load(data / "arrays" / (task + ".npz"), allow_pickle=False) as z:
            truth, coeff = z["truth"], z["coefficients"]
            verify(truth.shape == coeff.shape == (8, 8, k), task)
            verify(np.array_equal(truth, model.truth) and np.array_equal(truth, abs(coeff) > .01), task)
            np.testing.assert_allclose(coeff, model.coefficients, rtol=0, atol=1e-12)
            metrics_by_run = {}
            for split, indices in (("train", np.arange(k, t)), ("test", np.arange(t, t + 200))):
                verify(np.array_equal(z[split + "_targets_u"], indices), task)
                target = z[split + "_target"]
                verify(target.shape == z[split + "_prediction"].shape == (len(indices), 8), task)
                np.testing.assert_array_equal(target, series[:, indices].T.astype(np.float32),
                                              err_msg=task)
                if not r["d_cond"]:
                    verify(np.array_equal(z[split + "_total"], z[split + "_partial"]), task)
                metrics_by_run.update(evaluate(z, split, truth, coeff))
        metrics_by_run["gap"] = metrics_by_run["test_mse"] - metrics_by_run["train_mse"]
        info = dict(system=r["generator"] + "_T" + str(t), data_seed=seed,
                    model_seed=str(r["model_seed"]), method=name)
        archived = reference.pop(task)
        for field, value in info.items():
            verify(archived.pop(field) == value, (task, field))
        check_difference(metrics_by_run, {k: float(v) for k, v in archived.items() if v}, errors)
        verify(info["model_seed"] not in groups[seed][name], task)
        groups[seed][name][info["model_seed"]] = metrics_by_run
        by_run[seed, info["model_seed"], name] = metrics_by_run
        detail.append(dict(task=task, **info, **metrics_by_run))
    verify(not reference and len(groups) == 18, "VAR systems")
    save(output / "runs.csv", detail)
    means = {}
    for seed, methods in groups.items():
        fits = set(methods["baseline_jrngc"])
        verify(all(set(reps) == fits for reps in methods.values()), seed)
        means[seed] = {name: average(list(reps.values())) for name, reps in methods.items()}
    contrasts, cells = compare_effects(data, means, errors, output)
    verify(contrasts == 39, contrasts)
    for fig, n in [(3, 35), (5, 60)]:
        source = rows(root / f"manuscript_figures/Figure_{fig}/data/matched.csv")
        verify(len(source) == n, fig)
        for row in source:
            key = tuple(row.pop(k) for k in ("data_seed", "model_seed", "method"))
            check_difference({k: by_run[key][k] for k in row}, {k: float(v) for k, v in row.items()}, errors)
    return dict(passed=True, records=len(detail), independent_systems=len(groups),
                contrasts=contrasts, summaries=cells, plot_rows_checked=95,
                **supporting_examples(root, data, output, errors),
                max_native_coefficient_diff=max(native_errors), comparisons=len(errors), maximum_absolute_error=max(errors))
