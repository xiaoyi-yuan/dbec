"""Numerical experiments and figure generation for Sections 2.4 and 5.4.

Usage:
    python run_simulations.py              # run ODE integrations, checks, and plots
    python run_simulations.py --plot-only  # regenerate figures from data/*.csv
"""
from pathlib import Path
import csv
import json
import platform
import sys
import time

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = (
    HERE.parent
    if any((HERE.parent / name).exists() for name in ("jmb_article.tex", "jmb_article_clean.tex"))
    else HERE
)
DATA = HERE / "data"
FIG = ROOT
RTOL = 1e-9
ATOL = 1e-12
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
plt.rcParams.update({"font.family": "serif", "font.size": 9,
                     "axes.labelsize": 9, "axes.titlesize": 10,
                     "legend.fontsize": 7.5, "lines.linewidth": 1.4,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def save_csv(name, rows):
    with (DATA / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / (name + "." + ext), dpi=350, bbox_inches="tight")
    plt.close(fig)


def integrate(rhs, x0, w, expected, rtol=RTOL, atol=ATOL):
    """Integrate until steady-state residual and reference discrepancy meet tolerances."""
    x0 = np.asarray(x0, float)
    w = np.atleast_2d(w)
    totals = w @ x0
    mass_scale = max(1., float(np.max(np.abs(totals))))
    all_x = [x0[:, None]]
    all_t = [np.array([0.])]
    x = x0.copy()
    t0, step = 0., 8.
    for _ in range(24):
        sol = solve_ivp(rhs, (t0, t0 + step), x, method="Radau",
                        rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        all_x.append(sol.y[:, 1:])
        all_t.append(sol.t[1:])
        x = sol.y[:, -1]
        t0 = float(sol.t[-1])
        residual = float(np.linalg.norm(rhs(t0, x), ord=np.inf))
        reference_error = float(np.max(np.abs(x - expected)))
        if residual <= 1e-11 * mass_scale and reference_error <= 2e-9:
            break
        step *= 2.
    else:
        raise RuntimeError("The ODE did not reach the specified equilibrium tolerance")
    path = np.concatenate(all_x, axis=1)
    times = np.concatenate(all_t)
    drift = float(np.max(np.abs(w @ path - totals[:, None])))
    minimum = float(np.min(path))
    if drift > 1e-8 * mass_scale or minimum < -1e-10:
        raise AssertionError(("conservation or positivity", drift, minimum))
    return x, {"terminal_time": t0, "ode_error": reference_error,
               "residual": residual, "mass_drift": drift,
               "relative_mass_drift": drift / mass_scale,
               "min_concentration": minimum}, (times, path)


def binding_equilibrium(a, b, k):
    # Rationalized smaller quadratic root, avoiding subtractive cancellation.
    s = a + b + 1. / k
    c = 2. * a * b / (s + np.sqrt((a - b)**2 + 2. * (a + b) / k + 1. / k**2))
    return np.array([a - c, b - c, c])


def binding_rhs(k):
    def rhs(t, x):
        flux = k * x[0] * x[1] - x[2]
        return np.array([-flux, -flux, flux])
    return rhs


def cubic_root(m, eps=0., k=1.):
    return brentq(lambda x: x + 2. * eps * x * x + 3. * k * x**3 - m,
                  0., m, xtol=5e-15, rtol=1e-14)


def trimer_rhs(k=1.):
    def rhs(t, xy):
        flux = k * xy[0]**3 - xy[1]
        return np.array([-3. * flux, flux])
    return rhs


def chain_rhs(eps, k=1.):
    def rhs(t, xzy):
        x, z, y = xzy
        j1 = eps * x * x - z
        j2 = k / eps * x * z - y
        return np.array([-2. * j1 - j2, j1 - j2, j2])
    return rhs


def summarize(rows):
    return {key: float(max(r[key] for r in rows)) for key in
            ("ode_error", "residual", "mass_drift", "relative_mass_drift",
             "terminal_time")}


def experiment_binding(reuse_data=False):
    grid = np.geomspace(0.05, 5., 21)
    constants = (0.01, 1., 100.)
    w = np.array([[1., 0., 1.], [0., 1., 1.]])
    rows, matrices = [], {}
    if reuse_data:
        with (DATA / "experiment1_binding_grid.csv").open(encoding="utf-8") as f:
            rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]
        for k in constants:
            matrices[k] = np.array([r["C_ode"] for r in rows if r["K"] == k]).reshape(21, 21).T
    else:
        for k in constants:
            values = np.empty((len(grid), len(grid)))
            for i, a in enumerate(grid):
                for j, b in enumerate(grid):
                    eq = binding_equilibrium(a, b, k)
                    out, diag, _ = integrate(binding_rhs(k), [a, b, 0.], w, eq)
                    values[j, i] = out[2]
                    rows.append({"K": k, "input_a": a, "input_b": b,
                                 "C_ode": out[2], "C_formula": eq[2], **diag})
            matrices[k] = values
            print("binding K =", k, "finished", flush=True)
        save_csv("experiment1_binding_grid.csv", rows)

    fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.1), constrained_layout=True)
    ax = axs[0, 0]
    im = ax.pcolormesh(grid, grid, matrices[1.], shading="auto", cmap="viridis")
    ax.set(xscale="log", yscale="log", xlabel=r"Input $u_1$", ylabel=r"Input $u_2$",
           title=r"(a) Bivariate output, $K=1$")
    fig.colorbar(im, ax=ax, label=r"Output $x_3^\star$")
    ax = axs[0, 1]
    dense = np.linspace(.05, 5., 400)
    slice_rows = []
    if reuse_data:
        with (DATA / "experiment1_slices.csv").open(encoding="utf-8") as f:
            slice_rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]
    for k, color in zip(constants, COLORS):
        ax.plot(dense, [binding_equilibrium(a, 1., k)[2] for a in dense],
                color=color, label=r"$K=%g$" % k)
        if reuse_data:
            vals = [r["C_ode"] for r in slice_rows if r["K"] == k]
        else:
            vals = []
            for a in grid[::2]:
                eq = binding_equilibrium(a, 1., k)
                out, diag, _ = integrate(binding_rhs(k), [a, 1., 0.], w, eq)
                vals.append(out[2])
                slice_rows.append({"K": k, "input_a": a, "input_b": 1., "C_ode": out[2], "C_formula": eq[2], **diag})
        ax.plot(grid[::2], vals, "o", ms=3., mfc="none", color=color)
    ax.plot(dense, np.minimum(dense, 1.), ":", color="0.35", label=r"$\min\{u_1,1\}$")
    ax.set(xlabel=r"Input $u_1$ ($u_2=1$)", ylabel=r"Output $x_3^\star$",
           title="(b) From binding to a soft minimum")
    ax.legend(loc="center right", framealpha=1.)
    if not reuse_data:
        save_csv("experiment1_slices.csv", slice_rows)
    ax = axs[1, 0]
    for b, color in zip((.2, 1., 3.), COLORS):
        ax.plot(dense, [binding_equilibrium(a, b, .01)[2] / .01 for a in dense],
                color=color, label=r"$u_2=%g$" % b)
        ax.plot(dense, dense * b, "--", color=color, alpha=.65)
    ax.set(xlabel=r"Input $u_1$", ylabel=r"$x_3^\star/K$",
           title=r"(c) Weak binding ($K=0.01$)")
    ax.legend(loc="upper left", framealpha=1.)
    ax = axs[1, 1]
    transient_rows = []
    if reuse_data:
        with (DATA / "experiment1_transients.csv").open(encoding="utf-8") as f:
            transient_rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]
        for c0, color in zip((0., .3, .9), COLORS):
            sub = [r for r in transient_rows if abs(r["C0"] - c0) < 1e-12]
            ax.plot([r["time"] for r in sub], [r["X3"] for r in sub], color=color, label=r"$x_3(0)=%g$" % c0)
    else:
        for c0, color in zip((0., .3, .9), COLORS):
            ts = np.linspace(0., 6., 301)
            sol = solve_ivp(binding_rhs(1.), (0., 6.), [2. - c0, 1. - c0, c0],
                            method="Radau", rtol=RTOL, atol=ATOL, t_eval=ts)
            if not sol.success:
                raise RuntimeError(sol.message)
            ax.plot(ts, sol.y[2], color=color, label=r"$x_3(0)=%g$" % c0)
            transient_rows += [{"C0": c0, "time": t, "X1": a, "X2": b, "X3": c}
                               for t, a, b, c in zip(ts, *sol.y)]
        save_csv("experiment1_transients.csv", transient_rows)
    ax.axhline(binding_equilibrium(2., 1., 1.)[2], color="0.3", ls="--", lw=1)
    ax.set(xlabel="Time", ylabel=r"$x_3(t)$", title="(d) Same totals, same output")
    ax.legend()
    save_figure(fig, "binding_computation")
    result = summarize(rows)
    result.update({"grid_size": 21, "ode_runs_grid": len(rows), "K_values": constants,
                   "input_range": [.05, 5.], "same_totals_output": float(binding_equilibrium(2., 1., 1.)[2])})
    return result


def experiment_trimer(reuse_data=False):
    inputs = np.geomspace(1e-3, 1e3, 121)
    epsilons = (.3, .1, .03, .01)
    originals, chains = [], []
    targets = np.array([cubic_root(m) for m in inputs])
    values = {}
    if reuse_data:
        with (DATA / "experiment2_original.csv").open(encoding="utf-8") as f:
            originals = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]
        with (DATA / "experiment2_chains.csv").open(encoding="utf-8") as f:
            chains = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]
        for eps in epsilons:
            sub = [r for r in chains if abs(r["epsilon"] - eps) < 1e-12]
            values[eps] = (np.array([r["x_root"] for r in sub]),
                           np.array([r["x_ode"] for r in sub]))
    else:
        for m, target in zip(inputs, targets):
            eq = np.array([target, target**3])
            out, diag, _ = integrate(trimer_rhs(), [m, 0.], [[1., 3.]], eq)
            originals.append({"M": m, "x_ode": out[0], "x_formula": target, **diag})
        for eps in epsilons:
            roots, ends = [], []
            for m, target in zip(inputs, targets):
                x = cubic_root(m, eps)
                eq = np.array([x, eps * x * x, x**3])
                out, diag, _ = integrate(chain_rhs(eps), [m, 0., 0.], [[1., 2., 3.]], eq)
                error = target - x
                if not (0. < error <= 2. * eps / 9. + 2e-12):
                    raise AssertionError("Absolute approximation bound failed")
                if not error / target <= eps / 3. + 2e-12:
                    raise AssertionError("Relative approximation bound failed")
                roots.append(x)
                ends.append(out[0])
                chains.append({"epsilon": eps, "M": m, "x_ode": out[0], "x_root": x,
                               "x_target": target, "approx_error": error,
                               "approx_relative_error": error / target,
                               "absolute_bound": 2. * eps / 9., "relative_bound": eps / 3., **diag})
            values[eps] = (np.array(roots), np.array(ends))
            print("trimer epsilon =", eps, "finished", flush=True)
        save_csv("experiment2_original.csv", originals)
        save_csv("experiment2_chains.csv", chains)

    fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.1), constrained_layout=True)
    ax = axs[0, 0]
    ax.loglog(inputs, targets, "k-", label=r"$M=x+3x^3$")
    for eps, color in zip(epsilons, COLORS):
        roots, ends = values[eps]
        ax.loglog(inputs, roots, color=color, label=r"$\varepsilon=%g$" % eps)
        ax.plot(inputs[::12], ends[::12], "o", color=color, mfc="none", ms=3)
    ax.set(xlabel=r"Input $M$", ylabel=r"Output $x$", title="(a) Cubic inversion")
    ax.legend()
    ax = axs[0, 1]
    for eps, color in zip(epsilons, COLORS):
        err = targets - values[eps][0]
        ax.loglog(inputs, err, color=color, label=r"$\varepsilon=%g$" % eps)
        ax.axhline(2. * eps / 9., ls="--", lw=.8, color=color, alpha=.7)
    ax.set(xlabel=r"Input $M$", ylabel=r"$x^\star-x_\varepsilon$", title="(b) Absolute error and uniform bounds")
    ax = axs[1, 0]
    for eps, color in zip(epsilons, COLORS):
        rel = (targets - values[eps][0]) / targets
        ax.semilogx(inputs, rel / (eps / 3.), color=color, label=r"$\varepsilon=%g$" % eps)
    ax.axhline(1., ls="--", color="0.3", lw=1)
    ax.set(xlabel=r"Input $M$", ylabel=r"Relative error / $(\varepsilon/3)$",
           title="(c) Relative error below the bound", ylim=(0., 1.06))
    ax = axs[1, 1]
    m = 3.
    ts = np.r_[0., np.geomspace(1e-3, 1e3, 500)]
    if reuse_data:
        with (DATA / "experiment2_transients.csv").open(encoding="utf-8") as f:
            transient_rows = [row for row in csv.DictReader(f)]
        orig = [r for r in transient_rows if r["model"] == "original"][1:]
        ax.semilogx([float(r["time"]) for r in orig], [float(r["x"]) for r in orig], "k-", label="Original")
        for eps, color in zip(epsilons, COLORS):
            sub = [r for r in transient_rows if r["model"] == "chain" and abs(float(r["epsilon"]) - eps) < 1e-12][1:]
            ax.semilogx([float(r["time"]) for r in sub], [float(r["x"]) for r in sub], color=color, label=r"$\varepsilon=%g$" % eps)
    else:
        transient_rows = []
        sol = solve_ivp(trimer_rhs(), (0., ts[-1]), [m, 0.], method="Radau",
                        rtol=RTOL, atol=ATOL, t_eval=ts)
        if not sol.success:
            raise RuntimeError(sol.message)
        ax.semilogx(ts[1:], sol.y[0, 1:], "k-", label="Original")
        transient_rows += [{"model": "original", "epsilon": 0., "time": t,
                            "x": x, "z": 0., "y": y} for t, x, y in zip(ts, *sol.y)]
        for eps, color in zip(epsilons, COLORS):
            sol = solve_ivp(chain_rhs(eps), (0., ts[-1]), [m, 0., 0.], method="Radau",
                            rtol=RTOL, atol=ATOL, t_eval=ts)
            if not sol.success:
                raise RuntimeError(sol.message)
            ax.semilogx(ts[1:], sol.y[0, 1:], color=color, label=r"$\varepsilon=%g$" % eps)
            transient_rows += [{"model": "chain", "epsilon": eps, "time": t,
                                "x": x, "z": z, "y": y} for t, x, z, y in zip(ts, *sol.y)]
        save_csv("experiment2_transients.csv", transient_rows)
    ax.set(xlabel="Time", ylabel=r"$x(t)$", title=r"(d) Relaxation at $M=3$")
    ax.legend()
    save_figure(fig, "trimer_approximation")
    if reuse_data:
        return None

    # Independent solver/tolerance check at the two extremes and M=1.
    checks = []
    for m in (1e-3, 1., 1e3):
        eps = .01
        x = cubic_root(m, eps)
        rhs = chain_rhs(eps)
        eq = np.array([x, eps * x * x, x**3])
        radau, diag, _ = integrate(rhs, [m, 0., 0.], [[1., 2., 3.]], eq, rtol=1e-11, atol=1e-14)
        bdf = solve_ivp(rhs, (0., diag["terminal_time"]), [m, 0., 0.], method="BDF", rtol=1e-11, atol=1e-14)
        if not bdf.success:
            raise RuntimeError(bdf.message)
        difference = float(np.max(np.abs(radau - bdf.y[:, -1])))
        if difference > 2e-8:
            raise AssertionError("Independent solver disagreement")
        checks.append({"M": m, "epsilon": eps, "Radau_BDF_max_difference": difference})
    save_csv("solver_crosscheck.csv", checks)
    result = {"original": summarize(originals), "chains": summarize(chains),
              "input_count": len(inputs), "input_range": [1e-3, 1e3], "epsilons": epsilons,
              "solver_crosscheck": checks,
              "errors_by_epsilon": {str(eps): {
                  "max_absolute_error": max(r["approx_error"] for r in chains if r["epsilon"] == eps),
                  "max_relative_error": max(r["approx_relative_error"] for r in chains if r["epsilon"] == eps),
                  "absolute_bound": 2. * eps / 9., "relative_bound": eps / 3.} for eps in epsilons}}
    return result


def verify_exact_replication():
    """Verify exact output preservation for the dimer-pool construction (Example 5.3)."""
    rows = []
    for n_aux in (1, 2, 8, 16):
        count = n_aux + 1
        for m in (.01, .1, 1., 10., 100.):
            x = 2. * m / (1. + np.sqrt(1. + 8. * m))
            eq = np.r_[x, np.repeat(x * x / count, count)]
            def rhs(t, state):
                fluxes = state[0]**2 / count - state[1:]
                return np.r_[-2. * sum(fluxes), fluxes]
            out, diag, _ = integrate(rhs, np.r_[m, np.zeros(count)], np.r_[1., np.repeat(2., count)][None, :], eq)
            rows.append({"auxiliary_species": n_aux, "M": m, "x_ode": out[0], "x_exact": x, **diag})
    save_csv("exact_dimer_replication_check.csv", rows)
    return summarize(rows)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    summary = {"environment": {"python": platform.python_version(), "numpy": np.__version__,
                               "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
               "method": "Radau", "rtol": RTOL, "atol": ATOL,
               "experiment1": experiment_binding(), "experiment2": experiment_trimer(),
               "exact_dimer_replication": verify_exact_replication()}
    summary["runtime_seconds"] = time.perf_counter() - started
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    def latex_number(x):
        mantissa, exponent = ("%.2e" % x).split("e")
        return mantissa + r"\times10^{" + str(int(exponent)) + "}"
    numbers = {"BindingNumericalError": summary["experiment1"]["ode_error"],
               "TrimerNumericalError": max(summary["experiment2"]["original"]["ode_error"], summary["experiment2"]["chains"]["ode_error"]),
               "ConservationDrift": max(summary["experiment1"]["relative_mass_drift"], summary["experiment2"]["original"]["relative_mass_drift"], summary["experiment2"]["chains"]["relative_mass_drift"]),
               "SolverCrosscheckError": max(c["Radau_BDF_max_difference"] for c in summary["experiment2"]["solver_crosscheck"])}
    (ROOT / "simulation_metrics.tex").write_text("% Numerical diagnostics produced by run_simulations.py\n" + "\n".join(
        "\\newcommand{\\" + key + "}{" + latex_number(value) + "}" for key, value in numbers.items()) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        experiment_binding(reuse_data=True)
        experiment_trimer(reuse_data=True)
    else:
        main()
