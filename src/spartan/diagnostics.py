"""Diagnostic plots for the dictionary returned by ``run_spartan``. Each returns the figure."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from corner import corner

COL = {
    "selected": "tab:green",
    "not_selected": "tab:red",
    "calibration": "tab:orange",
    "trial": "tab:purple",
    "proposal": "tab:blue",
}


def corner_plot(result, show_sys_cov=True):
    """
    Posterior of the sampled parameters. Blue lines mark the values the trial run was
    simulated with, ``result["truth"]``, when the run was given the trial's config; an
    axis is widened to hold its true value when the samples do not reach it.

    With ``show_sys_cov``, and if the run estimated it, the calibration
    systematic ``result["sys_cov"]`` is drawn in the bottom left of each panel:
    a bar spanning +/- 1 sigma on the diagonal, and the 1 sigma ellipse of the
    two parameters off it. The bar is as wide as the ellipses below it.
    """
    samples = np.asarray(result["samples"])
    D = samples.shape[2]
    flat, truth = samples.reshape(-1, D), result.get("truth")
    low, high = flat.min(0), flat.max(0)
    if truth is not None:  # widen each axis to hold its true value, with a margin beyond it
        margin = 0.05 * (high - low)
        low, high = np.minimum(low, truth - margin), np.maximum(high, truth + margin)
    fig = corner(flat, labels=result["param_names"], truths=truth, range=list(zip(low, high)))
    if not show_sys_cov or result["sys_cov"] is None:
        return fig

    cov = np.asarray(result["sys_cov"])
    sig = np.sqrt(np.diag(cov))
    axes = np.array(fig.axes).reshape(D, D)
    angle = np.linspace(0, 2 * np.pi, 100)
    circle = np.stack([np.cos(angle), np.sin(angle)])
    style = dict(color=COL["calibration"], scalex=False, scaley=False)

    def corner_of(lim):  # 5% in from the lower limit of an axis
        return lim[0] + 0.05 * (lim[1] - lim[0])

    for i in range(D):
        ax = axes[i, i]
        left = corner_of(ax.get_xlim())
        bar = ax.plot(
            [left, left + 2 * sig[i]], [0.05, 0.05], transform=ax.get_xaxis_transform(), **style
        )
        for j in range(i):  # the panel with parameter j on x and parameter i on y
            ax = axes[i, j]
            w, V = np.linalg.eigh(cov[np.ix_([j, i], [j, i])])
            x, y = V * np.sqrt(np.clip(w, 0, None)) @ circle
            ax.plot(
                corner_of(ax.get_xlim()) + sig[j] + x,
                corner_of(ax.get_ylim()) + sig[i] + y,
                **style,
            )
    fig.legend(bar, ["calibration systematic (1 sigma)"], loc="upper right")
    return fig


def chains_plot(result, show_burnin=False):
    """
    Trace of each sampled parameter and of the log posterior, one line per chain.

    With ``show_burnin`` the burn-in steps are drawn first, at negative step
    numbers, so that step 0 is the first kept sample.
    """
    traces = np.concatenate(
        [np.asarray(result["samples"]), np.asarray(result["logps"])[..., None]], axis=2
    )
    steps = np.arange(len(traces))
    if show_burnin:
        burnin = np.concatenate(
            [np.asarray(result["burnin_samples"]), np.asarray(result["burnin_logps"])[..., None]],
            axis=2,
        )
        traces = np.concatenate([burnin, traces])
        steps = np.arange(-len(burnin), len(steps))
    labels = [*result["param_names"], "log posterior"]
    fig, axes = plt.subplots(
        len(labels), 1, figsize=(8, 1.5 * len(labels)), sharex=True, constrained_layout=True
    )
    for ax, trace, label in zip(axes, np.moveaxis(traces, 2, 0), labels):
        ax.plot(steps, trace, linewidth=0.5)
        ax.set_ylabel(label)
        if show_burnin:
            ax.axvline(0, color="grey", linestyle=":")
    axes[0].set_title(f"acceptance rate {np.mean(result['accepts']):.2f}")
    axes[-1].set_xlabel("step")
    fig.align_ylabels(axes)
    return fig


def hubble_diagram(result, num_bins=10):
    """
    Hubble diagram of the calibration simulation, split by selection, with the trial sample.

    Top: standardised distance modulus against redshift. For the calibration
    supernovae this is the true ``mu + M_abs - M0``; for the trial supernovae it
    is ``fit_mB + alpha * fit_x1 - beta * fit_c - M0`` at the posterior mean
    alpha and beta. Bottom: mean residual from the calibration cosmology in
    ``num_bins`` redshift bins, with its standard error.
    """
    cal, trial, M0 = (
        result["calibration"],
        result["trial"],
        result["sim_config"]["population"]["M0"],
    )
    samples = np.asarray(result["samples"])
    mean = dict(zip(result["param_names"], samples.reshape(-1, samples.shape[2]).mean(0)))

    # ponytail: calibration cosmology read off the simulated supernovae, not recomputed
    z_line, mu_line = cal.sort_values("redshift")[["redshift", "true_mu"]].to_numpy().T
    trial_mu = (
        trial["fit_mB"] + mean["alpha"] * trial["fit_x1"] - mean["beta"] * trial["fit_c"] - M0
    )
    cal_resid = cal["true_M_abs"] - M0
    groups = [  # label, colour, redshift, residual from the calibration cosmology
        ("calibration, not selected", "not_selected", cal["redshift"], cal_resid, ~cal["selected"]),
        ("calibration, selected", "selected", cal["redshift"], cal_resid, cal["selected"]),
        (
            "trial",
            "trial",
            trial["redshift"],
            trial_mu - np.interp(trial["redshift"], z_line, mu_line),
            slice(None),
        ),
    ]

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, height_ratios=(2, 1), constrained_layout=True
    )
    top.plot(z_line, mu_line, color=COL["calibration"], label="calibration cosmology", zorder=3)
    bottom.axhline(0.0, color=COL["calibration"])
    bins = np.linspace(cal["redshift"].min(), cal["redshift"].max(), num_bins + 1)
    for label, colour, z, resid, keep in groups:
        z, resid = z[keep].to_numpy(), resid[keep].to_numpy()
        top.scatter(
            z,
            resid + np.interp(z, z_line, mu_line),
            s=3,
            linewidth=0,
            alpha=0.4,
            color=COL[colour],
            label=label,
            rasterized=True,
        )
        binned = pd.Series(resid).groupby(pd.cut(z, bins, include_lowest=True), observed=False)
        bottom.errorbar(
            0.5 * (bins[1:] + bins[:-1]),
            binned.mean(),
            yerr=binned.sem(),
            color=COL[colour],
            marker="o",
            markersize=4,
            capsize=2,
        )
    top.set_ylabel("standardised distance modulus [mag]")
    for handle in top.legend(markerscale=4).legend_handles:
        handle.set_alpha(1.0)
    bottom.set_ylabel("mean residual [mag]")
    bottom.set_xlabel("redshift")
    return fig
