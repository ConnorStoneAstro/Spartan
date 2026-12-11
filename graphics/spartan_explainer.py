import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import jax
import jax.numpy as jnp
import cosmographi as cg
import numpy as np

COL = {
    "selected": "tab:green",
    "not_selected": "tab:red",
    "fiducial": "tab:orange",
    "proposal": "tab:blue",
}


def generate_samples(
    Nsim, Mmean, Mstd, m_threshold, m_std, z_std, z_max, Omega_m, w0, wa=0.0, key=None
):
    cosmology = cg.Cosmology()
    cosmology.Omega_m = Omega_m
    cosmology.w0 = w0
    cosmology.wa = wa
    rateIa = cg.rates.RateConst(cosmology, r=1, z_min=0.0, z_max=z_max, name="rateIa")

    # Sample true redshifts
    # --------------------------------------------------------------------
    key, subkey = jax.random.split(key)
    z_true = rateIa.sample_z(subkey, Nsim)

    # Compute true distance modulus
    # --------------------------------------------------------------------
    DL = jax.jit(jax.vmap(cosmology.luminosity_distance))(z_true)
    mu_true = 5 * jnp.log10(DL) - 5

    # Sample true absolute magnitudes
    # --------------------------------------------------------------------
    key, subkey = jax.random.split(key)
    M_true = jax.random.normal(subkey, shape=(Nsim,)) * Mstd + Mmean

    # Compute true apparent magnitudes
    # --------------------------------------------------------------------
    m_true = mu_true + M_true

    # Generate noised values with noise
    # --------------------------------------------------------------------
    key, subkey = jax.random.split(key)
    z_noise = z_true + jax.random.normal(subkey, shape=(Nsim,)) * z_std
    key, subkey = jax.random.split(key)
    m_noise = m_true + jax.random.normal(subkey, shape=(Nsim,)) * m_std

    # Apply detection threshold
    # --------------------------------------------------------------------
    select = m_noise < m_threshold
    z_sel = z_noise[select]
    m_sel = m_noise[select]

    return {
        "z_true": z_true,
        "mu_true": mu_true,
        "m_true": m_true,
        "M_true": M_true,
        "Mmean": Mmean,
        "z_noise": z_noise,
        "m_noise": m_noise,
        "z_sel": z_sel,
        "m_sel": m_sel,
        "select": select,
        "Mstd": Mstd,
        "Omega_m": Omega_m,
        "w0": w0,
        "wa": wa,
    }


def importance_weights(samples, Omega_m, w0, wa=0.0):
    # Compute the distance modulus for the new cosmology
    cosmo_new = cg.Cosmology()
    cosmo_new.Omega_m = Omega_m
    cosmo_new.w0 = w0
    cosmo_new.wa = wa

    DL_new = jax.jit(jax.vmap(cosmo_new.luminosity_distance))(samples["z_true"])
    mu_new = 5 * jnp.log10(DL_new) - 5

    # Compute the importance weights
    weights_denom = -0.5 * (samples["M_true"] - samples["Mmean"]) ** 2 / samples["Mstd"] ** 2
    weights_numer = (
        -0.5 * (samples["mu_true"] - mu_new + samples["M_true"] - samples["Mmean"]) ** 2 / 0.1**2
    )

    return jnp.exp(weights_numer - weights_denom), mu_new


def main():
    # Build a 2x3 parent grid where upper-middle is split into selected/not-selected examples.
    fig = plt.figure(figsize=(12, 8), constrained_layout=True)

    parent = fig.add_gridspec(
        nrows=2,
        ncols=3,
        width_ratios=[1.0, 1.0, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.05,
        hspace=0.0,
    )

    # Main-level panels.
    ax_ul = fig.add_subplot(parent[0, 0])
    ax_ur = fig.add_subplot(parent[0, 2])
    ax_ll = fig.add_subplot(parent[1, 0])
    ax_lm = fig.add_subplot(parent[1, 1])
    ax_lr = fig.add_subplot(parent[1, 2])

    # Upper-middle panel split into a nested 2x1 grid.
    nested_um = parent[0, 1].subgridspec(
        nrows=2,
        ncols=1,
        wspace=0.04,
        hspace=0.04,
    )
    ax_ur_00 = fig.add_subplot(nested_um[0, 0])
    ax_ur_10 = fig.add_subplot(nested_um[1, 0])

    # Upper left figure
    # ----------------------------------------------------------------
    print("sims")
    sims = generate_samples(
        Nsim=10000,
        Mmean=-19.3,
        Mstd=0.5,
        m_threshold=-4,
        m_std=0.1,
        z_std=0.001,
        z_max=3.0,
        Omega_m=0.3,
        w0=-1.0,
        wa=0.0,
        key=jax.random.PRNGKey(42),
    )
    show_frac = 0.1
    show = np.random.rand(sims["z_true"].shape[0]) < show_frac
    xlims = (jnp.min(sims["z_true"]), jnp.max(sims["z_true"]))
    ylims = (jnp.min(sims["m_true"]), jnp.max(sims["m_true"]))
    ax_ul.scatter(
        sims["z_true"][show], sims["m_true"][show], s=5, c="k", linewidth=0, label="simulated SNe"
    )
    ax_ul.plot(
        jnp.sort(sims["z_true"]),
        sims["Mmean"] + sims["mu_true"][jnp.argsort(sims["z_true"])],
        c=COL["fiducial"],
        linestyle="--",
        lw=2,
        label="fiducial model",
    )
    ax_ul.set_xlim(xlims)
    ax_ul.set_ylim(ylims)
    ax_ul.set_xlabel("True redshift ($z_\\mathrm{true}$)")
    ax_ul.set_ylabel("True apparent magnitude ($m_\\mathrm{true}$)")
    ax_ul.legend(frameon=False, loc="upper left")
    ax_ul.set_title("Fiducial Sample: $D_i \\sim P(D_i|\\Omega^*)$")

    # Upper middle figure
    # ----------------------------------------------------------------
    # (Now occupied by two stacked subpanels.)

    # add lines connecting selected samples
    sim_points = []
    connect_ax = []
    connect_ax.append(ax_ur_00)
    sim_points.append(
        (sims["z_true"][~sims["select"] & show][0], sims["m_true"][~sims["select"] & show][0])
    )
    connect_ax.append(ax_ur_10)
    sim_points.append(
        (sims["z_true"][sims["select"] & show][0], sims["m_true"][sims["select"] & show][0])
    )
    for sim, ax_lc in zip(sim_points, connect_ax):
        connector = ConnectionPatch(
            xyA=sim,
            coordsA=ax_ul.transData,
            xyB=(0.0, 0.95),
            coordsB=ax_lc.transAxes,
            color="white",
            linestyle="-",
            lw=3,
            # alpha=0.5,
            clip_on=False,
            # zorder=10,
        )
        fig.add_artist(connector)
        connector = ConnectionPatch(
            xyA=sim,
            coordsA=ax_ul.transData,
            xyB=(0.0, 0.95),
            coordsB=ax_lc.transAxes,
            color="tab:gray",
            linestyle="--",
            lw=1.5,
            # alpha=0.5,
            clip_on=False,
            # zorder=10,
        )
        fig.add_artist(connector)

    # Upper right figures
    # ----------------------------------------------------------------
    print("Selection examples")
    x = np.linspace(-1, 1, 7)
    np.random.seed(43)
    for subax, scale in zip([ax_ur_00, ax_ur_10], [0.8, 1.4]):
        subax.errorbar(
            x,
            scale * np.exp(-0.5 * x**2 / 0.5**2) + np.random.normal(scale=0.2, size=len(x)),
            yerr=0.2,
            fmt="o",
            c=COL["selected"] if scale > 1 else COL["not_selected"],
            label="light curve",
        )
        subax.axhline(1.0, linestyle="--", c="grey", label="Detection threshold")
        subax.set_xlim([-1.05, 1.05])
        subax.set_ylim([0, 3])
        subax.set_xticks([])
        subax.set_yticks([])
        if scale < 1:
            subax.legend(frameon=False, loc="upper left")
    ax_ur_00.set_title("Not selected: $\\mathbb{S}_i = 0$")
    ax_ur_10.set_title("Selected: $\\mathbb{S}_i = 1$")

    # Upper right figure
    # ----------------------------------------------------------------
    print("Selected and not selected sims")
    ax_ur.scatter(
        sims["z_true"][~sims["select"] & show],
        sims["m_true"][~sims["select"] & show],
        s=5,
        c=COL["not_selected"],
        linewidth=0,
        label="Not selected",
    )
    ax_ur.scatter(
        sims["z_true"][sims["select"] & show],
        sims["m_true"][sims["select"] & show],
        s=5,
        c=COL["selected"],
        linewidth=0,
        label="Selected",
    )
    ax_ur.plot(
        jnp.sort(sims["z_true"]),
        sims["Mmean"] + sims["mu_true"][jnp.argsort(sims["z_true"])],
        c=COL["fiducial"],
        linestyle="--",
        lw=2,
    )
    ax_ur.set_xlim(xlims)
    ax_ur.set_ylim(ylims)
    ax_ur.set_xlabel("True redshift ($z_\\mathrm{true}$)")
    ax_ur.set_ylabel("True apparent magnitude ($m_\\mathrm{true}$)")
    ax_ur.set_title("Selection: $P(\\mathbb{S}_i|D_i)$")
    ax_ur.legend(frameon=False, markerscale=2)

    # Lower left figure
    # ----------------------------------------------------------------
    print("weight calculation")
    Om_ref = 0.36
    w0_ref = -0.8
    z_ref = 1.3
    M_scan = jnp.linspace(sims["Mmean"] - 1.0, sims["Mmean"] + 1.4, 500)

    cosmo_fid = cg.Cosmology()
    cosmo_fid.Omega_m = sims["Omega_m"]
    cosmo_fid.w0 = sims["w0"]
    cosmo_fid.wa = sims["wa"]

    cosmo_new = cg.Cosmology()
    cosmo_new.Omega_m = Om_ref
    cosmo_new.w0 = w0_ref
    cosmo_new.wa = 0.0
    mu_ref_fid = 5 * jnp.log10(cosmo_fid.luminosity_distance(z_ref)) - 5
    mu_ref_new = 5 * jnp.log10(cosmo_new.luminosity_distance(z_ref)) - 5
    M_implied_new = M_scan + mu_ref_fid - mu_ref_new

    fid_gaussian = jax.scipy.stats.norm.pdf(M_scan, loc=sims["Mmean"], scale=sims["Mstd"])
    new_gaussian = jax.scipy.stats.norm.pdf(M_implied_new, loc=sims["Mmean"], scale=0.1)
    weight_curve = new_gaussian / fid_gaussian
    print(jnp.max(weight_curve))
    ax_ll.plot(
        M_scan,
        fid_gaussian,  # / jnp.max(fid_gaussian),
        c=COL["fiducial"],
        lw=2,
        label="Fiducial $M$ dist",
    )
    ax_ll.plot(
        M_scan,
        new_gaussian,  # / jnp.max(new_gaussian),
        c=COL["proposal"],
        lw=2,
        label="Proposal $M$ dist",
    )
    ax_ll.plot(
        M_scan,
        weight_curve,  # / jnp.max(weight_curve),
        c="k",
        lw=2,
        linestyle="--",
        label="Importance weight",
    )
    ax_ll.set_xlim(M_scan[0], M_scan[-1])
    # ax_ll.set_ylim(-0.05, 1.3)
    ax_ll.invert_xaxis()
    ax_ll.set_xlabel("True absolute magnitude ($M_\\mathrm{true}$)")
    ax_ll.set_ylabel("Density or Weight")
    ax_ll.set_title("Importance Weight at $z_\\mathrm{true}=1.3$")
    ax_ll.legend(frameon=False, loc="upper left")

    # Lower middle figure
    # ----------------------------------------------------------------
    print("importance weights")
    weights, mu_new = importance_weights(sims, Omega_m=Om_ref, w0=w0_ref, wa=0.0)
    weights = weights[sims["select"] & show]
    weights = weights / jnp.max(weights)  # Normalize weights for plotting
    ax_lm.scatter(
        sims["z_true"][sims["select"] & show],
        sims["m_true"][sims["select"] & show],
        s=5,
        alpha=(weights + 0.2) / 1.2,
        c=COL["selected"],
        linewidth=0,
    )
    ax_lm.plot(
        jnp.sort(sims["z_true"]),
        sims["Mmean"] + sims["mu_true"][jnp.argsort(sims["z_true"])],
        c=COL["fiducial"],
        linestyle="--",
        lw=2,
    )
    ax_lm.plot(
        jnp.sort(sims["z_true"]),
        sims["Mmean"] + mu_new[jnp.argsort(sims["z_true"])],
        c=COL["proposal"],
        lw=2,
    )
    ax_lm.set_xlim(xlims)
    ax_lm.set_ylim(ylims)
    ax_lm.set_xlabel("True redshift ($z_\\mathrm{true}$)")
    ax_lm.set_ylabel("True apparent magnitude ($m_\\mathrm{true}$)")
    ax_lm.set_title("Importance Weights: $\\frac{P(D_i|\\Omega)}{P(D_i|\\Omega^*)}$")

    # Lower right figure
    # ----------------------------------------------------------------
    print("Heatmap")
    Om, W0 = jnp.meshgrid(jnp.linspace(0.2, 0.4, 100), jnp.linspace(-1.3, -0.7, 100))

    # Z = jax.vmap(lambda om, w0: jnp.sum(importance_weights(sims, Omega_m=om, w0=w0)[0]))(
    #     Om.ravel(), W0.ravel()
    # )
    def selection_probability(om, w0):
        weights = importance_weights(sims, Omega_m=om, w0=w0)[0]
        weights = weights * (sims["Mstd"] / 0.1)
        return jnp.mean(jnp.where(sims["select"], weights, 0.0))

    Z = jax.vmap(selection_probability)(Om.ravel(), W0.ravel())
    Z = Z.reshape(Om.shape)
    ax_lr.contourf(
        Om,
        W0,
        Z,
        levels=25,
        cmap="Greys_r",  # vmin=jnp.quantile(Z, 0.05), vmax=jnp.quantile(Z, 0.9)
    )
    ax_lr.scatter(0.3, -1.0, c=COL["fiducial"], marker="*", s=125)
    ax_lr.scatter(Om_ref, w0_ref, c=COL["proposal"], marker="o", s=100, zorder=21)

    # Connect the lower-middle panel to the corresponding blue point in parameter space.
    blue_point = (Om_ref, w0_ref)
    for corner in [(1.0, 0.0), (1.0, 1.0)]:
        connector = ConnectionPatch(
            xyA=corner,
            coordsA=ax_lm.transAxes,
            xyB=blue_point,
            coordsB=ax_lr.transData,
            color="tab:gray",
            linestyle="--",
            lw=1.5,
            # alpha=0.5,
            clip_on=False,
            zorder=11,
        )
        fig.add_artist(connector)

    ax_lr.set_xlabel("Omega_m")
    ax_lr.set_ylabel("w0")
    ax_lr.set_title("Marginal Selection Probability: $P(\\mathbb{S}|\\Omega)$")

    # Constrained layout plus per-axis titles can make stacked subpanels slightly taller.
    # Squish all top-row subpanels so their top/bottom align with the top-left panel.
    fig.canvas.draw()
    ur_axes = [ax_ur_00, ax_ur_10]
    top_ref = ax_ul.get_position()
    ur_y0 = min(ax.get_position().y0 for ax in ur_axes)
    ur_y1 = max(ax.get_position().y1 for ax in ur_axes)

    target_y0 = top_ref.y0
    target_y1 = top_ref.y1
    current_h = ur_y1 - ur_y0
    target_h = target_y1 - target_y0

    # Affine remap each nested axis y-position into the target vertical span.
    if current_h > 0:
        yscale = target_h / current_h
        for ax in ur_axes:
            pos = ax.get_position()
            new_y0 = target_y0 + (pos.y0 - ur_y0) * yscale
            new_h = pos.height * yscale
            ax.set_position([pos.x0, new_y0, pos.width, new_h])

    plt.savefig("spartan_explainer.pdf", bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
