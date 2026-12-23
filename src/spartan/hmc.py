import blackjax
import jax
import jax.numpy as jnp
from blackjax.adaptation.step_size import dual_averaging_adaptation
from blackjax.mcmc import hmc


def per_chain(x0, step_size, inverse_mass_matrix):
    """Step size as (num_chains,) and inverse mass matrix as (num_chains, D, D)."""
    C, D = x0.shape
    return (
        jnp.broadcast_to(jnp.asarray(step_size, x0.dtype), (C,)),
        jnp.broadcast_to(jnp.asarray(inverse_mass_matrix, x0.dtype), (C, D, D)),
    )


def hmc_sampler(
    key,  # jax.random.key(seed)
    initial_state,  # (num_chains, D)
    log_prob,  # single point: (D,) -> scalar; batching and gradient are derived
    num_samples,
    step_size,  # scalar, or one per chain
    inverse_mass_matrix,  # covariance of the target, (D, D) or one per chain
    num_integration_steps,
):
    """
    Hamiltonian Monte Carlo with blackjax, one independent chain per row of ``initial_state``.

    Returns samples (num_samples, num_chains, D), logps (num_samples, num_chains), and
    accepts (num_samples, num_chains).
    """
    x0 = jnp.asarray(initial_state)
    step_size, inverse_mass_matrix = per_chain(x0, step_size, inverse_mass_matrix)
    kernel = hmc.build_kernel()

    def one_chain(key, state, step_size, inverse_mass_matrix):
        return kernel(key, state, log_prob, step_size, inverse_mass_matrix, num_integration_steps)

    def step(state, key):  # all chains, one step
        state, info = jax.vmap(one_chain)(
            jax.random.split(key, x0.shape[0]), state, step_size, inverse_mass_matrix
        )
        return state, (state.position, state.logdensity, info.is_accepted)

    initial = jax.vmap(lambda x: hmc.init(x, log_prob))(x0)
    _, out = jax.lax.scan(step, initial, jax.random.split(key, num_samples))
    return out


def hmc_window_adaptation(
    key,
    initial_state,  # (num_chains, D)
    log_prob,
    num_steps,
    step_size,  # initial step size
    inverse_mass_matrix,  # initial covariance, (D, D) or one per chain
    num_integration_steps,
    target_acceptance_rate=0.9,
):
    """
    HMC burn-in that tunes the step size and a dense inverse mass matrix for each chain,
    with blackjax's window adaptation (Stan's), starting from ``inverse_mass_matrix``.

    The adaptation runs in coordinates in which the starting matrix is the identity: blackjax
    shrinks every covariance it estimates toward 1e-3 times the identity, which in the
    original coordinates would swamp a parameter known to 1e-4.

    Returns the burn-in chains as ``hmc_sampler`` does (samples, logps, accepts), then the
    tuned step sizes (num_chains,) and inverse mass matrices (num_chains, D, D).
    """
    x0 = jnp.asarray(initial_state)
    step_size, inverse_mass_matrix = per_chain(x0, step_size, inverse_mass_matrix)

    def one_chain(key, x0, step_size, L):
        warmup = blackjax.window_adaptation(
            blackjax.hmc,
            lambda z: log_prob(x0 + L @ z),
            is_mass_matrix_diagonal=False,
            initial_step_size=step_size,
            target_acceptance_rate=target_acceptance_rate,
            num_integration_steps=num_integration_steps,
        )
        (_, tuned), info = warmup.run(key, jnp.zeros_like(x0), num_steps)
        samples = x0 + info.state.position @ L.T
        matrix = L @ tuned["inverse_mass_matrix"] @ L.T
        return samples, info.state.logdensity, info.info.is_accepted, tuned["step_size"], matrix

    keys = jax.random.split(key, x0.shape[0])
    L = jnp.linalg.cholesky(inverse_mass_matrix)
    samples, logps, accepts, step_size, matrix = jax.vmap(one_chain)(keys, x0, step_size, L)
    chains_second = lambda a: jnp.swapaxes(a, 0, 1)
    return chains_second(samples), chains_second(logps), chains_second(accepts), step_size, matrix


def hmc_step_size_adaptation(
    key,
    initial_state,  # (num_chains, D)
    log_prob,
    num_steps,
    step_size,  # initial step size, scalar or one per chain
    inverse_mass_matrix,  # kept as given, (D, D) or one per chain
    num_integration_steps,
    target_acceptance_rate=0.9,
):
    """
    HMC burn-in that tunes only the step size of each chain (dual averaging, as in the last
    window of Stan's adaptation), for a mass matrix that did not come with one.

    Returns the chains as ``hmc_sampler`` does (samples, logps, accepts), then the tuned
    step sizes (num_chains,).
    """
    x0 = jnp.asarray(initial_state)
    step_size, inverse_mass_matrix = per_chain(x0, step_size, inverse_mass_matrix)
    kernel = hmc.build_kernel()
    init, update, final = dual_averaging_adaptation(target_acceptance_rate)

    def one_chain(key, x0, step_size, inverse_mass_matrix):
        def step(carry, key):
            state, tuning = carry
            state, info = kernel(
                key,
                state,
                log_prob,
                jnp.exp(tuning.log_step_size),
                inverse_mass_matrix,
                num_integration_steps,
            )
            tuning = update(tuning, info.acceptance_rate)
            return (state, tuning), (state.position, state.logdensity, info.is_accepted)

        carry = (hmc.init(x0, log_prob), init(step_size))
        (_, tuning), out = jax.lax.scan(step, carry, jax.random.split(key, num_steps))
        return *out, final(tuning)

    keys = jax.random.split(key, x0.shape[0])
    samples, logps, accepts, step_size = jax.vmap(one_chain)(
        keys, x0, step_size, inverse_mass_matrix
    )
    chains_second = lambda a: jnp.swapaxes(a, 0, 1)
    return chains_second(samples), chains_second(logps), chains_second(accepts), step_size
