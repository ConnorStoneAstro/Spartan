import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular


def mala_sampler(
    key,  # jax.random.key(seed)
    initial_state,  # (num_chains, D)
    log_prob,  # single point: (D,) -> scalar; batching and gradient are derived
    num_samples,
    epsilon,
    mass_matrix,  # covariance, (D, D)
):
    """Returns samples (num_samples, num_chains, D), logps (num_samples, num_chains), and accepts (num_samples, num_chains)."""
    x0 = jnp.asarray(initial_state)
    mass = jnp.asarray(mass_matrix, dtype=x0.dtype)
    L = jnp.linalg.cholesky(mass)
    value_and_grad = jax.value_and_grad(log_prob)

    def chain_step(state, key):  # one chain, one step
        x, logp, grad = state
        k_noise, k_accept = jax.random.split(key)

        z = jax.random.normal(k_noise, x.shape, x.dtype)
        mu = 0.5 * epsilon**2 * mass @ grad
        x_prop = x + mu + epsilon * L @ z

        logp_prop, grad_prop = value_and_grad(x_prop)
        mu_prop = 0.5 * epsilon**2 * mass @ grad_prop

        # log q(x'|x) = -0.5 |z|^2 exactly; log q(x|x') = -0.5 |r|^2 with r = L^-1 d / eps
        r = solve_triangular(L, x - x_prop - mu_prop, lower=True) / epsilon
        log_alpha = logp_prop - logp + 0.5 * (z @ z - r @ r)

        accept = jnp.log(jax.random.uniform(k_accept)) < log_alpha  # NaN -> reject
        state = jax.tree.map(
            lambda new, old: jnp.where(accept, new, old),
            (x_prop, logp_prop, grad_prop),
            state,
        )
        return state, accept

    def step(state, key):  # all chains, one step
        state, accept = jax.vmap(chain_step)(state, jax.random.split(key, x0.shape[0]))
        return state, (state[0], state[1], accept)

    init = (x0, *jax.vmap(value_and_grad)(x0))
    _, (samples, logps, accepts) = jax.lax.scan(step, init, jax.random.split(key, num_samples))
    return samples, logps, accepts


if __name__ == "__main__":
    # Self-check: correlated Gaussian target, recover its mean and covariance.
    cov = jnp.array([[1.0, 0.8], [0.8, 2.0]])
    prec = jnp.linalg.inv(cov)
    samples, logps, accepts = mala_sampler(
        jax.random.key(0),
        jnp.zeros((64, 2)),
        lambda x: -0.5 * x @ prec @ x,
        num_samples=3000,
        epsilon=0.9,
        mass_matrix=cov,
    )
    flat = samples[500:].reshape(-1, 2)
    print("acceptance:", accepts.mean(), "\ncov:\n", jnp.cov(flat.T), "\nlogps:\n", logps.mean())
    assert samples.shape == (3000, 64, 2)
    assert 0.3 < accepts.mean() < 0.99
    assert jnp.allclose(flat.mean(0), 0.0, atol=0.05)
    assert jnp.allclose(jnp.cov(flat.T), cov, atol=0.08)
    print("ok")
