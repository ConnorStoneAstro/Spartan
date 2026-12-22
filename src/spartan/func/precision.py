"""
Sums that keep their rounding error, so that 32-bit floats give totals as accurate as 64-bit.

A total is carried as a pair ``(hi, lo)`` of floats of the working precision whose exact sum
is the total: ``hi`` is the float nearest to it and ``lo`` what that float could not hold.
Every addition is a TwoSum (Knuth), which returns the rounded sum and its rounding error
exactly, so the pair does not depend on the order of the additions (which differs between a
CPU and a GPU).

Gradients: ``hi`` has the gradient of the plain sum and ``lo`` has none; nothing
differentiates through the TwoSums.

Follows the double-float sums of novamac (github.com/ConnorStoneAstro/novamac, issue 2).
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

STEP = 4096  # 2^12: two factors of at most 12 bits have a product that a 32-bit float holds


def two_sum(a, b):
    """``a + b`` as ``(hi, lo)``, where ``hi + lo`` is exactly the sum (Knuth's TwoSum)."""
    # lo is zero in exact arithmetic: the barriers keep a compiler that reorders
    # floating-point operations from removing it
    hi = jax.lax.optimization_barrier(a + b)
    b_part = jax.lax.optimization_barrier(hi - a)
    return hi, (a - (hi - b_part)) + (b - b_part)


def split(value, dtype):
    """A Python or numpy float (64-bit) as a ``(hi, lo)`` pair of ``dtype``."""
    hi = np.asarray(value, dtype)
    return hi, np.asarray(value - np.float64(hi), dtype)


def precise_sum(x):
    """Sum of a 1D array as ``(hi, lo)``, by a balanced tree of TwoSums."""
    plain = jnp.sum(x)
    n = x.shape[0]
    hi = jnp.pad(jax.lax.stop_gradient(x), (0, (1 << (n - 1).bit_length()) - n))
    lo = jnp.zeros((), x.dtype)
    while hi.shape[0] > 1:
        hi, error = two_sum(hi[0::2], hi[1::2])
        lo = lo + jnp.sum(error)
    hi, lo = two_sum(hi[0], lo)
    # hi with the gradient of the plain sum: the difference added is exactly zero
    return hi + jax.lax.optimization_barrier(plain - jax.lax.stop_gradient(plain)), lo


def precise_logsumexp(x):
    """
    ``logsumexp`` of a 1D array as ``(q, r)`` with ``q + r`` the result: ``q`` is a multiple
    of 1/4096 and ``r`` is of order 1e-4, which a float holds to far smaller absolute error
    than it could hold ``q + r``. Meant for results that get multiplied by a large number.
    """
    q = jax.lax.stop_gradient(jnp.round(logsumexp(x) * STEP) / STEP)
    hi, lo = precise_sum(jnp.exp(x - q))  # hi is within 1e-3 of one, so hi - 1 is exact
    return q, jnp.log1p((hi - 1) + lo)


def exact_products(n, q):
    """
    ``n * q`` as four products whose sum is the result and that are each exact in 32-bit
    floats, for a whole number ``0 <= n < 2^24`` and ``q`` a multiple of 1/4096 below 4096.
    """
    whole = jnp.round(q)
    return [m * p for m in (n - n % STEP, n % STEP) for p in (whole, q - whole)]
