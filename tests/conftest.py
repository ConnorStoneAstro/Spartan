import os

# spartan is written against JAX, and caskade picks its backend when it is first imported.
os.environ["CASKADE_BACKEND"] = "jax"

import jax  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")  # no windows from the plotting tests

# 64-bit so that comparisons against reference codes test the formulae, not float32 round-off.
jax.config.update("jax_enable_x64", True)
