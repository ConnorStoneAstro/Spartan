import caskade as ck
from spartan.cosmology import Cosmology


class Prior_specz_AB(ck.Module):
    def __init__(
        self, cosmology: Cosmology, alpha: ck.Param, beta: ck.Param, M0: ck.Param, Mstd: ck.Param
    ):
        super().__init__()
        self.cosmology = cosmology
        self.alpha = alpha
        self.beta = beta
        self.M0 = M0
        self.Mstd = Mstd

    @ck.forward
    def log_prior(self, alpha, beta, M0, Mstd):
        logp = 0.0

        logp = logp - 0.5 * ((alpha - 0.17) / 1.0) ** 2
        logp = logp - 0.5 * ((beta - 3.12) / 1.0) ** 2
        logp = logp - 0.5 * ((M0 - (-19.3)) / 0.001) ** 2
        logp = logp - 0.5 * ((Mstd - 0.1) / 0.01) ** 2
        logp = logp - 0.5 * ((self.cosmology.Omega_m.value - 0.3) / 0.1) ** 2
        logp = logp - 0.5 * ((self.cosmology.w0.value - (-1)) / 0.3) ** 2
        logp = logp - 0.5 * ((self.cosmology.wa.value - 0.0) / 0.1) ** 2
        return logp
