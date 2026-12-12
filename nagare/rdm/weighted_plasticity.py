"""Experimental weighted RLS; original N8 and the production reference are unchanged.

The ordinary write minimizes a local quadratic centered at the retained row.
Confidence and memory receive the same observation weight. NOW keeps the core's
Euclidean overwrite, so a whole-history least-squares interpretation does not
hold across NOW writes. See theory D9 for the precise conditional guarantee.
"""
from __future__ import annotations

import torch
from torch import nn

from rdm.core import C_FLOOR, RLS_DELTA, Nagare


def weighted_rls(mean, covariance, key, target, weight):
    """Solve .5*(s-mean)' P^-1 (s-mean) + .5*w*(target-key's)^2.

    Leading dimensions broadcast; key/mean end in k, covariance in (k,k),
    target/weight omit k. Requires SPD covariance and nonnegative weight.
    Returns the minimizer and inverse updated precision, without mutation.
    """
    pk = (covariance @ key[..., None]).squeeze(-1)
    gain = weight[..., None] * pk / (1 + weight * (key * pk).sum(-1))[..., None]
    error = target - (mean * key).sum(-1)
    updated = mean + error[..., None] * gain
    posterior = covariance - gain[..., None] * pk[..., None, :]
    # Remove roundoff asymmetry, without changing the exact algebra.
    return updated, (posterior + posterior.transpose(-1, -2)) * .5


class WeightedNagare(Nagare):
    """N8w: post-retention residual and confidence-weighted ordinary writes.

    N8wf additionally forgets confidence via P_prior=P/lambda. Both are
    experiments, not registered production arms. No new learned parameters.
    """

    def __init__(self, *args, forget_confidence=False, weight_confidence=True,
                 residual_after_retention=True, **kwargs):
        super().__init__(*args, rls=True, key="input", **kwargs)
        self.forget_confidence = forget_confidence
        self.weight_confidence = weight_confidence
        self.residual_after_retention = residual_after_retention
        if self.protect:
            raise ValueError("Projection would invalidate the quadratic minimizer")

    def step(self, state, d, write=True, decay=True, rel=None, now_read=True,
             now_write=True, d_prev=None):
        z, old, previous, covariance = state
        # Reuse the unchanged activity/read/gate law, suppressing its plasticity.
        z1, _, _, _ = super().step(state, d, write=False, decay=False, rel=rel,
                                  now_read=now_read, now_write=False, d_prev=d_prev)
        if decay:
            shift = (d @ self.dw_lv + z @ self.dw_lu)[:, None] if self.dyn in (True, "lam") else 0
            retention = torch.sigmoid(self.lam_raw[None, :] + shift)
            retained = retention[..., None] * old
        else:
            retention = torch.ones_like(old[..., 0])
            retained = old
        if covariance is not None and self.forget_confidence and decay:
            covariance = covariance / retention[..., None, None]
        if not write:
            return z1, retained, d, covariance
        previous = torch.zeros_like(d) if previous is None else previous
        key = (self._sparse(previous) if self.key_active else previous)[:, self.nb]
        if covariance is None:
            covariance = torch.eye(self.deg, dtype=d.dtype, device=d.device).expand(
                d.shape[0], self.N, self.deg, self.deg) / RLS_DELTA
        weight = (torch.sigmoid(d @ self.dw_ev + z @ self.dw_eu + self.dw_eb)[:, None]
                  if self.dyn in (True, "eta") else torch.ones_like(d))
        center = retained if self.residual_after_retention else old
        fitted, covariance = weighted_rls(center, covariance, key, d,
                                        weight if self.weight_confidence else torch.ones_like(weight))
        increment = fitted - center
        updated = (fitted if self.weight_confidence and self.residual_after_retention else
                   retained + (increment if self.weight_confidence else weight[..., None] * increment))
        if self.now != "none" and now_write:
            cn = self.now_c[self.nb]
            gate = self.gate(z, d, rel, d_prev)
            target = z1 if self.recommit == "state" else torch.softmax(self.out(z1), -1) @ self.E[:self.n_val]
            if self.gated:
                error = target - self.mv(updated, self.now_c)
                rate = gate * torch.sigmoid(self.now_rate_raw) / cn.square().sum(1).clamp_min(C_FLOOR)
            else:
                error = target - self.mv(retained, self.now_c)
                rate = nn.functional.softplus(self.now_eta_raw) * gate / (1 + self.now_c.square().sum())
            updated = updated + (rate * error)[..., None] * cn
        return z1, updated, d, covariance
