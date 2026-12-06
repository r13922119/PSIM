#!/usr/bin/env python3
"""Step 1b: first-order crossing condition when class priors are unequal (trainable intercept), by 1-D quadrature.

r ~ pi_p N(m,1) + (1-pi_p) N(-m,1); eta = 2 m r + L, L = log(pi_p / (1 - pi_p)) (true log-odds; model well specified).
q(r) = sigma'(eta) tanh(eta/2) (the penalty-gradient weight); H2 = E[sigma'(eta) [1, r][1, r]^T].
(db, dc_par) = (lam/2) H2^{-1} [E q s_bar, E q s_bar r],  s_bar = C2 r^2 + C1 r + C0.
dg(r_tau) = db + dc_par r_tau = alpha C2 + beta C1 + gamma C0  (linear in C).
Over the feasible cone {C1^2 <= 4 C2 C0}: a negative dg exists iff alpha < 0, gamma < 0, or beta^2 > alpha gamma.
Also reports kappa_needed = sqrt(alpha gamma) / |beta|: the frozen branch must reach |C1| / (2 sqrt(C2 C0)) > kappa_needed.
"""
import numpy as np
from scipy import integrate, stats, optimize

def coeffs(m, pip, asr):
    L = np.log(pip / (1 - pip))
    dens = lambda r: pip * stats.norm.pdf(r - m) + (1 - pip) * stats.norm.pdf(r + m)
    sp = lambda r: 1 / (4 * np.cosh((2 * m * r + L) / 2) ** 2)
    q = lambda r: sp(r) * np.tanh((2 * m * r + L) / 2)
    I = lambda f: integrate.quad(lambda r: f(r) * dens(r), -30, 30, limit=400)[0]
    H2 = np.array([[I(sp), I(lambda r: sp(r) * r)], [I(lambda r: sp(r) * r), I(lambda r: sp(r) * r * r)]])
    Hi = np.linalg.inv(H2)
    # gradient vectors for each C component: s_bar basis r^2, r, 1
    out = []
    for k in (2, 1, 0):
        v = np.array([I(lambda r: q(r) * r ** k), I(lambda r: q(r) * r ** (k + 1))])
        out.append(Hi @ v)
    # threshold on positives: ASR = P(eta <= tau | +) = Phi(r_tau - m)
    rt = m + stats.norm.ppf(asr)
    a, b, g = [o[0] + o[1] * rt for o in out]
    return a, b, g, rt

m = 1.645
print("m = 1.645 (Bayes err 5% at equal priors). dg(r_tau) = alpha C2 + beta C1 + gamma C0 (units lam/2).")
print("pi_+ | baseline ASR | alpha   beta    gamma  | crossing possible? | kappa needed (= |C1|/(2 sqrt(C2 C0)) the frozen branch must exceed)")
for pip in (0.5, 0.4, 0.3, 0.2, 0.1):
    for asr in (0.2, 0.5, 0.8):
        a, b, g, rt = coeffs(m, pip, asr)
        poss = (a < 0) or (g < 0) or (b * b > a * g)
        kap = np.sqrt(max(a * g, 0)) / abs(b) if b != 0 else np.inf
        print(f"{pip:4.2f} | {100*asr:5.0f}%       | {a:+.4f} {b:+.4f} {g:+.4f} | {str(poss):5s} | {kap:.3f}")
