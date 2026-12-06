#!/usr/bin/env python3
"""Step 1a: check the first-order algebra for Ch 3 (linear, CE) on a symmetric GMM by 1-D quadrature.

Setting: z | y ~ N(y mu, I), equal priors, eta = 2 mu.z, r = mu_hat.z, m = ||mu||.
Conditioned on r, the frozen noise energy is s_bar(r) = C2 r^2 + C1 r + C0 with C1^2 <= 4 C2 C0 (Cauchy-Schwarz).
nu(r) propto sigma'(2 m r) p(r) propto exp(-r^2/2) / cosh(m r)  (normalised).
K = E_nu[tanh(m r) r], M2 = E_nu[r^2], M3 = E_nu[tanh(m r) r^3].
First order (lambda -> 0) with a trainable intercept:
   (2/lambda) dg(r_tau) = C1 K + r_tau (C2 M3 + C0 K) / M2
Crossing (dg < 0) is possible at all only if r_tau < r_star = M2 sqrt(K / M3); baseline ASR = Phi(r_tau - m).
"""
import numpy as np
from scipy import integrate, stats

def moments(m):
    w = lambda r: np.exp(-r * r / 2) / np.cosh(m * r)
    Z = integrate.quad(w, -40, 40, limit=400)[0]
    K = integrate.quad(lambda r: w(r) * np.tanh(m * r) * r, -40, 40, limit=400)[0] / Z
    M2 = integrate.quad(lambda r: w(r) * r * r, -40, 40, limit=400)[0] / Z
    M3 = integrate.quad(lambda r: w(r) * np.tanh(m * r) * r ** 3, -40, 40, limit=400)[0] / Z
    return K, M2, M3

print("m = ||mu|| | Bayes err | K       M2      M3      | M3 >= K*M2 ? | r* = M2 sqrt(K/M3) | max baseline ASR where a crossing is possible = Phi(r* - m)")
for m in (0.5, 0.8, 1.0, 1.282, 1.645, 2.0):
    K, M2, M3 = moments(m)
    rstar = M2 * np.sqrt(K / M3)
    print(f"{m:9.3f} | {100*stats.norm.cdf(-m):8.1f}% | {K:.4f}  {M2:.4f}  {M3:.4f} | {str(M3 >= K * M2):5s} ({M3/(K*M2):.3f}) | {rstar:.4f} | {100*stats.norm.cdf(rstar - m):.2f}%")

# Gemini's bound at the 50% baseline (r_tau = m): bracket = (r_tau / M2) sqrt(M3/K) - 1 must be > 0 for "never crosses"
m = 1.645
K, M2, M3 = moments(m)
print(f"\nm = 1.645, r_tau = m (baseline ASR 50%): (r_tau/M2) sqrt(M3/K) = {(m / M2) * np.sqrt(M3 / K):.3f}  (> 1 means no crossing for any frozen branch)")

# brute-force check of the bound: random feasible (C2, C1, C0) incl. the CS-extreme, at several baseline ASR levels
rng = np.random.default_rng(0)
print("\nbrute force over 200k random feasible (C2, C1, C0) per baseline ASR (m = 1.645): share with dg(r_tau) < 0, and min of (2/lam) dg / C0")
for asr in (0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80):
    rt = m + stats.norm.ppf(asr)
    C2 = rng.uniform(0, 3, 200000); C0 = rng.uniform(0.01, 3, 200000)
    C1 = rng.uniform(-1, 1, 200000) * 2 * np.sqrt(C2 * C0)
    dg = C1 * K + rt * (C2 * M3 + C0 * K) / M2
    print(f"  baseline ASR {100*asr:4.0f}% (r_tau {rt:+.3f}): share dg<0 = {np.mean(dg < 0):.4f}; min dg/C0 = {np.min(dg / C0):+.4f}")
