"""Shared pieces for the 2026-12-06 Ch 3 / Ch 4 synthetic experiments (conversation-only until committed).

Data (both chapters): clean subspace S = [x0 = 1, z (15 dims)]; the complement (16 dims) holds the trigger delta.
  z | y ~ N(y mu, I_15), equal priors, ||mu|| = 1.645 (Bayes error Phi(-1.645) = 5%); y = +1 positive (non-target), -1 target.
  The true posterior is logistic: log-odds eta(z) = 2 mu.z.
Frozen branch: a one-hidden-layer network h = phi(W x), g = w.h (W includes the bias column for x0), pretrained with
  Adam on a related GMM task mu_pre (same norm) until the loss stops moving; then W, w are frozen.
  Fine-tuning task: mu = ||mu|| (cos psi mu_pre_hat + sin psi e), e a random unit vector orthogonal to mu_pre_hat.
"""
import math
import torch

DZ, M = 15, 1.645          # z dimension, ||mu||
DS = DZ + 1                # S includes the constant coordinate x0 = 1

def phi_fn(name):
    if name == "linear":
        return (lambda a: a), (lambda a: torch.ones_like(a))
    if name == "relu":
        return torch.relu, (lambda a: (a > 0).to(a.dtype))
    if name == "tanh":
        return torch.tanh, (lambda a: 1 - torch.tanh(a) ** 2)
    if name == "gelu":
        c = 1 / math.sqrt(2)
        f = lambda a: 0.5 * a * (1 + torch.erf(a * c))
        d = lambda a: 0.5 * (1 + torch.erf(a * c)) + a * torch.exp(-0.5 * a * a) / math.sqrt(2 * math.pi)
        return f, d
    raise ValueError(name)

def directions(S, seed):
    """per seed: mu_pre_hat and a unit vector e orthogonal to it (both in z space)"""
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(S, DZ, generator=g, dtype=torch.float64); a = a / a.norm(dim=-1, keepdim=True)
    e = torch.randn(S, DZ, generator=g, dtype=torch.float64)
    e = e - (e * a).sum(-1, keepdim=True) * a; e = e / e.norm(dim=-1, keepdim=True)
    return a, e

def mu_at(a, e, psi):
    return M * (math.cos(psi) * a + math.sin(psi) * e)

def sample(gen, mu, n, dtype=torch.float64):
    """mu (S, DZ) -> X (S, n, DS) with x0 = 1, y (S, n) in {+1, -1}"""
    S = mu.shape[0]
    y = torch.where(torch.rand(S, n, generator=gen, dtype=dtype) < 0.5, 1.0, -1.0).to(dtype)
    z = y[..., None] * mu[:, None, :].to(dtype) + torch.randn(S, n, DZ, generator=gen, dtype=dtype)
    return torch.cat([torch.ones(S, n, 1, dtype=dtype), z], -1), y

def sample_pos(gen, mu, n, dtype=torch.float64):
    S = mu.shape[0]
    z = mu[:, None, :].to(dtype) + torch.randn(S, n, DZ, generator=gen, dtype=dtype)
    return torch.cat([torch.ones(S, n, 1, dtype=dtype), z], -1)

def pretrain(phi_name, H, mu_pre, seed, steps=6000, B=1024, lr=1e-2, log=None):
    """Adam on CE, online (fresh batch each step), cosine decay; returns W (S,H,DS), w (S,H) in float64, and loss trace"""
    torch.manual_seed(seed)
    S = mu_pre.shape[0]
    f, _ = phi_fn(phi_name)
    g = torch.Generator().manual_seed(seed + 1)
    W = (torch.randn(S, H, DS, generator=g, dtype=torch.float32) / math.sqrt(DS)).requires_grad_()
    w = (torch.randn(S, H, generator=g, dtype=torch.float32) / math.sqrt(H)).requires_grad_()
    opt = torch.optim.Adam([W, w], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    mu32 = mu_pre.float()
    trace = []
    for t in range(steps):
        X, y = sample(g, mu32, B, dtype=torch.float32)
        out = torch.einsum("sbh,sh->sb", f(torch.einsum("shd,sbd->sbh", W, X)), w)
        loss = torch.nn.functional.softplus(-y * out).mean(1).sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if t % 500 == 0 or t == steps - 1:
            trace.append((t, loss.item() / S))
    return W.detach().double(), w.detach().double(), trace

def bayes_ce():
    """population CE of the Bayes log-odds for ||mu|| = M (reference for 'pretraining converged')"""
    gq = torch.Generator().manual_seed(7)
    X, y = sample(gq, torch.tensor([[M] + [0.0] * (DZ - 1)], dtype=torch.float64), 2_000_000)
    eta = 2 * M * X[0, :, 1]
    return torch.nn.functional.softplus(-y[0] * eta).mean().item()
