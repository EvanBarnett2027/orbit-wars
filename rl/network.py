"""Policy/value network as plain parameter dicts + an xp-agnostic forward pass.

No framework: params are a flat dict {name: array}, which makes them
trivially saveable as .npz and runnable in pure NumPy on Kaggle. The
forward pass (`apply`) uses only ops shared by numpy and jax.numpy.
`init_params` is the one jax-only function (lazy import).

Architecture (see rl/README.md section 3.3):
  per-planet MLP -> masked mean+max pool + globals -> context
  -> pointer-attention target head, fraction head, value head.
"""

try:
    from .config import Config
except ImportError:          # flat layout inside the Kaggle submission tarball
    from config import Config

NEG = -1e9


def init_params(rng, cfg: Config) -> dict:
    import jax

    dp, dc, da = cfg.d_planet, cfg.d_context, cfg.d_attn
    n_in = 17
    n_glob = 8
    n_frac = len(cfg.fractions)
    ortho = jax.nn.initializers.orthogonal
    shapes = {
        "enc1_w": ((n_in, dp), 2.0**0.5), "enc2_w": ((dp, dp), 2.0**0.5),
        "ctx_w": ((2 * dp + n_glob, dc), 2.0**0.5),
        "q_w": ((dp + dc, da), 1.0), "k_w": ((dp, da), 1.0),
        "noop_w": ((dp + dc, 1), 0.01),
        "frac_w": ((dp + dc, n_frac), 0.01),
        "v1_w": ((dc, dp), 2.0**0.5), "v2_w": ((dp, 1), 1.0),
    }
    keys = jax.random.split(rng, len(shapes))
    params = {n: ortho(g)(k, s) for k, (n, (s, g)) in zip(keys, shapes.items())}
    for n in ("enc1", "enc2", "ctx", "q", "noop", "frac", "v1", "v2"):
        params[n + "_b"] = jax.numpy.zeros((shapes[n + "_w"][0][1],))
    return params


def apply(params, xp, pf, gf):
    """pf (..., P, 17), gf (..., 8) ->
    target logits (..., P, P+1), fraction logits (..., P, n_frac), value (...,).

    Works for any leading batch shape, in numpy or jax.numpy.
    """
    relu = lambda x: xp.maximum(x, 0.0)
    h = relu(pf @ params["enc1_w"] + params["enc1_b"])
    h = relu(h @ params["enc2_w"] + params["enc2_b"])          # (..., P, dp)

    ex = pf[..., 0:1]                                          # exists flag
    mean = xp.sum(h * ex, axis=-2) / xp.maximum(xp.sum(ex, axis=-2), 1.0)
    mx = xp.max(xp.where(ex > 0, h, NEG), axis=-2)
    c = relu(xp.concatenate([mean, mx, gf], axis=-1)
             @ params["ctx_w"] + params["ctx_b"])              # (..., dc)

    cb = xp.broadcast_to(c[..., None, :], h.shape[:-1] + c.shape[-1:])
    hc = xp.concatenate([h, cb], axis=-1)                      # (..., P, dp+dc)

    q = hc @ params["q_w"] + params["q_b"]
    k = h @ params["k_w"]
    scores = xp.einsum("...id,...jd->...ij", q, k) / (q.shape[-1] ** 0.5)
    noop = hc @ params["noop_w"] + params["noop_b"]            # (..., P, 1)
    tgt_logits = xp.concatenate([scores, noop], axis=-1)

    frac_logits = hc @ params["frac_w"] + params["frac_b"]
    v = relu(c @ params["v1_w"] + params["v1_b"]) @ params["v2_w"] + params["v2_b"]
    return tgt_logits, frac_logits, v[..., 0]


def mask_logits(xp, logits, mask):
    return xp.where(mask, logits, NEG)


def greedy_actions(xp, params, pf, gf, tgt_mask, src_mask):
    """Deterministic (argmax) action selection -- used at Kaggle inference."""
    tl, fl, _ = apply(params, xp, pf, gf)
    tgt = xp.argmax(mask_logits(xp, tl, tgt_mask), axis=-1)
    frac = xp.argmax(fl, axis=-1)
    n_planets = pf.shape[-2]
    tgt = xp.where(src_mask, tgt, n_planets)   # non-sources hold
    return tgt, frac
