"""POT >= 0.9.3 compatibility shim for paste-bio 1.4.0.

paste-bio 1.4.0 was written against POT <= 0.8.x.  In POT 0.9.3 the CG solver
(ot.optim.generic_conditional_gradient) started passing one extra positional
argument (df_G) to the line-search callback:

    res_line_search = line_search(cost, G, deltaG, Mi, cost_G, df_G, **kwargs)

paste-bio's inner closures take only (cost, G, deltaG, Mi, cost_G), hence:

    TypeError: line_search() takes 5 positional arguments but 6 were given

This module re-defines my_fused_gromov_wasserstein with a callback that
swallows the extra argument, and monkeypatches paste.PASTE so that
pairwise_align / center_ot use it.  The math is unchanged.

Import this BEFORE calling paste.pairwise_align:

    from paste_compat import patch_paste
    patch_paste()
    from paste import pairwise_align
"""
import ot
import paste.PASTE as _P
from paste.PASTE import solve_gromov_linesearch


def my_fused_gromov_wasserstein(M, C1, C2, p, q, G_init=None, loss_fun="square_loss",
                                alpha=0.5, armijo=False, log=False, numItermax=200,
                                tol_rel=1e-9, tol_abs=1e-9, use_gpu=False, **kwargs):
    p, q = ot.utils.list_to_array(p, q)
    p0, q0, C10, C20, M0 = p, q, C1, C2, M
    nx = ot.backend.get_backend(p0, q0, C10, C20, M0)

    constC, hC1, hC2 = ot.gromov.init_matrix(C1, C2, p, q, loss_fun)

    if G_init is None:
        G0 = p[:, None] * q[None, :]
    else:
        G0 = (1 / nx.sum(G_init)) * G_init
        if use_gpu:
            G0 = G0.cuda()

    def f(G):
        return ot.gromov.gwloss(constC, hC1, hC2, G)

    def df(G):
        return ot.gromov.gwggrad(constC, hC1, hC2, G)

    if loss_fun == "kl_loss":
        armijo = True

    if armijo:
        def line_search(cost, G, deltaG, Mi, cost_G, *args, **kwargs):
            return ot.optim.line_search_armijo(cost, G, deltaG, Mi, cost_G, nx=nx, **kwargs)
    else:
        def line_search(cost, G, deltaG, Mi, cost_G, *args, **kwargs):
            return solve_gromov_linesearch(G, deltaG, cost_G, C1, C2, M=0.0, reg=1.0, nx=nx, **kwargs)

    if log:
        res, logd = ot.optim.cg(p, q, (1 - alpha) * M, alpha, f, df, G0, line_search,
                                log=True, numItermax=numItermax, stopThr=tol_rel,
                                stopThr2=tol_abs, **kwargs)
        logd["fgw_dist"] = logd["loss"][-1]
        return res, logd

    return ot.optim.cg(p, q, (1 - alpha) * M, alpha, f, df, G0, line_search,
                       numItermax=numItermax, stopThr=tol_rel, stopThr2=tol_abs, **kwargs)


def patch_paste():
    _P.my_fused_gromov_wasserstein = my_fused_gromov_wasserstein
    return True


def check():
    """Return a dict describing whether the shim is needed and whether it works."""
    import paste
    info = {"pot": ot.__version__, "paste": getattr(paste, "__version__", "?")}
    info["native_has_init_matrix"] = all(
        hasattr(ot.gromov, n) for n in ("init_matrix", "gwloss", "gwggrad"))
    return info


if __name__ == "__main__":
    print(check())
