#!/usr/bin/env python
"""Per-method adapters for the 8-baseline comparison.

Each ``run_<method>(pair, out, seed, device)`` calls the AUTHOR'S alignment
entry point on the common observable-only exchange, and returns a dict with:
  output_type, native_output (path), pred_xy/hard/plan (numpy or None),
  adapter_derived, init, commands, timing, resources.

Adapters NEVER read supervision.npz. Derived coordinates and every deviation
from the authors' published workflow are explicitly flagged in ``init``.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

import common as C

HOME = os.environ.get("AGGREG_HOME", "")
# Set AGGREG_HOME to the directory holding the conda envs and the vendor
# checkouts (see method/README.md); AGGREG_XJJ overrides the sub-path.
XJJ = HOME + "/xjj"
ROOT = XJJ + "/agg_consistent_reg"
V26 = XJJ + "/Xing-v26"


def _save(out, name, arr):
    p = os.path.join(out, name + ".npy")
    np.save(p, np.asarray(arr))
    return p


def _blank(method, pair, output_type, **kw):
    d = C.blank_row(method, pair.pair_id, "ok", "", output_type=output_type)
    d.update(kw)
    return d


def _lognorm(X):
    """Library-size normalise + log1p, applied identically to both sides."""
    X = np.asarray(X, dtype=np.float32)
    tot = X.sum(1, keepdims=True)
    tot[tot == 0] = 1.0
    return np.log1p(X / tot * 1e4).astype(np.float32)


def _ad(X, xy, genes, prefix):
    import anndata as ad
    import scipy.sparse as sp
    a = ad.AnnData(X=sp.csr_matrix(np.asarray(X, dtype=np.float32)))
    a.var_names = [str(g) for g in genes]
    a.obs_names = [f"{prefix}_{i}" for i in range(a.n_obs)]
    a.obsm["spatial"] = np.asarray(xy, dtype=np.float64)
    return a


# ---------------------------------------------------------------------------
# PASTE (existing control). Official: paste.pairwise_align -> transport plan.
# Coordinate derivation (pi-weighted spot centres) is an EXPLICIT adapter step,
# matching the existing aggsweep/paste_adapter.py; it is NOT an author-native
# coordinate transform.
# ---------------------------------------------------------------------------
def run_PASTE(pair, out, seed=0, device="cpu"):
    import scipy.sparse as sp
    import anndata as ad
    # Reuse the project's existing POT>=0.9.3 compatibility shim. It only
    # changes the line-search callback arity; the OT math is unchanged.
    sys.path.insert(0, XJJ + "/aggsweep_work/aggsweep")
    from paste_compat import patch_paste
    patch_paste()
    from paste import pairwise_align

    def lognorm(X):
        X = sp.csr_matrix(X, dtype=np.float32)
        tot = np.asarray(X.sum(1)).ravel()
        tot[tot == 0] = 1.0
        X = sp.diags(1e4 / tot) @ X
        X.data = np.log1p(X.data).astype(np.float32)
        return X.tocsr()

    A = ad.AnnData(X=lognorm(pair.A_X))
    B = ad.AnnData(X=lognorm(pair.B_Y))
    A.obsm["spatial"] = pair.A_xy
    B.obsm["spatial"] = pair.B_xy
    t0 = time.perf_counter()
    # NOTE: do NOT pass `backend` here - paste expects an ot backend OBJECT,
    # a string causes "'str' object has no attribute 'from_numpy'".
    pi = pairwise_align(A, B, alpha=0.1, dissimilarity="kl", norm=False)
    if isinstance(pi, tuple):
        pi = pi[0]
    pi = np.asarray(pi, dtype=np.float64)
    t1 = time.perf_counter()
    pred = (pi @ pair.B_xy) / np.maximum(pi.sum(1, keepdims=True), 1e-300)
    hard = pi.argmax(1)
    return _blank(
        "PASTE", pair, "soft_plan",
        native_output=_save(out, "paste_plan", pi),
        pred_xy=pred, hard=hard, plan=pi,
        adapter_derived=True,
        init={"alpha": 0.1, "dissimilarity": "kl",
              "preprocessing": "CP10K+log1p both sides",
              "compat_patch": "aggsweep_work/aggsweep/paste_compat.py (POT>=0.9.3 callback arity)",
              "seed_scope": "deterministic (no randomness)"},
        commands=["from paste_compat import patch_paste; patch_paste()",
                  "from paste import pairwise_align; pairwise_align(A,B,alpha=0.1,dissimilarity='kl')"],
        train_or_fit_s=0.0, inference_s=t1 - t0, end_to_end_s=t1 - t0,
    )


# ---------------------------------------------------------------------------
# SLAT. Official: Cal_Spatial_Net -> load_anndatas(DPCA) -> run_SLAT
# -> spatial_match. Output is a HARD correspondence (A cell -> B spot).
# Direction fix from existing aggsweep/slat_adapter.py (query=A, source=B).
# ---------------------------------------------------------------------------
def run_SLAT(pair, out, seed=0, device="cpu"):
    import scipy.sparse as sp
    import anndata as ad
    import torch
    from scSLAT.model import Cal_Spatial_Net, load_anndatas, run_SLAT, spatial_match

    np.random.seed(seed)
    torch.manual_seed(seed)
    A = ad.AnnData(X=sp.csr_matrix(pair.A_X, dtype=np.float32))
    B = ad.AnnData(X=sp.csr_matrix(pair.B_Y, dtype=np.float32))
    A.var_names = [str(g) for g in pair.gene_ids]
    B.var_names = [str(g) for g in pair.gene_ids]
    A.obsm["spatial"] = pair.A_xy
    B.obsm["spatial"] = pair.B_xy
    t0 = time.perf_counter()
    k = min(10, pair.N - 1, pair.M - 1)
    Cal_Spatial_Net(A, k_cutoff=k, model="KNN")
    Cal_Spatial_Net(B, k_cutoff=k, model="KNN")
    edges, features = load_anndatas([A, B], feature="DPCA", check_order=False)
    embd0, embd1, _ = run_SLAT(features, edges)
    t1 = time.perf_counter()
    best, index, dist = spatial_match([embd1, embd0], adatas=[B, A],
                                      reorder=False, smooth=True)
    hard = np.asarray(best).astype(int)
    t2 = time.perf_counter()
    if len(hard) != pair.N:
        raise ValueError(f"SLAT match length {len(hard)} != N {pair.N}")
    pred = pair.B_xy[hard]           # adapter-derived spot-centre coordinates
    return _blank(
        "SLAT", pair, "hard_correspondence",
        native_output=_save(out, "slat_hard", hard),
        pred_xy=pred, hard=hard, plan=None,
        adapter_derived=True,
        init={"k_cutoff": k, "feature": "DPCA", "smooth": True,
              "seed": seed, "seed_scope": "per-pair unsupervised fitting"},
        commands=["Cal_Spatial_Net(A/B,k_cutoff=10,model='KNN')",
                  "load_anndatas([A,B],feature='DPCA')", "run_SLAT(features,edges)",
                  "spatial_match([embd1,embd0],adatas=[B,A],reorder=False,smooth=True)"],
        train_or_fit_s=t1 - t0, inference_s=t2 - t1, end_to_end_s=t2 - t0,
    )


# ---------------------------------------------------------------------------
# STalign. Official: rasterize both point sets -> LDDMM -> transform points.
# Output is a CONTINUOUS transform (author-native predicted coordinates).
# ---------------------------------------------------------------------------
def _load_stalign():
    """Load the pinned STalign.py, omitting unused atlas visualisation imports.

    Same compatibility step as the existing
    Xing-v26/experiments/benchmark_expansion_v26/external.py::load_stalign;
    registration/raster/transform function bodies are UNCHANGED.
    """
    import ast
    import types
    path = (V26 + "/experiments/benchmark_expansion_v26/"
            "vendor/stalign/STalign/STalign.py")
    tree = ast.parse(open(path, encoding="utf-8").read())
    drop = {"nrrd", "tornado", "plotly"}
    tree.body = [n for n in tree.body
                 if not (isinstance(n, ast.Import)
                         and any(a.name.split(".")[0] in drop for a in n.names))]
    mod = types.ModuleType("v26_pinned_stalign")
    mod.__file__ = path
    exec(compile(tree, path, "exec"), mod.__dict__)
    return mod


def _standardized_xy(x):
    """Existing v26 helper: centre + isotropically scale to nominal 1000 units."""
    x = np.asarray(x, float)
    center = x.mean(0)
    scale = max(float(np.ptp(x, axis=0).max()), 1e-12) / 1000.0
    return (x - center) / scale, center, scale


def run_STalign(pair, out, seed=0, device="cpu", niter=200):
    import torch
    st = _load_stalign()
    np.random.seed(seed)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    x, xc, xs = _standardized_xy(pair.A_xy)
    y, yc, ys = _standardized_xy(pair.B_xy)
    xi, yi, I = st.rasterize(x[:, 0], x[:, 1], dx=30.0, blur=1.0, draw=0)
    xj, yj, J = st.rasterize(y[:, 0], y[:, 1], dx=30.0, blur=1.0, draw=0)
    t1 = time.perf_counter()
    fitted = st.LDDMM([yi, xi], I, [yj, xj], J, niter=niter, device=device)
    t2 = time.perf_counter()
    pts = torch.as_tensor(x[:, [1, 0]], dtype=torch.float64, device=device)
    res = st.transform_points_source_to_target(
        fitted["xv"], fitted["v"], fitted["A"], pts)
    pred = res.detach().cpu().numpy()[:, [1, 0]] * ys + yc
    t3 = time.perf_counter()
    return _blank(
        "STalign", pair, "continuous_transform",
        native_output=_save(out, "stalign_pred", pred),
        pred_xy=pred, hard=None, plan=None,
        adapter_derived=False,
        init={"dx": 30.0, "blur": 1.0, "niter": niter, "device": device,
              "seed": seed, "standardize": "centre + isotropic scale to 1000",
              "input": "density only; no truth image / no artificial landmarks",
              "compat_patch": "unused nrrd/tornado/plotly atlas imports omitted",
              "workflow_only": niter != 5000,
              "source_commit": "b2068edc98974efa54537eca194736e177bbe11d",
              "seed_scope": "per-pair unsupervised fitting"},
        commands=["st.rasterize(x[:,0],x[:,1],dx=30,blur=1,draw=0)",
                  "st.rasterize(y[:,0],y[:,1],dx=30,blur=1,draw=0)",
                  "st.LDDMM([yi,xi],I,[yj,xj],J,niter=...)",
                  "st.transform_points_source_to_target(xv,v,A,x[:,[1,0]])"],
        train_or_fit_s=t2 - t1, inference_s=t3 - t2, end_to_end_s=t3 - t0,
    )


# ---------------------------------------------------------------------------
# Spateo. The pinned commit's paste_alignment.paste_align is internally broken
# (paste.py calls the newer deprecated_utils.align_preprocess with the old
# `layer=` keyword and unpacks 7 returns where 8 are produced:
# "align_preprocess() got an unexpected keyword argument 'layer'"). We therefore
# use the OTHER official alignment entry of the SAME pinned commit,
# spateo.alignment.morpho_alignment.morpho_align, which uses the current API.
# models=[B,A] + author's internal reverse (sampleA=A, sampleB=B) means A is
# aligned TO B, so align_models[1].obsm['align_spatial'] is the A->B warp.
# ---------------------------------------------------------------------------
def run_Spateo(pair, out, seed=0, device="cpu", niter=200):
    from spateo.alignment.morpho_alignment import morpho_align

    np.random.seed(seed)
    A = _ad(pair.A_X, pair.A_xy, pair.gene_ids, "A")
    B = _ad(pair.B_Y, pair.B_xy, pair.gene_ids, "B")
    # Spateo's SKM decorator requires the declared AnnData type.
    A.uns["__type"] = "UMI"
    B.uns["__type"] = "UMI"
    t0 = time.perf_counter()
    models, pis = morpho_align(
        [B, A], rep_layer="X", rep_field="layer", spatial_key="spatial",
        mode="SN-S", dissimilarity="kl", max_iter=niter,
        dtype="float32", device="cpu", verbose=False)
    t1 = time.perf_counter()
    pred = np.asarray(models[1].obsm["align_spatial"], dtype=np.float64)
    if pred.shape != (pair.N, 2):
        raise C.InputIncompatible(
            f"Spateo morpho align_spatial shape {pred.shape} != (N,2)=({pair.N},2)")
    pi = None
    hard = None
    if pis:
        p = np.asarray(pis[0], dtype=np.float64)
        if p.shape == (pair.M, pair.N):
            p = p.T
        if p.shape == (pair.N, pair.M):
            # morpho_align's alignment matrix is NOT a Pi-convention plan:
            # measured row sums span ~1e-11 .. 1.0 instead of 1/N.  Reporting
            # plan_row_err / plan_eff_cols / plan_acc on it would produce
            # impossible values (eff_cols < 1).  They are therefore NA.
            # Its argmax is still a legal A->B hard correspondence, so
            # correspondence_acc is retained and explicitly flagged.
            hard = p.argmax(1)
            _save(out, "spateo_morpho_plan", p)
    t2 = time.perf_counter()
    return _blank(
        "Spateo", pair, "continuous_transform",
        native_output=_save(out, "spateo_align_spatial", pred),
        pred_xy=pred, hard=hard, plan=None,
        adapter_derived=False,
        init={"author_entry": "spateo.alignment.morpho_alignment.morpho_align",
              "models_order": ["B", "A"],
              "mode": "SN-S", "dissimilarity": "kl",
              "max_iter": niter, "dtype": "float32",
              "workflow_only": niter != 200,
              "anndata_type_key": "__type=UMI (required by author SKM decorator)",
              "paste_align_status": "run_failed in this pinned commit: paste.py -> deprecated_utils.align_preprocess API mismatch ('layer' kwarg / 7 vs 8 returns)",
              "alternative_used": "same-commit official morpho_align (rigid+nonrigid Morpho) instead of broken paste_align",
              "plan_contract_status": "morpho_align alignment matrix is NOT a Pi-convention plan (row sums ~1e-11..1.0, not 1/N); plan_* metrics are NA; raw matrix kept in spateo_morpho_plan.npy",
              "hard_correspondence": "adapter-derived argmax of that matrix; legal A->B hard mapping, correspondence_acc retained",
              "environment": "baselines/env_spateo (pyvista+shapely+opencv+colorcet, numpy pinned 1.26.4, AggReg env untouched)",
              "seed_scope": "deterministic (no randomness)"},
        commands=["morpho_align([B,A],rep_layer='X',rep_field='layer',"
                  "spatial_key='spatial',mode='SN-S',max_iter=...)",
                  "align_models[1].obsm['align_spatial']"],
        train_or_fit_s=t1 - t0, inference_s=t2 - t1, end_to_end_s=t2 - t0,
    )


# ---------------------------------------------------------------------------
# 3d-OT. Official: lib_3d_OT.threeDrecon.pairwise_dpca_and_train
# (DPCA + graph feature extractor), then the author's UnifiedModel/train
# produces a reconstruction flow over the point clouds. The A->B direction is
# obtained by putting [graphA, graphB] into the SAME unchanged author model
# (the author's pairwise_align_reverse helper trains B->A, hence the explicit
# direction adaptation). Coordinates are inverted from the author's per-cloud
# min-max normalisation; that inversion is an adapter step and is flagged.
# ---------------------------------------------------------------------------
def _load_3dot_utils():
    """Inject the pinned utils.py with ONLY its unused R/mclust imports removed.

    Server has no R/rpy2. utils.py imports rpy2 at module scope solely for an
    unused mclust_R helper. All numerical code (Graph, set_seed, dpca,
    prepare_data, extractMODEL, train_graph_extractor) is executed unchanged.
    """
    import ast
    import types
    path = V26 + "/3d-OT-main/lib_3d_OT/utils.py"
    tree = ast.parse(open(path, encoding="utf-8").read())
    keep = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.Assign, ast.Expr)):
            s = ast.unparse(n)
            if any(k in s for k in ("rpy2", "robjects", "R_HOME", "importr")):
                continue
        keep.append(n)
    tree.body = keep
    mod = types.ModuleType("lib_3d_OT.utils")
    mod.__file__ = path
    mod.__package__ = "lib_3d_OT"
    sys.modules["lib_3d_OT.utils"] = mod
    exec(compile(tree, path, "exec"), mod.__dict__)
    return mod


def run_3dOT(pair, out, seed=0, device="cpu", epochs=100):
    import torch
    _load_3dot_utils()           # must run BEFORE importing threeDrecon
    from lib_3d_OT.threeDrecon import pairwise_dpca_and_train
    from lib_3d_OT.single_modialty import UnifiedModel, train as train_flow

    np.random.seed(seed)
    torch.manual_seed(seed)
    A = _ad(pair.A_X, pair.A_xy, pair.gene_ids, "A")
    B = _ad(pair.B_Y, pair.B_xy, pair.gene_ids, "B")
    # Author prepare_data reads adata.obs['truth']. We supply a CONSTANT
    # placeholder: NO truth position, NO true correspondence, NO oracle
    # cell counts. The unsupervised loss never reads this field.
    A.obs["truth"] = np.zeros(pair.N, dtype=np.int64)
    B.obs["truth"] = np.zeros(pair.M, dtype=np.int64)
    n_comps = min(12, pair.N - 1, pair.M - 1, pair.G - 1)
    nb = min(8, pair.N - 1, pair.M - 1)
    t0 = time.perf_counter()
    corrected, graphs, best_models = pairwise_dpca_and_train(
        [A, B], join="inner", n_comps=n_comps, epochs=epochs,
        neighbors=nb, device=device)
    t1 = time.perf_counter()
    dim = int(graphs[0].express.shape[-1])
    # Author defaults simk=5, otk=200 assume M >= 200. Here M << N (M=17 on
    # the smallest pair), and ot.sinkhorn does torch.topk(distances,k=dist_k)
    # with distances of length M. Clamp to the observable spot count.
    otk = min(200, int(pair.M))
    simk = min(5, otk)
    model = UnifiedModel(
        input_dim1=dim, input_dim2=dim, simk=simk, otk=otk, reconk=1,
        best_encoder1=best_models[0], best_encoder2=best_models[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0)
    args = {"backward_dist_weight": 1.0, "use_corr_conf": 0,
            "corr_conf_loss_weight": 1.0, "use_smooth_flow": 1,
            "smooth_flow_loss_weight": 1.0, "use_div_flow": 1,
            "div_flow_loss_weight": 1.0, "div_neighbor": 8,
            "lattice_steps": 10, "nb_neigh_smooth_flow": 32}
    # A->B: graphA is pcloud[0], graphB is pcloud[1]; target_cross_recon =
    # transport @ normalised B point cloud = predicted A positions in B frame.
    train_flow(model=model, pcloud_list=[graphs[0], graphs[1]],
               optimizer=opt, scheduler=sch, device=device, nb_epochs=1,
               use_corr_conf=False, use_smooth_flow=True, use_div_flow=True,
               args=args)
    t2 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        recon_flow, corr_conf, target_recon, graph1, pclouds = model(
            graphs[0], graphs[1])
    pB = pclouds[1].reshape(-1, 2)
    mn = pB.min(0)[0]
    span = (pB.max(0)[0] - mn).clamp_min(1e-12)
    recon = torch.as_tensor(target_recon).reshape(-1, 2)
    pred = recon.detach().cpu().numpy() * span.detach().cpu().numpy() \
        + mn.detach().cpu().numpy()
    if pred.shape != (pair.N, 2):
        raise C.InputIncompatible(
            f"3d-OT recon shape {pred.shape} != (N,2)=({pair.N},2)")
    t3 = time.perf_counter()
    return _blank(
        "3d-OT", pair, "predicted_coords",
        native_output=_save(out, "3dot_recon_flow",
                            torch.as_tensor(recon_flow).detach().cpu().numpy()),
        pred_xy=pred, hard=None, plan=None,
        adapter_derived=True,
        init={"author_entries": ["lib_3d_OT.threeDrecon.pairwise_dpca_and_train",
                                 "lib_3d_OT.single_modialty.UnifiedModel/train"],
              "n_comps": n_comps, "nb_neighbors": nb,
              "simk": simk, "otk": otk,
              "otk_adaptation": "clamped author otk=200 to M (author sinkhorn topk needs k<=M)",
              "extractor_epochs": epochs, "flow_nb_epochs": 1,
              "workflow_only": True,
              "author_epochs_default": 1150,
              "direction": "A->B via [graphA,graphB]; author pairwise_align_reverse trains B->A",
              "compat_patch": "module-scope rpy2/mclust import removed from utils.py (server has no R); numerical code unchanged",
              "truth_placeholder": "constant zeros in obs['truth'] required by author prepare_data; NO supervision value used",
              "coordinate_inversion": "adapter: undo author per-cloud min-max normalisation using B point-cloud min/span",
              "environment": "env_slat (scanpy+torch+torch_geometric)",
              "seed_scope": "author set_seed(7) inside training"},
        commands=["pairwise_dpca_and_train([A,B],n_comps=...,epochs=...,neighbors=8)",
                  "UnifiedModel(...); train(model,[graphA,graphB],nb_epochs=1)",
                  "model(graphA,graphB) -> target_cross_recon; invert min-max"],
        train_or_fit_s=t2 - t0, inference_s=t3 - t2, end_to_end_s=t3 - t0,
    )


# ---------------------------------------------------------------------------
# STAIR. Official: STAIR.loc_alignment.Loc_Align.init_align
# -> STAIR.location.align_init.initial_alignment (MNN + best_fit_transform).
# batch_order=[B,A] means A is aligned TO B. Fine alignment (which requires
# author spatial-domain labels/alpha shapes) is NOT run; flagged workflow_only.
# ---------------------------------------------------------------------------
def run_STAIR(pair, out, seed=0, device="cpu"):
    import anndata as ad
    from sklearn.decomposition import PCA

    np.random.seed(seed)
    XB, XA = _lognorm(pair.B_Y), _lognorm(pair.A_X)
    k = min(30, pair.G - 1, pair.N - 1, pair.M - 1)
    emb = PCA(n_components=k, random_state=seed).fit_transform(
        np.vstack([XB, XA])).astype(np.float32)
    A = _ad(pair.A_X, pair.A_xy, pair.gene_ids, "A")
    B = _ad(pair.B_Y, pair.B_xy, pair.gene_ids, "B")
    A.obs["batch_name"] = "A"
    B.obs["batch_name"] = "B"
    t0 = time.perf_counter()
    concat = ad.concat([B, A], join="inner", index_unique=None)
    concat.obsm["spatial"] = np.vstack([pair.B_xy, pair.A_xy])
    concat.obsm["STAIR"] = emb
    from STAIR.loc_alignment import Loc_Align
    la = Loc_Align(concat, batch_key="batch_name", batch_order=["B", "A"],
                   make_log=False, result_path=out)
    la.init_align(emb_key="STAIR", spatial_key="spatial", num_mnn=1,
                  use_scale=False)
    pred = np.asarray(la.init_adatas[1].obsm["transform_init"], dtype=float)
    t1 = time.perf_counter()
    if pred.shape != (pair.N, 2):
        raise C.InputIncompatible(
            f"STAIR transform_init shape {pred.shape} != (N,2)=({pair.N},2)")
    return _blank(
        "STAIR", pair, "continuous_transform",
        native_output=_save(out, "stair_transform_init", pred),
        pred_xy=pred, hard=None, plan=None,
        adapter_derived=True,
        init={"author_entries": ["STAIR.loc_alignment.Loc_Align.init_align",
                                 "STAIR.location.align_init.initial_alignment"],
              "batch_order": ["B", "A"], "num_mnn": 1, "use_scale": False,
              "embedding": "adapter joint PCA(30) of CP10K+log1p expression, NOT author STAIR/HGAT embedding",
              "fine_align_executed": False, "workflow_only": True,
              "reason": "author fine alignment needs spatial-domain labels + alpha shapes unavailable from observables",
              "embedding_only": False,
              "environment": "env_slat",
              "seed_scope": "PCA random_state + deterministic MNN"},
        commands=["Loc_Align(concat,batch_key='batch_name',batch_order=['B','A'])",
                  "la.init_align(emb_key='STAIR',num_mnn=1,use_scale=False)",
                  "la.init_adatas[1].obsm['transform_init']"],
        train_or_fit_s=t1 - t0, inference_s=0.0, end_to_end_s=t1 - t0,
    )


# ---------------------------------------------------------------------------
# GPSA. Official: gpsa.models.vgpsa.VariationalGPSA. The call chain mirrors the
# existing Xing-v26/experiments/baseline_extension_pre_v30/adapters.py::fit_gpsa
# (same view order [B fixed, A warped], same fixed_view_idx=0). Only the epoch
# / inducing budgets are reduced for the minimal run; flagged workflow_only.
# ---------------------------------------------------------------------------
def _gpsa_expression(objects, max_genes=10):
    import scanpy as sc
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics import r2_score

    def build(min_cells):
        processed = []
        for obj in objects:
            a = obj.copy()
            sc.pp.filter_genes(a, min_cells=min_cells)
            if a.n_vars < 2:
                raise ValueError(f"only {a.n_vars} genes after min_cells={min_cells}")
            sc.pp.normalize_total(a)
            sc.pp.log1p(a)
            sc.pp.highly_variable_genes(
                a, flavor="seurat", n_top_genes=min(6000, a.n_vars), subset=True)
            processed.append(a)
        return processed

    min_cells = 10
    try:
        processed = build(min_cells)
    except ValueError:
        # B is an aggregated spot grid with M << N; the author's Visium-scale
        # min_cells=10 can leave too few genes. Explicitly recorded deviation.
        min_cells = 1
        processed = build(min_cells)
    common = np.intersect1d(processed[0].var_names.to_numpy(str),
                            processed[1].var_names.to_numpy(str))
    if not len(common):
        raise C.InputIncompatible("GPSA: no common HVGs after per-view QC")
    matrices = [a[:, common].X.toarray() for a in processed]
    valid = np.logical_and.reduce([np.std(y, axis=0) > 1e-8 for y in matrices])
    genes = np.flatnonzero(valid)
    if not len(genes):
        raise C.InputIncompatible("GPSA: no common nonconstant RNA genes")
    y = matrices[1][:, genes]
    nn = NearestNeighbors(n_neighbors=2).fit(objects[1].obsm["spatial"])
    order = nn.kneighbors(return_distance=False)[:, 0]
    scores = r2_score(y, y[order], multioutput="raw_values")
    chosen = np.argsort(-scores, kind="stable")[:max_genes]
    selected = genes[chosen]
    values = [((m[:, selected] - m[:, selected].mean(0)) /
               np.maximum(m[:, selected].std(0), 1e-8)) for m in matrices]
    return values, common[selected], min_cells, len(common)


def _gpsa_scale(x):
    low = np.min(x, axis=0)
    span = np.ptp(x, axis=0)
    if (span <= 0).any():
        raise C.InputIncompatible("GPSA needs nondegenerate 2D coordinates")
    return (x - low) / span * 10.0, low, span


def run_GPSA(pair, out, seed=0, device="cpu", epochs=100):
    import torch
    from gpsa import VariationalGPSA, rbf_kernel

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.autograd.set_detect_anomaly(False)
    objects = [_ad(pair.A_X, pair.A_xy, pair.gene_ids, "A"),
               _ad(pair.B_Y, pair.B_xy, pair.gene_ids, "B")]
    t0 = time.perf_counter()
    ys, genes, min_cells, n_common = _gpsa_expression(objects)
    xs = [_gpsa_scale(objects[0].obsm["spatial"]),
          _gpsa_scale(objects[1].obsm["spatial"])]
    # gpsa.models.gpsa and gpsa.models.vgpsa hardcode a MODULE-LEVEL global
    # `device = "cuda" if torch.cuda.is_available() else "cpu"` and allocate
    # intermediate tensors with it. The adapter must follow that same device
    # or parameters (moved by .to()) and intermediates disagree.
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.as_tensor(np.vstack([xs[1][0], xs[0][0]]),
                        dtype=torch.float32, device=dev)      # [B, A]
    y = torch.as_tensor(np.vstack([ys[1], ys[0]]),
                        dtype=torch.float32, device=dev)
    data = {"expression": dict(spatial_coords=x, outputs=y,
                               n_samples_list=[int(pair.M), int(pair.N)])}
    inducing = min(20, pair.N, pair.M)
    model = VariationalGPSA(
        data, n_spatial_dims=2, m_X_per_view=inducing, m_G=inducing,
        data_init=True, minmax_init=False, grid_init=False,
        n_latent_gps={"expression": None}, mean_function="identity_fixed",
        kernel_func_warp=rbf_kernel, kernel_func_data=rbf_kernel,
        fixed_view_idx=0).to(dev)
    view_idx, ns, _, _ = model.create_view_idx_dict(data)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        means, _, _, samples = model.forward(
            X_spatial={"expression": x}, view_idx=view_idx, Ns=ns, S=5)
        loss = model.loss_fn(data, samples)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite native GPSA ELBO")
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
    t1 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        means, _, _, _ = model.forward(
            X_spatial={"expression": x}, view_idx=view_idx, Ns=ns, S=5)
    warped = means["expression"][view_idx["expression"][1]].detach().cpu().numpy()
    pred = warped / 10.0 * xs[1][2] + xs[1][1]
    t2 = time.perf_counter()
    _save(out, "gpsa_negative_elbo", np.asarray(losses))
    return _blank(
        "GPSA", pair, "continuous_transform",
        native_output=_save(out, "gpsa_warped_source", warped),
        pred_xy=pred, hard=None, plan=None,
        adapter_derived=False,
        init={"author_entries": ["gpsa.models.vgpsa.VariationalGPSA.forward",
                                 "gpsa.models.vgpsa.VariationalGPSA.loss_fn"],
              "reference_chain": "Xing-v26/experiments/baseline_extension_pre_v30/adapters.py::fit_gpsa",
              "view_order": ["B(fixed)", "A(warped)"], "fixed_view_idx": 0,
              "epochs": epochs, "author_epochs_default": 5000,
              "inducing_points_per_view": inducing,
              "monte_carlo_samples": 5, "learning_rate": 0.01,
              "gene_selection": "per-view min_cells, CP10K+log1p, Seurat HVG intersection, top10 by target neighbour R2",
              "min_cells_used": min_cells, "common_hvgs": n_common,
              "workflow_only": True,
              "coordinate_scale": "independent per-view per-axis [0,10], inverse B normalisation",
              "output": "native nonlinear GP posterior warp mean at observed A coordinates; no added TPS",
              "device_override": "author modules hardcode a module-level global device; adapter follows it (cuda when available)",
              "environment": "env_slat", "seed_scope": "per-pair variational fit"},
        commands=["VariationalGPSA(data,m_X_per_view=...,m_G=...,fixed_view_idx=0)",
                  "for epoch: model.forward(x,view_idx,Ns,S=5); model.loss_fn(data,samples)",
                  "means['expression'][view_idx[1]] -> unscale by B min/span"],
        train_or_fit_s=t1 - t0, inference_s=t2 - t1, end_to_end_s=t2 - t0,
    )


# ---------------------------------------------------------------------------
# STAligner. Official: STAligner.train_STAligner.train_STAligner produces the
# STAligner embedding, then STAligner.ST_utils.ICP_align (author's MNN+ICP)
# returns the full target slice transformed into the reference frame. We set a
# single shared landmark domain because no domain labels are observable.
# ---------------------------------------------------------------------------
def run_STAligner(pair, out, seed=0, device="cpu", epochs=520):
    import anndata as ad
    import numpy as np
    import torch
    from scipy import sparse
    from STAligner.ST_utils import Cal_Spatial_Net, ICP_align
    from STAligner.train_STAligner import train_STAligner

    np.random.seed(seed)
    torch.manual_seed(seed)
    A = _ad(_lognorm(pair.A_X), pair.A_xy, pair.gene_ids, "A")
    B = _ad(_lognorm(pair.B_Y), pair.B_xy, pair.gene_ids, "B")
    A.obs["batch_name"] = "A"
    B.obs["batch_name"] = "B"
    k = min(10, pair.N - 1, pair.M - 1)
    t0 = time.perf_counter()
    # Cal_Spatial_Net defaults max_neigh=50 -> NearestNeighbors(n_neighbors=51)
    # which exceeds M on an aggregated spot grid. Clamp per slice.
    Cal_Spatial_Net(A, k_cutoff=k, max_neigh=k, model="KNN", verbose=False)
    Cal_Spatial_Net(B, k_cutoff=k, max_neigh=k, model="KNN", verbose=False)
    concat = ad.concat([A, B], join="inner", index_unique=None)
    concat.obsm["spatial"] = np.vstack([pair.A_xy, pair.B_xy])
    a0 = A.uns["adj"].tocoo()
    a1 = B.uns["adj"].tocoo()
    e0 = np.vstack([a0.row, a0.col]).T
    e1 = np.vstack([a1.row + pair.N, a1.col + pair.N]).T
    edges = np.vstack([e0, e1])
    concat.uns["edgeList"] = [edges[:, 0], edges[:, 1]]
    concat.obs["louvain"] = "0"        # single shared landmark domain
    concat.obs["batch_name"] = ["A"] * pair.N + ["B"] * pair.M
    n_epochs = max(520, int(epochs))   # author pretrains 500 epochs
    train_STAligner(concat, n_epochs=n_epochs, random_seed=seed,
                    device=torch.device(device), verbose=False,
                    knn_neigh=min(50, pair.M - 1))
    if "STAligner" not in concat.obsm:
        concat.obsm["STAligner"] = concat.obsm["STAGATE"]
    t1 = time.perf_counter()
    at = concat[concat.obs["batch_name"] == "A"].copy()
    ar = concat[concat.obs["batch_name"] == "B"].copy()
    pred = np.asarray(ICP_align(concat, at, ar, "A", "B", ["0"]), dtype=float)
    t2 = time.perf_counter()
    if pred.shape != (pair.N, 2):
        raise C.InputIncompatible(
            f"STAligner ICP shape {pred.shape} != (N,2)=({pair.N},2)")
    return _blank(
        "STAligner", pair, "continuous_transform",
        native_output=_save(out, "staligner_icp_pred", pred),
        pred_xy=pred, hard=None, plan=None,
        adapter_derived=False,
        init={"author_entries": ["STAligner.train_STAligner.train_STAligner",
                                 "STAligner.ST_utils.ICP_align / best_fit_transform"],
              "n_epochs": n_epochs, "author_n_epochs_default": 1000,
              "workflow_only": True,
              "k_cutoff": k, "max_neigh": k,
              "max_neigh_adaptation": "clamped author max_neigh=50 to k (spot grid M<<N)",
              "knn_neigh": min(50, pair.M - 1),
              "landmark_domain": "single shared domain '0' (no observable domain labels)",
              "graph": "adapter block-diagonal assembly of author Cal_Spatial_Net adj per slice",
              "embedding_only": False,
              "environment": "baselines/env_staligner (annoy/hnswlib/torch_sparse, isolated)",
              "seed_scope": "author random_seed + torch/np seeds"},
        commands=["Cal_Spatial_Net(A/B,k_cutoff=...,model='KNN')",
                  "train_STAligner(concat,n_epochs=...,random_seed=...)",
                  "ICP_align(concat,adata_A,adata_B,'A','B',['0'])"],
        train_or_fit_s=t1 - t0, inference_s=t2 - t1, end_to_end_s=t2 - t0,
    )


# ---------------------------------------------------------------------------
# SPIRAL. Official coordinate-alignment stage: spiral.CoordAlignment.CoordAlignment
# (cluster-wise Gromov-Wasserstein + barycentric coordinate mapping).
#
# HONEST DEVIATIONS (all recorded in init / report):
#   * The author's stage-1 SPIRAL_integration GNN embedding is NOT trained here.
#     The server has no R / rpy2 / vegan, which the author's clustering and
#     AlignCoordSpecific() require, and the pinned GNN hardcodes .cuda().
#   * The embedding fed to CoordAlignment is an observable joint PCA, and all
#     points are declared as ONE shared cluster (no domain labels observable).
#   * AlignCoordSpecific() is skipped by a no-op patch: with a single shared
#     cluster its `specific cluster` set is empty, i.e. it is mathematically a
#     no-op; the patch only avoids the unconditional rpy2 import.
#   * AlignClust / AlignPairs / AlignCoordShared are UNCHANGED author code.
# Therefore this is a MINIMAL ADAPTED run, NOT the author's full SPIRAL result.
# ---------------------------------------------------------------------------
def run_SPIRAL(pair, out, seed=0, device="cpu", niter=200):
    import pandas as pd
    import ot
    from sklearn.decomposition import PCA
    from spiral.CoordAlignment import CoordAlignment

    # POT>=0.9 removed the `ot.gromov.cg` re-export; the identical conditional
    # gradient solver now lives in ot.optim.cg with the SAME leading signature
    # (a, b, M, reg, f, df, G0). Re-export it on the module object the author
    # code looks it up on. init_matrix/gwloss/gwggrad are unchanged.
    if not hasattr(ot.gromov, "cg"):
        ot.gromov.cg = ot.optim.cg

    np.random.seed(seed)
    work = os.path.join(out, "spiral_io")
    os.makedirs(work, exist_ok=True)
    # B (spot grid) is the reference batch; A (cells) is the query batch.
    # Use NON-NUMERIC labels: pandas would coerce '0'/'1' to ints and the
    # author's AlignClust batch comparison would match nothing (ref_id unset).
    idx = [f"S{i}" for i in range(pair.M)] + [f"C{i}" for i in range(pair.N)]
    batch = ["B"] * pair.M + ["A"] * pair.N
    xy = np.vstack([pair.B_xy, pair.A_xy])
    X = np.vstack([_lognorm(pair.B_Y), _lognorm(pair.A_X)])
    k = min(30, pair.G - 1, len(idx) - 1)
    emb = PCA(n_components=k, random_state=seed).fit_transform(X)
    # CoordAlignment.inputs drops the first znoise_dim=4 columns.
    emb_df = pd.DataFrame(
        np.hstack([np.zeros((len(idx), 4)), emb]), index=idx,
        columns=[f"e{i}" for i in range(4 + k)])
    pd.DataFrame({"batch": batch}, index=idx).to_csv(
        os.path.join(work, "meta.csv"))
    pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]}, index=idx).to_csv(
        os.path.join(work, "coord.csv"))
    emb_df.to_csv(os.path.join(work, "embed.csv"))
    pd.DataFrame({"clusters": np.zeros(len(idx), dtype=int)},
                 index=idx).to_csv(os.path.join(work, "cluster.csv"))

    # Skip ONLY the R/vegan post-step; its specific-cluster set is empty here.
    def _noop_align_specific(self, Coord, ub, R_dirs):
        return None
    CoordAlignment.AlignCoordSpecific = _noop_align_specific

    t0 = time.perf_counter()
    ca = CoordAlignment(
        input_file=([os.path.join(work, "meta.csv")],
                    [os.path.join(work, "coord.csv")],
                    os.path.join(work, "embed.csv"),
                    os.path.join(work, "cluster.csv")),
        output_dirs=work + "/", ub=np.array(["B", "A"]),
        flags="_agg", clust_cate="0", R_dirs="",
        alpha=0.5, dissimilarity="euc", norm=False,
        loss_fun="square_loss", numItermax=niter, types="weighted_mean")
    t1 = time.perf_counter()
    nc = ca.New_Coord
    a_idx = [i for i in idx[pair.M:] if i in nc.index]
    pred = nc.loc[a_idx, ["x", "y"]].to_numpy(dtype=np.float64)
    if pred.shape != (pair.N, 2):
        raise C.InputIncompatible(
            f"SPIRAL New_Coord A rows {pred.shape} != (N,2)=({pair.N},2)")
    plan, hard = None, None
    ppath = os.path.join(work, "gwd_pi_B_A_0_agg.csv")
    if os.path.exists(ppath):
        p = pd.read_csv(ppath, index_col=0)
        # author pi: index = reference B rows, columns = query A rows
        P = p.to_numpy(dtype=np.float64).T
        if P.shape == (pair.N, pair.M):
            plan, hard = P, P.argmax(1)
            _save(out, "spiral_gwd_plan", plan)
    t2 = time.perf_counter()
    return _blank(
        "SPIRAL", pair, "continuous_transform",
        native_output=os.path.join(work, "gtt_new_coordinate_agg_0.csv"),
        pred_xy=pred, hard=hard, plan=plan,
        adapter_derived=True,
        init={"author_entry": "spiral.CoordAlignment.CoordAlignment",
              "author_stages_executed": ["AlignClust", "AlignPairs",
                                         "AlignCoordShared"],
              "author_stages_skipped": ["SPIRAL_integration (stage-1 GNN)",
                                        "AlignCoordSpecific (R/vegan)"],
              "spiral_integration_trained": False,
              "embedding_source": "observable joint PCA(30) of CP10K+log1p expression, NOT author GNN embedding",
              "cluster_labels": "single shared cluster 0 (no observable domain labels)",
              "r_vegan_status": "server has no R/rpy2/vegan; skipped step is a mathematical no-op with a single shared cluster",
              "compat_patch": ["AlignCoordSpecific replaced by no-op to avoid unconditional rpy2 import; other methods unchanged",
                               "POT>=0.9 removed ot.gromov.cg: re-exported unchanged ot.optim.cg under the author's lookup name"],
              "alpha": 0.5, "dissimilarity": "euc", "numItermax": niter,
              "workflow_only": True,
              "result_interpretation": "MINIMAL ADAPTED SPIRAL coordinate stage, NOT author's full SPIRAL performance",
              "environment": "spapath (ot/pandas/numpy); pytorch-revgrad available but GNN stage not run",
              "seed_scope": "PCA random_state + deterministic GWD"},
        commands=["CoordAlignment(input_file=([meta],[coord],embed,cluster),"
                  "ub=['0','1'],flags='_agg',clust_cate='0',alpha=0.5)",
                  "CoordAlignment.New_Coord -> A rows"],
        train_or_fit_s=t1 - t0, inference_s=t2 - t1, end_to_end_s=t2 - t0,
    )


METHODS = {
    "PASTE": run_PASTE,
    "SLAT": run_SLAT,
    "STalign": run_STalign,
    "Spateo": run_Spateo,
    "3d-OT": run_3dOT,
    "STAIR": run_STAIR,
    "GPSA": run_GPSA,
    "STAligner": run_STAligner,
    "SPIRAL": run_SPIRAL,
}
