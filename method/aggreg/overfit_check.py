"""P1 acceptance: small-sample overfit check on ONE pair (train split).

Verifies gradients can actually fit the task: correspondence/coordinate losses
must fall far below their step-0 values within the budget.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aggreg.data.feature_pca import load_extractor, transform_features  # noqa: E402
from aggreg.data.nested_builder import load_pair  # noqa: E402
from aggreg.models.model import AggRegModel  # noqa: E402
from aggreg.train import obs_to_tensors, sup_to_tensors  # noqa: E402

DEV = torch.device("cpu")


def main():
    torch.manual_seed(0)
    root = os.path.expanduser("~/xjj/agg_consistent_reg/outputs/manifests_v0")
    entry = [json.loads(l) for l in open(os.path.join(root, "train.jsonl"))][0]
    extractor = load_extractor(os.path.join(root, "feature_pca.npz"))
    obs, sup, meta, feats = load_features = None, None, None, None
    from aggreg.train import load_features as lf
    obs, sup, meta, feats = lf(entry["dir"], extractor)
    t = obs_to_tensors(obs, feats, DEV, with_coarse=False)
    st = sup_to_tensors(sup, DEV)
    model = AggRegModel(frozen_dim=extractor["n_components"], refinement_rounds=3,
                        train_iterations=80, use_feedback=True).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    D = float(meta["diag"])
    from aggreg.losses import supervised_losses
    w = {"correspondence": 1.0, "count": 1.0, "coordinate": 10.0, "reconstruction": 0.1}
    hist = []
    for step in range(300):
        flags = ({"correspondence": True, "capacity": True, "coordinate": False,
                  "reconstruction": False} if step < 50 else
                 {"correspondence": True, "capacity": True, "coordinate": True,
                  "reconstruction": True})
        pred = model(t["fine"])
        out = supervised_losses(pred, st, D, w, flags)
        opt.zero_grad()
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 25 == 0 or step == 299:
            rec = {"step": step, **{k: round(float(v), 5) for k, v in out.items()}}
            hist.append(rec)
            print(rec)
    c0, cT = hist[0], hist[-1]
    c_coord0 = next(h for h in hist if "coordinate" in h)
    assert cT["correspondence"] < 0.5 * c0["correspondence"], "correspondence not fitting"
    assert cT["coordinate"] < 0.5 * c_coord0["coordinate"], "coordinate not fitting"
    print("OVERFIT_CHECK_PASS", json.dumps({"first": c0, "last": cT}))


if __name__ == "__main__":
    main()
