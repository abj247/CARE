"""CLEVR-era helper, imported by the trainers; not used by the paper's tasks.

Object level metrics between a predicted and a ground truth scene (analysis only)."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def object_metrics(pred, gt):
    if pred is None:
        return {"n_pred": 0, "n_halluc": 0, "obj_recall": 0.0, "obj_precision": 0.0,
                "attr_acc": 0.0, "pos_err": 200.0, "dup_rate": 0.0}
    n, m = len(pred), len(gt)
    if n == 0:
        return {"n_pred": 0, "n_halluc": 0, "obj_recall": 0.0, "obj_precision": 0.0,
                "attr_acc": 0.0, "pos_err": 200.0, "dup_rate": 0.0}
    # cost: must agree on color and shape to count as the same object; tie break by position
    C = np.full((n, m), 1e6)
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            if p["color"] == g["color"] and p["shape"] == g["shape"]:
                d = 0.0
                if p["x"] is not None and p["y"] is not None:
                    d = np.hypot(p["x"] - g["x"], p["y"] - g["y"]) / 600.0
                C[i, j] = d
    r, c = linear_sum_assignment(C)
    pairs = [(i, j) for i, j in zip(r, c) if C[i, j] < 1e5]
    k = len(pairs)
    attr = [np.mean([pred[i]["size"] == gt[j]["size"], pred[i]["material"] == gt[j]["material"]]) for i, j in pairs]
    pos = [np.hypot(pred[i]["x"] - gt[j]["x"], pred[i]["y"] - gt[j]["y"]) for i, j in pairs
           if pred[i]["x"] is not None and pred[i]["y"] is not None]
    keys = [(o["color"], o["shape"], o["size"], o["material"]) for o in pred]
    return {"n_pred": n, "n_halluc": n - k, "obj_recall": k / max(1, m), "obj_precision": k / n,
            "attr_acc": float(np.mean(attr)) if attr else 0.0,
            "pos_err": float(np.mean(pos)) if pos else 200.0,
            "dup_rate": 1 - len(set(keys)) / n}
