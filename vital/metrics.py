from typing import Dict, Iterable, Optional

import numpy as np


def regression_metrics(preds: Iterable[Optional[float]], gts: Iterable[float]) -> Dict[str, Optional[float]]:
    pred_arr = np.asarray([np.nan if p is None else p for p in preds], dtype=np.float32)
    gt_arr = np.asarray(list(gts), dtype=np.float32)
    valid = np.isfinite(pred_arr)
    pred_arr = pred_arr[valid]
    gt_arr = gt_arr[valid]
    if pred_arr.size == 0:
        return {"mae": None, "rmse": None, "pearson_r": None, "std": None, "n": 0}
    pearson = None
    if pred_arr.size >= 2 and pred_arr.std() > 1e-6 and gt_arr.std() > 1e-6:
        pearson = float(np.corrcoef(gt_arr, pred_arr)[0, 1])
    err = pred_arr - gt_arr
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "pearson_r": pearson,
        "std": float(err.std()),
        "n": int(pred_arr.size),
    }
