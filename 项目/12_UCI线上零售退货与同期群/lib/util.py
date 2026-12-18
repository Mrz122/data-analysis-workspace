# -*- coding: utf-8 -*-
"""JSON 输出小工具：把 numpy 标量转成原生类型。"""
import json
import math

import numpy as np


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if np.isnan(v) or np.isinf(v) else v
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serializable: {type(o)}")


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=_default, allow_nan=False)


def pct(a, b):
    return None if b == 0 else float(a / b)


def wilson_ci(k, n, z=1.96):
    """二项比例 Wilson 95% 置信区间；n=0 时返回 null。"""
    if n == 0:
        return {"low": None, "high": None}
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"low": max(0.0, center - half), "high": min(1.0, center + half)}
