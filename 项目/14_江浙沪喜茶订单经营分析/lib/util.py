# -*- coding: utf-8 -*-
"""JSON 输出、百分比、统计小工具（与项目 12 的约定保持一致）。"""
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
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"not serializable: {type(o)}")


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, ensure_ascii=False, indent=1, default=_default, allow_nan=False)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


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


def hhi(shares):
    """份额（0–1）计算的 HHI，取值范围 0–10000。"""
    return float(sum(s * s for s in shares) * 10000)


def norm_entropy(shares):
    """归一化熵：H / ln(K)；K<=1 返回 null。"""
    k = len(shares)
    if k <= 1:
        return None
    h = -sum(s * math.log(s) for s in shares if s > 0)
    return float(h / math.log(k))


def r2(x):
    return None if x is None else round(float(x), 2)


def r4(x):
    return None if x is None else round(float(x), 4)