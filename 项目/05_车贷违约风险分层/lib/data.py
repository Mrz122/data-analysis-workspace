# -*- coding: utf-8 -*-
"""共享数据加载：原始车贷违约表只读加载，基础清洗与口径常量在 features.py。"""
import pandas as pd

from paths import RAW_CSV, TARGET


def load_raw():
    df = pd.read_csv(RAW_CSV, low_memory=False)
    assert TARGET in df.columns, f"missing target column {TARGET}"
    return df
