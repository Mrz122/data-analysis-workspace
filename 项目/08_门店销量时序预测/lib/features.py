# -*- coding: utf-8 -*-
"""特征工程与样本构建。

口径红线：
1. 特征只用起点 T_s 及之前的信息；目标日的日历 / 促销计划 / 油价属当日已知，可用
2. 训练起点与评估起点严格不相交
3. 内验只用训练起点的最后 2 个，禁用评估窗调参
4. transactions 与 sales 同期，不是特征
5. 周内异质性特征组（W 组）只做「水平 × 形状」的解耦，特征时点按 T 截断
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import HORIZON as H, CLOSED_DAYS, OUT
import data as D

# 基础特征：序列历史统计 + 目标日已知信息 + 门店静态属性
BASE_FEAT = ["s_mean", "s_med", "s_std", "mean28", "std28", "mean56", "mean364",
             "val_T", "val_T7", "zero_rate28", "promo_T", "promo_mean28",
             "prof_wd", "h", "weekday", "month", "day", "is_weekend", "is_payday",
             "days_to_month_end", "promo_d", "oil", "is_holiday",
             "fam_code", "type_code", "cluster"]

RECENT_FEAT = ["mean3", "mean7", "mean14"]

# 时间特征三组：A 周期日历可外推；B 绝对时间轴必越界；C 序列自身趋势
CAL_FEAT = ["doy", "woy", "sin1", "cos1", "sin2", "cos2", "sin3", "cos3"]
AXIS_FEAT = ["trend_abs", "year"]
TREND_FEAT = ["slope28", "slope56", "trend_ratio"]

PROMO_FEAT = ["promo_T", "promo_mean28", "promo_d"]

# ---------------------------------------------------------------- W 组：周内异质性
# 动机：周末/工作日量级不同（历史市场层面周末 uplift 中位 1.43）。
# 但基础集里 mean28 等是「含周末的混合水平」，prof_wd 又是「周末专属水平」，
# 两者同时进模型等于把周末抬升计入两次。这里把「水平」与「形状」拆开：
#   水平（level）  lvl_wd      只用工作日算的近期水平，剥离周末抬升
#   形状（shape）  prof_rel    该序列在目标星期几相对自身周均的倍率（无量纲）
#                wk_ratio     该序列的周末抬升强度（周末日均 / 工作日日均）
#                wk_ratio_x   显式交互：目标日是周末时才生效
# 另有星期几哑变量（weekday 是序数，树只能切阈值，分不开周六与周日）与假日链特征。
WD_DUMMY = ["wd_d0", "wd_d1", "wd_d2", "wd_d3", "wd_d4", "wd_d5", "wd_d6"]
SHAPE_FEAT = ["prof_rel", "prof56_rel", "wd_rel_lvl", "lvl_wd", "wk_ratio", "wk_ratio_x"]
HOLIDAY_FEAT = ["hol_next1", "hol_prev1", "hol_dense", "hol_x_we", "hol_trans"]
WEEK_FEAT = WD_DUMMY + SHAPE_FEAT + HOLIDAY_FEAT

# W 组内部三块，可单独消融
W1_DUMMY = WD_DUMMY
W2_SHAPE = SHAPE_FEAT
W3_HOLIDAY = HOLIDAY_FEAT


class Dataset:
    """构建面板与起点特征缓存，供 build() 反复取用。

    back>0 时把评估窗向前平移 back 个 16 天窗口，训练集随之截断，口径不变。
    """

    def __init__(self, n_starts=45, verbose=True, back=0, win_start=None):
        """win_start 指定评估窗首日（不传则按 back 从数据末端回退）。

        用于按月等非 16 天整倍数对齐的分段复核：评估窗固定 16 天，
        起点可以是任意日期，训练集仍只到评估窗首日之前一天。
        """
        pf, cf, sf = (OUT / "02_panel.parquet", OUT / "02_calendar.parquet",
                      OUT / "02_stores.parquet")
        if not pf.exists():
            raise FileNotFoundError("缺少 out/02_panel.parquet —— 请先运行 02_数据预处理")
        panel = pd.read_parquet(pf)
        cal = pd.read_parquet(cf)
        stores = pd.read_parquet(sf).set_index("store_nbr")

        # 必须转 float64：float32 在 mean364 / 斜率这类长窗累加上有可见误差，
        # 会改变 LightGBM 的分裂点，使 WAPE 漂移 0.1~0.2pp（实测确有可见漂移）
        self.mat = D.to_matrix(panel, "sales").astype(np.float64)
        self.promo = D.to_matrix(panel, "onpromotion").astype(np.float64)
        self.dates = self.mat.columns
        end = len(self.dates) - H * back if win_start is None else self.dates.get_loc(
            pd.Timestamp(win_start)) + H
        self.T = self.dates[end - H - 1]
        self.ev_dates = self.dates[end - H: end]
        self.n_seq = len(self.mat)

        self.oil = cal.set_index("date")["oil"]
        self.hday = cal.set_index("date")[["is_holiday", "holiday_lead1", "holiday_lag1"]].copy()
        # 移位假日（type == 'Transfer'）：假期被挪到工作日，周末客流被吸走
        self.hday["is_trans"] = (cal.set_index("date")["h_type"] == "Transfer").astype(int)

        fam = self.mat.index.get_level_values("family")
        sno = self.mat.index.get_level_values("store_nbr")
        self.fam, self.sno = fam, sno
        meta = stores.loc[sno]
        self.fam_f = pd.Categorical(fam).codes.astype(float)
        self.type_f = pd.Categorical(meta["type"]).codes.astype(float)
        self.cluster = meta["cluster"].values.astype(float)

        self.start_pos = [self.dates.get_loc(self.T - pd.Timedelta(days=H * (k + 1)))
                          for k in range(n_starts)][::-1]
        self.pos_T = self.dates.get_loc(self.T)
        self.cache = {p: self._start_feats(p) for p in self.start_pos}
        self.cache[self.pos_T] = self._start_feats(self.pos_T)

        # 假日密度（±2 天内还有几天是假日）：holiday_lead1/lag1 只看 ±1 天，
        # 而「假日链」（连休）在 2016/2017 的 8 月都出现过，±1 抓不住
        _hf = self.hday["is_holiday"].reindex(self.dates).fillna(0.0)
        self.hol_near2 = (_hf.shift(-2).fillna(0.0) + _hf.shift(2).fillna(0.0))

        # 时点护栏内置：主训练路径不再依赖外部审计脚本兜底（S-05）
        tr_max = self.dates[max(p + H for p in self.start_pos)]
        assert tr_max < self.ev_dates[0], (
            f'训练目标日最大 {tr_max.date()} 晚于评估窗首日 '
            f'{self.ev_dates[0].date()} —— 时点越界')
        assert not any(d in CLOSED_DAYS for d in self.ev_dates), (
            '评估窗含停业日 —— 请先检查 02_数据预处理 的 CLOSED_DAYS')

        if verbose:
            print(f"序列 {self.n_seq:,} | T = {self.T.date()} | 训练起点 {n_starts} 个 | "
                  f"预测 {self.ev_dates[0].date()}~{self.ev_dates[-1].date()}")

    # -------------------------------------------------------------- 起点侧
    def _start_feats(self, i):
        h = self.mat.values[:, : i + 1]
        pm = self.promo.values[:, : i + 1]
        last28 = h[:, -28:]
        wd28 = np.array([d.weekday() for d in self.dates[i - 27: i + 1]])
        prof = np.stack([last28[:, wd28 == k].mean(1) for k in range(7)], 1)
        # 56 天窗口（每星期几 8 个样本）：28 天只有 4 个样本，剖面自身 p90 相对差达 31~39%
        last56 = h[:, -56:]
        wd56 = np.array([d.weekday() for d in self.dates[i - 55: i + 1]])
        prof56 = np.stack([last56[:, wd56 == k].mean(1) for k in range(7)], 1)
        # 只用工作日算的水平：把周末抬升从「水平」里剥掉，避免与 prof 重复计入
        lvl_wd = last28[:, wd28 < 5].mean(1)
        return {
            "s_mean": h.mean(1), "s_med": np.median(h, 1), "s_std": h.std(1),
            "mean3": h[:, -3:].mean(1), "mean7": h[:, -7:].mean(1),
            "mean14": h[:, -14:].mean(1),
            "mean28": last28.mean(1), "std28": last28.std(1),
            "mean56": h[:, -56:].mean(1), "mean364": h[:, -364:].mean(1),
            # val_T7 = T-7（与起点同星期几）。此处修正了一处下标偏差：
            # h[:, -7] 实际取到的是 T-6，与特征名的「T-7」不符
            "val_T": h[:, -1], "val_T7": h[:, -8],
            "zero_rate28": (last28 == 0).mean(1),
            "promo_T": pm[:, -1], "promo_mean28": pm[:, -28:].mean(1),
            "prof": prof, "prof56": prof56,
            "prof_mean": prof.mean(1), "prof56_mean": prof56.mean(1),
            "lvl_wd": lvl_wd, "wk_ratio": self._wk_ratio(prof56),
            **self._trend_feats(h),
        }

    @staticmethod
    def _wk_ratio(prof):
        """周末抬升强度 = 周末日均 / 工作日日均（近 56 天剖面，无量纲）。

        用 56 天而非 28 天：每星期几 8 个样本比 4 个样本稳定。
        分母为 0 的序列（整周零销量）返回 1.0，避免除零产生 inf。
        """
        we = prof[:, 5:].mean(1)
        wd = prof[:, :5].mean(1)
        return np.where(wd > 1e-6, we / np.maximum(wd, 1e-6), 1.0)

    @staticmethod
    def _trend_feats(h):
        """最近 28 / 56 天对时间的最小二乘斜率，除以自身水平 +1 做相对化。

        序列量级从 0 到上万，绝对斜率不可跨序列比较；分母 +1 是因为 31% 的格子为 0。
        """
        out = {}
        for n in (28, 56):
            y = h[:, -n:].astype(np.float64)
            x = np.arange(n, dtype=np.float64)
            xc = x - x.mean()
            out[f"slope{n}"] = (y @ xc / float((xc ** 2).sum())) / (y.mean(1) + 1.0)
        m28, m56 = h[:, -28:].mean(1), h[:, -56:].mean(1)
        out["trend_ratio"] = m28 / (m56 + 0.5) - 1.0
        return out

    # -------------------------------------------------------------- 样本
    def build(self, pairs, feats=None, meta_cols=("start", "date", "h"), with_shape=False):
        """pairs: [(起点列位置, h), ...] → X, y, meta

        with_shape=True 时额外返回形状因子 s（该序列在目标星期几相对自身周均的倍率），
        供「去季节化目标」用：训练时 y/s，预测时 pred×s，把水平与星期几形状拆开建模。
        """
        feats = list(feats or BASE_FEAT)
        Xb, yb, mb, sb = [], [], [], []
        for p, h in pairs:
            d = self.dates[p + h]
            c = self.cache[p]
            col = {k: v for k, v in c.items() if k not in ("prof", "prof56")}
            wd_t = int(d.weekday())
            prof_wd = c["prof"][:, wd_t]
            prof56_wd = c["prof56"][:, wd_t]
            col["prof_wd"] = prof_wd
            col["prof56_wd"] = prof56_wd
            col["fam_code"], col["type_code"], col["cluster"] = self.fam_f, self.type_f, self.cluster

            # 骨架固定为 n_seq 行：若 feats 全为目标日标量，按交集建表会得到 0 行且不报错
            df_ = pd.DataFrame(index=np.arange(self.n_seq))
            for k, v in col.items():
                if k in feats:
                    df_[k] = v
            assert len(df_) == self.n_seq, f"骨架行数 {len(df_)} != 序列数 {self.n_seq}"

            doy = d.dayofyear
            ang = 2 * np.pi * doy / 365.25
            is_we = int(d.weekday() >= 5)
            hol_now = float(self.hday["is_holiday"].get(d, 0))
            scal = {
                "h": h, "weekday": wd_t, "month": d.month, "day": d.day,
                "is_weekend": is_we,
                "is_payday": int(d.day == 15 or d.is_month_end),
                "days_to_month_end": d.days_in_month - d.day,
                "promo_d": self.promo[d].values,
                "oil": float(self.oil.get(d, np.nan)),
                "is_holiday": hol_now,
                "doy": doy, "woy": int(d.isocalendar()[1]),
                "trend_abs": (d - self.dates[0]).days, "year": d.year,
                "sin1": np.sin(ang), "cos1": np.cos(ang),
                "sin2": np.sin(2 * ang), "cos2": np.cos(2 * ang),
                "sin3": np.sin(3 * ang), "cos3": np.cos(3 * ang),
                # ---- W 组：目标日侧
                **{f"wd_d{k}": float(k == wd_t) for k in range(7)},
                "prof_rel": prof_wd / np.maximum(c["prof_mean"], 1e-6),
                "prof56_rel": prof56_wd / np.maximum(c["prof56_mean"], 1e-6),
                "wd_rel_lvl": prof_wd / np.maximum(c["lvl_wd"], 1e-6),
                "wk_ratio_x": is_we * c["wk_ratio"],
                "hol_next1": float(self.hday["holiday_lead1"].get(d, 0)),
                "hol_prev1": float(self.hday["holiday_lag1"].get(d, 0)),
                "hol_dense": hol_now + float(self.hday["holiday_lead1"].get(d, 0))
                             + float(self.hday["holiday_lag1"].get(d, 0))
                             + float(self.hol_near2.get(d, 0)),
                "hol_x_we": hol_now * is_we,
                "hol_trans": float(self.hday["is_trans"].get(d, 0)),
            }
            for k, v in scal.items():
                if k in feats:
                    df_[k] = v
            Xb.append(df_[feats].values.astype(np.float32))
            yb.append(self.mat.values[:, p + h].astype(np.float32))
            if with_shape:
                # 形状因子：该序列在目标星期几相对自身周均的倍率。
                # 裁剪到 [0.2, 3.0]：整周零销量的序列分母近 0，不裁会放大成 inf
                sb.append(np.clip(prof_wd / np.maximum(c["prof_mean"], 1e-6), 0.2, 3.0))

            meta = {"start": self.dates[p], "date": d, "h": h,
                    "store_nbr": self.sno, "family": self.fam}
            row = {}
            for k in meta_cols:
                v = meta[k]
                row[k] = np.repeat(v, self.n_seq) if (np.isscalar(v) or isinstance(v, pd.Timestamp)) else v
            mb.append(pd.DataFrame(row))
        if with_shape:
            return np.vstack(Xb), np.concatenate(yb), pd.concat(mb, ignore_index=True), np.concatenate(sb)
        return np.vstack(Xb), np.concatenate(yb), pd.concat(mb, ignore_index=True)

    def train_pairs(self):
        return [(p, h) for p in self.start_pos for h in range(1, H + 1)]

    def eval_pairs(self):
        return [(self.pos_T, h) for h in range(1, H + 1)]

    def fit_split(self, feats=None, with_meta=False, deseason=False):
        """返回 Xfit, yfit, Xva, yva, meta；内验 = 训练起点里的最后 2 个。

        deseason=True 时目标改为去季节化水平（y / 星期几形状因子），
        **返回值末尾多一个 shape 因子 s**，调用方预测后乘回。
        动机见 03b：把「水平 × 形状」拆开，树不必再学乘法。

        注意：只有 deseason=True 时才多返回 s，默认调用的元数保持 5 个，
        避免下游已有代码解包失败。
        """
        if deseason:
            X, y, m, s = self.build(self.train_pairs(), feats=feats, with_shape=True)
            ok = ~m["date"].isin(CLOSED_DAYS).values
            X, y, m, s = X[ok], y[ok], m[ok].reset_index(drop=True), s[ok]
            y = y / s
        else:
            X, y, m = self.build(self.train_pairs(), feats=feats)
            ok = ~m["date"].isin(CLOSED_DAYS).values
            X, y, m = X[ok], y[ok], m[ok].reset_index(drop=True)
            s = None
        vmask = m["start"].isin([self.dates[p] for p in self.start_pos[-2:]]).values
        meta = ((m[~vmask].reset_index(drop=True), m[vmask].reset_index(drop=True))
                if with_meta else m)
        if deseason:
            return X[~vmask], y[~vmask], X[vmask], y[vmask], meta, s
        return X[~vmask], y[~vmask], X[vmask], y[vmask], meta

    def eval_set(self, feats=None, full=False, deseason=False):
        cols = ("date", "h", "store_nbr", "family") if full else ("date", "h")
        if deseason:
            X, y, m, s = self.build(self.eval_pairs(), feats=feats, meta_cols=cols, with_shape=True)
            return X, y, m, s
        return self.build(self.eval_pairs(), feats=feats, meta_cols=cols)

    # -------------------------------------------------------------- 汇总序列
    def agg_series(self, level="family", end_pos=None):
        """把 1782 条序列汇总到品类 / 全店，供 SARIMAX 之类的统计模型使用。"""
        pos = self.pos_T if end_pos is None else end_pos
        block = self.mat.values[:, : pos + 1]
        if level == "total":
            return pd.DataFrame({"total": block.sum(0)}, index=self.dates[: pos + 1])
        g = pd.DataFrame(block.T, index=self.dates[: pos + 1],
                         columns=self.fam).groupby(level=0, axis=1).sum()
        return g


def fit_lgb(Xfit, yfit, Xva, yva, feats, objective="regression", seed=42,
            weight=None, wva=None, rounds=1200, es=60, **kw):
    """统一训练入口；weight 只作用于训练集，保证早停口径一致。"""
    params = dict(objective=objective, learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=50, feature_fraction=0.85, bagging_fraction=0.85,
                  bagging_freq=1, verbose=-1, num_threads=8, seed=seed)
    if objective == "tweedie":
        params["tweedie_variance_power"] = 1.2
        params["metric"] = "mae"
    elif objective == "quantile":
        params["alpha"] = kw.pop("alpha", 0.5)
        params["metric"] = "quantile"
    else:
        params["metric"] = "mae"
    params.update(kw)
    ds_f = lgb.Dataset(Xfit, yfit, feature_name=feats, weight=weight)
    ds_v = lgb.Dataset(Xva, yva, reference=ds_f, weight=wva)
    return lgb.train(params, ds_f, num_boost_round=rounds, valid_sets=[ds_v],
                     callbacks=[lgb.early_stopping(es, verbose=False)])
