"""回檔事件標籤與市場狀態定義（嚴格區分預測、最大回撤與當前狀態）。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_current_drawdown_state(
    close: pd.Series, lookback: int = 60
) -> pd.DataFrame:
    """計算預測當下 t 日「是否已處於回檔中」（嚴格只用 t 日及過去資訊）。"""
    rolling_peak = close.rolling(window=lookback, min_periods=1).max()
    current_dd = (close / rolling_peak) - 1.0
    return pd.DataFrame(
        {
            f"current_dd_{lookback}d": current_dd,
            f"in_drawdown_5pct_{lookback}d": (current_dd <= -0.05).astype(int),
            f"in_drawdown_10pct_{lookback}d": (current_dd <= -0.10).astype(int),
        },
        index=close.index,
    )


def compute_forward_labels(
    close: pd.Series, horizon: int = 20, threshold: float = 0.10
) -> pd.DataFrame:
    """計算未來 H 個交易日內的兩類明確分離標籤：
    1. fwd_close_drop: (C_{t+H} / C_t - 1) <= -threshold
    2. fwd_max_dd_from_t: min_{1<=k<=H} (C_{t+k} / C_t - 1) <= -threshold
    3. fwd_peak_to_trough_dd: 未來區間 [t, t+H] 內任一高點到後續低點之最大回撤 <= -threshold

    最後 H 筆無法得知未來結果，一律設為 NaN，避免末端標籤污染。
    """
    values = close.to_numpy(dtype=float)
    n = len(values)

    fwd_ret = np.full(n, np.nan)
    fwd_min_from_t = np.full(n, np.nan)
    fwd_p2t_dd = np.full(n, np.nan)

    for i in range(n - horizon):
        c0 = values[i]
        if not np.isfinite(c0) or c0 <= 0:
            continue
        window = values[i + 1 : i + horizon + 1]
        if not np.all(np.isfinite(window)):
            continue
        fwd_ret[i] = (window[-1] / c0) - 1.0
        fwd_min_from_t[i] = (np.min(window) / c0) - 1.0

        # 區間內 [t, t+H] 高點到後續低點最大回撤
        seg = values[i : i + horizon + 1]
        running_max = np.maximum.accumulate(seg)
        p2t = np.min((seg / running_max) - 1.0)
        fwd_p2t_dd[i] = p2t

    out = pd.DataFrame(
        {
            f"fwd_ret_{horizon}d": fwd_ret,
            f"fwd_min_from_t_{horizon}d": fwd_min_from_t,
            f"fwd_p2t_dd_{horizon}d": fwd_p2t_dd,
            f"y_close_drop_{horizon}d_{int(threshold*100)}": np.where(
                np.isnan(fwd_ret), np.nan, (fwd_ret <= -threshold).astype(float)
            ),
            f"y_dd_from_t_{horizon}d_{int(threshold*100)}": np.where(
                np.isnan(fwd_min_from_t),
                np.nan,
                (fwd_min_from_t <= -threshold).astype(float),
            ),
            f"y_p2t_dd_{horizon}d_{int(threshold*100)}": np.where(
                np.isnan(fwd_p2t_dd), np.nan, (fwd_p2t_dd <= -threshold).astype(float)
            ),
        },
        index=close.index,
    )
    return out
