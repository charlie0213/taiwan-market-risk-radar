"""防前視偏誤特徵工程（所有特徵嚴格只依賴 t 日及之前的可取得資料）。"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


FEATURE_AVAILABILITY: Dict[str, str] = {
    # 1. 台股 T 日收盤（13:30）已知：技術面、波動面、成交量、權值股背離
    "bias_ma20": "tw_close_t",
    "bias_ma60": "tw_close_t",
    "bias_ma120": "tw_close_t",
    "ret_5d": "tw_close_t",
    "ret_20d": "tw_close_t",
    "rsi_14": "tw_close_t",
    "realized_vol_20d": "tw_close_t",
    "vol_ratio_20_60": "tw_close_t",
    "downside_vol_20d": "tw_close_t",
    "current_dd_60d": "tw_close_t",
    "vol_zscore_20d": "tw_close_t",
    "tsmc_taiex_div_20d": "tw_close_t",
    # 2. 台股 T 日收盤前已結束之美股/全球總經前一日收盤
    "vix_level": "us_prev_close_before_tw_t",
    "vix_chg_5d": "us_prev_close_before_tw_t",
    "sox_ret_20d": "us_prev_close_before_tw_t",
    "usdtwd_chg_20d": "us_prev_close_before_tw_t",
    "us10y_diff_20d": "us_prev_close_before_tw_t",
    # 3. 台股 T 日盤後公布（證交所/期交所盤後籌碼，僅供 T 日收盤後評分與 T+1 日執行）
    "inst_foreign_net_5d_z": "tw_post_close_t",
    "inst_total_net_5d_z": "tw_post_close_t",
    "margin_chg_20d": "tw_post_close_t",
    "margin_taiex_div_20d": "tw_post_close_t",
    "futures_foreign_oi_net_z60": "tw_post_close_t",
    "futures_foreign_oi_chg_5d": "tw_post_close_t",
}


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0).rolling(window=window, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window=window, min_periods=window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _rolling_zscore(
    series: pd.Series,
    window: int = 60,
    min_periods: Optional[int] = None,
) -> pd.Series:
    """純歷史滾動 z-score（僅使用 t 日及以前資料）。"""
    mp = window if min_periods is None else min_periods
    mean = series.rolling(window=window, min_periods=mp).mean()
    std = series.rolling(window=window, min_periods=mp).std().replace(0.0, np.nan)
    return (series - mean) / std


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """從對齊後之市場資料表建構 Phase 1 核心風險特徵。"""
    if "taiex_close" not in panel.columns:
        raise ValueError("panel 缺少 taiex_close 欄位")

    c = panel["taiex_close"].astype(float)
    ret1 = c.pct_change()

    feats = pd.DataFrame(index=panel.index)

    # 1. 趨勢與均線乖離（技術面）
    ma20 = c.rolling(20, min_periods=20).mean()
    ma60 = c.rolling(60, min_periods=60).mean()
    ma120 = c.rolling(120, min_periods=120).mean()
    feats["bias_ma20"] = (c / ma20) - 1.0
    feats["bias_ma60"] = (c / ma60) - 1.0
    feats["bias_ma120"] = (c / ma120) - 1.0
    feats["ret_5d"] = c.pct_change(5)
    feats["ret_20d"] = c.pct_change(20)
    feats["rsi_14"] = _rsi(c, 14)

    # 2. 波動率與尾端風險（波動面）
    vol20 = ret1.rolling(20, min_periods=20).std() * np.sqrt(252)
    vol60 = ret1.rolling(60, min_periods=60).std() * np.sqrt(252)
    feats["realized_vol_20d"] = vol20
    feats["vol_ratio_20_60"] = vol20 / vol60.replace(0.0, np.nan)
    feats["downside_vol_20d"] = (
        ret1.clip(upper=0.0).rolling(20, min_periods=20).std() * np.sqrt(252)
    )
    feats["current_dd_60d"] = (c / c.rolling(60, min_periods=1).max()) - 1.0

    # 3. 成交量異常（若有）
    if "taiex_volume" in panel.columns:
        v = panel["taiex_volume"].astype(float).replace(0.0, np.nan)
        feats["vol_zscore_20d"] = (
            v - v.rolling(20, min_periods=20).mean()
        ) / v.rolling(20, min_periods=20).std().replace(0.0, np.nan)

    # 4. 權值股集中度與背離（台積電 vs 大盤）
    if "tsmc_close" in panel.columns:
        tsmc = panel["tsmc_close"].astype(float)
        feats["tsmc_taiex_div_20d"] = tsmc.pct_change(20) - c.pct_change(20)

    # 5. 全球總經與風險偏好（已在 data_fetcher 做美股時間對齊）
    if "vix_close" in panel.columns:
        vix = panel["vix_close"].astype(float)
        feats["vix_level"] = vix
        feats["vix_chg_5d"] = vix.pct_change(5)
    if "sox_close" in panel.columns:
        feats["sox_ret_20d"] = panel["sox_close"].astype(float).pct_change(20)
    if "usdtwd_close" in panel.columns:
        feats["usdtwd_chg_20d"] = panel["usdtwd_close"].astype(float).pct_change(20)
    if "us10y_close" in panel.columns:
        feats["us10y_diff_20d"] = panel["us10y_close"].astype(float).diff(20)

    # 6. 台股盤後籌碼面（tw_post_close_t，嚴格只依賴 t 日及之前資料）
    if "inst_foreign_net" in panel.columns:
        f_net = panel["inst_foreign_net"].astype(float)
        f_net_5d = f_net.rolling(5, min_periods=5).sum()
        feats["inst_foreign_net_5d_z"] = _rolling_zscore(f_net_5d, window=60, min_periods=60)
    if "inst_total_net" in panel.columns:
        t_net = panel["inst_total_net"].astype(float)
        t_net_5d = t_net.rolling(5, min_periods=5).sum()
        feats["inst_total_net_5d_z"] = _rolling_zscore(t_net_5d, window=60, min_periods=60)
    if "margin_balance" in panel.columns:
        mb = panel["margin_balance"].astype(float).replace(0.0, np.nan)
        margin_chg_20d = mb.pct_change(20, fill_method=None)
        feats["margin_chg_20d"] = margin_chg_20d
        feats["margin_taiex_div_20d"] = margin_chg_20d - feats["ret_20d"]
    if "futures_foreign_oi_net" in panel.columns:
        foi = panel["futures_foreign_oi_net"].astype(float)
        feats["futures_foreign_oi_net_z60"] = _rolling_zscore(foi, window=60, min_periods=60)
        feats["futures_foreign_oi_chg_5d"] = foi.diff(5)

    return feats
