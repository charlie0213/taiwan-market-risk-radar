"""Taiwan Market Risk Radar CLI 執行入口。

用法：
    python3 -m radar.pipeline --fetch --train --export
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from radar.baseline_model import (
    _empirical_percentile_score,
    _fit_calibrated_fold,
    backtest_strategies,
    compare_walk_forward_models,
    predict_latest_risk,
    run_feature_ablation,
)
from radar.config import RadarConfig
from radar.close_horizons import build_close_horizon_forecast
from radar.data_fetcher import (
    fetch_finmind_chip_panel,
    fetch_yahoo_panel,
    load_existing_active_etf_snapshot,
)
from radar.features import FEATURE_AVAILABILITY, build_features
from radar.labels import compute_current_drawdown_state, compute_forward_labels


# 五大維度子風險分數定義：(特徵名, 高風險方向 +1=越高越危險 / -1=越低或越負越危險)
SUB_RISK_DIMENSIONS: Dict[str, Tuple[str, List[Tuple[str, int]]]] = {
    "technical": (
        "技術面",
        [
            ("bias_ma20", -1),
            ("bias_ma60", -1),
            ("bias_ma120", -1),
            ("ret_5d", -1),
            ("ret_20d", -1),
            ("rsi_14", -1),
        ],
    ),
    "chips": (
        "外資與籌碼",
        [
            ("inst_foreign_net_5d_z", -1),
            ("inst_total_net_5d_z", -1),
            ("margin_chg_20d", 1),
            ("margin_taiex_div_20d", 1),
            ("futures_foreign_oi_net_z60", -1),
            ("futures_foreign_oi_chg_5d", -1),
        ],
    ),
    "macro": (
        "全球總經",
        [
            ("vix_level", 1),
            ("vix_chg_5d", 1),
            ("sox_ret_20d", -1),
            ("usdtwd_chg_20d", 1),
            ("us10y_diff_20d", 1),
        ],
    ),
    "volatility": (
        "市場波動與流動性",
        [
            ("realized_vol_20d", 1),
            ("vol_ratio_20_60", 1),
            ("downside_vol_20d", 1),
            ("current_dd_60d", -1),
            ("vol_zscore_20d", 1),
        ],
    ),
    "breadth": (
        "市場廣度",
        [
            ("tsmc_taiex_div_20d", 1),
            ("vol_zscore_20d", 1),
        ],
    ),
}

MODEL_LIMITATIONS: List[str] = [
    "目前模型仍處於 research_only 研究狀態（尚未同時通過全部選型護欄），僅適合作為風險監控與警示輔助，不可直接作為自動化交易依據。",
    "樣本外機率校準 Brier Score 尚略高於常數基準（Brier Skill Score 仍為負值），事件機率的絕對校準精度仍有改善空間。",
    "在嚴格 T+1 開盤價換倉與單邊交易成本假設下，AI 降倉策略與混合策略之樣本外報酬尚未勝過 Buy & Hold 與單純 MA60 均線避險。",
    "FinMind 台指期外資未平倉（TX）於 2018-06 前缺乏歷史資料（約 28.6% 缺失率），較早 Walk-Forward 折次無法依賴期貨籌碼特徵。",
    "於高波動與深度回撤期間，樹模型（HistGBDT）可能因歷史急跌後反彈樣本而對部分極端特徵給出均值回歸式負貢獻，解讀單一因子貢獻時應搭配波動面與總經面共同檢視。",
    "本系統輸出之綜合風險分數、子維度分數、事件機率與主動式 ETF 快照僅供研究與風險預警參考，不構成任何投資建議。",
]


def sanitize_for_json(obj: Any) -> Any:
    """遞迴將 NaN / Inf 轉為 None（JSON null），並將 NumPy 純量轉為原生型別。"""
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    return obj


def _round_or_none(val: Any, ndigits: int) -> Optional[float]:
    f = float(val)
    return None if not math.isfinite(f) else round(f, ndigits)


def _build_ablation_feature_subsets(feats: pd.DataFrame) -> Dict[str, Any]:
    """依特徵可用時點與資料源建立 17 / 21 / 23 特徵消融子集。"""
    spot_margin_cols = [
        "inst_foreign_net_5d_z",
        "inst_total_net_5d_z",
        "margin_chg_20d",
        "margin_taiex_div_20d",
    ]
    futures_cols = [
        "futures_foreign_oi_net_z60",
        "futures_foreign_oi_chg_5d",
    ]
    core_cols = [
        c for c in feats.columns if FEATURE_AVAILABILITY.get(c) != "tw_post_close_t"
    ]
    subsets: Dict[str, list[str]] = {"core_17": core_cols}
    if any(c in feats.columns for c in spot_margin_cols):
        subsets["core_plus_spot_margin_21"] = core_cols + [
            c for c in spot_margin_cols if c in feats.columns
        ]
    if any(c in feats.columns for c in futures_cols):
        subsets["full_23"] = list(feats.columns)
    return subsets


def _compute_sub_risk_scores(
    feats: pd.DataFrame,
    latest_ts: pd.Timestamp,
    lookback_days: int = 252,
) -> Dict[str, Dict[str, Any]]:
    """計算四大維度子風險分數（0–100，嚴格僅使用截至 latest_ts 的近 252 日歷史分位數）。"""
    hist_window = feats.loc[:latest_ts].tail(lookback_days)
    sub_scores: Dict[str, Dict[str, Any]] = {}

    for dim_key, (label, spec_list) in SUB_RISK_DIMENSIONS.items():
        pcts: List[float] = []
        used_features: List[str] = []
        for col, direction in spec_list:
            if col not in hist_window.columns:
                continue
            series = pd.to_numeric(hist_window[col], errors="coerce").dropna()
            if len(series) < 2 or latest_ts not in series.index:
                continue
            latest_val = float(series.loc[latest_ts])
            if not math.isfinite(latest_val):
                continue
            aligned_hist = series.to_numpy(dtype=float) * float(direction)
            aligned_latest = latest_val * float(direction)
            pct = float(np.mean(aligned_hist <= aligned_latest) * 100.0)
            pcts.append(float(np.clip(pct, 0.0, 100.0)))
            used_features.append(col)

        if pcts:
            dim_score = round(float(np.clip(np.mean(pcts), 0.0, 100.0)), 1)
            sub_scores[dim_key] = {
                "label": label,
                "score": dim_score,
                "features": used_features,
                "available": True,
            }
        else:
            # 缺少該維度特徵（例如離線合成測試未含籌碼欄位）時以中性 50.0 呈現並明確標記
            sub_scores[dim_key] = {
                "label": label,
                "score": 50.0,
                "features": [],
                "available": False,
            }
    return sub_scores


def _build_history_series(
    clean_panel: pd.DataFrame,
    selected_feats: pd.DataFrame,
    target: pd.Series,
    oos_predictions: pd.DataFrame,
    selected_model: str,
    embargo_days: int,
    max_days: int = 756,
) -> List[Dict[str, Any]]:
    """組合近 3 年（預設 756 交易日）歷史風險分數序列：OOS 區間 + 最終模型批量推論之 Live Tail。"""
    records: List[Dict[str, Any]] = []

    # 1. OOS 評估區間（嚴格取 Walk-Forward 真實 OOS 結果）
    for ts, row in oos_predictions.iterrows():
        if ts not in clean_panel.index:
            continue
        close_val = _round_or_none(clean_panel.loc[ts, "taiex_close"], 2)
        score_val = _round_or_none(row["risk_score"], 1)
        prob_val = _round_or_none(row["prob"], 4)
        if close_val is None or score_val is None or prob_val is None:
            continue
        records.append(
            {
                "date": str(pd.Timestamp(ts).date()),
                "taiex_close": close_val,
                "risk_score": score_val,
                "event_probability": prob_val,
                "is_live_tail": False,
            }
        )

    # 2. oos_evaluation_end_date 之後到 latest_data_date 的 Live Tail（以最終已訓練模型批量推論，無洩漏）
    oos_end_ts = oos_predictions.index[-1]
    tail_dates = selected_feats.index[selected_feats.index > oos_end_ts]
    if len(tail_dates) > 0:
        feature_cols = list(selected_feats.columns)
        train_df = selected_feats.join(target.rename("y"), how="inner").dropna(subset=["y"])
        if not train_df.empty and len(np.unique(train_df["y"].to_numpy(dtype=float))) >= 2:
            X_tr = train_df[feature_cols].to_numpy(dtype=float)
            y_tr = train_df["y"].to_numpy(dtype=float)
            final_fold_art = _fit_calibrated_fold(
                X_tr=X_tr,
                y_tr=y_tr,
                model_type=selected_model,
                embargo_days=embargo_days,
                calibrate=True,
            )
            X_tail = selected_feats.loc[tail_dates, feature_cols].to_numpy(dtype=float)
            raw_p_tail = final_fold_art.estimator.predict_raw_proba(X_tail)
            cal_p_tail = final_fold_art.calibrator.transform(raw_p_tail)
            risk_tail = _empirical_percentile_score(final_fold_art.oof_ref_probs, cal_p_tail)

            for ts, cal_p, r_score in zip(tail_dates, cal_p_tail, risk_tail):
                if ts not in clean_panel.index:
                    continue
                close_val = _round_or_none(clean_panel.loc[ts, "taiex_close"], 2)
                score_val = _round_or_none(r_score, 1)
                prob_val = _round_or_none(cal_p, 4)
                if close_val is None or score_val is None or prob_val is None:
                    continue
                records.append(
                    {
                        "date": str(pd.Timestamp(ts).date()),
                        "taiex_close": close_val,
                        "risk_score": score_val,
                        "event_probability": prob_val,
                        "is_live_tail": True,
                    }
                )

    records.sort(key=lambda item: item["date"])
    if max_days > 0 and len(records) > max_days:
        records = records[-max_days:]
    return records


def _compute_multi_horizon_probabilities(
    close: pd.Series,
    selected_feats: pd.DataFrame,
    selected_model: str,
    primary_horizon: int,
    primary_threshold: float,
    primary_latest_pred: Dict[str, Any],
    horizons: Tuple[int, ...] = (5, 10, 20),
    thresholds: Tuple[float, ...] = (0.05, 0.10),
    min_positive_samples: int = 15,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """依同一套防洩漏 Purged OOF + Platt 校準流程，計算未來 5/10/20 日回檔 >= 5% 與 >= 10% 之真實校準機率。"""
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for th in thresholds:
        th_pct = int(round(th * 100))
        th_key = f"dd_{th_pct}pct"
        out[th_key] = {}
        for h in horizons:
            h_key = f"{h}d"
            lbl_df = compute_forward_labels(close, horizon=h, threshold=th)
            col_name = f"y_dd_from_t_{h}d_{th_pct}"
            # Use the same date intersection and mature-label mask as predict_latest_risk.
            y_series = lbl_df[col_name].reindex(selected_feats.index).dropna()
            pos_cnt = int((y_series == 1).sum())
            neg_cnt = int((y_series == 0).sum())
            sample_counts = {"positive_samples": pos_cnt, "negative_samples": neg_cnt}
            # 主目標直接複用已計算好的最終模型推論結果，確保與頂部卡片數值完全一致
            if h == primary_horizon and abs(th - primary_threshold) < 1e-9:
                out[th_key][h_key] = {
                    "horizon_days": h,
                    "threshold_pct": th_pct,
                    "prob": _round_or_none(primary_latest_pred["prob"], 4),
                    "raw_prob": _round_or_none(primary_latest_pred["raw_prob"], 4),
                    "calibration_applied": bool(primary_latest_pred["calibration_applied"]),
                    "calibration_note": str(primary_latest_pred["calibration_note"]),
                    **sample_counts,
                    "status": "ok",
                }
                continue

            if pos_cnt < min_positive_samples or neg_cnt < min_positive_samples:
                out[th_key][h_key] = {
                    "horizon_days": h,
                    "threshold_pct": th_pct,
                    "prob": None,
                    "raw_prob": None,
                    "calibration_applied": False,
                    "calibration_note": f"insufficient_samples(pos={pos_cnt},neg={neg_cnt})",
                    **sample_counts,
                    "status": "insufficient_samples",
                }
                continue

            try:
                pred = predict_latest_risk(
                    features=selected_feats,
                    target=lbl_df[col_name],
                    model_type=selected_model,
                    embargo_days=h,
                )
                out[th_key][h_key] = {
                    "horizon_days": h,
                    "threshold_pct": th_pct,
                    "prob": _round_or_none(pred["prob"], 4),
                    "raw_prob": _round_or_none(pred["raw_prob"], 4),
                    "calibration_applied": bool(pred["calibration_applied"]),
                    "calibration_note": str(pred["calibration_note"]),
                    **sample_counts,
                    "status": "ok",
                }
            except Exception as exc:  # noqa: BLE001
                out[th_key][h_key] = {
                    "horizon_days": h,
                    "threshold_pct": th_pct,
                    "prob": None,
                    "raw_prob": None,
                    "calibration_applied": False,
                    "calibration_note": str(exc),
                    **sample_counts,
                    "status": "error",
                }
    return out


def build_risk_payload(
    panel: pd.DataFrame,
    cfg: RadarConfig,
    etf_json_path: Optional[Union[str, Path]] = None,
    chip_metadata: Optional[Dict[str, Any]] = None,
    run_ablation: bool = True,
    allow_remote_etf: bool = False,
) -> Dict[str, Any]:
    """執行 Walk-Forward 多模型歷史評估、特徵消融與最新有效交易日推論，組裝儀表板輸出資料。"""
    clean_panel = panel.dropna(subset=["taiex_close"]).sort_index()
    if clean_panel.empty:
        raise ValueError("market panel 無有效的 taiex_close 資料。")

    feats = build_features(clean_panel)
    state_df = compute_current_drawdown_state(clean_panel["taiex_close"], lookback=60)
    labels = compute_forward_labels(
        clean_panel["taiex_close"],
        horizon=cfg.primary_horizon,
        threshold=cfg.primary_threshold,
    )

    target_col = f"y_dd_from_t_{cfg.primary_horizon}d_{int(cfg.primary_threshold*100)}"
    subsets = _build_ablation_feature_subsets(feats)

    ablation_summary: Dict[str, Any] = {}
    if run_ablation and len(subsets) > 1:
        ablation_res = run_feature_ablation(
            features=feats,
            target=labels[target_col],
            feature_subsets=subsets,
            min_train_days=cfg.min_train_days,
            test_window_days=cfg.test_window_days,
            embargo_days=cfg.primary_horizon,
        )
        best_cfg = ablation_res["best_config"]
        selected_feature_set = str(best_cfg["feature_set"])
        selected_model = str(best_cfg["model_type"])
        selected_cols = ablation_res["subsets"][selected_feature_set]["features"]
        selected_feats = feats[selected_cols]
        result = ablation_res["subsets"][selected_feature_set]["models"][selected_model]
        guardrail_passed = bool(best_cfg["passes_guardrail"])
        cmp_table = ablation_res["subsets"][selected_feature_set]["comparison_table"]
        sel_metrics = cmp_table[selected_model]
        selection_reason = (
            f"經 17/21/23 特徵消融比較，最佳研究配置為 {selected_feature_set}（{len(selected_cols)} 特徵）+ {selected_model}："
            f"PR-AUC {sel_metrics['pr_auc']}、Brier {sel_metrics['brier_score']}（常數基準 {sel_metrics['naive_brier_score']}，BSS {sel_metrics['brier_skill_score']}）、"
            f"誤報天數 {sel_metrics['false_alert_days']}（亮燈率 {sel_metrics['oos_alert_rate']*100:.1f}%）；"
            f"選型護欄：{'通過' if guardrail_passed else '未通過（research_only）'}。"
        )
        ablation_summary = {
            "rows": ablation_res["rows"],
            "best_config": best_cfg,
        }
    else:
        cmp_res = compare_walk_forward_models(
            features=feats,
            target=labels[target_col],
            min_train_days=cfg.min_train_days,
            test_window_days=cfg.test_window_days,
            embargo_days=cfg.primary_horizon,
        )
        selected_feature_set = next(iter(subsets.keys()))
        selected_model = str(cmp_res["selected_model"])
        selected_feats = feats
        result = cmp_res["models"][selected_model]
        guardrail_passed = bool(cmp_res["guardrail_passed"])
        cmp_table = cmp_res["comparison_table"]
        selection_reason = str(cmp_res["selection_reason"])

    strat_cmp = backtest_strategies(
        close=clean_panel["taiex_close"],
        oos_risk_score=result.oos_predictions["risk_score"],
        one_way_cost_bps=cfg.one_way_cost_bps,
        open_price=clean_panel["taiex_open"] if "taiex_open" in clean_panel.columns else None,
    )

    # 2018-09 後期貨完整區間純淨子樣本檢驗（排除前期期貨 28.6% 缺失，驗證模型非靠缺失年份作弊）
    clean_subsample_summary: Dict[str, Any] = {}
    if run_ablation and "full_23" in subsets:
        clean_start = pd.Timestamp("2018-09-01")
        sub_feats = feats.loc[feats.index >= clean_start]
        sub_target = labels[target_col].reindex(sub_feats.index)
        valid_sub_n = int(sub_target.dropna().shape[0])
        sub_min_train = 500
        if valid_sub_n >= sub_min_train + cfg.primary_horizon + 50:
            sub_ablation = run_feature_ablation(
                features=sub_feats,
                target=sub_target,
                feature_subsets=subsets,
                min_train_days=sub_min_train,
                test_window_days=cfg.test_window_days,
                embargo_days=cfg.primary_horizon,
            )
            fut_missing = (
                float(sub_feats["futures_foreign_oi_net_z60"].isna().mean())
                if "futures_foreign_oi_net_z60" in sub_feats.columns
                else None
            )
            clean_subsample_summary = {
                "start_date": "2018-09-01",
                "end_date": str(sub_target.dropna().index[-1].date()),
                "min_train_days": sub_min_train,
                "futures_z60_missing_ratio": _round_or_none(fut_missing, 4)
                if fut_missing is not None
                else None,
                "rows": sub_ablation["rows"],
                "best_config": sub_ablation["best_config"],
            }

    # 使用與 Walk-Forward 一致的同 Fold 內部 Purged OOF 分布計算最新有效交易日百分位風險分數
    latest_pred = predict_latest_risk(
        features=selected_feats,
        target=labels[target_col],
        model_type=selected_model,
        embargo_days=cfg.primary_horizon,
    )
    latest_ts = latest_pred["latest_timestamp"]
    latest_score = float(latest_pred["risk_score"])
    latest_prob = float(latest_pred["prob"])
    latest_raw_prob = float(latest_pred["raw_prob"])
    latest_date = str(latest_pred["latest_date"])
    oos_end_date = str(result.oos_predictions.index[-1].date())
    etf_info = load_existing_active_etf_snapshot(
        source=etf_json_path,
        allow_remote=allow_remote_etf,
    )
    history_series = _build_history_series(
        clean_panel=clean_panel,
        selected_feats=selected_feats,
        target=labels[target_col],
        oos_predictions=result.oos_predictions,
        selected_model=selected_model,
        embargo_days=cfg.primary_horizon,
        max_days=756,
    )
    sub_risk_scores = _compute_sub_risk_scores(
        feats=feats,
        latest_ts=latest_ts,
        lookback_days=252,
    )
    horizon_probabilities = _compute_multi_horizon_probabilities(
        close=clean_panel["taiex_close"],
        selected_feats=selected_feats,
        selected_model=selected_model,
        primary_horizon=cfg.primary_horizon,
        primary_threshold=cfg.primary_threshold,
        primary_latest_pred=latest_pred,
    )

    active_feature_availability = {
        col: FEATURE_AVAILABILITY.get(col, "unknown") for col in selected_feats.columns
    }

    out_payload = {
        "model_version": f"phase2.2-{selected_model}-{selected_feature_set}-purged-oof-v0.2.2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "latest_data_date": latest_date,
        "oos_evaluation_end_date": oos_end_date,
        "final_model_train_end_date": str(latest_pred["train_end_date"]),
        "target_definition": f"未來 {cfg.primary_horizon} 個交易日內相對於當日收盤最大跌幅 >= {int(cfg.primary_threshold*100)}%",
        "latest": {
            "taiex_close": _round_or_none(clean_panel.loc[latest_ts, "taiex_close"], 2),
            "risk_score": _round_or_none(latest_score, 1),
            "risk_level": cfg.risk_level_label(latest_score),
            "event_probability": _round_or_none(latest_prob, 4),
            "raw_event_probability": _round_or_none(latest_raw_prob, 4),
            "percentile_reference_source": str(latest_pred["percentile_reference_source"]),
            "calibration_applied": bool(latest_pred["calibration_applied"]),
            "calibration_note": str(latest_pred["calibration_note"]),
            "current_dd_60d_pct": _round_or_none(
                float(state_df.loc[latest_ts, "current_dd_60d"]) * 100.0, 2
            ),
        },
        "sub_risk_scores": sub_risk_scores,
        "horizon_probabilities": horizon_probabilities,
        "close_horizon_forecast": build_close_horizon_forecast(clean_panel["taiex_close"], feats),
        "history_series": history_series,
        "model_limitations": list(MODEL_LIMITATIONS),
        "feature_contributions": latest_pred["feature_contributions"],
        "daily_metrics": result.daily_metrics,
        "event_metrics": result.event_metrics,
        "model_comparison": {
            "selected_feature_set": selected_feature_set,
            "selected_model": selected_model,
            "guardrail_passed": guardrail_passed,
            "selection_reason": selection_reason,
            "comparison_table": cmp_table,
        },
        "ablation_study": ablation_summary,
        "clean_futures_subsample_201809": clean_subsample_summary,
        "strategy_comparison": strat_cmp,
        "active_etf_integration": etf_info,
        "data_quality": {
            "missing_ratio_by_col": {
                k: _round_or_none(v, 4) for k, v in clean_panel.isna().mean().items()
            },
            "feature_availability": active_feature_availability,
            "finmind_chips": chip_metadata if chip_metadata is not None else {},
            "note": "美股與匯率特徵採前一個已結束美股交易日對齊；台股籌碼特徵為 T 日盤後公布（tw_post_close_t），策略回測改採 T+1 開盤價執行換倉以反映隔夜跳空。",
        },
    }
    return sanitize_for_json(out_payload)


def export_risk_json(payload: Dict[str, Any], out_path: Path) -> Path:
    """嚴格以標準 JSON（allow_nan=False）寫出儀表板資料。"""
    clean_payload = sanitize_for_json(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(clean_payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Taiwan Market Risk Radar 管線")
    parser.add_argument("--fetch", action="store_true", help="抓取最新 Yahoo Finance 資料")
    parser.add_argument("--train", action="store_true", help="執行 Walk-Forward 基準回測")
    parser.add_argument("--export", action="store_true", help="輸出 web/data/latest_risk.json")
    parser.add_argument("--start", default="2015-01-01", help="歷史資料起始日期")
    parser.add_argument("--etf-json", default=None, help="既有主動 ETF 追蹤 latest.json 路徑或 URL")
    args = parser.parse_args()

    cfg = RadarConfig()
    cache_csv = Path("data/cache/market_panel.csv")

    if args.fetch or not cache_csv.exists():
        panel = fetch_yahoo_panel(cfg, start_date=args.start, cache_path=cache_csv)
    else:
        panel = pd.read_csv(cache_csv, index_col="date", parse_dates=True)

    panel = panel.dropna(subset=["taiex_close"]).sort_index()
    chip_df, chip_meta = fetch_finmind_chip_panel(
        taiex_index=panel.index,
        start_date=args.start,
        force_refresh=args.fetch,
    )
    existing_chip_cols = [c for c in chip_df.columns if c in panel.columns]
    if existing_chip_cols:
        panel = panel.drop(columns=existing_chip_cols)
    panel = panel.join(chip_df, how="left")

    out_payload = build_risk_payload(
        panel=panel,
        cfg=cfg,
        etf_json_path=args.etf_json,
        chip_metadata=chip_meta,
        allow_remote_etf=True,
    )

    if args.export:
        out_path = export_risk_json(out_payload, Path("web/data/latest_risk.json"))
        print(f"已匯出儀表板資料：{out_path}")
    else:
        print(
            json.dumps(
                out_payload["daily_metrics"],
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
