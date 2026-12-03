"""Taiwan Market Risk Radar 每日排程更新與跨階預警腳本。

用法：
    python3 scripts/daily_update.py
    python3 scripts/daily_update.py --no-fetch
    python3 scripts/daily_update.py --etf-source path/to/latest.json --output web/data/latest_risk.json --history data/alert_history.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# 確保以 `python3 scripts/daily_update.py` 直接執行時可正確載入專案根目錄的 radar 套件
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar.config import RadarConfig
from radar.data_fetcher import fetch_finmind_chip_panel, fetch_yahoo_panel
from radar.pipeline import build_risk_payload, export_risk_json, sanitize_for_json


def read_last_alert_record(history_path: Path) -> Optional[Dict[str, Any]]:
    """讀取 alert_history.jsonl 最後一筆有效 JSON 紀錄；若檔案不存在或為空則回傳 None。"""
    if not history_path.exists():
        return None
    lines = history_path.read_text(encoding="utf-8").splitlines()
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def compute_alert_transition(
    payload: Dict[str, Any],
    prev_record: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """比對前期與當期風險等級，計算跨階變動資訊。"""
    latest = payload.get("latest", {})
    current_score = latest.get("risk_score")
    prev_score = prev_record.get("risk_score") if prev_record is not None else None
    cfg = RadarConfig()
    def level_for(score: Any) -> Optional[str]:
        if isinstance(score, (int, float)) and math.isfinite(score):
            return cfg.risk_level_label(score)
        return None

    prev_level = level_for(prev_score)
    current_level = level_for(current_score)
    level_changed = prev_level is not None and current_level is not None and prev_level != current_level

    score_delta: Optional[float] = None
    if prev_level is not None and current_level is not None:
        score_delta = round(float(current_score) - float(prev_score), 1)

    if level_changed:
        delta_str = (
            f"（{score_delta:+.1f}）" if score_delta is not None else ""
        )
        message = (
            f"風險等級跨階變動：{prev_level} → {current_level}，"
            f"風險分數由 {prev_score} 變動至 {current_score}{delta_str}。"
        )
    elif current_level is None:
        message = "當期風險分數缺漏，無法比較等級。"
    elif prev_level is None:
        message = f"首次建立預警歷史紀錄：當前風險等級 {current_level}（分數 {current_score}）。"
    else:
        delta_str = (
            f"（較前次 {score_delta:+.1f}）" if score_delta is not None else ""
        )
        message = f"風險等級維持 {current_level}（分數 {current_score}{delta_str}）。"

    return {
        "prev_risk_level": prev_level,
        "prev_risk_score": prev_score,
        "current_risk_level": current_level,
        "current_risk_score": current_score,
        "score_delta": score_delta,
        "level_changed": level_changed,
        "message": message,
    }


def append_alert_history(
    history_path: Path,
    payload: Dict[str, Any],
    transition: Dict[str, Any],
    run_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """將本次執行結果以嚴格 JSON Lines 格式追加寫入 alert_history.jsonl。"""
    latest = payload.get("latest", {})
    record = sanitize_for_json(
        {
            "run_at_utc": run_at_utc or datetime.now(timezone.utc).isoformat(),
            "latest_data_date": payload.get("latest_data_date"),
            "taiex_close": latest.get("taiex_close"),
            "risk_score": latest.get("risk_score"),
            "risk_level": transition.get("current_risk_level"),
            "event_probability": latest.get("event_probability"),
            "model_version": payload.get("model_version"),
            "prev_risk_level": transition.get("prev_risk_level"),
            "level_changed": bool(transition.get("level_changed", False)),
        }
    )
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return record


def record_and_export_daily_update(
    payload: Dict[str, Any],
    output_path: Path,
    history_path: Path,
    run_at_utc: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """讀取前期歷史、寫入 latest_alert_transition 並匯出 JSON 與追加歷史紀錄。"""
    prev_record = read_last_alert_record(history_path)
    transition = compute_alert_transition(payload, prev_record)

    enriched_payload = dict(payload)
    enriched_payload["latest_alert_transition"] = transition
    export_risk_json(enriched_payload, output_path)
    record = append_alert_history(
        history_path=history_path,
        payload=enriched_payload,
        transition=transition,
        run_at_utc=run_at_utc,
    )
    return record, transition


def _format_top_risk_factors(
    contributions: Dict[str, Any],
    top_n: int = 3,
) -> List[Tuple[str, float]]:
    """取出對風險影響最顯著（優先正向拉高風險，否則依絕對值）的前 N 大因子。"""
    numeric_items: List[Tuple[str, float]] = []
    for name, val in contributions.items():
        if isinstance(val, (int, float)):
            numeric_items.append((str(name), float(val)))
    positive = sorted(
        [item for item in numeric_items if item[1] > 0],
        key=lambda x: x[1],
        reverse=True,
    )
    if len(positive) >= top_n:
        return positive[:top_n]
    remaining = sorted(
        [item for item in numeric_items if item not in positive],
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    return (positive + remaining)[:top_n]


def print_daily_summary(
    payload: Dict[str, Any],
    transition: Dict[str, Any],
    output_path: Path,
    history_path: Path,
) -> None:
    """輸出終端每日摘要；若發生跨階變動則輸出醒目預警區塊。"""
    latest = payload.get("latest", {})
    latest_date = payload.get("latest_data_date")
    taiex_close = latest.get("taiex_close")
    risk_score = latest.get("risk_score")
    risk_level = latest.get("risk_level")
    event_prob = latest.get("event_probability")
    prob_pct = f"{event_prob * 100:.2f}%" if isinstance(event_prob, (int, float)) else "N/A"

    if transition.get("level_changed"):
        top_factors = _format_top_risk_factors(
            payload.get("feature_contributions", {}), top_n=3
        )
        print("=" * 68)
        print("🚨 [Taiwan Market Risk Radar] 風險等級跨階預警 🚨")
        print("=" * 68)
        print(f"最新交易日：{latest_date} ｜ 加權收盤：{taiex_close}")
        print(
            f"等級變動  ：{transition['prev_risk_level']}  --->  {transition['current_risk_level']}"
        )
        print(
            f"分數變化  ：{transition['prev_risk_score']}  --->  {transition['current_risk_score']}"
            + (
                f" ({transition['score_delta']:+.1f})"
                if transition.get("score_delta") is not None
                else ""
            )
        )
        print(f"20 日重挫機率（校準後）：{prob_pct}")
        print("前三大風險貢獻因子：")
        for rank, (fname, fval) in enumerate(top_factors, start=1):
            print(f"  {rank}. {fname}: {fval:+.4f}")
        print(f"輸出 JSON ：{output_path}")
        print(f"預警歷史  ：{history_path}")
        print("=" * 68)
    else:
        print(
            f"[Risk Radar 每日更新] {latest_date} | TAIEX {taiex_close} | "
            f"風險分數 {risk_score} ({risk_level}) | 事件機率 {prob_pct} | "
            f"{transition['message']} | 已更新 {output_path}"
        )


def run_daily_update(
    fetch: bool = True,
    start_date: str = "2015-01-01",
    etf_source: Optional[str] = None,
    output_path: Path = Path("web/data/latest_risk.json"),
    history_path: Path = Path("data/alert_history.jsonl"),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """執行完整每日更新管線：抓資料 -> 模型評估與推論 -> 跨階檢查 -> 輸出 JSON 與 JSONL。"""
    cfg = RadarConfig()
    cache_csv = Path("data/cache/market_panel.csv")

    if fetch or not cache_csv.exists():
        panel = fetch_yahoo_panel(cfg, start_date=start_date, cache_path=cache_csv)
    else:
        panel = pd.read_csv(cache_csv, index_col="date", parse_dates=True)

    panel = panel.dropna(subset=["taiex_close"]).sort_index()
    chip_df, chip_meta = fetch_finmind_chip_panel(
        taiex_index=panel.index,
        start_date=start_date,
        force_refresh=fetch,
    )
    existing_chip_cols = [c for c in chip_df.columns if c in panel.columns]
    if existing_chip_cols:
        panel = panel.drop(columns=existing_chip_cols)
    panel = panel.join(chip_df, how="left")

    payload = build_risk_payload(
        panel=panel,
        cfg=cfg,
        etf_json_path=etf_source,
        chip_metadata=chip_meta,
        allow_remote_etf=True,
    )
    record, transition = record_and_export_daily_update(
        payload=payload,
        output_path=output_path,
        history_path=history_path,
    )
    print_daily_summary(
        payload=payload,
        transition=transition,
        output_path=output_path,
        history_path=history_path,
    )
    return record, transition


def main() -> None:
    parser = argparse.ArgumentParser(description="Taiwan Market Risk Radar 每日更新與跨階預警")
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="使用本機快取資料，不重新向 Yahoo Finance / FinMind 抓檔",
    )
    parser.add_argument("--start", default="2015-01-01", help="歷史資料起始日期")
    parser.add_argument(
        "--etf-source",
        default=None,
        help="主動式 ETF latest.json 本機路徑或 URL（預設抓取 charlie0213/-ETF- GitHub raw JSON）",
    )
    parser.add_argument(
        "--output",
        default="web/data/latest_risk.json",
        help="輸出儀表板 JSON 路徑（預設 web/data/latest_risk.json）",
    )
    parser.add_argument(
        "--history",
        default="data/alert_history.jsonl",
        help="預警歷史 JSONL 路徑（預設 data/alert_history.jsonl）",
    )
    args = parser.parse_args()

    run_daily_update(
        fetch=not args.no_fetch,
        start_date=args.start,
        etf_source=args.etf_source,
        output_path=Path(args.output),
        history_path=Path(args.history),
    )


if __name__ == "__main__":
    main()
