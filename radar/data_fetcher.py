"""真實市場資料抓取與快取模組（支援 Yahoo Finance、FinMind 與既有 ETF JSON）。

設計原則：
1. 所有資料落地快取於 data/cache/，避免重複抓取與限流。
2. 嚴格記錄資料來源與缺失狀態，絕不憑空捏造數據。
3. 區分「美股收盤（台北 T+1 凌晨）」與「台股收盤（台北 T 日 13:30）」，
   在對齊台股交易日時，美股資料預設取前一個已結束之美股交易日，杜絕前視偏誤。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import requests

from radar.config import RadarConfig

DEFAULT_ACTIVE_ETF_URL = (
    "https://raw.githubusercontent.com/charlie0213/-ETF-/main/data/json/latest.json"
)


def _download_yf_with_retry(
    yf_module: Any,
    ticker: str,
    start_date: str,
    end_date: Optional[str],
    max_retries: int = 3,
    base_backoff_sec: float = 1.0,
) -> Optional[pd.DataFrame]:
    """對單一 Yahoo Finance 標的執行最多 max_retries 次指數退避重試。"""
    for attempt in range(max_retries):
        try:
            df = yf_module.download(
                ticker,
                start=start_date,
                end=end_date,
                auto_adjust=False,
                progress=False,
            )
            if df is not None and not df.empty:
                return df
        except Exception:  # noqa: BLE001
            pass
        if attempt < max_retries - 1:
            time.sleep(base_backoff_sec * (2 ** attempt))
    return None


def fetch_yahoo_panel(
    cfg: RadarConfig,
    start_date: str = "2015-01-01",
    end_date: Optional[str] = None,
    cache_path: Optional[Path] = None,
    max_retries: int = 3,
    base_backoff_sec: float = 1.0,
) -> pd.DataFrame:
    """透過 yfinance 抓取全球與台股核心日線收盤價與成交量。"""
    import yfinance as yf  # 延遲載入以利離線單元測試

    frames: Dict[str, pd.Series] = {}
    taiex_open: Optional[pd.Series] = None
    taiex_volume: Optional[pd.Series] = None

    for key, ticker in cfg.yf_tickers.items():
        df = _download_yf_with_retry(
            yf,
            ticker=ticker,
            start_date=start_date,
            end_date=end_date,
            max_retries=max_retries,
            base_backoff_sec=base_backoff_sec,
        )
        if df is None or df.empty:
            continue
        close = df["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close.index = pd.to_datetime(close.index).tz_localize(None)
        close = close.astype(float)
        close = close[~close.index.duplicated(keep="last")].sort_index()
        if key == "taiex":
            close = close.dropna()
            if close.empty:
                continue
        frames[f"{key}_close"] = close

        if key == "taiex" and "Open" in df.columns:
            op = df["Open"]
            if isinstance(op, pd.DataFrame):
                op = op.iloc[:, 0]
            op.index = pd.to_datetime(op.index).tz_localize(None)
            op = op.astype(float)
            taiex_open = op[~op.index.duplicated(keep="last")].sort_index()

        if key == "taiex" and "Volume" in df.columns:
            vol = df["Volume"]
            if isinstance(vol, pd.DataFrame):
                vol = vol.iloc[:, 0]
            vol.index = pd.to_datetime(vol.index).tz_localize(None)
            vol = vol.astype(float)
            taiex_volume = vol[~vol.index.duplicated(keep="last")].sort_index()

    if "taiex_close" not in frames or frames["taiex_close"].empty:
        raise RuntimeError("無法取得 TAIEX (^TWII) 歷史資料，請確認網路連線或資料源狀態。")

    taiex_clean = frames["taiex_close"].dropna()
    panel = pd.DataFrame(index=taiex_clean.index)
    panel["taiex_close"] = taiex_clean
    if taiex_open is not None:
        panel["taiex_open"] = taiex_open.reindex(panel.index)
    if taiex_volume is not None:
        panel["taiex_volume"] = taiex_volume.reindex(panel.index)

    # 關鍵防洩漏規則：
    # 台股與台積電為 T 日收盤已知；美股/匯率/VIX 對應台股 T 日收盤預測時，
    # 僅能使用「在台股 T 日收盤前已完成」的最近一次收盤（shift 1 個美股日曆日對齊）。
    tw_keys = {"taiex_close", "tsmc_close"}
    for col, series in frames.items():
        if col == "taiex_close":
            continue
        if col in tw_keys:
            panel[col] = series.reindex(panel.index).ffill(limit=3)
        else:
            # 將美股序列往後推移 1 天再向台股日期做 backward asof / ffill（設 10 日容忍上限避免無限過期填補）
            shifted = series.copy()
            shifted.index = shifted.index + pd.Timedelta(days=1)
            panel[col] = shifted.reindex(
                panel.index, method="ffill", tolerance=pd.Timedelta(days=10)
            )

    panel.index.name = "date"
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        panel.to_csv(cache_path)
    return panel


def fetch_finmind_dataset(
    dataset: str,
    start_date: str,
    data_id: Optional[str] = None,
    token: Optional[str] = None,
    retries: int = 3,
    end_date: Optional[str] = None,
    base_backoff_sec: float = 1.5,
    timeout: float = 30.0,
) -> pd.DataFrame:
    """抓取 FinMind 免費開放資料（例如三大法人買賣超、融資融券、期貨未平倉）。"""
    url = "https://api.finmindtrade.com/api/v4/data"
    params: Dict[str, Any] = {"dataset": dataset, "start_date": start_date}
    if end_date:
        params["end_date"] = end_date
    if data_id:
        params["data_id"] = data_id
    if token:
        params["token"] = token

    max_attempts = max(1, int(retries))
    last_err: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("status") != 200:
                raise RuntimeError(f"FinMind 回傳非 200：{payload.get('msg')}")
            return pd.DataFrame(payload.get("data", []))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < max_attempts - 1:
                time.sleep(base_backoff_sec * (2 ** attempt))
    raise RuntimeError(f"FinMind 抓取 {dataset} 失敗：{last_err}")


def _normalize_date_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(index))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx


def _load_or_fetch_finmind_csv(
    dataset: str,
    start_date: str,
    end_date: Optional[str],
    data_id: Optional[str],
    token: Optional[str],
    cache_dir: Path,
    force_refresh: bool,
    retries: int,
) -> Tuple[pd.DataFrame, str, Path]:
    """讀取本機快取或向 FinMind 抓取並落地快取至 cache_dir/<dataset>.csv。"""
    cache_path = Path(cache_dir) / f"{dataset}.csv"
    if not force_refresh and cache_path.exists():
        raw_df = pd.read_csv(cache_path)
        return raw_df, "cached", cache_path

    raw_df = fetch_finmind_dataset(
        dataset=dataset,
        start_date=start_date,
        data_id=data_id,
        token=token,
        retries=retries,
        end_date=end_date,
    )
    if not raw_df.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(cache_path, index=False)
    return raw_df, "ok", cache_path


def _summarize_dataset_meta(
    status: str,
    data_id: Optional[str],
    cache_path: Path,
    raw_rows: int,
    aligned_df: pd.DataFrame,
    cols: List[str],
    units: Dict[str, str],
    error: Optional[str] = None,
) -> Dict[str, Any]:
    total_days = len(aligned_df)
    if total_days > 0 and cols:
        valid_mask = aligned_df[cols].notna().any(axis=1)
        valid_dates = aligned_df.index[valid_mask]
        first_date = valid_dates.min().strftime("%Y-%m-%d") if len(valid_dates) > 0 else None
        last_date = valid_dates.max().strftime("%Y-%m-%d") if len(valid_dates) > 0 else None
        missing_ratio = float(aligned_df[cols].isna().mean().mean())
    else:
        first_date = None
        last_date = None
        missing_ratio = 1.0

    return {
        "status": status,
        "data_id": data_id,
        "cache_path": str(cache_path),
        "rows": int(raw_rows),
        "first_date": first_date,
        "last_date": last_date,
        "missing_ratio": round(missing_ratio, 6),
        "availability_timing": "tw_post_close_t",
        "columns": cols,
        "units": units,
        "error": error,
    }


def fetch_finmind_chip_panel(
    taiex_index: pd.DatetimeIndex,
    start_date: str = "2015-01-01",
    end_date: Optional[str] = None,
    token: Optional[str] = None,
    cache_dir: Path = Path("data/cache/finmind"),
    force_refresh: bool = False,
    retries: int = 3,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """抓取並對齊 FinMind 免費台股盤後籌碼資料（三大法人、融資融券、台指期外資未平倉）。

    嚴格防前視偏誤原則：
    - 所有台股盤後籌碼資料皆標記為 `tw_post_close_t`，僅對齊當日 T，絕不前移亦不使用 `bfill()`。
    - 任一資料集抓取失敗或歷史較短時保留 `NaN`，絕不偽造或填補假數據，並於 metadata 明確記錄狀態與缺值率。
    """
    idx = _normalize_date_index(taiex_index)
    chip_cols = [
        "inst_foreign_net",
        "inst_trust_net",
        "inst_total_net",
        "margin_balance",
        "short_balance",
        "futures_foreign_oi_net",
    ]
    chip_df = pd.DataFrame(np.nan, index=idx, columns=chip_cols, dtype=float)
    chip_df.index.name = "date"
    metadata: Dict[str, Any] = {}

    # 1. 台股整體三大法人買賣超 (TaiwanStockTotalInstitutionalInvestors)
    ds_inst = "TaiwanStockTotalInstitutionalInvestors"
    inst_cols = ["inst_foreign_net", "inst_trust_net", "inst_total_net"]
    inst_units = {
        "inst_foreign_net": "NTD (元), Foreign_Investor (+ Foreign_Dealer_Self) buy - sell",
        "inst_trust_net": "NTD (元), Investment_Trust buy - sell",
        "inst_total_net": "NTD (元), total buy - sell",
    }
    cache_path_inst = Path(cache_dir) / f"{ds_inst}.csv"
    try:
        raw_inst, status_inst, cache_path_inst = _load_or_fetch_finmind_csv(
            dataset=ds_inst,
            start_date=start_date,
            end_date=end_date,
            data_id=None,
            token=token,
            cache_dir=cache_dir,
            force_refresh=force_refresh,
            retries=retries,
        )
        if raw_inst.empty:
            metadata[ds_inst] = _summarize_dataset_meta(
                status="failed",
                data_id=None,
                cache_path=cache_path_inst,
                raw_rows=0,
                aligned_df=chip_df,
                cols=inst_cols,
                units=inst_units,
                error="FinMind 回傳空資料集",
            )
        else:
            df_i = raw_inst.copy()
            df_i["date"] = pd.to_datetime(df_i["date"])
            df_i["net"] = pd.to_numeric(df_i["buy"], errors="coerce") - pd.to_numeric(
                df_i["sell"], errors="coerce"
            )
            piv_i = df_i.pivot_table(index="date", columns="name", values="net", aggfunc="sum")
            piv_i = piv_i.sort_index()

            if "Foreign_Investor" in piv_i.columns:
                foreign_net = piv_i["Foreign_Investor"].copy()
                if "Foreign_Dealer_Self" in piv_i.columns:
                    foreign_net = foreign_net + piv_i["Foreign_Dealer_Self"].fillna(0.0)
                chip_df["inst_foreign_net"] = foreign_net.reindex(idx)
            if "Investment_Trust" in piv_i.columns:
                chip_df["inst_trust_net"] = piv_i["Investment_Trust"].reindex(idx)
            if "total" in piv_i.columns:
                chip_df["inst_total_net"] = piv_i["total"].reindex(idx)
            else:
                non_total = [c for c in piv_i.columns if c != "total"]
                if non_total:
                    chip_df["inst_total_net"] = piv_i[non_total].sum(axis=1, min_count=1).reindex(idx)

            metadata[ds_inst] = _summarize_dataset_meta(
                status=status_inst,
                data_id=None,
                cache_path=cache_path_inst,
                raw_rows=len(raw_inst),
                aligned_df=chip_df,
                cols=inst_cols,
                units=inst_units,
            )
    except Exception as exc:  # noqa: BLE001
        metadata[ds_inst] = _summarize_dataset_meta(
            status="failed",
            data_id=None,
            cache_path=cache_path_inst,
            raw_rows=0,
            aligned_df=chip_df,
            cols=inst_cols,
            units=inst_units,
            error=str(exc),
        )

    # 2. 整體市場融資融券餘額 (TaiwanStockTotalMarginPurchaseShortSale)
    ds_margin = "TaiwanStockTotalMarginPurchaseShortSale"
    margin_cols = ["margin_balance", "short_balance"]
    margin_units = {
        "margin_balance": "NTD (元), MarginPurchaseMoney TodayBalance",
        "short_balance": "lots (張, 1000 shares), ShortSale TodayBalance",
    }
    cache_path_margin = Path(cache_dir) / f"{ds_margin}.csv"
    try:
        raw_margin, status_margin, cache_path_margin = _load_or_fetch_finmind_csv(
            dataset=ds_margin,
            start_date=start_date,
            end_date=end_date,
            data_id=None,
            token=token,
            cache_dir=cache_dir,
            force_refresh=force_refresh,
            retries=retries,
        )
        if raw_margin.empty:
            metadata[ds_margin] = _summarize_dataset_meta(
                status="failed",
                data_id=None,
                cache_path=cache_path_margin,
                raw_rows=0,
                aligned_df=chip_df,
                cols=margin_cols,
                units=margin_units,
                error="FinMind 回傳空資料集",
            )
        else:
            df_m = raw_margin.copy()
            df_m["date"] = pd.to_datetime(df_m["date"])
            df_m["TodayBalance"] = pd.to_numeric(df_m["TodayBalance"], errors="coerce")
            piv_m = df_m.pivot_table(
                index="date", columns="name", values="TodayBalance", aggfunc="last"
            ).sort_index()

            if "MarginPurchaseMoney" in piv_m.columns:
                chip_df["margin_balance"] = piv_m["MarginPurchaseMoney"].reindex(idx)
            elif "MarginPurchase" in piv_m.columns:
                chip_df["margin_balance"] = piv_m["MarginPurchase"].reindex(idx)
                margin_units["margin_balance"] = "lots (張), MarginPurchase TodayBalance (fallback)"

            if "ShortSale" in piv_m.columns:
                chip_df["short_balance"] = piv_m["ShortSale"].reindex(idx)

            metadata[ds_margin] = _summarize_dataset_meta(
                status=status_margin,
                data_id=None,
                cache_path=cache_path_margin,
                raw_rows=len(raw_margin),
                aligned_df=chip_df,
                cols=margin_cols,
                units=margin_units,
            )
    except Exception as exc:  # noqa: BLE001
        metadata[ds_margin] = _summarize_dataset_meta(
            status="failed",
            data_id=None,
            cache_path=cache_path_margin,
            raw_rows=0,
            aligned_df=chip_df,
            cols=margin_cols,
            units=margin_units,
            error=str(exc),
        )

    # 3. 台指期外資未平倉淨部位 (TaiwanFuturesInstitutionalInvestors, data_id="TX")
    ds_fut = "TaiwanFuturesInstitutionalInvestors"
    fut_cols = ["futures_foreign_oi_net"]
    fut_units = {
        "futures_foreign_oi_net": (
            "contracts (口), TX long_open_interest_balance_volume - "
            "short_open_interest_balance_volume"
        ),
    }
    cache_path_fut = Path(cache_dir) / f"{ds_fut}.csv"
    try:
        raw_fut, status_fut, cache_path_fut = _load_or_fetch_finmind_csv(
            dataset=ds_fut,
            start_date=start_date,
            end_date=end_date,
            data_id="TX",
            token=token,
            cache_dir=cache_dir,
            force_refresh=force_refresh,
            retries=retries,
        )
        if raw_fut.empty:
            metadata[ds_fut] = _summarize_dataset_meta(
                status="failed",
                data_id="TX",
                cache_path=cache_path_fut,
                raw_rows=0,
                aligned_df=chip_df,
                cols=fut_cols,
                units=fut_units,
                error="FinMind 回傳空資料集",
            )
        else:
            df_f = raw_fut.copy()
            df_f["date"] = pd.to_datetime(df_f["date"])
            inv_col = df_f["institutional_investors"].astype(str).str.strip()
            foreign_df = df_f[inv_col.isin({"外資", "外資及陸資", "Foreign_Investor"})].copy()
            if not foreign_df.empty:
                long_oi = pd.to_numeric(
                    foreign_df["long_open_interest_balance_volume"], errors="coerce"
                )
                short_oi = pd.to_numeric(
                    foreign_df["short_open_interest_balance_volume"], errors="coerce"
                )
                foreign_df["oi_net"] = long_oi - short_oi
                oi_series = foreign_df.groupby("date")["oi_net"].sum(min_count=1).sort_index()
                chip_df["futures_foreign_oi_net"] = oi_series.reindex(idx)

            metadata[ds_fut] = _summarize_dataset_meta(
                status=status_fut,
                data_id="TX",
                cache_path=cache_path_fut,
                raw_rows=len(raw_fut),
                aligned_df=chip_df,
                cols=fut_cols,
                units=fut_units,
            )
    except Exception as exc:  # noqa: BLE001
        metadata[ds_fut] = _summarize_dataset_meta(
            status="failed",
            data_id="TX",
            cache_path=cache_path_fut,
            raw_rows=0,
            aligned_df=chip_df,
            cols=fut_cols,
            units=fut_units,
            error=str(exc),
        )

    return chip_df, metadata


def _extract_compact_moves(raw_changes: Any, max_items: int = 10) -> List[Dict[str, Any]]:
    """精簡擷取扣除申贖後推估買賣超異動明細（僅保留實際存在欄位，不捏造數據）。"""
    if not isinstance(raw_changes, list) or not raw_changes:
        return []
    compact: List[Dict[str, Any]] = []
    keep_keys = (
        "stock_code",
        "code",
        "symbol",
        "stock_name",
        "name",
        "action",
        "change_type",
        "weight_pct",
        "weight_diff",
        "shares_diff",
        "lots_diff",
        "active_adj_lots",
        "estimated_lots",
        "estimated_amount_million",
        "amount_million",
    )
    for item in raw_changes[:max_items]:
        if isinstance(item, dict):
            trimmed = {k: item[k] for k in keep_keys if k in item}
            if not trimmed:
                # 若欄位命名與預期不同，保留前 6 個原始鍵值以維持精簡
                trimmed = dict(list(item.items())[:6])
            compact.append(trimmed)
    return compact


def load_existing_active_etf_snapshot(
    source: Optional[Union[str, Path]] = None,
    allow_remote: bool = True,
    timeout: float = 12.0,
    focus_codes: Tuple[str, ...] = ("00981A", "00980A", "00982A"),
) -> Dict[str, Any]:
    """讀取既有主動式 ETF 追蹤專案（charlie0213/-ETF-）產出之 latest.json。

    支援本機路徑或遠端 HTTP(S) URL；任何網路、404、逾時或解析失敗皆優雅降級，
    絕不中斷主風險雷達管線。嚴格區分「官方揭露」與「扣除申贖後推估異動」。
    """
    source_used: Optional[str] = None
    is_remote = False

    if source is None:
        if not allow_remote:
            return {
                "available": False,
                "source": "remote_disabled",
                "error": None,
                "note": "已停用遠端主動式 ETF 快照抓取（離線模式），維持公開指數與波動/籌碼指標運行。",
            }
        source_used = DEFAULT_ACTIVE_ETF_URL
        is_remote = True
    else:
        source_str = str(source).strip()
        if source_str.startswith(("http://", "https://")):
            if not allow_remote:
                return {
                    "available": False,
                    "source": source_str,
                    "error": "remote_disabled",
                    "note": "已停用遠端主動式 ETF 快照抓取（離線模式），維持公開指數與波動/籌碼指標運行。",
                }
            source_used = source_str
            is_remote = True
        else:
            source_used = source_str
            is_remote = False

    try:
        if is_remote:
            resp = requests.get(source_used, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
        else:
            local_path = Path(source_used)
            if not local_path.exists():
                return {
                    "available": False,
                    "source": source_used,
                    "error": "file_not_found",
                    "note": "指定的主動式 ETF 本機快照檔案不存在，已優雅降級。",
                }
            data = json.loads(local_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "source": source_used,
            "error": str(exc),
            "note": "主動式 ETF 快照抓取或解析失敗，已優雅降級，不影響主風險雷達管線。",
        }

    if not isinstance(data, dict):
        return {
            "available": False,
            "source": source_used,
            "error": f"unexpected_json_root_type:{type(data).__name__}",
            "note": "主動式 ETF 快照 JSON 根結構非預期物件，已優雅降級。",
        }

    as_of_date = data.get("trade_date") or data.get("as_of_date") or data.get("date")
    generated_at = data.get("generated_at")
    prev_date = data.get("prev_date")

    # 擷取 cross_analysis 中外資買賣超主動式 ETF 張數（官方盤後統計）
    foreign_net_map: Dict[str, Any] = {}
    cross_analysis = data.get("cross_analysis")
    if isinstance(cross_analysis, dict):
        active_etf_foreign = cross_analysis.get("active_etf_foreign")
        if isinstance(active_etf_foreign, list):
            for row in active_etf_foreign:
                if isinstance(row, dict) and row.get("etf_code"):
                    foreign_net_map[str(row["etf_code"])] = row.get("foreign_net_lots")

    etf_details = data.get("etf_details")
    funds: List[Dict[str, Any]] = []
    total_tracked = 0
    published_count = 0
    pending_count = 0

    if isinstance(etf_details, dict) and etf_details:
        total_tracked = len(etf_details)
        published_codes: List[str] = []
        for code, entry in etf_details.items():
            if not isinstance(entry, dict):
                continue
            meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
            status = str(meta.get("status", "")).upper()
            if status == "PENDING":
                pending_count += 1
            else:
                published_count += 1
                published_codes.append(str(code))

        # 優先納入重點關注標的（如 00981A）與已公布標的，最多保留 5 檔精簡摘要
        selected_codes: List[str] = []
        for code in focus_codes:
            if code in etf_details and code not in selected_codes:
                selected_codes.append(code)
        for code in published_codes:
            if code not in selected_codes and len(selected_codes) < 5:
                selected_codes.append(code)
        if not selected_codes:
            selected_codes = list(etf_details.keys())[:5]

        for code in selected_codes:
            entry = etf_details.get(code)
            if not isinstance(entry, dict):
                continue
            meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
            official_disclosure: Dict[str, Any] = {
                "trade_date": meta.get("trade_date") or as_of_date,
                "status": meta.get("status"),
                "source": meta.get("source"),
                "nav": meta.get("nav"),
                "aum_million": meta.get("aum_million"),
                "units_thousand": meta.get("units_thousand"),
                "updated_at": meta.get("updated_at"),
            }
            if meta.get("error_msg"):
                official_disclosure["error_msg"] = meta.get("error_msg")
            if code in foreign_net_map:
                official_disclosure["foreign_net_lots"] = foreign_net_map[code]

            # 若未來來源檔新增 holdings / top_holdings 欄位則精簡擷取前 5 大，否則不捏造
            raw_holdings = entry.get("top_holdings") or entry.get("holdings")
            if isinstance(raw_holdings, list):
                official_disclosure["holdings_count"] = len(raw_holdings)
                official_disclosure["top_holdings"] = raw_holdings[:5]

            estimated_moves = _extract_compact_moves(entry.get("changes"), max_items=10)
            fund_note = entry.get("note")
            if not fund_note:
                fund_note = (
                    "當日尚無扣除申贖後推估異動明細"
                    if not estimated_moves
                    else "已區分官方揭露摘要與扣除申贖後推估異動"
                )

            funds.append(
                {
                    "code": str(code),
                    "name": meta.get("etf_name") or entry.get("name") or str(code),
                    "official_disclosure": official_disclosure,
                    "estimated_moves": estimated_moves,
                    "note": str(fund_note),
                }
            )

    if total_tracked > 0 and published_count == 0:
        summary_note = (
            f"已成功連線讀取 {as_of_date} 快照（共追蹤 {total_tracked} 檔主動式 ETF），"
            "目前投信官方當日持股明細皆為 PENDING（尚未公布），僅呈現狀態與已揭露之外資買賣超，絕不推估或捏造持股異動。"
        )
    elif total_tracked > 0:
        summary_note = (
            f"已成功讀取 {as_of_date} 主動式 ETF 快照（共 {total_tracked} 檔，已公布 {published_count} 檔、PENDING {pending_count} 檔），"
            f"精簡呈現 {len(funds)} 檔重點標的。"
        )
    else:
        summary_note = f"已讀取 {as_of_date or '未知日期'} 主動式 ETF 快照，但來源未包含 etf_details 明細。"

    return {
        "available": True,
        "source": source_used,
        "as_of_date": as_of_date,
        "prev_date": prev_date,
        "generated_at": generated_at,
        "attribution_rule": "明確區分「官方揭露」持股權重／張數與「扣除申贖後推估異動」",
        "total_tracked_etfs": total_tracked,
        "published_etfs_count": published_count,
        "pending_etfs_count": pending_count,
        "funds": funds,
        "note": summary_note,
    }
