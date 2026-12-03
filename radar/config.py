"""Taiwan Market Risk Radar 核心參數設定。"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class RadarConfig:
    # 預測視窗（交易日）與回檔門檻（小數表示）
    horizons: Tuple[int, ...] = (5, 10, 20, 60)
    drawdown_thresholds: Tuple[float, ...] = (0.03, 0.05, 0.10, 0.15, 0.20)

    # Phase 1 預設主評測目標：未來 20 個交易日內最大回撤 >= 10%
    primary_horizon: int = 20
    primary_threshold: float = 0.10

    # Walk-Forward 驗證設定
    min_train_days: int = 750   # 約 3 年交易日
    test_window_days: int = 125 # 約半年滾動一次
    # Embargo 預設等於預測視窗長度，杜絕重疊標籤洩漏

    # 台股交易成本假設（單邊手續費 0.1425% * 折數 + 賣出證交稅 0.3% 折算平均單邊）
    one_way_cost_bps: float = 20.0  # 0.20% 保守估計含滑價

    # Yahoo Finance Phase 1 免費核心代碼
    yf_tickers: Dict[str, str] = field(
        default_factory=lambda: {
            "taiex": "^TWII",
            "tsmc": "2330.TW",
            "sp500": "^GSPC",
            "nasdaq": "^IXIC",
            "sox": "^SOX",
            "vix": "^VIX",
            "dxy": "DX-Y.NYB",
            "us10y": "^TNX",
            "usdtwd": "TWD=X",
        }
    )

    # 風險等級初始門檻（待 Phase 2 依歷史樣本外分布校準）
    risk_bands: List[Tuple[int, int, str]] = field(
        default_factory=lambda: [
            (0, 20, "低風險"),
            (21, 40, "輕度警戒"),
            (41, 60, "中度警戒"),
            (61, 80, "高度警戒"),
            (81, 100, "極高風險"),
        ]
    )

    def risk_level_label(self, score: float) -> str:
        s = max(0.0, min(100.0, float(score)))
        for lo, hi, label in self.risk_bands:
            if lo <= s <= hi:
                return label
        return "極高風險"
