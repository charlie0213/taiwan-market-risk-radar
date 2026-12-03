# 個人 Multi-Agent AI 協作系統與台股風險預警平台 (Taiwan Market Risk Radar)

本專案包含兩套可長期複用的核心基礎設施：
1. **Alex 個人多代理協作框架 (`agents/`)**：定義總指揮 Alex、五大專業團隊角色池、預算熔斷器（`BudgetGuard`）、任務 DAG 與跨對話狀態持久化（`STATE.md`）。
2. **Taiwan Market Risk Radar 第一階段原型 (`radar/` + `web/`)**：以嚴格防資料洩漏（Zero Look-ahead Bias）的 Walk-Forward 回測框架，實作台股大幅回檔風險預警基準模型與繁體中文淺色研究儀表板。

## 快速開始（本機或 Google Antigravity）

```bash
# 1. 建立虛擬環境並安裝依賴
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. 執行自動化測試（驗證無前視偏誤、事件去重、預算熔斷）
python3 -m unittest discover -s tests -v

# 3. 抓取真實市場資料、執行 Walk-Forward 基準回測並匯出儀表板 JSON
python3 -m radar.pipeline --fetch --train --export

# 4. 本地預覽繁體中文儀表板
python3 -m http.server 8000 --directory web
# 瀏覽器開啟 http://localhost:8000
```

## 匯入 Google Antigravity 建議流程
1. 用 Antigravity 開啟本專案根目錄。
2. 先讓主代理讀取 `SPEC.md`、`ARCHITECTURE.md` 與 `STATE.md`（無須重複貼長篇需求）。
3. 依據 `agents/registry.yaml` 的角色等級，在 Antigravity Agent Manager 或 `/teamwork` 中分批派工（預設單批最多 3 個平行子代理）。
4. 每次開發里程碑結束後，要求代理更新 `STATE.md` 並跑完 `tests/test_no_leakage.py`。
