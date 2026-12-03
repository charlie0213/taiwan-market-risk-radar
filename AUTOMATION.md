# 每日自動化更新操作手冊（AUTOMATION.md）

本手冊說明如何將 `Taiwan Market Risk Radar` 的每日更新管線（`scripts/daily_update.py`）掛載至 **Google Antigravity 左側 Automations**，並提供 **Windows 工作排程器**作為本機備案。

---

## 1. 排程建議與時間理由

- **建議排程**：**每週一至週五 21:30（台北時間 UTC+8）**
- **Cron 表示式**：`30 21 * * 1-5`
- **為何選在 21:30？**
  1. 台股現貨於 13:30 收盤，三大法人買賣超與外資台指期未平倉通常於 15:00–16:30 公布。
  2. **證交所融資融券餘額**通常要到盤後 **20:00–21:00** 才全數公布並同步至 FinMind。
  3. 排定在 **21:30** 執行，可確保當日台股開收盤（`TAIEX Open/Close`）、三大法人、融資融券、外資台指期未平倉與 `00981A` 盤後資料全數入庫，避免過早執行導致當日籌碼缺值。
  4. 遇到台股國定假日或休市日執行亦完全安全：管線會自動以「最新有效交易日」進行推論，不會偽造休市日數據。

---

## 2. 專案路徑與精確執行指令

請務必在專案根目錄下使用本專案獨立的 Python 虛擬環境執行：

- **專案工作目錄（Working Directory）**：
  ```text
  C:\Users\charlie\Downloads\taiwan_market_risk_radar_v0.1\taiwan_market_risk_radar
  ```
- **精確執行指令（PowerShell）**：
  ```powershell
  .\.venv\Scripts\python.exe scripts/daily_update.py
  ```
- **選填環境變數**：
  - 若有申請 FinMind 免費帳號 Token，可設定環境變數 `FINMIND_API_TOKEN` 以提升 API 請求配額穩定度；未設定時管線仍會以公開免費端點執行。

---

## 3. 方案一（推薦）：掛載至 Google Antigravity 左側 Automations

### 設定步驟
1. 在 Google Antigravity 開啟本專案根目錄：
   `C:\Users\charlie\Downloads\taiwan_market_risk_radar_v0.1\taiwan_market_risk_radar`
2. 點擊左側邊欄的 **Automations**，選擇 **New Automation**（新增自動化任務）。
3. 依序填入以下設定：
   - **Name（名稱）**：`Taiwan Market Risk Radar 每日盤後更新`
   - **Schedule（排程）**：每週一至週五 `21:30`（時區選擇 `Asia/Taipei (UTC+8)`；若使用 Cron 欄位則填 `30 21 * * 1-5`）
   - **Working Directory（工作目錄）**：`C:\Users\charlie\Downloads\taiwan_market_risk_radar_v0.1\taiwan_market_risk_radar`
4. 在 **Prompt / Instructions** 欄位貼上下列範本並儲存啟用：

```markdown
請在專案根目錄執行台股風險雷達每日盤後更新：

1. 執行指令：`.\.venv\Scripts\python.exe scripts/daily_update.py`
2. 確認指令 exit code 為 0。
3. 讀取 `web/data/latest_risk.json` 與 `data/alert_history.jsonl` 最後 1 筆，以繁體中文精簡回報以下摘要：
   - 最新有效交易日與 TAIEX 收盤價、近 60 日回撤
   - 當日 `risk_score`、風險等級與校準事件機率
   - 是否觸發跨階預警（若有跨階請在首行以【跨階預警】標註）
   - 資料源狀態（Yahoo Finance / FinMind 籌碼 / 00981A 主動 ETF 是否有降級或缺失）
4. 若執行失敗，請附上完整錯誤訊息與可能原因，勿修改任何程式碼。
```

---

## 4. 方案二（本機備案）：Windows 工作排程器（Task Scheduler）

若希望在未開啟 Antigravity 時也能由 Windows 背景自動排程執行，可直接以 PowerShell 建立工作排程器任務。

### 以 PowerShell 一鍵註冊排程
在專案根目錄開啟 PowerShell（無須系統管理員權限即可建立當前使用者排程）：

```powershell
$ProjectDir = "C:\Users\charlie\Downloads\taiwan_market_risk_radar_v0.1\taiwan_market_risk_radar"
$PythonExe  = Join-Path $ProjectDir ".venv\Scripts\python.exe"
$LogDir     = Join-Path $ProjectDir "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Cmd = "cd /d `"$ProjectDir`" && `"$PythonExe`" scripts/daily_update.py >> `"$LogDir\daily_update.log`" 2>&1"
$Action   = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c $Cmd" -WorkingDirectory $ProjectDir
$Trigger  = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 21:30
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

Register-ScheduledTask `
  -TaskName "TaiwanMarketRiskRadar_DailyUpdate" `
  -Action $Action `
  -Trigger $Trigger `
  -Settings $Settings `
  -Description "每週一至週五 21:30 執行 Taiwan Market Risk Radar 盤後更新" `
  -Force
```

> **備註**：`-StartWhenAvailable` 可確保若電腦於 21:30 剛好休眠，醒來後會自動補跑一次。

### 常用管理指令
```powershell
# 立即手動測試執行一次
Start-ScheduledTask -TaskName "TaiwanMarketRiskRadar_DailyUpdate"

# 檢視排程狀態與上次執行結果（LastTaskResult 為 0 表示成功）
Get-ScheduledTaskInfo -TaskName "TaiwanMarketRiskRadar_DailyUpdate"

# 檢視最近 40 行執行日誌
Get-Content ".\logs\daily_update.log" -Tail 40

# 停用或移除排程
Disable-ScheduledTask -TaskName "TaiwanMarketRiskRadar_DailyUpdate"
# Unregister-ScheduledTask -TaskName "TaiwanMarketRiskRadar_DailyUpdate" -Confirm:$false
```

---

## 5. 如何檢查產出

每次排程完成後，系統會更新兩個核心檔案：`web/data/latest_risk.json`（前端儀表板資料源）與 `data/alert_history.jsonl`（每日推論與跨階預警歷史紀錄）。

### 5.1 檢查 `web/data/latest_risk.json`
使用專案虛擬環境快速印出最新有效交易日、風險分數、資料源健康度與 `00981A` 狀態：

```powershell
.\.venv\Scripts\python.exe -c "
import json
d = json.load(open('web/data/latest_risk.json', encoding='utf-8'))
latest = d.get('latest', {})
print('更新時間:', d.get('generated_at'))
print('最新交易日:', latest.get('date'), '| TAIEX:', latest.get('taiex_close'), '| 60D回撤:', latest.get('current_dd_60d'))
print('風險分數:', latest.get('risk_score'), '| 等級:', latest.get('risk_level'), '| 校準機率:', latest.get('event_probability'))
etf = d.get('active_etf', {})
print('00981A 狀態: available =', etf.get('available'), '| source =', etf.get('source'))
"
```

檢查重點：
- `latest.date` 應為當日（或最近一個台股有效交易日）。
- JSON 必須為嚴格標準格式（管線強制 `allow_nan=False`，不得出現 `NaN` / `Infinity`）。
- 預覽前端儀表板：`.\.venv\Scripts\python.exe -m http.server 8000 --directory web`，開啟 `http://localhost:8000`。

### 5.2 檢查 `data/alert_history.jsonl`
`data/alert_history.jsonl` 為每行一筆 JSON 的附加式紀錄（JSON Lines），方便追蹤歷史風險變化與跨階預警。

- **快速檢視最近 5 筆紀錄（PowerShell）**：
  ```powershell
  Get-Content "data/alert_history.jsonl" -Tail 5
  ```

- **以表格整理最近 5 筆與篩選所有「跨階預警」紀錄**：
  ```powershell
  .\.venv\Scripts\python.exe -c "
  import json
  from pathlib import Path
  p = Path('data/alert_history.jsonl')
  if not p.exists():
      print('尚未產生 data/alert_history.jsonl')
      raise SystemExit(0)
  rows = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
  print('=== 最近 5 筆紀錄 ===')
  for r in rows[-5:]:
      print(r)
  print('\n=== 跨階預警紀錄 ===')
  alerts = [r for r in rows if r.get('level_changed') or r.get('alert_triggered') or r.get('transition')]
  for a in alerts[-10:]:
      print(a)
  print(f'總筆數: {len(rows)} | 跨階/預警筆數: {len(alerts)}')
  "
  ```

---

## 6. 異常與降級處理機制

本管線針對常見外部資料源異常皆已設計自動保護與優雅降級，避免單一非關鍵來源故障導致整條更新鏈中斷：

| 異常情境 | 系統內建處理與降級行為 | 建議人工處置 |
| :--- | :--- | :--- |
| **Yahoo Finance 限流或短暫逾時** | `radar/data_fetcher.py` 針對每個標的自動執行最多 **3 次指數退避重試**（`max_retries=3`，間隔 `1s → 2s`），並將成功資料快取於 `data/cache/`。僅在核心標的 `^TWII` 完全無法取得時才會中斷報錯。 | 若因網路中斷失敗，待網路恢復後手動補跑 `.\.venv\Scripts\python.exe scripts/daily_update.py` 即可。 |
| **FinMind 盤後籌碼抓取失敗或延遲** | 三大法人、融資融券、外資台指期任一資料集抓取失敗時，該欄位**嚴格保留 `NaN`（絕不 `bfill` 補值）**，並在 metadata 標記 `status: "failed"` 與錯誤訊息；`HistGradientBoostingClassifier` 原生支援缺失值，仍可安全完成推論。 | 若 21:30 剛好遇證交所延遲公布，可於 22:00 後手動補跑一次覆寫快取。 |
| **00981A 遠端 JSON 抓不到或逾時** | 讀取 `charlie0213/-ETF-` 遠端快照失敗時，自動優雅降級為 `available: false` 並寫入降級說明，前端儀表板顯示降級提示，**不影響主模型推論與 `latest_risk.json` 匯出**。 | 確認上游 ETF repo 排程是否正常更新；本專案無須改碼。 |
| **防洩漏與 JSON 完整性檢查** | 管線匯出強制 `allow_nan=False`，所有非有限數值皆轉為標準 `null`。 | 若懷疑資料異常，可執行 `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` 驗證防洩漏與 JSON 規格測試。 |
