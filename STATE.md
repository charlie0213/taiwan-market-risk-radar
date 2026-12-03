# 專案進度與決策紀錄（STATE.md）

> 本檔案為跨對話與跨平台（Gemini <-> Antigravity）的唯一進度真實來源。每次完成階段性任務後必須更新。

## 當前階段
- **Phase 3 已完成（正式金融研究平台、主動 ETF 00981A 對接、每日自動更新與預警歷史、整合評估與 AUTOMATION.md 皆已驗證通過；Phase 2.2 模型維持鎖定不調參）**
- **最後更新日期**：2026-12-03

## 已完成項目
- [x] 核對 2026 年 10–11 月台股真實歷史點位（高點 49,968.92 → 11/23 低點 35,442.41 / 收盤 36,811.89）。
- [x] 盤點並確認執行環境限制（Gemini 無法為子代理個別指定模型；實際模型分派交由 Antigravity 或 API Orchestrator）。
- [x] 建立 `agents/registry.yaml`（Alex + 五大團隊角色池與預算護欄）與 `agents/alex_orchestrator.py`（狀態機、併發上限、熔斷與斷點續傳）。
- [x] 建立 `radar/` Phase 1 基準管線（資料抓取器、三軌標籤定義、防洩漏特徵工程、Walk-Forward + Embargo Logistic Regression 基準模型與策略回測）。
- [x] 建立 `tests/test_no_leakage.py` 並於本機 `.venv` 通過驗證。
- [x] 建立 `web/index.html` 繁體中文淺色研究儀表板原型，並已匯出標準 JSON `web/data/latest_risk.json`。
- [x] 修復 Phase 1 管線 3 項實作問題：
  1. `radar/data_fetcher.py`：為每個 Yahoo Finance 標的加上最多 3 次指數退避重試，並確保 `taiex_close` 先 `dropna()` 去重排序後再作為主索引，所有 9 個標的（10 欄位）缺失率降為 `0.0`。
  2. `radar/baseline_model.py` & `radar/pipeline.py`：分離「Walk-Forward 歷史樣本外評估（至 `2026-11-03`）」與「最新有效交易日推論（`2026-12-01`）」，並強制以 `allow_nan=False` 匯出標準 JSON（所有非有限值轉 `null`）。
  3. `tests/test_no_leakage.py`：新增嚴格 JSON 解析（禁止 `NaN`/`Infinity`）與最新推論日不得停在被切尾訓練末端的測試。
- [x] **Phase 2 任務 1（資料與特徵）**：串接 FinMind 免費台股盤後籌碼資料（三大法人買賣超、融資融券餘額、外資台指期未平倉），實作 6 項 `tw_post_close_t` 籌碼特徵並落地快取；`futures_foreign_oi_net` 2018-06-05 前保留 `NaN`（無 `bfill`）。
- [x] **Phase 2 任務 2（校準與雙模型比較）**：實作 Fold 內 Platt Scaling 校準、經驗百分位數 `risk_score` 轉換、`HistGradientBoostingClassifier` 與 `logistic_l2` 雙模型對照，並更新 `web/data/latest_risk.json`。
- [x] **Phase 2 任務 3（獨立反方審查）**：由 `adversarial_reviewer` 完成原始程式碼與實際回測輸出 JSON 審查，結論與修正優先清單紀錄如下。
- [x] **Phase 2.1（P0 + P1 修正與特徵消融）**：
  1. `radar/baseline_model.py`：百分位 `risk_score` 改為純滾動 OOF（最近 500 日歷史 OOS，暖身期僅用純 OOF `cal_val`），徹底移除 `X_base` in-sample 查表；`logistic_l2` 改為無權重 L2 正則化消除 Fallback 尺度混算；強化 Platt 小樣本正則保護（`l2_reg=0.05, min_positives=8`）；加入常數基準 Brier (`< 0.0638`) + Phase 1.1 PR-AUC (`> 0.0864`) 雙重選型護欄。
  2. `radar/data_fetcher.py` & `radar/baseline_model.py`：補抓 `taiex_open`（缺失率 `0.0`），`backtest_strategies` 改以 **T+1 開盤價換倉（含隔夜跳空與平均曝險）** 實測；美股對齊加上 10 日容忍上限。
  3. `radar/pipeline.py` & `tests/test_no_leakage.py`：實作 17 vs 21 vs 23 特徵消融實驗並補強防洩漏/護欄/開盤價回測測試（7/7 OK）。
- [x] **Phase 2.2（最終收斂並鎖定 Phase 2 模型，不再反覆調參）**：
  1. `radar/baseline_model.py`：改以「同 Fold 內部 4-Fold Purged + Embargoed OOF」擬合 Platt Scaling 校準器與百分位查表；`backtest_strategies` 加入 3 日平滑＋雙門檻滯後（Hysteresis：`>= 75` 降倉至 `0.3`、`<= 50` 恢復 `1.0`）與 `AI_MA60_Hybrid` 對照策略。
  2. `radar/pipeline.py`：加入「2018-09 後期貨完整區間（`futures_z60_missing_ratio = 0.0`）」純淨子樣本檢驗。
  3. 驗證：全套單元測試 7/7 OK，管線匯出 `web/data/latest_risk.json` 零警告。
- [x] **Phase 3（研究平台升級、主動 ETF 對接、自動化與零侵入整合評估）**：
  1. `radar/data_fetcher.py` & `radar/pipeline.py`：擴充 `web/data/latest_risk.json` 輸出近 3 年 `history_series`（OOS + 最終模型即時尾部）、四大維度 `sub_risk_scores`（技術面／波動面／總經面／籌碼面）、`model_limitations` 反方警語，並對接遠端 `00981A` 主動 ETF 快照（`https://raw.githubusercontent.com/charlie0213/-ETF-/main/data/json/latest.json`，HTTP 200，具優雅降級）。
  2. `scripts/daily_update.py`：新增每日更新與預警歷史腳本，追加寫入 `data/alert_history.jsonl` 並偵測風險等級跨階變動。
  3. `web/index.html`：升級為象牙白＋深松綠正式淺色金融研究平台（Chart.js 3 年雙軸圖＋回檔區間標記、四大維度條狀圖、00981A 動向卡、前十大特徵貢獻、2018-09 後消融表、T+1 開盤價策略表與反方提醒），經瀏覽器實測 `http://localhost:8000` **Console 錯誤數為 0**。
  4. `AUTOMATION.md`：撰寫 Antigravity 左側 Automations（每週一至五 21:30 台北時間）與 Windows Task Scheduler 操作手冊。
  5. 驗證：全套單元測試 **10/10 OK**，`scripts/daily_update.py` 執行成功。

## Phase 2.2 最終鎖定模型成績（v0.2.2，不再反覆調參）

- **鎖定研究模型**：`full_23 + hist_gbdt`（`phase2.2-hist_gbdt-full_23-purged-oof-v0.2.2`）
- **誠實護欄狀態**：`guardrail_passed = False`（定位為 **`research_only` 風險預警參考指標**，非全自動擇時策略）。
- **最新有效交易日推論（`2026-12-01`）**：TAIEX `41,540.04`（近 60 日回撤 `-16.62%`）、`risk_score = 63.3`（高度警戒，`in_fold_purged_oof_4fold`）、校準事件機率 `4.70%`（原始 `1.80%`）。

### 全區間消融成績（`2015–2026`，`oos_days = 2,103`，`naive_brier = 0.0638`）

| 特徵組 | 模型 | PR-AUC | Brier（校準） | Raw Brier | BSS | 事件捕獲 | 誤報天數 | OOS 亮燈率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `core_17` | `logistic_l2` | 0.0832 | 0.0669 | 0.0682 | -0.0495 | 6/9 (66.7%) | 369 | 21.6% |
| `core_17` | `hist_gbdt` | 0.0761 | 0.0659 | 0.0670 | -0.0339 | 6/9 (66.7%) | **338** | **19.7%** |
| `core_plus_spot_margin_21` | `logistic_l2` | 0.0837 | 0.0674 | 0.0688 | -0.0568 | 6/9 (66.7%) | 387 | 22.6% |
| `core_plus_spot_margin_21` | `hist_gbdt` | 0.0967 | 0.0647 | 0.0661 | -0.0150 | 7/9 (77.8%) | 365 | 23.1% |
| `full_23` | `logistic_l2` | 0.0924 | 0.0669 | 0.0695 | -0.0489 | 6/9 (66.7%) | 378 | 22.4% |
| `full_23` | **`hist_gbdt`** | **0.1055** | **0.0645** | **0.0656** | **-0.0114** | **8/9 (88.9%)** | 524 | 31.0% |

### 2018-09 後期貨完整區間純淨子樣本檢驗（`2018-09-01 ~ 2026-11-03`，`oos_days = 1,462`，`futures_z60_missing_ratio = 0.0`，`naive_brier = 0.0707`）

| 特徵組 | 模型 | PR-AUC | Brier（校準） | BSS | Precision | 事件捕獲 | 誤報天數 | OOS 亮燈率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `core_17` | `logistic_l2` | 0.0669 | 0.0769 | -0.0875 | 8.65% | 4/7 (57.1%) | 235 | 19.8% |
| `core_17` | `hist_gbdt` | 0.0934 | 0.0724 | -0.0236 | 12.30% | 5/7 (71.4%) | 184 | 17.2% |
| `core_plus_spot_margin_21` | `logistic_l2` | 0.0708 | 0.0764 | -0.0805 | 9.19% | 4/7 (57.1%) | 230 | 19.4% |
| `core_plus_spot_margin_21` | `hist_gbdt` | 0.1261 | 0.0710 | -0.0038 | 12.76% | **6/7 (85.7%)** | 174 | 16.6% |
| `full_23` | `logistic_l2` | 0.0788 | 0.0755 | -0.0677 | 10.29% | 4/7 (57.1%) | 205 | 16.6% |
| `full_23` | **`hist_gbdt`** | **0.1279** | **0.0708** | **-0.0010** | **18.22%** | 5/7 (71.4%) | **135** | **14.6%** |

> **純淨檢驗結論**：在完全不含期貨缺值（`missing_ratio = 0.0`）的 2018-09 後區間，所有 6 組配置的 OOS 亮燈率皆精準收斂至 `14.6%–19.8%`；籌碼與期貨因子為 `hist_gbdt` 帶來真實的樣本外單調改善（PR-AUC `0.0934 → 0.1261 → 0.1279`、Brier `0.0724 → 0.0710 → 0.0708`、Precision `12.30% → 18.22%`、誤報 `184 → 135` 天），證實模型並非靠前期缺失年份作弊。

### T+1 開盤價策略回測（含 3 日平滑＋Hysteresis `>=75 / <=50`，單邊 20 bps）

| 策略 | 成交基準 | CAGR | Max Drawdown | Sharpe | 平均曝險 | Total Turnover |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `Buy_and_Hold` | `T+1_open` | 18.04% | -31.63% | 0.92 | 100.0% | 0.0 |
| `MA60_Hedge` | `T+1_open` | 11.01% | -27.04% | 0.79 | 68.3% | 117.0 |
| `AI_Risk_Radar`（滯後降倉） | `T+1_open` | 5.45% | -32.33% | 0.47 | 60.6% | **58.1**（原 164.85，-64.8%） |
| `AI_MA60_Hybrid`（AI+MA60） | `T+1_open` | 8.14% | **-26.96%** | 0.70 | 64.8% | 79.2 |

## Phase 2.1 特徵消融對照表與最終選型結果（`oos_days = 2,103`，`positive_rate = 6.85%`，`naive_brier = 0.0638`）

| 特徵組 | 特徵數 | 模型 | PR-AUC | Brier（校準後） | Raw Brier | BSS | 事件捕獲 | 誤報天數 | OOS 亮燈率 | 通過護欄？ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `core_17`（純價量+總經） | 17 | `logistic_l2` | 0.0777 | 0.0743 | 0.0792 | -0.1650 | 8 / 9 (88.9%) | 637 | 34.7% | 否 |
| `core_17`（純價量+總經） | 17 | `hist_gbdt` | 0.0915 | 0.0671 | 0.0673 | -0.0516 | 8 / 9 (88.9%) | 754 | 40.0% | 否（僅過 PR-AUC） |
| `core_plus_spot_margin_21`（+法人/融資） | 21 | `logistic_l2` | 0.0738 | 0.0755 | 0.0809 | -0.1832 | 8 / 9 (88.9%) | **619** | **34.4%** | 否 |
| `core_plus_spot_margin_21`（+法人/融資） | 21 | `hist_gbdt` | 0.0864 | 0.0655 | 0.0668 | -0.0261 | 8 / 9 (88.9%) | 788 | 43.8% | 否 |
| `full_23`（+外資台指期未平倉） | 23 | `logistic_l2` | 0.0789 | 0.0751 | 0.0820 | -0.1771 | 7 / 9 (77.8%) | 628 | 35.0% | 否 |
| `full_23`（+外資台指期未平倉） | 23 | **`hist_gbdt`** | **0.1092** | **0.0647** | **0.0652** | **-0.0150** | **9 / 9 (100%)** | 814 | 44.8% | 否（僅過 PR-AUC；Brier 差 0.0009） |

- **最終選型結論（誠實回報）**：
  - **選型護欄判定**：`guardrail_passed = False`（**`research_only`**）。6 組配置皆未同時滿足 `Brier < 0.0638` 與 `PR-AUC > 0.0864`。
  - **最佳研究追蹤配置**：`full_23` + `hist_gbdt`（PR-AUC `0.1092` 較 Phase 1.1 `0.0864` 提升 `+26.4%`；校準後 Brier `0.0647` 首次優於校準前 `0.0652`，距常數基準 `0.0638` 僅差 `0.0009`）。
  - **消融關鍵發現**：單獨加入現貨三大法人與融資融券（17 → 21）對 PR-AUC 無增益甚至略降；再加入外資台指期未平倉（21 → 23）才使 `hist_gbdt` 的 PR-AUC 從 `0.0864` 躍升至 `0.1092`、Brier 降至 `0.0647`。
  - **T+1 開盤價實戰回測真相（`execution_price_basis = "T+1_open"`，單邊 20 bps）**：
    - `Buy_and_Hold`：CAGR `18.04%` / MDD `-31.63%` / Sharpe `0.92` / 平均曝險 `100.0%` / Turnover `0.0`
    - `MA60_Hedge`：CAGR `11.01%` / MDD `-27.04%` / Sharpe `0.79` / 平均曝險 `68.3%` / Turnover `117.0`
    - `AI_Risk_Radar`（`full_23 + hist_gbdt`）：CAGR `8.25%` / MDD `-26.09%` / Sharpe `0.59` / 平均曝險 `64.2%` / Turnover `164.85`（反映隔夜跳空與高換手摩擦後，現行降倉門檻與 44.8% 高亮燈率仍需改善）。
  - **最新有效交易日推論（`2026-12-01`）**：TAIEX `41,540.04`（近 60 日回撤 `-16.62%`）、`risk_score = 41.8`（中度警戒，採 `rolling_oof_last_500d`）、校準事件機率 `4.92%`（原始 `0.75%`）。

## Phase 1 最新真實資料基準回測紀錄（2026-12-03）
- **最新有效交易日推論（`2026-12-01`）**：TAIEX 收盤 `41,540.04`（近 60 日高點回撤 `-16.62%`）、風險分數 `91.6`（極高風險）、未來 20 日回檔 ≥ 10% 機率 `91.61%`；最終模型訓練截止日 `2026-11-03`。
- **日級樣本外指標（`oos_days = 2,103`，`positive_rate = 6.85%`）**：PR-AUC `0.0864`、Brier Score `0.1623`、Precision `11.61%`、Recall `34.03%`。
- **事件層級指標**：捕獲 `4 / 9` 次大幅回檔事件（捕獲率 `44.44%`）、中位數提前預警 `12.0` 天、誤報天數 `338` 天。
- **策略對照（含單邊 20 bps 成本與 T+1 生效）**：
  - `Buy_and_Hold`：CAGR `18.02%` / MDD `-31.63%` / Sharpe `0.91` / Turnover `0.0`
  - `MA60_Hedge`：CAGR `11.58%` / MDD `-25.28%` / Sharpe `0.83` / Turnover `117.0`
  - `AI_Risk_Radar`：CAGR `13.21%` / MDD `-30.92%` / Sharpe `0.82` / Turnover `88.2`

## Phase 1.1 vs Phase 2 指標對照表（`oos_days = 2,103`，`positive_rate = 6.85%`）

> 誠實基準線（Naive Constant Predictor，每日預測常數基準率 $p = 0.0685$）：**PR-AUC = `0.0685`**、**Brier Score = $0.0685 \times (1 - 0.0685) = \mathbf{0.0638}$**。

| 評估指標 | Phase 1.1 Logistic (未校準) | Phase 2 Logistic (calibrated) | Phase 2 HistGBDT (calibrated，現行選用) | 變化判讀（vs Phase 1.1 / 常數基準） |
| :--- | :---: | :---: | :---: | :--- |
| 特徵數 | 17（技術 + 波動 + 全球總經） | 23（+6 盤後籌碼） | 23（+6 盤後籌碼） | 尚未做特徵消融對照 |
| 警戒規則 | `prob >= 0.50` | `risk_score >= 80.0` | `risk_score >= 80.0` | 理論應約 20% 天數觸發 |
| **PR-AUC** | **0.0864** | 0.0602 | 0.0791 | **雙雙退步**；P2 Logistic 甚至低於隨機 (`0.0685`) |
| **Brier Score** | 0.1623 | 0.0694 | 0.0673 | P2 大幅改善，但**仍全數輸給常數基準 (`0.0638`)** |
| Raw Brier Score | 0.1623 | 0.1533 | **0.0656** | HistGBDT 經 Platt 校準後反惡化 (`+0.0017`) |
| Precision | **11.61%** | 7.83% | 9.67% | 全面下降 |
| Recall | 34.03% | 64.58% | **68.75%** | 靠過度頻繁拉警報換得 |
| 推算總警戒天數（佔比） | ~422 天 (20.1%) | ~1,188 天 (**56.5%**) | ~1,024 天 (**48.7%**) | **嚴重異常**：80th pct 門檻實際觸發近半數交易日 |
| 事件捕獲（共 9 次） | 4 / 9 (44.44%) | 9 / 9 (100.0%) | 8 / 9 (88.89%) | 伴隨海量誤報，不可單獨解讀為能力提升 |
| 中位數提前天數 | 12.0 天 | N/A（未單獨輸出） | 15.0 天（頂到回溯上限） | 因長期亮燈，易在回溯起點即觸發 |
| **誤報天數 (`false_alert_days`)** | **338 天** | 980 天 | 820 天 | **惡化 2.4x ~ 2.9x** |
| 策略 CAGR（單邊 20 bps） | **13.21%** | N/A | 11.02% | 落後 Buy & Hold (`18.02%`) 與 MA60 (`11.58%`) |
| 策略 MDD | -30.92% | N/A | **-19.46%** | 主因長期低曝險，非精準擇時 |
| 策略 Sharpe | 0.82 | N/A | 0.91 | 僅打平零換手 Buy & Hold (`0.91`) |
| 策略 Total Turnover | 88.2 | N/A | 143.5 | 換手率暴增 62.7% |

*(註：Buy & Hold 同期 CAGR `18.02%` / MDD `-31.63%` / Sharpe `0.91` / Turnover `0.0`；MA60_Hedge CAGR `11.58%` / MDD `-25.28%` / Sharpe `0.83` / Turnover `117.0`。Phase 2 `2026-12-01` 最新推論為 HistGBDT：`risk_score = 48.0`（中度警戒）、`event_probability = 9.87%`、`raw_event_probability = 0.93%`。)*

## 獨立反方審查結論（2026-12-03，Reviewer: `adversarial_reviewer`）

> 整體判定：**未通過實戰／上線驗收（Fail with Actionable Fixes）**。資料層面未發現傳統「偷看未來」的前視洩漏，但 Fold 內部百分位查表、Platt Scaling 跨 Fold 拼接與模型選型存在實質統計漏洞，導致樣本外 PR-AUC 全面倒退、Brier 輸給常數預測、誤報天數暴增至 820–980 天。

### 高風險漏洞（High）

1. **H1｜`sorted_train_probs` 混用 80% In-Sample 預測建表，導致百分位數查表嚴重漂移與海量誤報**
   - **位置**：`radar/baseline_model.py` L279–L313（`_fit_calibrated_fold`）、L323–L329（`_empirical_percentile_score`）。
   - **證據**：`estimator` 僅在 `X_base`（約 80% 訓練集）擬合，但第 310 行建表卻使用整個 `X_tr`（`estimator.predict_raw_proba(X_tr)`）。對 `hist_gbdt` 而言，in-sample 負樣本機率被過度壓縮趨近 0，導致測試集 `X_te` 查表時系統性偏高；加上 Expanding Window 的長期非平穩漂移，使名義上的「80th percentile 門檻」在 OOS 實際觸發高達 **48.7%（1,024 天，誤報 820 天）** 與 **56.5%（1,188 天，誤報 980 天）**。
2. **H2｜Platt Scaling 反而讓 `hist_gbdt` 校準惡化，且跨 Fold 混算 Fallback 未校準 Fold 摧毀 `logistic_l2` 全域 PR-AUC**
   - **位置**：`radar/baseline_model.py` L273–L304、L470–L481、L515–L517；`web/data/latest_risk.json` L12–L15、L50–L54、L107–L126。
   - **證據**：
     - `hist_gbdt` 未設 `class_weight="balanced"`，原始機率已接近基準率（`raw_brier = 0.0656`），經小樣本且高度自相關的 `cal_val`（最後 20%）做 Platt Scaling 後，反而惡化至 `brier = 0.0673`（且輸給常數預測 `0.0638`）。`2026-12-01` 最新推論中 `raw_event_probability = 0.0093` 被 Platt 拉高逾 10 倍至 `0.0987`，正是小樣本校準集過擬合 2026 局部高基準率的典型病徵。
     - `calibration_folds_fallback = 2` 代表有 2 個 Fold 因 `y_cal` 單一類別回退成 `identity` 未校準。對使用 `balanced` 權重的 `logistic_l2` 而言，未校準 Fold 機率落在 `0.3–0.9`，其餘 15 個校準 Fold 落在 `0.02–0.25`，第 517 行跨 Fold 直接拼接計算全域 `pr_auc_score(y_v, p_v)` 會讓未校準 Fold 的大量負樣本排在最頂端，導致 PR-AUC 崩跌至 `0.0602`（低於隨機基準 `0.0685`）。
3. **H3｜模型選型缺乏 Phase 1 基準與常數基準護欄，且 PR-AUC 全面退步卻仍自動晉級**
   - **位置**：`radar/baseline_model.py` L594–L626（`compare_walk_forward_models`）。
   - **證據**：現行邏輯只比較 Phase 2 內部的 `hist_gbdt` vs `logistic_l2`，未與「無籌碼 Phase 1 特徵集」及「常數基準線」對照，亦未對 `false_alert_days` 設上限。結果選出的 `hist_gbdt` PR-AUC（`0.0791`）低於 Phase 1.1 Logistic（`0.0864`）、Brier（`0.0673`）輸給常數預測（`0.0638`），策略 Sharpe（`0.91`）亦僅打平零換手的 Buy & Hold（`0.91`）但換手率暴增至 `143.5`。

### 中風險漏洞（Medium）

4. **M1｜`futures_foreign_oi_net` 缺失率 28.62%（2018-06-05 前全空）在過渡期 Fold 造成結構偏差**
   - **位置**：`radar/data_fetcher.py` L410–L465、`radar/features.py` L130–L134、`radar/baseline_model.py` L147–L161 & L189–L203。
   - **證據**：資料層確實安全保留 `NaN`、無 `bfill()`。但進入模型後，2015–2018-09 約 890 個交易日全為 `NaN`：在過渡期 Fold，`logistic_l2` 以常數中位數填補大量前期缺值，嚴重壓縮訓練集 `std` 並放大測試集 z-score；`hist_gbdt` 原生分裂 `NaN` 則易將「是否缺失」當作「2018 年前／後」的 **時間代理變數（time proxy）** 導致過擬合。
5. **M2｜盤後籌碼（`tw_post_close_t`）與策略回測「收盤價換倉」存在隔夜跳空執行時滯（Execution Look-ahead）**
   - **位置**：`radar/baseline_model.py` L698–L723（`backtest_strategies`）、`radar/pipeline.py` L145。
   - **證據**：證交所融資融券餘額須至 T 日晚間 20:00–21:00 才公布，實務上無法在 T 日 13:30 收盤價調倉，最快只能在 T+1 日 09:00 開盤價成交。但回測使用 `w.shift(1) * close.pct_change()`，數學上等同假設以 T 日收盤價成交，直接躲過大跌時的 T→T+1 隔夜跳空（overnight gap）。
6. **M3｜自動化測試缺少分位數校準偏移與跨 Fold 尺度一致性斷言**
   - **位置**：`tests/test_no_leakage.py` L181–L225。
   - **證據**：測試僅驗證「竄改未來不影響早期 Fold」，未檢驗 `sorted_train_probs` 是否排除 in-sample `X_base`、未檢驗 OOS 警報觸發率是否偏離名義百分位（20%），亦未檢驗 fallback Fold 混算造成的尺度污染。

### 低風險項目（Low）

7. **L1｜美股序列對齊無 `ffill(limit=...)` 上限**：`radar/data_fetcher.py` L116–L118 對美股推移 +1 日（嚴格防前視，合規），但 `reindex(..., method="ffill")` 未設最大前填天數限制；若未來單一外部代碼停止更新，將靜默沿用過期報價。
8. **L2｜`latest_risk.json` 單日解讀風險**：`web/data/latest_risk.json` L18–L42 顯示 `2026-12-01`（`current_dd_60d = -16.62%`）下 `hist_gbdt` 將高波動與深回撤判為負貢獻（均值回歸邏輯），與一般投資人直覺相反，前端應明確區分「已處於回檔狀態」與「未來再跌 10% 機率」。

### 下一步優先修正清單（Phase 2.1 必做 → Phase 3）

1. **【P0 / Phase 2.1】修正 `sorted_train_probs` 建表邏輯（消除 In-Sample 污染與過量誤報）**：
   - 改用純 out-of-sample 預測（例如 Fold 內部時序 Purged K-Fold / Expanding OOF 預測，或近期滾動 OOF 視窗如近 252–500 日）建立經驗百分位數查表，嚴禁納入 `X_base` 的 in-sample 預測；並在測試中加入「OOS `risk_score >= 80` 觸發率須落在合理區間（例如 10%–35%）」的健全性檢查。
2. **【P0 / Phase 2.1】重構機率校準與 Fallback 機制**：
   - `logistic_l2` 改用 **先驗機率修正（Prior-shift / Log-odds offset）** 修正 `balanced` 權重偏差（零額外自由度、永不 fallback），或改為不加 `balanced` 權重直接以正規化 Log-loss 訓練。
   - `hist_gbdt` 先評估不經小樣本 Platt Scaling 的原始機率（或改採跨多段 OOF 的 Temperature Scaling / Isotonic with monotonicity），並確保 `pr_auc` 同時回報「各 Fold 內部 PR-AUC 平均」與「全域校準後 PR-AUC」，禁止未校準 Fallback Fold 與已校準 Fold 混算。
3. **【P1 / Phase 2.1】執行特徵消融實驗（Ablation Study）並修正期貨缺值處理**：
   - 在相同管線下對照：(a) Phase 1 純價量+總經（17 特徵）、(b) +三大法人與融資融券（21 特徵，2015 起完整）、(c) +外資台指期（23 特徵，或將期貨特徵限定於 2018-09 後的獨立子實驗／改採平滑缺失標記隔離），確認籌碼特徵是否真的帶來正的樣本外 PR-AUC 與 Brier Skill Score（BSS > 0，即擊敗常數基準 `0.0638`）。
4. **【P1 / Phase 2.1】強化誠實選型與實務執行回測**：
   - `compare_walk_forward_models` 納入常數基準線（BSS > 0）與誤報天數上限；若複雜模型或新特徵集未實質勝出，誠實回退或降維。
   - `backtest_strategies` 改抓 TAIEX `Open` 價，將 `tw_post_close_t` 訊號之換倉改為 **T+1 日開盤價生效**（扣除隔夜跳空），並加報「平均持股曝險（Average Exposure）」與「等曝險 Buy & Hold 對照」。
5. **【P2 / Phase 3】再行串接 `00981A` 主動 ETF 與 Regime / HMM 模型**：
   - 須在 Phase 2.1 確認 Brier 穩定擊敗常數基準（`< 0.0638`）且誤報率受控後，再推進新資料源與儀表板升級。

## 關鍵技術決策紀錄
1. **不捏造模型 ID**：`agents/registry.yaml` 以抽象等級（`tier: high / mid-high / mid / light`）標註，落地至 Antigravity 或 API 時再填入當時已驗證之實際模型 ID。
2. **嚴格防洩漏**：Walk-Forward 強制加入長度等於預測視窗 $H$ 的 Embargo，並於各 Fold 內部獨立擬合標準化器；最新日推論僅使用標籤已實現之歷史樣本訓練最終模型。
3. **既有系統整合**：保留對 `charlie0213/-ETF-` 主動 ETF 追蹤 JSON 的讀取介面，UI 採用象牙白＋深松綠與紅漲綠跌慣例。
4. **誠實評估原則（Phase 2 審查新增）**：所有模型必須同時對照「Naive 常數基準（Brier `0.0638`、PR-AUC `0.0685`）」與「Phase 1.1 基準」，並揭露實際警報觸發率與平均曝險，不可僅憑高 Recall 或低 MDD 宣稱改善。

## 下一步待辦
- [x] 在本機執行 `pip install -r requirements.txt` 並跑 `python3 -m radar.pipeline --fetch --train --export`。
- [x] 檢視真實 2015–2026 台股資料上的樣本外 PR-AUC、Brier Score 與事件捕獲表現。
- [x] 啟動「獨立反方審查員」完成 Phase 2 原始碼與回測輸出審查。
- [x] **Phase 2.1（優先）**：修正 `sorted_train_probs` in-sample 污染、重構 Platt/無權重校準與 Fallback 處理、完成 17/21/23 特徵消融實驗及 T+1 開盤價回測。
- [x] **Phase 2.2（收斂鎖定）**：改用同 Fold 內部 Purged OOF 百分位查表、加入 3 日平滑＋Hysteresis 與 `AI_MA60_Hybrid` 對照策略、完成 2018-09 後期貨純淨子樣本檢驗並鎖定 Phase 2 模型（`research_only`）。
- [x] **Phase 3（已完成）**：串接 `charlie0213/-ETF-` 主動 ETF（`00981A`）持股與異動快照，升級 `web/index.html` 並新增 `scripts/daily_update.py` 與 `AUTOMATION.md`。
- [ ] **後續維運**：依 `AUTOMATION.md` 將 `scripts/daily_update.py` 掛入 Antigravity 左側 Automations（每週一至五 21:30 執行），累積 `data/alert_history.jsonl` 實盤追蹤紀錄。

## `tw-us-market-dashboard` 整合評估與零侵入方案（Phase 3，2026-12-03）

### 1. 本機唯讀搜尋結果
- **狀態**：**本機未找到 `tw-us-market-dashboard` 目錄**（全程採純唯讀檢視，未建立、修改或刪除任何外部檔案）。
- **已搜尋路徑**：`C:\`、`G:\`、`G:\我的雲端硬碟`、`C:\Users\charlie`（含深度 2 子目錄）、`Downloads`、`Documents`、`Desktop`、`Desktop\python`、`OneDrive`、`Dropbox`（`Projects`/`source`/`dev`/`workspace`/`git` 皆不存在）。
- **判讀**：既有 `tw-us-market-dashboard` 應僅存於遠端 GitHub repository 或其他開發環境；未來若 clone 至本機可再補做實地唯讀檢視。

### 2. 最安全、零破壞的整合方案（Zero-Intrusion Read-Only Architecture）
1. **獨立 Repo 產出靜態契約 JSON（Producer 解耦）**：`taiwan_market_risk_radar` 獨立運作與發布 `web/data/latest_risk.json`（`allow_nan=False`），不共用 Python/Node 依賴、不寫入既有專案目錄。
2. **階段 A（零改碼最安全）**：將 `taiwan_market_risk_radar/web/` 獨立部署（如 GitHub Pages），於 `tw-us-market-dashboard` 導覽列僅新增外部連結（`target="_blank" rel="noopener noreferrer"`），完全零樣式污染與零建置風險。
3. **階段 B（輕量嵌入，選配）**：於 `tw-us-market-dashboard` 首頁新增純唯讀摘要卡片，以 `fetch("https://<radar-host>/data/latest_risk.json", { cache: "no-store", signal: AbortSignal.timeout(4000) })` 僅讀取 `latest_data_date`、`risk_score`、`risk_level`、`event_probability`，連線失敗或 CORS 異常時靜默降級顯示「風險雷達暫時離線」，絕不影響既有美股/台股圖表。
