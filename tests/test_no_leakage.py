"""核心防洩漏與多代理預算熔斷自動化測試。"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from agents.alex_orchestrator import (
    AgentTask,
    AlexOrchestrator,
    BudgetExceededError,
    BudgetGuard,
    GuardrailViolationError,
)
from radar.baseline_model import (
    backtest_strategies,
    compare_walk_forward_models,
    run_walk_forward_baseline,
)
from radar.config import RadarConfig
from radar.data_fetcher import load_existing_active_etf_snapshot
from radar.features import FEATURE_AVAILABILITY, build_features
from radar.labels import compute_current_drawdown_state, compute_forward_labels
from radar.pipeline import build_risk_payload, export_risk_json
from scripts.daily_update import (
    read_last_alert_record,
    record_and_export_daily_update,
)


class TestNoLeakageAndGuardrails(unittest.TestCase):
    def _make_synthetic_panel(self, n: int = 900) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2020-01-02", periods=n)
        rets = rng.normal(0.0004, 0.012, size=n)
        # 人為注入兩波明顯回檔以測試標籤與事件偵測邏輯（僅供單元測試）
        rets[600:615] = -0.015
        rets[780:795] = -0.018
        close = 20000.0 * np.cumprod(1.0 + rets)
        return pd.DataFrame(
            {
                "taiex_close": close,
                "tsmc_close": close * 0.05 * (1.0 + rng.normal(0, 0.003, size=n)),
                "vix_close": 15.0 + np.abs(rets) * 500.0,
                "sox_close": 3000.0 * np.cumprod(1.0 + rets * 1.1),
            },
            index=dates,
        )

    def test_features_have_zero_lookahead(self) -> None:
        """修改未來日期的價格，絕不得影響過去任何一天的特徵值。"""
        panel_a = self._make_synthetic_panel(300)
        panel_b = panel_a.copy()
        panel_b.iloc[200:, panel_b.columns.get_loc("taiex_close")] *= 0.5

        f_a = build_features(panel_a).iloc[:200]
        f_b = build_features(panel_b).iloc[:200]
        pd.testing.assert_frame_equal(f_a, f_b)

    def test_labels_separate_future_and_current_state(self) -> None:
        panel = self._make_synthetic_panel(300)
        lbl = compute_forward_labels(panel["taiex_close"], horizon=20, threshold=0.10)
        # 最後 20 筆不可得知未來，必須全為 NaN
        self.assertTrue(lbl["y_dd_from_t_20d_10"].iloc[-20:].isna().all())
        state = compute_current_drawdown_state(panel["taiex_close"], lookback=60)
        self.assertFalse(state["current_dd_60d"].isna().any())

    def test_walk_forward_and_backtest_run_cleanly(self) -> None:
        panel = self._make_synthetic_panel(900)
        feats = build_features(panel)
        lbl = compute_forward_labels(panel["taiex_close"], horizon=20, threshold=0.10)
        res = run_walk_forward_baseline(
            features=feats,
            target=lbl["y_dd_from_t_20d_10"],
            min_train_days=500,
            test_window_days=100,
            embargo_days=20,
        )
        self.assertGreater(res.daily_metrics["oos_days"], 100)
        self.assertIsNotNone(res.event_metrics["total_events"])
        cmp = backtest_strategies(panel["taiex_close"], res.oos_predictions["risk_score"])
        self.assertIn("AI_Risk_Radar", cmp)
        self.assertIn("Buy_and_Hold", cmp)

    def test_alex_budget_guard_and_checkpoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.json"
            guard = BudgetGuard(max_calls=2, max_concurrent_subagents=3, max_recursion_depth=1)
            # 測試遞迴禁止
            with self.assertRaises(GuardrailViolationError):
                guard.check_before_call("sub_sub_agent", depth=2)

            orch = AlexOrchestrator(checkpoint_path=ckpt, budget=guard)
            for i in range(4):
                orch.add_task(AgentTask(task_id=f"t{i}", role_id="quant_researcher", description=f"task {i}"))

            # 單批上限 3，但預算僅 2 次呼叫，第 3 個任務會觸發熔斷
            with self.assertRaises(BudgetExceededError):
                orch.run_next_batch(lambda t: {"summary": f"done {t.task_id}", "tokens": 100})

            # 確認斷點已保存且可恢復
            reloaded = AlexOrchestrator.load_checkpoint(ckpt)
            self.assertEqual(reloaded.budget.calls_used, 2)
            done = [t for t in reloaded.tasks.values() if t.status == "completed"]
            self.assertEqual(len(done), 2)

    def test_export_json_strict_and_latest_inference_not_truncated(self) -> None:
        """匯出的 JSON 必須不含 NaN 且可嚴格解析，最新推論日不得停在被切尾的訓練末端。"""
        panel = self._make_synthetic_panel(950)
        expected_latest_valid_date = str(panel.index[-1].date())
        # 故意在末端加上一筆 taiex_close 為 NaN 的空交易日，驗證會被清理
        extra_day = panel.index[-1] + pd.offsets.BDay(1)
        panel.loc[extra_day] = [np.nan, np.nan, np.nan, np.nan]

        cfg = RadarConfig(min_train_days=500, test_window_days=100, primary_horizon=20)
        payload = build_risk_payload(panel=panel, cfg=cfg)

        def _reject_nonstandard(token: str) -> None:
            raise ValueError(f"發現非標準 JSON 常數：{token}")

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "latest_risk.json"
            export_risk_json(payload, out_path)
            raw_text = out_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text, parse_constant=_reject_nonstandard)

            # 驗證最新推論日等於最後一個有效交易日，且嚴格晚於被切尾的訓練/OOS 末端
            self.assertEqual(parsed["latest_data_date"], expected_latest_valid_date)
            self.assertGreater(
                parsed["latest_data_date"], parsed["final_model_train_end_date"]
            )
            self.assertGreater(
                parsed["latest_data_date"], parsed["oos_evaluation_end_date"]
            )
            self.assertIsNotNone(parsed["latest"]["taiex_close"])
            self.assertIsNotNone(parsed["latest"]["current_dd_60d_pct"])
            self.assertIsNotNone(parsed["latest"]["risk_score"])

            # 額外驗證含 NaN / Inf 的欄位在匯出時一律轉為 null（None）
            nan_path = Path(tmp) / "nan_test.json"
            export_risk_json({"a": float("nan"), "b": [float("inf"), -float("inf"), 1.5]}, nan_path)
            nan_parsed = json.loads(
                nan_path.read_text(encoding="utf-8"),
                parse_constant=_reject_nonstandard,
            )
            self.assertIsNone(nan_parsed["a"])
            self.assertEqual(nan_parsed["b"], [None, None, 1.5])

    def test_chip_features_have_zero_lookahead_and_availability_tagged(self) -> None:
        """修改未來籌碼資料絕不得影響過去特徵，且所有籌碼特徵均須標記 tw_post_close_t。"""
        panel_a = self._make_synthetic_panel(300)
        rng = np.random.default_rng(123)
        panel_a["inst_foreign_net"] = rng.normal(0.0, 1e10, size=len(panel_a))
        panel_a["inst_total_net"] = panel_a["inst_foreign_net"] + rng.normal(0.0, 3e9, size=len(panel_a))
        panel_a["margin_balance"] = 2.5e11 * np.cumprod(1.0 + rng.normal(0.0002, 0.004, size=len(panel_a)))
        # 模擬期貨歷史較短：前 80 天為 NaN，不得 bfill
        oi = rng.normal(-10000.0, 5000.0, size=len(panel_a))
        oi[:80] = np.nan
        panel_a["futures_foreign_oi_net"] = oi

        panel_b = panel_a.copy()
        for col in ["inst_foreign_net", "inst_total_net", "margin_balance", "futures_foreign_oi_net"]:
            panel_b.iloc[200:, panel_b.columns.get_loc(col)] = 9.9e12

        f_a = build_features(panel_a)
        f_b = build_features(panel_b)
        pd.testing.assert_frame_equal(f_a.iloc[:200], f_b.iloc[:200])

        chip_feature_cols = [
            "inst_foreign_net_5d_z",
            "inst_total_net_5d_z",
            "margin_chg_20d",
            "margin_taiex_div_20d",
            "futures_foreign_oi_net_z60",
            "futures_foreign_oi_chg_5d",
        ]
        for col in chip_feature_cols:
            self.assertIn(col, f_a.columns)
            self.assertEqual(FEATURE_AVAILABILITY.get(col), "tw_post_close_t")
        # 前 80 天期貨原為 NaN，其特徵也必須維持 NaN（無 bfill）
        self.assertTrue(f_a["futures_foreign_oi_net_z60"].iloc[:80].isna().all())

    def test_calibrated_walk_forward_and_model_comparison_zero_leakage(self) -> None:
        """驗證 Fold 內校準、百分位風險分數分離與雙模型比較皆無前視洩漏。"""
        panel_a = self._make_synthetic_panel(950)
        panel_b = panel_a.copy()
        # 竄改最後 100 天的價格，前 750 天（對應更早的 OOS Fold）絕不得受影響
        panel_b.iloc[850:, panel_b.columns.get_loc("taiex_close")] *= 0.4

        feats_a = build_features(panel_a)
        lbl_a = compute_forward_labels(panel_a["taiex_close"], horizon=20, threshold=0.10)
        cmp_a = compare_walk_forward_models(
            features=feats_a,
            target=lbl_a["y_dd_from_t_20d_10"],
            min_train_days=500,
            test_window_days=100,
            embargo_days=20,
        )
        self.assertIn("logistic_l2", cmp_a["comparison_table"])
        self.assertIn("hist_gbdt", cmp_a["comparison_table"])
        self.assertIn(cmp_a["selected_model"], {"logistic_l2", "hist_gbdt"})

        # 確認校準機率與 0-100 風險分數分離（非直接 prob * 100）
        oos_a = cmp_a["models"]["logistic_l2"].oos_predictions
        self.assertFalse(np.allclose(oos_a["risk_score"].to_numpy(), np.round(oos_a["prob"].to_numpy() * 100.0, 1)))

        # 驗證竄改未來資料不影響較早 Fold 的校準機率與百分位風險分數
        feats_b = build_features(panel_b)
        lbl_b = compute_forward_labels(panel_b["taiex_close"], horizon=20, threshold=0.10)
        res_b = run_walk_forward_baseline(
            features=feats_b,
            target=lbl_b["y_dd_from_t_20d_10"],
            min_train_days=500,
            test_window_days=100,
            embargo_days=20,
            model_type="logistic_l2",
            calibrate=True,
        )
        # 取出第 1 個 OOS Fold（遠早於第 850 天）比對必須完全一致
        early_idx = oos_a.index[:100]
        pd.testing.assert_series_equal(
            oos_a.loc[early_idx, "prob"], res_b.oos_predictions.loc[early_idx, "prob"]
        )
        pd.testing.assert_series_equal(
            oos_a.loc[early_idx, "risk_score"], res_b.oos_predictions.loc[early_idx, "risk_score"]
        )

        # 驗證選型護欄欄位與 T+1 開盤價回測模式標記
        self.assertIn("guardrail_passed", cmp_a)
        self.assertIn("brier_skill_score", cmp_a["comparison_table"]["logistic_l2"])
        self.assertIn("oos_alert_rate", cmp_a["comparison_table"]["logistic_l2"])

        open_series = panel_a["taiex_close"].shift(1).fillna(panel_a["taiex_close"]) * 1.001
        bt_open = backtest_strategies(
            panel_a["taiex_close"], oos_a["risk_score"], open_price=open_series
        )
        bt_close = backtest_strategies(panel_a["taiex_close"], oos_a["risk_score"])
        self.assertEqual(bt_open["AI_Risk_Radar"]["execution_price_basis"], "T+1_open")
        self.assertIn("avg_exposure_pct", bt_open["AI_Risk_Radar"])
        self.assertIn("AI_MA60_Hybrid", bt_open)
        self.assertEqual(bt_open["AI_MA60_Hybrid"]["execution_price_basis"], "T+1_open")
        self.assertEqual(
            bt_close["AI_Risk_Radar"]["execution_price_basis"],
            "T+1_close_fallback_no_open_price",
        )

    def test_phase3_payload_history_sub_scores_and_limitations_strict_json(self) -> None:
        """驗證 history_series、四大維度 sub_risk_scores（0-100）、model_limitations 與嚴格無 NaN 匯出。"""
        panel = self._make_synthetic_panel(950)
        rng = np.random.default_rng(77)
        panel["usdtwd_close"] = 31.5 + np.cumsum(rng.normal(0.0, 0.03, size=len(panel)))
        panel["us10y_close"] = 4.0 + np.cumsum(rng.normal(0.0, 0.02, size=len(panel)))
        panel["inst_foreign_net"] = rng.normal(0.0, 8e9, size=len(panel))
        panel["inst_total_net"] = panel["inst_foreign_net"] + rng.normal(0.0, 2e9, size=len(panel))
        panel["margin_balance"] = 2.6e11 * np.cumprod(1.0 + rng.normal(0.0001, 0.003, size=len(panel)))
        panel["futures_foreign_oi_net"] = rng.normal(-15000.0, 4000.0, size=len(panel))

        cfg = RadarConfig(min_train_days=500, test_window_days=100, primary_horizon=20)
        payload = build_risk_payload(
            panel=panel,
            cfg=cfg,
            run_ablation=False,
            allow_remote_etf=False,
        )

        def _reject_nonstandard(token: str) -> None:
            raise ValueError(f"發現非標準 JSON 常數：{token}")

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "latest_risk.json"
            export_risk_json(payload, out_path)
            parsed = json.loads(
                out_path.read_text(encoding="utf-8"),
                parse_constant=_reject_nonstandard,
            )

        # 1. history_series 驗證
        history = parsed["history_series"]
        self.assertIsInstance(history, list)
        self.assertGreater(len(history), 50)
        self.assertLessEqual(len(history), 756)

        required_hist_keys = {"date", "taiex_close", "risk_score", "event_probability", "is_live_tail"}
        dates_seen = []
        for item in history:
            self.assertEqual(set(item.keys()), required_hist_keys)
            self.assertIsInstance(item["is_live_tail"], bool)
            self.assertGreaterEqual(item["risk_score"], 0.0)
            self.assertLessEqual(item["risk_score"], 100.0)
            dates_seen.append(item["date"])
        self.assertEqual(dates_seen, sorted(dates_seen))
        self.assertEqual(history[-1]["date"], parsed["latest_data_date"])
        self.assertEqual(history[-1]["risk_score"], parsed["latest"]["risk_score"])

        oos_items = [x for x in history if not x["is_live_tail"]]
        tail_items = [x for x in history if x["is_live_tail"]]
        self.assertGreater(len(oos_items), 0)
        self.assertGreater(len(tail_items), 0)
        self.assertLessEqual(oos_items[-1]["date"], parsed["oos_evaluation_end_date"])
        self.assertGreater(tail_items[0]["date"], parsed["oos_evaluation_end_date"])

        # 2. sub_risk_scores 驗證（四大維度皆在 0-100 且皆為 available）
        sub = parsed["sub_risk_scores"]
        for dim in ("technical", "volatility", "macro", "chips"):
            self.assertIn(dim, sub)
            self.assertIn("label", sub[dim])
            self.assertIn("score", sub[dim])
            self.assertIn("features", sub[dim])
            self.assertIsInstance(sub[dim]["score"], (int, float))
            self.assertGreaterEqual(sub[dim]["score"], 0.0)
            self.assertLessEqual(sub[dim]["score"], 100.0)
            self.assertGreater(len(sub[dim]["features"]), 0)

        # 3. model_limitations 驗證
        limitations = parsed["model_limitations"]
        self.assertIsInstance(limitations, list)
        self.assertGreaterEqual(len(limitations), 5)
        joined_lim = "\n".join(limitations)
        self.assertIn("research_only", joined_lim)
        self.assertIn("Brier", joined_lim)
        self.assertIn("MA60", joined_lim)
        self.assertIn("投資建議", joined_lim)

    def test_active_etf_snapshot_local_parse_and_graceful_degradation(self) -> None:
        """驗證主動式 ETF 快照可解析本機 JSON 並在缺檔或離線模式下優雅降級。"""
        offline_res = load_existing_active_etf_snapshot(source=None, allow_remote=False)
        self.assertFalse(offline_res["available"])

        with tempfile.TemporaryDirectory() as tmp:
            missing_res = load_existing_active_etf_snapshot(
                source=Path(tmp) / "missing.json", allow_remote=False
            )
            self.assertFalse(missing_res["available"])
            self.assertEqual(missing_res["error"], "file_not_found")

            sample_etf_json = {
                "trade_date": "2026-11-27",
                "prev_date": "2026-11-26",
                "generated_at": "2026-12-02 11:45:12 CST",
                "etf_details": {
                    "00981A": {
                        "meta": {
                            "trade_date": "2026-11-27",
                            "etf_code": "00981A",
                            "etf_name": "主動統一台股增長",
                            "nav": 12.34,
                            "aum_million": 5678.9,
                            "units_thousand": 460000,
                            "status": "OK",
                            "source": "官方網站",
                            "updated_at": "2026-12-02 11:44:04",
                        },
                        "changes": [
                            {
                                "stock_code": "2330",
                                "stock_name": "台積電",
                                "action": "BUY",
                                "active_adj_lots": 120,
                            }
                        ],
                        "note": "已完成扣除申贖推估",
                    }
                },
                "cross_analysis": {
                    "active_etf_foreign": [
                        {"etf_code": "00981A", "foreign_net_lots": 7007}
                    ]
                },
            }
            sample_path = Path(tmp) / "latest.json"
            sample_path.write_text(
                json.dumps(sample_etf_json, ensure_ascii=False), encoding="utf-8"
            )
            parsed = load_existing_active_etf_snapshot(source=sample_path, allow_remote=False)
            self.assertTrue(parsed["available"])
            self.assertEqual(parsed["as_of_date"], "2026-11-27")
            self.assertIn("官方揭露", parsed["attribution_rule"])
            self.assertEqual(len(parsed["funds"]), 1)
            fund = parsed["funds"][0]
            self.assertEqual(fund["code"], "00981A")
            self.assertEqual(fund["official_disclosure"]["foreign_net_lots"], 7007)
            self.assertEqual(len(fund["estimated_moves"]), 1)
            self.assertEqual(fund["estimated_moves"][0]["stock_code"], "2330")

    def test_daily_update_alert_history_and_level_transition(self) -> None:
        """離線測試 scripts/daily_update.py 的 JSONL 追加寫入與跨階變動偵測邏輯。"""
        def _make_payload(date_str: str, score: float, level: str) -> dict:
            return {
                "model_version": "phase2.2-hist_gbdt-full_23-purged-oof-v0.2.2",
                "latest_data_date": date_str,
                "latest": {
                    "taiex_close": 23000.0,
                    "risk_score": score,
                    "risk_level": level,
                    "event_probability": 0.1234,
                },
                "feature_contributions": {
                    "downside_vol_20d": 0.35,
                    "vix_level": 0.21,
                    "ret_20d": -0.10,
                },
            }

        def _reject_nonstandard(token: str) -> None:
            raise ValueError(f"發現非標準 JSON 常數：{token}")

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "latest_risk.json"
            hist_jsonl = Path(tmp) / "alert_history.jsonl"

            self.assertIsNone(read_last_alert_record(hist_jsonl))

            # 第 1 次執行：無歷史前值，level_changed 必為 False
            rec1, tr1 = record_and_export_daily_update(
                payload=_make_payload("2026-11-25", 63.3, "高度警戒"),
                output_path=out_json,
                history_path=hist_jsonl,
                run_at_utc="2026-11-25T10:00:00+00:00",
            )
            self.assertIsNone(tr1["prev_risk_level"])
            self.assertFalse(tr1["level_changed"])
            self.assertFalse(rec1["level_changed"])

            # 第 2 次執行：同等級，level_changed 仍為 False
            rec2, tr2 = record_and_export_daily_update(
                payload=_make_payload("2026-11-26", 63.0, "高風險警戒"),
                output_path=out_json,
                history_path=hist_jsonl,
                run_at_utc="2026-11-26T10:00:00+00:00",
            )
            self.assertEqual(tr2["prev_risk_level"], "高風險警戒")
            self.assertEqual(tr2["current_risk_level"], "高風險警戒")
            self.assertFalse(tr2["level_changed"])
            self.assertFalse(rec2["level_changed"])

            # 第 3 次執行：分數真正跨階，level_changed 必為 True
            rec3, tr3 = record_and_export_daily_update(
                payload=_make_payload("2026-11-27", 81.2, "高警戒"),
                output_path=out_json,
                history_path=hist_jsonl,
                run_at_utc="2026-11-27T10:00:00+00:00",
            )
            self.assertEqual(tr3["prev_risk_level"], "高風險警戒")
            self.assertEqual(tr3["current_risk_level"], "極端風險")
            self.assertTrue(tr3["level_changed"])
            self.assertTrue(rec3["level_changed"])

            # 檢查 alert_history.jsonl 共有 3 行且皆為嚴格合法 JSON
            lines = [
                json.loads(line, parse_constant=_reject_nonstandard)
                for line in hist_jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(lines), 3)
            self.assertEqual(lines[-1]["risk_level"], "極端風險")
            self.assertTrue(lines[-1]["level_changed"])

            # 檢查 latest_risk.json 同步寫入 latest_alert_transition
            exported = json.loads(
                out_json.read_text(encoding="utf-8"),
                parse_constant=_reject_nonstandard,
            )
            self.assertIn("latest_alert_transition", exported)
            self.assertTrue(exported["latest_alert_transition"]["level_changed"])
            self.assertEqual(exported["latest_alert_transition"]["prev_risk_level"], "高風險警戒")
            self.assertEqual(exported["latest_alert_transition"]["current_risk_level"], "極端風險")


if __name__ == "__main__":
    unittest.main()
