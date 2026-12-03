"""Walk-Forward + Embargo 防洩漏基準模型（Logistic Regression / HistGBDT + Fold 內 Platt 校準 + 雙層回測）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


SUPPORTED_MODELS = ("logistic_l2", "hist_gbdt")


class _SimpleLogisticL2:
    """純 NumPy/SciPy 實作的 L2 Logistic Regression（預設無權重正則化，輸出原生對齊訓練期真實基準率）。"""

    def __init__(self, c_reg: float = 0.5, class_weight: str = "none"):
        self.c_reg = c_reg
        self.class_weight = class_weight
        self.coef_: np.ndarray = np.array([])
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_SimpleLogisticL2":
        n, d = X.shape
        if self.class_weight == "balanced":
            pos = max(1.0, float(np.sum(y == 1)))
            neg = max(1.0, float(np.sum(y == 0)))
            w_sample = np.where(y == 1, n / (2.0 * pos), n / (2.0 * neg))
        else:
            w_sample = np.ones(n, dtype=float)
        lam = 1.0 / max(1e-6, self.c_reg)
        base_rate = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        init_b = float(np.log(base_rate / (1.0 - base_rate)))

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w = params[:-1]
            b = params[-1]
            z = np.clip(X @ w + b, -30.0, 30.0)
            p = expit(z)
            eps = 1e-12
            bce = -np.mean(
                w_sample * (y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
            )
            reg = 0.5 * lam * float(np.sum(w * w)) / n
            diff = (w_sample * (p - y)) / n
            grad_w = X.T @ diff + (lam / n) * w
            grad_b = float(np.sum(diff))
            return float(bce + reg), np.append(grad_w, grad_b)

        x0 = np.zeros(d + 1, dtype=float)
        x0[-1] = init_b
        res = minimize(
            loss_and_grad,
            x0=x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 200},
        )
        self.coef_ = res.x[:-1]
        self.intercept_ = float(res.x[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(X @ self.coef_ + self.intercept_, -30.0, 30.0)
        return expit(z)


class _PlattCalibrator:
    """1D Platt Scaling 機率校準器：p_cal = sigmoid(a * logit(p_raw) + b)，強制 a >= 0 並具備小樣本正則保護。"""

    def __init__(self, l2_reg: float = 0.05, min_positives: int = 8):
        self.l2_reg = l2_reg
        self.min_positives = min_positives
        self.a_: float = 1.0
        self.b_: float = 0.0
        self.is_identity_: bool = True

    @staticmethod
    def prob_to_logit(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped))

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "_PlattCalibrator":
        y = np.asarray(y_true, dtype=float)
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        if len(y) < 20 or n_pos < self.min_positives or n_neg < self.min_positives:
            self.a_, self.b_, self.is_identity_ = 1.0, 0.0, True
            return self

        logits = self.prob_to_logit(raw_probs)
        if float(np.std(logits)) < 1e-8:
            # 僅校準基準率截距
            base_rate = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
            self.a_ = 0.0
            self.b_ = float(np.log(base_rate / (1.0 - base_rate)))
            self.is_identity_ = False
            return self

        n = float(len(y))
        base_rate = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
        init_b = float(np.log(base_rate / (1.0 - base_rate)) - np.mean(logits))

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            a, b = float(params[0]), float(params[1])
            z = np.clip(a * logits + b, -30.0, 30.0)
            p = expit(z)
            eps = 1e-12
            bce = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
            # 輕微 L2 正則化避免小樣本分離發散
            reg = 0.5 * self.l2_reg * ((a - 1.0) ** 2 + b * b)
            diff = (p - y) / n
            grad_a = float(np.dot(diff, logits)) + self.l2_reg * (a - 1.0)
            grad_b = float(np.sum(diff)) + self.l2_reg * b
            return float(bce + reg), np.array([grad_a, grad_b], dtype=float)

        res = minimize(
            loss_and_grad,
            x0=np.array([1.0, init_b], dtype=float),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, 10.0), (-10.0, 10.0)],
            options={"maxiter": 200},
        )
        if np.all(np.isfinite(res.x)):
            self.a_ = float(res.x[0])
            self.b_ = float(res.x[1])
            self.is_identity_ = False
        else:
            self.a_, self.b_, self.is_identity_ = 1.0, 0.0, True
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw_probs, dtype=float)
        if self.is_identity_:
            return np.clip(arr, 1e-6, 1.0 - 1e-6)
        logits = self.prob_to_logit(arr)
        z = np.clip(self.a_ * logits + self.b_, -30.0, 30.0)
        return expit(z)


def _safe_nanmedian(X: np.ndarray, default: float = 0.0) -> np.ndarray:
    """安全計算每欄中位數；對全為 NaN 的欄位直接回傳 default，避免 RuntimeWarning。"""
    n_cols = X.shape[1]
    out = np.full(n_cols, default, dtype=float)
    for j in range(n_cols):
        col = X[:, j]
        finite = col[np.isfinite(col)]
        if finite.size > 0:
            out[j] = float(np.median(finite))
    return out


def _fit_in_fold_scaler(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """僅使用訓練集統計量做中位數補值與 Z-score 標準化（杜絕洩漏）。"""
    medians = _safe_nanmedian(X_train, default=0.0)
    filled = np.where(np.isfinite(X_train), X_train, medians)
    mean = np.mean(filled, axis=0)
    std = np.std(filled, axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    return medians, mean, std


def _apply_scaler(
    X: np.ndarray, medians: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    filled = np.where(np.isfinite(X), X, medians)
    return np.clip((filled - mean) / std, -5.0, 5.0)


class _BaseEstimatorAdapter:
    """統一封裝 logistic_l2 與 hist_gbdt 的擬合、原始機率預測與特徵貢獻計算。"""

    def __init__(self, model_type: str = "logistic_l2", c_reg: float = 0.5):
        if model_type not in SUPPORTED_MODELS:
            raise ValueError(
                f"不支援的 model_type={model_type!r}，僅支援 {SUPPORTED_MODELS}。"
            )
        self.model_type = model_type
        self.c_reg = c_reg
        self.medians_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.valid_col_mask_: Optional[np.ndarray] = None
        self.model_: Any = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "_BaseEstimatorAdapter":
        if self.model_type == "logistic_l2":
            medians, mean, std = _fit_in_fold_scaler(X_train)
            self.medians_, self.mean_, self.std_ = medians, mean, std
            X_s = _apply_scaler(X_train, medians, mean, std)
            self.model_ = _SimpleLogisticL2(c_reg=self.c_reg).fit(X_s, y_train)
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier

            # HistGradientBoostingClassifier 原生支援部分 NaN，但 sklearn 1.9 對整欄全 NaN 會在 binning 報錯；
            # 僅依據訓練集遮罩排除全空欄位，絕不偷看測試集。
            self.valid_col_mask_ = np.any(np.isfinite(X_train), axis=0)
            self.medians_ = _safe_nanmedian(X_train, default=np.nan)
            X_fit = X_train[:, self.valid_col_mask_]
            self.model_ = HistGradientBoostingClassifier(
                max_depth=3,
                min_samples_leaf=30,
                l2_regularization=1.0,
                learning_rate=0.05,
                max_iter=100,
                random_state=42,
            )
            self.model_.fit(X_fit, y_train.astype(int))
        return self

    def predict_raw_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model_type == "logistic_l2":
            assert self.medians_ is not None and self.mean_ is not None and self.std_ is not None
            X_s = _apply_scaler(X, self.medians_, self.mean_, self.std_)
            return self.model_.predict_proba(X_s)
        assert self.valid_col_mask_ is not None
        proba = self.model_.predict_proba(X[:, self.valid_col_mask_])
        return np.asarray(proba[:, 1], dtype=float)

    def explain_single(self, x_row: np.ndarray, feature_cols: List[str]) -> Dict[str, float]:
        """計算單筆樣本之特徵貢獻度：logistic_l2 為 coef * zscore；hist_gbdt 為中位數替換之 logit 敏感度。"""
        row_2d = np.asarray(x_row, dtype=float).reshape(1, -1)
        if self.model_type == "logistic_l2":
            assert self.medians_ is not None and self.mean_ is not None and self.std_ is not None
            row_s = _apply_scaler(row_2d, self.medians_, self.mean_, self.std_)[0]
            contrib_vec = self.model_.coef_ * row_s
            return {
                col: round(float(val), 4) for col, val in zip(feature_cols, contrib_vec)
            }

        assert self.medians_ is not None and self.valid_col_mask_ is not None
        base_prob = float(self.predict_raw_proba(row_2d)[0])
        base_logit = float(_PlattCalibrator.prob_to_logit(np.array([base_prob]))[0])
        contrib: Dict[str, float] = {}
        for idx, col in enumerate(feature_cols):
            if not self.valid_col_mask_[idx]:
                contrib[col] = 0.0
                continue
            med_val = self.medians_[idx]
            cur_val = row_2d[0, idx]
            if not np.isfinite(med_val) and not np.isfinite(cur_val):
                contrib[col] = 0.0
                continue
            if np.isfinite(med_val) and np.isfinite(cur_val) and abs(cur_val - med_val) <= 1e-12:
                contrib[col] = 0.0
                continue
            perturbed = row_2d.copy()
            perturbed[0, idx] = med_val
            pert_prob = float(self.predict_raw_proba(perturbed)[0])
            pert_logit = float(_PlattCalibrator.prob_to_logit(np.array([pert_prob]))[0])
            contrib[col] = round(base_logit - pert_logit, 4)
        return contrib


@dataclass
class _CalibratedFoldArtifact:
    estimator: _BaseEstimatorAdapter
    calibrator: _PlattCalibrator
    oof_ref_probs: np.ndarray
    calibration_applied: bool
    calibration_note: str


def _build_purged_oof_raw_probs(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    model_type: str,
    c_reg: float,
    embargo_days: int,
    n_splits: int = 4,
) -> np.ndarray:
    """在訓練集內部執行 Purged + Embargoed K-Fold，產出 100% 純 OOF 原始機率（杜絕標籤重疊與 In-Sample 偏差）。"""
    n_tr = len(y_tr)
    oof_raw = np.full(n_tr, np.nan, dtype=float)
    if n_tr < max(80, n_splits * 20):
        return oof_raw

    boundaries = np.linspace(0, n_tr, n_splits + 1, dtype=int)
    emb = max(0, int(embargo_days))
    for k in range(n_splits):
        val_start = int(boundaries[k])
        val_end = int(boundaries[k + 1])
        if val_end - val_start < 10:
            continue
        # 嚴格清除驗證段前後各 embargo_days 的樣本，防止未來 20 日標籤重疊洩漏
        purge_start = max(0, val_start - emb)
        purge_end = min(n_tr, val_end + emb)
        train_mask = np.ones(n_tr, dtype=bool)
        train_mask[purge_start:purge_end] = False

        if int(np.sum(train_mask)) < 40:
            continue
        y_k_tr = y_tr[train_mask]
        if len(np.unique(y_k_tr)) < 2:
            continue

        est_k = _BaseEstimatorAdapter(model_type=model_type, c_reg=c_reg).fit(
            X_tr[train_mask], y_k_tr
        )
        oof_raw[val_start:val_end] = est_k.predict_raw_proba(X_tr[val_start:val_end])
    return oof_raw


def _fit_calibrated_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    model_type: str = "logistic_l2",
    c_reg: float = 0.5,
    embargo_days: int = 20,
    calibrate: bool = True,
    n_oof_splits: int = 4,
) -> _CalibratedFoldArtifact:
    """在訓練集內部以 Purged K-Fold OOF 擬合 Platt Scaling 校準器與同 Fold 百分位查表，並以全訓練集擬合最終模型。"""
    calibrator = _PlattCalibrator()
    calibration_applied = False
    calibration_note = "disabled"

    oof_raw = _build_purged_oof_raw_probs(
        X_tr=X_tr,
        y_tr=y_tr,
        model_type=model_type,
        c_reg=c_reg,
        embargo_days=embargo_days,
        n_splits=n_oof_splits,
    )
    valid_oof = np.isfinite(oof_raw)

    if calibrate:
        if int(np.sum(valid_oof)) >= 40:
            calibrator.fit(oof_raw[valid_oof], y_tr[valid_oof])
            calibration_applied = not calibrator.is_identity_
            calibration_note = (
                "purged_oof_platt_scaling_applied"
                if calibration_applied
                else "fallback_identity_insufficient_oof_positives"
            )
        else:
            calibration_note = "fallback_identity_insufficient_purged_oof_samples"

    # 以完整 X_tr 擬合該 Fold 最終模型（與內部 Purged OOF 同演算法同參數，且完全不看測試集）
    estimator = _BaseEstimatorAdapter(model_type=model_type, c_reg=c_reg).fit(X_tr, y_tr)

    if int(np.sum(valid_oof)) >= 40:
        oof_cal = calibrator.transform(oof_raw[valid_oof])
    else:
        oof_cal = calibrator.transform(estimator.predict_raw_proba(X_tr))

    return _CalibratedFoldArtifact(
        estimator=estimator,
        calibrator=calibrator,
        oof_ref_probs=np.sort(oof_cal),
        calibration_applied=calibration_applied,
        calibration_note=calibration_note,
    )


def _empirical_percentile_score(
    sorted_ref_probs: np.ndarray, test_probs: np.ndarray
) -> np.ndarray:
    """依純 OOF 歷史校準機率分布查表轉換為 0–100 綜合風險分數（零測試集與零 In-Sample 洩漏）。"""
    ranks = np.searchsorted(sorted_ref_probs, test_probs, side="right")
    pct = (ranks / max(1, len(sorted_ref_probs))) * 100.0
    return np.clip(pct, 0.0, 100.0)


def pr_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """純 NumPy 計算 Precision-Recall AUC。"""
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    total_pos = float(np.sum(y_sorted == 1))
    if total_pos <= 0:
        return float("nan")
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / np.maximum(1.0, tp + fp)
    recall = tp / total_pos
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[1.0], precision])
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def evaluate_event_level(
    dates: pd.DatetimeIndex,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    alert_threshold: float = 0.5,
    merge_gap_days: int = 10,
    alert_rule: Optional[str] = None,
) -> Dict[str, object]:
    """事件層級評估：將連續回檔合併為單一事件，避免重複計算成功次數。"""
    events: List[Tuple[int, int]] = []
    in_evt = False
    start = 0
    last_pos = -999
    for idx, val in enumerate(y_true):
        if val == 1:
            if not in_evt:
                start = idx
                in_evt = True
            last_pos = idx
        elif in_evt and (idx - last_pos > merge_gap_days):
            events.append((start, last_pos))
            in_evt = False
    if in_evt:
        events.append((start, last_pos))

    alerts = y_prob >= alert_threshold
    caught = 0
    lead_days: List[int] = []
    covered_alert_mask = np.zeros(len(y_true), dtype=bool)

    for s, e in events:
        lookback_start = max(0, s - 15)
        window_alerts = np.where(alerts[lookback_start : e + 1])[0]
        if len(window_alerts) > 0:
            caught += 1
            first_alert_idx = lookback_start + int(window_alerts[0])
            lead_days.append(max(0, s - first_alert_idx))
            covered_alert_mask[lookback_start : e + 1] = True

    false_alert_days = int(np.sum(alerts & (~covered_alert_mask)))
    return {
        "total_events": len(events),
        "caught_events": caught,
        "event_capture_rate": round(caught / len(events), 4) if events else None,
        "median_lead_days": float(np.median(lead_days)) if lead_days else None,
        "false_alert_days": false_alert_days,
        "alert_rule": alert_rule or f"score >= {alert_threshold}",
        "event_ranges": [
            (str(dates[s].date()), str(dates[e].date())) for s, e in events
        ],
    }


@dataclass
class WalkForwardResult:
    oos_predictions: pd.DataFrame
    daily_metrics: Dict[str, Any]
    event_metrics: Dict[str, object]
    latest_feature_contrib: Dict[str, float]


def run_walk_forward_baseline(
    features: pd.DataFrame,
    target: pd.Series,
    min_train_days: int = 500,
    test_window_days: int = 125,
    embargo_days: int = 20,
    alert_threshold: float = 0.5,
    model_type: str = "logistic_l2",
    calibrate: bool = True,
    risk_alert_threshold: Optional[float] = 80.0,
    c_reg: float = 0.5,
    rolling_oof_window: int = 500,
) -> WalkForwardResult:
    """執行嚴格防洩漏 Expanding Walk-Forward 驗證（含 Embargo、Fold 內標準化、Platt 校準與純滾動 OOF 百分位風險分數）。"""
    if model_type not in SUPPORTED_MODELS:
        raise ValueError(
            f"不支援的 model_type={model_type!r}，僅支援 {SUPPORTED_MODELS}。"
        )

    df = features.join(target.rename("y"), how="inner")
    df = df.dropna(subset=["y"])
    feature_cols = list(features.columns)

    n = len(df)
    if n < min_train_days + embargo_days + 20:
        raise ValueError(
            f"有效樣本數 {n} 不足以執行 Walk-Forward（至少需 {min_train_days + embargo_days + 20} 筆）。"
        )

    X_all = df[feature_cols].to_numpy(dtype=float)
    y_all = df["y"].to_numpy(dtype=float)
    dates = df.index

    oos_probs = np.full(n, np.nan)
    oos_raw_probs = np.full(n, np.nan)
    oos_risk_scores = np.full(n, np.nan)
    last_contrib: Dict[str, float] = {}
    folds_applied = 0
    folds_fallback = 0
    fold_notes: List[str] = []
    prior_oos_history: List[float] = []

    split = min_train_days
    while split + embargo_days < n:
        train_end = split
        test_start = split + embargo_days
        test_end = min(n, test_start + test_window_days)

        X_tr, y_tr = X_all[:train_end], y_all[:train_end]
        X_te = X_all[test_start:test_end]

        if len(np.unique(y_tr)) < 2:
            split += test_window_days
            continue

        fold_art = _fit_calibrated_fold(
            X_tr=X_tr,
            y_tr=y_tr,
            model_type=model_type,
            c_reg=c_reg,
            embargo_days=embargo_days,
            calibrate=calibrate,
        )
        if fold_art.calibration_applied:
            folds_applied += 1
        else:
            folds_fallback += 1
        fold_notes.append(fold_art.calibration_note)

        raw_p_te = fold_art.estimator.predict_raw_proba(X_te)
        cal_p_te = fold_art.calibrator.transform(raw_p_te)

        # 使用同 Fold 內部 Purged K-Fold OOF 分布建立經驗百分位查表（同模型尺度、零 In-Sample 污染、零測試集洩漏）
        risk_te = _empirical_percentile_score(fold_art.oof_ref_probs, cal_p_te)

        oos_raw_probs[test_start:test_end] = raw_p_te
        oos_probs[test_start:test_end] = cal_p_te
        oos_risk_scores[test_start:test_end] = risk_te

        # 記錄最後一筆樣本的特徵貢獻
        last_contrib = fold_art.estimator.explain_single(X_te[-1], feature_cols)
        split += test_window_days

    valid = np.isfinite(oos_probs)
    y_v = y_all[valid]
    p_v = oos_probs[valid]
    raw_p_v = oos_raw_probs[valid]
    r_v = oos_risk_scores[valid]

    # 二元警戒規則：使用同 Fold 內部 Purged OOF 百分位門檻（預設 risk_score >= 80.0）
    if risk_alert_threshold is not None:
        alert_series = r_v
        active_threshold = float(risk_alert_threshold)
        alert_rule = (
            f"risk_score >= {active_threshold:.1f} "
            f"(in-fold purged-OOF {int(round(active_threshold))}th percentile)"
        )
    else:
        alert_series = p_v
        active_threshold = float(alert_threshold)
        alert_rule = f"prob >= {active_threshold:.2f}"

    pred_bin = (alert_series >= active_threshold).astype(float)

    tp = float(np.sum((pred_bin == 1) & (y_v == 1)))
    fp = float(np.sum((pred_bin == 1) & (y_v == 0)))
    fn = float(np.sum((pred_bin == 0) & (y_v == 1)))

    precision = tp / max(1.0, tp + fp)
    recall = tp / max(1.0, tp + fn)
    pos_rate = float(np.mean(y_v))
    naive_brier = pos_rate * (1.0 - pos_rate)
    brier = float(np.mean((p_v - y_v) ** 2))
    raw_brier = float(np.mean((raw_p_v - y_v) ** 2))
    bss = 1.0 - (brier / naive_brier) if naive_brier > 1e-12 else 0.0
    prauc = pr_auc_score(y_v, p_v)
    oos_alert_rate = float(np.mean(pred_bin))

    oos_df = pd.DataFrame(
        {
            "y_true": y_v,
            "prob": p_v,
            "raw_prob": raw_p_v,
            "risk_score": np.round(r_v, 1),
            "alert": pred_bin.astype(int),
        },
        index=dates[valid],
    )
    event_metrics = evaluate_event_level(
        dates=dates[valid],
        y_true=y_v,
        y_prob=alert_series,
        alert_threshold=active_threshold,
        alert_rule=alert_rule,
    )
    daily_metrics: Dict[str, Any] = {
        "model_type": model_type,
        "oos_days": int(np.sum(valid)),
        "positive_rate": round(pos_rate, 4),
        "oos_alert_rate": round(oos_alert_rate, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "pr_auc": round(prauc, 4) if np.isfinite(prauc) else None,
        "brier_score": round(brier, 4),
        "raw_brier_score": round(raw_brier, 4),
        "naive_brier_score": round(naive_brier, 4),
        "brier_skill_score": round(bss, 4),
        "calibrated": bool(folds_applied > 0),
        "calibration_folds_applied": int(folds_applied),
        "calibration_folds_fallback": int(folds_fallback),
        "percentile_reference_mode": "in_fold_purged_oof_4fold",
        "alert_rule": alert_rule,
    }
    return WalkForwardResult(
        oos_predictions=oos_df,
        daily_metrics=daily_metrics,
        event_metrics=event_metrics,
        latest_feature_contrib=last_contrib,
    )


def compare_walk_forward_models(
    features: pd.DataFrame,
    target: pd.Series,
    min_train_days: int = 500,
    test_window_days: int = 125,
    embargo_days: int = 20,
    calibrate: bool = True,
    risk_alert_threshold: Optional[float] = 80.0,
    phase1_baseline_pr_auc: float = 0.0864,
) -> Dict[str, Any]:
    """在完全相同的 Walk-Forward + Embargo + Fold 內校準架構下，誠實比較 logistic_l2 與 hist_gbdt，並套用選型護欄。"""
    results: Dict[str, WalkForwardResult] = {}
    comparison_table: Dict[str, Dict[str, Any]] = {}

    for mtype in SUPPORTED_MODELS:
        res = run_walk_forward_baseline(
            features=features,
            target=target,
            min_train_days=min_train_days,
            test_window_days=test_window_days,
            embargo_days=embargo_days,
            model_type=mtype,
            calibrate=calibrate,
            risk_alert_threshold=risk_alert_threshold,
        )
        results[mtype] = res
        dm = res.daily_metrics
        em = res.event_metrics
        pr_auc_val = float(dm["pr_auc"]) if dm["pr_auc"] is not None else float("-inf")
        beats_naive_brier = float(dm["brier_score"]) < float(dm["naive_brier_score"])
        beats_phase1_prauc = pr_auc_val > phase1_baseline_pr_auc
        passes_guardrail = bool(beats_naive_brier and beats_phase1_prauc)

        comparison_table[mtype] = {
            "pr_auc": dm["pr_auc"],
            "brier_score": dm["brier_score"],
            "raw_brier_score": dm["raw_brier_score"],
            "naive_brier_score": dm["naive_brier_score"],
            "brier_skill_score": dm["brier_skill_score"],
            "event_capture_rate": em["event_capture_rate"],
            "false_alert_days": em["false_alert_days"],
            "oos_alert_rate": dm["oos_alert_rate"],
            "precision": dm["precision"],
            "recall": dm["recall"],
            "oos_days": dm["oos_days"],
            "beats_naive_brier": beats_naive_brier,
            "beats_phase1_prauc": beats_phase1_prauc,
            "passes_guardrail": passes_guardrail,
        }

    passing = [m for m in SUPPORTED_MODELS if comparison_table[m]["passes_guardrail"]]
    lr = comparison_table["logistic_l2"]
    gb = comparison_table["hist_gbdt"]
    lr_prauc = float(lr["pr_auc"]) if lr["pr_auc"] is not None else float("-inf")
    gb_prauc = float(gb["pr_auc"]) if gb["pr_auc"] is not None else float("-inf")

    if passing:
        guardrail_passed = True
        if len(passing) == 1:
            selected_model = passing[0]
        else:
            selected_model = "hist_gbdt" if (gb_prauc - lr_prauc) >= 0.005 else "logistic_l2"
        sel = comparison_table[selected_model]
        selection_reason = (
            f"通過選型護欄（Brier < 常數基準 {sel['naive_brier_score']} 且 PR-AUC > Phase 1.1 {phase1_baseline_pr_auc}），"
            f"選用 {selected_model}：PR-AUC {sel['pr_auc']}、Brier {sel['brier_score']}（BSS {sel['brier_skill_score']}）、"
            f"事件捕獲率 {sel['event_capture_rate']}、誤報天數 {sel['false_alert_days']}。"
        )
    else:
        guardrail_passed = False
        # 未通過護欄時誠實標記，僅選取研究追蹤表現較穩健者（優先看是否至少勝過常數基準 Brier，再比 PR-AUC）
        def _rank_key(m: str) -> Tuple[int, float, float]:
            row = comparison_table[m]
            p_val = float(row["pr_auc"]) if row["pr_auc"] is not None else float("-inf")
            return (int(row["beats_naive_brier"]), p_val, -float(row["brier_score"]))

        selected_model = max(SUPPORTED_MODELS, key=_rank_key)
        sel = comparison_table[selected_model]
        selection_reason = (
            f"【未通過選型護欄（research_only）】兩個候選模型皆未同時滿足 "
            f"Brier < 常數基準 ({sel['naive_brier_score']}) 且 PR-AUC > Phase 1.1 ({phase1_baseline_pr_auc})。"
            f"暫以 {selected_model} 供研究追蹤（PR-AUC {sel['pr_auc']} vs logistic_l2 {lr['pr_auc']} / hist_gbdt {gb['pr_auc']}，"
            f"Brier {sel['brier_score']} vs 常數基準 {sel['naive_brier_score']}，誤報天數 {sel['false_alert_days']}）。"
        )

    return {
        "models": results,
        "comparison_table": comparison_table,
        "selected_model": selected_model,
        "guardrail_passed": guardrail_passed,
        "guardrail_criteria": {
            "require_brier_below_naive": True,
            "phase1_baseline_pr_auc": phase1_baseline_pr_auc,
        },
        "selection_reason": selection_reason,
    }


def run_feature_ablation(
    features: pd.DataFrame,
    target: pd.Series,
    feature_subsets: Dict[str, List[str]],
    min_train_days: int = 500,
    test_window_days: int = 125,
    embargo_days: int = 20,
    calibrate: bool = True,
    risk_alert_threshold: Optional[float] = 80.0,
    phase1_baseline_pr_auc: float = 0.0864,
) -> Dict[str, Any]:
    """執行多組特徵子集 × 多模型之嚴格防洩漏消融實驗，確認新增特徵是否帶來樣本外增益。"""
    ablation_rows: List[Dict[str, Any]] = []
    subset_results: Dict[str, Dict[str, Any]] = {}

    for subset_name, cols in feature_subsets.items():
        present_cols = [c for c in cols if c in features.columns]
        if not present_cols:
            continue
        sub_df = features[present_cols]
        cmp_res = compare_walk_forward_models(
            features=sub_df,
            target=target,
            min_train_days=min_train_days,
            test_window_days=test_window_days,
            embargo_days=embargo_days,
            calibrate=calibrate,
            risk_alert_threshold=risk_alert_threshold,
            phase1_baseline_pr_auc=phase1_baseline_pr_auc,
        )
        subset_results[subset_name] = {
            "feature_count": len(present_cols),
            "features": present_cols,
            "selected_model": cmp_res["selected_model"],
            "guardrail_passed": cmp_res["guardrail_passed"],
            "comparison_table": cmp_res["comparison_table"],
            "models": cmp_res["models"],
        }
        for mtype, metrics in cmp_res["comparison_table"].items():
            ablation_rows.append(
                {
                    "feature_set": subset_name,
                    "feature_count": len(present_cols),
                    "model_type": mtype,
                    **metrics,
                }
            )

    def _row_rank(r: Dict[str, Any]) -> Tuple[int, int, float, float]:
        p_val = float(r["pr_auc"]) if r["pr_auc"] is not None else float("-inf")
        return (
            int(r["passes_guardrail"]),
            int(r["beats_naive_brier"]),
            p_val,
            -float(r["brier_score"]),
        )

    best_row = max(ablation_rows, key=_row_rank) if ablation_rows else None
    return {
        "rows": ablation_rows,
        "best_config": best_row,
        "subsets": subset_results,
    }


def predict_latest_risk(
    features: pd.DataFrame,
    target: pd.Series,
    c_reg: float = 0.5,
    model_type: str = "logistic_l2",
    embargo_days: int = 20,
    calibrate: bool = True,
    reference_oof_probs: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """使用截至最新可訓練日（標籤已實現）的所有資料訓練最終模型，並以純 OOF 歷史分布計算最新有效交易日風險分數。"""
    if features.empty:
        raise ValueError("特徵表為空，無法執行最新交易日推論。")

    feature_cols = list(features.columns)
    train_df = features.join(target.rename("y"), how="inner").dropna(subset=["y"])
    if train_df.empty:
        raise ValueError("沒有任何可用的已實現標籤樣本，無法訓練最終基準模型。")

    X_tr = train_df[feature_cols].to_numpy(dtype=float)
    y_tr = train_df["y"].to_numpy(dtype=float)
    if len(np.unique(y_tr)) < 2:
        raise ValueError("可訓練樣本僅含單一類別，無法訓練最終基準模型。")

    fold_art = _fit_calibrated_fold(
        X_tr=X_tr,
        y_tr=y_tr,
        model_type=model_type,
        c_reg=c_reg,
        embargo_days=embargo_days,
        calibrate=calibrate,
    )

    latest_ts = features.index[-1]
    X_latest = features.loc[[latest_ts], feature_cols].to_numpy(dtype=float)
    raw_prob = float(fold_art.estimator.predict_raw_proba(X_latest)[0])
    cal_prob = float(fold_art.calibrator.transform(np.array([raw_prob]))[0])

    if reference_oof_probs is not None and len(reference_oof_probs) > 0:
        ref_sorted = np.sort(np.asarray(reference_oof_probs, dtype=float))
        ref_source = f"external_oof_{len(ref_sorted)}d"
    else:
        ref_sorted = fold_art.oof_ref_probs
        ref_source = "in_fold_purged_oof_4fold"

    risk_score = round(
        float(_empirical_percentile_score(ref_sorted, np.array([cal_prob]))[0]),
        1,
    )
    feature_contrib = fold_art.estimator.explain_single(X_latest[0], feature_cols)

    return {
        "latest_timestamp": latest_ts,
        "latest_date": str(latest_ts.date()),
        "train_end_date": str(train_df.index[-1].date()),
        "model_type": model_type,
        "prob": cal_prob,
        "raw_prob": raw_prob,
        "risk_score": risk_score,
        "percentile_reference_source": ref_source,
        "calibration_applied": fold_art.calibration_applied,
        "calibration_note": fold_art.calibration_note,
        "feature_contributions": feature_contrib,
    }


def _hysteresis_defensive_state(
    smoothed_risk: pd.Series,
    enter_threshold: float = 75.0,
    exit_threshold: float = 50.0,
) -> pd.Series:
    """純因果雙門檻滯後狀態機：>= enter_threshold 進入防禦態（True），回落至 <= exit_threshold 才解除（False）。"""
    in_defense = False
    states: List[bool] = []
    for val in smoothed_risk.to_numpy(dtype=float):
        if not in_defense and val >= enter_threshold:
            in_defense = True
        elif in_defense and val <= exit_threshold:
            in_defense = False
        states.append(in_defense)
    return pd.Series(states, index=smoothed_risk.index, dtype=bool)


def backtest_strategies(
    close: pd.Series,
    oos_risk_score: pd.Series,
    one_way_cost_bps: float = 20.0,
    high_risk_threshold: float = 75.0,
    recover_threshold: float = 50.0,
    smooth_window: int = 3,
    open_price: Optional[pd.Series] = None,
) -> Dict[str, Dict[str, Any]]:
    """比較 Buy & Hold、MA60 避險、AI 滯後降倉（Hysteresis）與 AI+MA60 混合策略。

    當提供 open_price（taiex_open）時，嚴格模擬「T 日盤後產生訊號 -> T+1 日開盤價執行換倉」：
    - 隔夜跳空報酬 Open(t) / Close(t-1) - 1 由換倉前倉位 w(t-2) 承擔；
    - 日內報酬 Close(t) / Open(t) - 1 由 T 日開盤新倉位 w(t-1) 承擔。
    若未提供開盤價，退回 T+1 收盤價近似並於 execution_price_basis 明確註記限制。
    """
    data_dict: Dict[str, pd.Series] = {"close": close, "risk": oos_risk_score}
    use_open = False
    if open_price is not None:
        aligned_open = open_price.reindex(oos_risk_score.index)
        if aligned_open.notna().mean() >= 0.95:
            data_dict["open"] = open_price
            use_open = True

    df = pd.DataFrame(data_dict).dropna()
    ma60 = close.rolling(60).mean().reindex(df.index)
    above_ma60 = df["close"] >= ma60

    # 3 日因果移動平均 + 雙門檻滯後（>= 75 降倉、<= 50 恢復），顯著壓低換手摩擦
    risk_smooth = df["risk"].rolling(max(1, int(smooth_window)), min_periods=1).mean()
    ai_defensive = _hysteresis_defensive_state(
        risk_smooth,
        enter_threshold=high_risk_threshold,
        exit_threshold=recover_threshold,
    )

    # T 日盤後產生的目標權重（尚未 shift）
    target_weights = {
        "Buy_and_Hold": pd.Series(1.0, index=df.index),
        "MA60_Hedge": above_ma60.astype(float),
        "AI_Risk_Radar": pd.Series(
            np.where(ai_defensive, 0.3, 1.0),
            index=df.index,
        ),
        "AI_MA60_Hybrid": pd.Series(
            np.where(
                (~above_ma60) & ai_defensive,
                0.2,
                np.where((~above_ma60) | ai_defensive, 0.6, 1.0),
            ),
            index=df.index,
        ),
    }

    if use_open:
        prev_close = df["close"].shift(1)
        r_overnight = (df["open"] / prev_close - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        r_intraday = (df["close"] / df["open"] - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        exec_basis = "T+1_open"
    else:
        ret_close = df["close"].pct_change().fillna(0.0)
        exec_basis = "T+1_close_fallback_no_open_price"

    cost_rate = one_way_cost_bps / 10000.0
    summary: Dict[str, Dict[str, Any]] = {}
    for name, w_target in target_weights.items():
        w_curr = w_target.shift(1).fillna(1.0)
        turnover = w_curr.diff().abs().fillna(0.0)
        if use_open:
            w_prev = w_target.shift(2).fillna(1.0)
            gross_ret = (1.0 + w_prev * r_overnight) * (1.0 + w_curr * r_intraday) - 1.0
            net_ret = gross_ret - turnover * cost_rate
        else:
            net_ret = w_curr * ret_close - turnover * cost_rate

        equity = (1.0 + net_ret).cumprod()
        peak = equity.cummax()
        mdd = float(((equity / peak) - 1.0).min())
        years = max(1e-6, len(net_ret) / 252.0)
        cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0)
        vol = float(net_ret.std() * np.sqrt(252))
        sharpe = float(cagr / vol) if vol > 1e-8 else 0.0
        summary[name] = {
            "cagr_pct": round(cagr * 100.0, 2),
            "max_drawdown_pct": round(mdd * 100.0, 2),
            "sharpe": round(sharpe, 2),
            "total_turnover": round(float(turnover.sum()), 2),
            "avg_exposure_pct": round(float(w_curr.mean()) * 100.0, 1),
            "execution_price_basis": exec_basis,
        }
    return summary
