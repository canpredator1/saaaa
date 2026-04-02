#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import final_project as fp


@dataclass(frozen=True)
class BandExecConfig:
    signal_lag_days: int = 1
    band_model_backend: fp.ModelBackend = "linear"
    entry_band_min: float = 0.0025
    entry_band_max: float = 0.0250
    exit_band_min: float = 0.0025
    exit_band_max: float = 0.0300
    regime_adaptive: bool = False
    trend_top_k: int = 0
    mixed_top_k: int = 0
    stress_top_k: int = 5
    trend_rebalance_every: int = 0
    mixed_rebalance_every: int = 0
    stress_rebalance_every: int = 3
    trend_exposure_scale: float = 1.0
    mixed_exposure_scale: float = 1.0
    stress_exposure_scale: float = 0.80


@dataclass
class BandRunResult:
    run_name: str
    daily: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict[str, Any]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="No-leak band-execution variant of final_project.")
    parser.add_argument("--panel_csv", type=str, default="./panel_dataset_clean_B.csv")
    parser.add_argument("--results_dir", type=str, default="./results/final_project_band_exec")
    parser.add_argument("--date_col", type=str, default="date_dt")
    parser.add_argument("--ticker_col", type=str, default="ticker")
    parser.add_argument("--target_col", choices=["y_next_ret", "y_up_down"], default="y_next_ret")
    parser.add_argument("--start", type=str, default="2016-01-01")
    parser.add_argument("--end", type=str, default="2025-12-31")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--rebalance_every", type=int, default=5)
    parser.add_argument("--tcost", type=float, default=0.0005)
    parser.add_argument("--train_years", type=int, default=2)
    parser.add_argument("--test_months", type=int, default=3)
    parser.add_argument("--refit_every_months", type=int, default=1)
    parser.add_argument("--model_backend", choices=["auto", "lightgbm", "xgboost", "linear"], default="lightgbm")
    parser.add_argument("--n_estimators", type=int, default=140)
    parser.add_argument("--learning_rate", type=float, default=0.03)
    parser.add_argument("--max_depth", type=int, default=4)
    parser.add_argument("--num_leaves", type=int, default=15)
    parser.add_argument("--min_child_samples", type=int, default=70)
    parser.add_argument("--reg_alpha", type=float, default=0.07)
    parser.add_argument("--reg_lambda", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--mom_col", type=str, default="ret_20d")
    parser.add_argument("--spy_ticker", type=str, default="SPY")
    parser.add_argument("--primary_run", choices=["ml_no_text", "ml_with_text"], default="ml_no_text")
    parser.add_argument("--signal_lag_days", type=int, default=1)
    parser.add_argument("--band_model_backend", choices=["auto", "lightgbm", "xgboost", "linear"], default="linear")
    parser.add_argument("--entry_band_min", type=float, default=0.0025)
    parser.add_argument("--entry_band_max", type=float, default=0.0250)
    parser.add_argument("--exit_band_min", type=float, default=0.0025)
    parser.add_argument("--exit_band_max", type=float, default=0.0300)
    parser.add_argument("--regime_adaptive", choices=["yes", "no"], default="no")
    parser.add_argument("--trend_top_k", type=int, default=0)
    parser.add_argument("--mixed_top_k", type=int, default=0)
    parser.add_argument("--stress_top_k", type=int, default=5)
    parser.add_argument("--trend_rebalance_every", type=int, default=0)
    parser.add_argument("--mixed_rebalance_every", type=int, default=0)
    parser.add_argument("--stress_rebalance_every", type=int, default=3)
    parser.add_argument("--trend_exposure_scale", type=float, default=1.0)
    parser.add_argument("--mixed_exposure_scale", type=float, default=1.0)
    parser.add_argument("--stress_exposure_scale", type=float, default=0.80)
    parser.add_argument("--output_mode", choices=["minimal", "full"], default="full")
    return parser.parse_args()


def _add_lagged_feature_frame(panel: pd.DataFrame, *, feature_cols: list[str], lag_days: int) -> tuple[pd.DataFrame, list[str]]:
    frame = panel.copy().sort_values(["ticker", "date_dt"]).reset_index(drop=True)
    grouped = frame.groupby("ticker", sort=False)
    lagged = grouped[feature_cols].shift(int(lag_days))
    lagged_cols = [f"lag{int(lag_days)}__{col}" for col in feature_cols]
    lagged.columns = lagged_cols
    frame = pd.concat([frame, lagged], axis=1)

    open_px = pd.to_numeric(frame.get("open"), errors="coerce")
    low_px = pd.to_numeric(frame.get("low"), errors="coerce")
    high_px = pd.to_numeric(frame.get("high"), errors="coerce")

    frame["entry_dip_target"] = np.where(
        (open_px > 0.0) & np.isfinite(low_px),
        np.clip((open_px - low_px) / open_px, 0.0, 0.10),
        np.nan,
    )
    frame["exit_pop_target"] = np.where(
        (open_px > 0.0) & np.isfinite(high_px),
        np.clip((high_px - open_px) / open_px, 0.0, 0.12),
        np.nan,
    )
    return frame, lagged_cols


def _clip_prediction(value: float, lo: float, hi: float) -> float:
    lo = float(max(0.0, min(lo, hi)))
    hi = float(max(0.0, max(lo, hi)))
    if not np.isfinite(value):
        return float((lo + hi) * 0.5)
    return float(np.clip(value, lo, hi))


def _resolve_regime_policy(
    regime_state: dict[str, float | str],
    *,
    cfg: fp.PanelBacktestConfig,
    band_cfg: BandExecConfig,
) -> dict[str, float | int | str]:
    label = str(regime_state.get("label", "mixed")).lower()
    if label not in {"trend", "mixed", "stress"}:
        label = "mixed"

    top_k_map = {
        "trend": int(band_cfg.trend_top_k),
        "mixed": int(band_cfg.mixed_top_k),
        "stress": int(band_cfg.stress_top_k),
    }
    rebalance_map = {
        "trend": int(band_cfg.trend_rebalance_every),
        "mixed": int(band_cfg.mixed_rebalance_every),
        "stress": int(band_cfg.stress_rebalance_every),
    }
    exposure_map = {
        "trend": float(band_cfg.trend_exposure_scale),
        "mixed": float(band_cfg.mixed_exposure_scale),
        "stress": float(band_cfg.stress_exposure_scale),
    }

    effective_top_k = int(top_k_map[label]) if int(top_k_map[label]) > 0 else int(cfg.top_k)
    effective_rebalance_every = int(rebalance_map[label]) if int(rebalance_map[label]) > 0 else int(cfg.rebalance_every)
    effective_exposure = float(exposure_map[label]) if np.isfinite(exposure_map[label]) else 1.0
    effective_exposure = float(np.clip(effective_exposure, 0.0, 1.0))

    if not bool(band_cfg.regime_adaptive):
        effective_top_k = int(cfg.top_k)
        effective_rebalance_every = int(cfg.rebalance_every)
        effective_exposure = 1.0

    return {
        "label": label,
        "top_k": max(1, int(effective_top_k)),
        "rebalance_every": max(1, int(effective_rebalance_every)),
        "exposure_scale": float(effective_exposure),
        "breadth": float(regime_state.get("breadth", 0.0)),
        "mean_mom": float(regime_state.get("mean_mom", 0.0)),
        "avg_vol": float(regime_state.get("avg_vol", 0.0)),
    }


def _buy_entry_bonus_predicted_band(
    snapshot: pd.DataFrame,
    *,
    prev_weights: dict[str, float],
    current_weights: dict[str, float],
    next_ret_map: pd.Series,
    entry_pred_map: dict[str, float],
    cfg: BandExecConfig,
) -> tuple[float, float, float, float]:
    if snapshot.empty or not {"ticker", "open", "low", "close"}.issubset(snapshot.columns):
        return 0.0, 0.0, 0.0, 0.0

    px = snapshot[["ticker", "open", "low", "close"]].copy()
    px["ticker"] = px["ticker"].astype(str)
    for col in ("open", "low", "close"):
        px[col] = pd.to_numeric(px[col], errors="coerce")
    px = px.dropna(subset=["ticker", "open", "close"]).drop_duplicates("ticker", keep="last")
    if px.empty:
        return 0.0, 0.0, 0.0, 0.0

    open_map = px.set_index("ticker")["open"].to_dict()
    low_map = px.set_index("ticker")["low"].to_dict()
    close_map = px.set_index("ticker")["close"].to_dict()

    bonus = 0.0
    buy_weight = 0.0
    fill_weight = 0.0
    improve_bps_weighted = 0.0

    for ticker, new_w in current_weights.items():
        prev_w = float(prev_weights.get(ticker, 0.0))
        delta = float(new_w - prev_w)
        if delta <= 1e-12:
            continue

        open_px = float(open_map.get(ticker, np.nan))
        low_px = float(low_map.get(ticker, np.nan))
        close_px = float(close_map.get(ticker, np.nan))
        if not np.isfinite(open_px) or not np.isfinite(close_px) or open_px <= 0.0 or close_px <= 0.0:
            continue

        pred_dip = _clip_prediction(entry_pred_map.get(ticker, np.nan), cfg.entry_band_min, cfg.entry_band_max)
        target_px = float(open_px * (1.0 - pred_dip))
        fill_px = close_px
        filled_band = 0.0
        if np.isfinite(low_px) and low_px > 0.0 and low_px <= target_px <= open_px:
            fill_px = target_px
            filled_band = 1.0

        next_r = next_ret_map.get(ticker, np.nan)
        if pd.isna(next_r):
            continue
        next_r = float(next_r)
        entry_mult = float(close_px / fill_px) if fill_px > 0.0 else 1.0
        bonus += delta * (1.0 + next_r) * (entry_mult - 1.0)
        buy_weight += delta
        fill_weight += delta * filled_band
        improve_bps_weighted += delta * (entry_mult - 1.0) * 10000.0

    return float(bonus), float(buy_weight), float(fill_weight), float(improve_bps_weighted)


def _sell_exit_bonus_predicted_band(
    snapshot: pd.DataFrame,
    *,
    prev_weights: dict[str, float],
    current_weights: dict[str, float],
    exit_pred_map: dict[str, float],
    cfg: BandExecConfig,
) -> tuple[float, float, float, float]:
    sell_weight = 0.0

    for ticker, prev_w in prev_weights.items():
        new_w = float(current_weights.get(ticker, 0.0))
        delta = float(new_w - float(prev_w))
        if delta >= -1e-12:
            continue

        sell_amt = float(-delta)
        sell_weight += sell_amt

    return 0.0, float(sell_weight), 0.0, 0.0


def run_band_strategy(
    panel: pd.DataFrame,
    *,
    cfg: fp.PanelBacktestConfig,
    feature_cols: list[str],
    run_name: str,
    band_cfg: BandExecConfig,
) -> BandRunResult:
    if int(band_cfg.signal_lag_days) < 1:
        raise ValueError("signal_lag_days must be >= 1 for no-leak band execution")

    frame = fp._prepare_panel(panel)
    frame, lagged_feature_cols = _add_lagged_feature_frame(frame, feature_cols=feature_cols, lag_days=band_cfg.signal_lag_days)
    eval_dates, first_eval_idx = fp._evaluation_dates(frame, cfg.train_years)
    fold_ids = fp._assign_fold_ids(eval_dates, cfg.test_months)
    panel_by_date = {pd.Timestamp(d): g.copy() for d, g in frame.groupby("date_dt", sort=False)}

    target_task: fp.TaskType = "classification" if cfg.target_col == "y_up_down" else "regression"
    dates = pd.DatetimeIndex(sorted(panel_by_date.keys()))

    current_weights: dict[str, float] = {}
    daily_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []

    fitted_rank: fp.FittedModel | None = None
    fitted_entry: fp.FittedModel | None = None
    effective_backend = "none"
    model_refits = 0
    last_fit_month: int | None = None
    last_fold_id: int | None = None
    last_rebalance_eval_counter: int | None = None
    current_regime_policy: dict[str, float | int | str] = {
        "label": "mixed",
        "top_k": int(cfg.top_k),
        "rebalance_every": int(cfg.rebalance_every),
        "exposure_scale": 1.0,
        "breadth": 0.0,
        "mean_mom": 0.0,
        "avg_vol": 0.0,
    }
    regime_counts = {"trend": 0, "mixed": 0, "stress": 0}
    regime_top_k_sum = 0.0
    regime_rebalance_sum = 0.0
    regime_exposure_sum = 0.0
    regime_obs = 0

    total_buy_entry_bonus = 0.0
    total_sell_exit_bonus = 0.0
    total_buy_weight = 0.0
    total_sell_weight = 0.0
    total_buy_fill_weight = 0.0
    total_sell_fill_weight = 0.0
    total_entry_improve_bps = 0.0
    total_exit_improve_bps = 0.0

    eval_counter = 0
    for i in range(first_eval_idx, len(dates)):
        date = pd.Timestamp(dates[i])
        fold_id = int(fold_ids.get(date, 0))
        current_eval_counter = int(eval_counter)
        eval_counter += 1

        turnover = 0.0
        cost = 0.0
        model_refit_flag = 0
        buy_entry_bonus = 0.0
        buy_weight_added = 0.0
        buy_fill_weight = 0.0
        sell_exit_bonus = 0.0
        sell_weight_reduced = 0.0
        sell_fill_weight = 0.0

        snapshot = panel_by_date.get(date, pd.DataFrame()).copy()
        next_ret_map = snapshot.set_index("ticker")["realized_ret_1d"] if "realized_ret_1d" in snapshot.columns else pd.Series(dtype=float)
        signal_idx = i - int(band_cfg.signal_lag_days)
        signal_date = pd.Timestamp(dates[signal_idx]) if signal_idx >= 0 else pd.NaT
        signal_snapshot = panel_by_date.get(signal_date, pd.DataFrame()).copy() if pd.notna(signal_date) else pd.DataFrame()
        if not signal_snapshot.empty:
            raw_regime_state = fp._infer_regime_state(signal_snapshot, cfg.mom_col)
        else:
            raw_regime_state = {
                "label": "mixed",
                "breadth": 0.0,
                "mean_mom": 0.0,
                "avg_vol": 0.0,
            }
        current_regime_policy = _resolve_regime_policy(raw_regime_state, cfg=cfg, band_cfg=band_cfg)
        regime_label = str(current_regime_policy["label"])
        regime_counts[regime_label] = regime_counts.get(regime_label, 0) + 1
        regime_top_k_sum += float(current_regime_policy["top_k"])
        regime_rebalance_sum += float(current_regime_policy["rebalance_every"])
        regime_exposure_sum += float(current_regime_policy["exposure_scale"])
        regime_obs += 1
        rebalance = (
            last_rebalance_eval_counter is None
            or (current_eval_counter - int(last_rebalance_eval_counter)) >= int(current_regime_policy["rebalance_every"])
        )

        if rebalance:
            month_now = fp._month_index(signal_date) if pd.notna(signal_date) else fp._month_index(date)
            fold_changed = last_fold_id is None or fold_id != last_fold_id
            refit_due = (
                fitted_rank is None
                or fold_changed
                or last_fit_month is None
                or (month_now - last_fit_month) >= max(1, int(cfg.refit_every_months))
            )
            if refit_due and pd.notna(signal_date):
                train_start = signal_date - pd.DateOffset(years=max(1, int(cfg.train_years)))
                train_end = signal_date - pd.Timedelta(days=1)
                train_df = frame[(frame["date_dt"] >= train_start) & (frame["date_dt"] <= train_end)].copy()
                try:
                    fitted_rank = fp.fit_model(
                        train_df,
                        feature_columns=lagged_feature_cols,
                        target_column=cfg.target_col,
                        task_type=target_task,
                        backend=cfg.model_backend,
                        seed=cfg.seed,
                        n_estimators=cfg.n_estimators,
                        learning_rate=cfg.learning_rate,
                        max_depth=cfg.max_depth,
                        num_leaves=cfg.num_leaves,
                        min_child_samples=cfg.min_child_samples,
                        reg_alpha=cfg.reg_alpha,
                        reg_lambda=cfg.reg_lambda,
                    )
                    fitted_entry = fp.fit_model(
                        train_df,
                        feature_columns=lagged_feature_cols,
                        target_column="entry_dip_target",
                        task_type="regression",
                        backend=band_cfg.band_model_backend,
                        seed=cfg.seed,
                        n_estimators=max(60, int(cfg.n_estimators // 2)),
                        learning_rate=cfg.learning_rate,
                        max_depth=max(3, int(cfg.max_depth)),
                        num_leaves=max(7, int(cfg.num_leaves)),
                        min_child_samples=max(50, int(cfg.min_child_samples)),
                        reg_alpha=max(0.0, float(cfg.reg_alpha)),
                        reg_lambda=max(0.05, float(cfg.reg_lambda)),
                    )
                    effective_backend = fitted_rank.backend
                    model_refits += 1
                    model_refit_flag = 1
                    last_fit_month = month_now
                except ValueError:
                    fitted_rank = None
                    fitted_entry = None
            last_fold_id = fold_id

            exec_needed = [c for c in ["ticker", "open", "high", "low", "close", "realized_ret_1d"] if c in snapshot.columns]
            universe = snapshot.dropna(subset=lagged_feature_cols + exec_needed).copy()
            if fitted_rank is not None and not universe.empty:
                universe["score"] = fp.predict_scores(fitted_rank, universe)
                target_weights, ranked = fp._top_k_weights(
                    universe,
                    score_col="score",
                    top_k=int(current_regime_policy["top_k"]),
                )
                exposure_scale = float(current_regime_policy["exposure_scale"])
                if exposure_scale < 1.0:
                    target_weights = {ticker: float(weight * exposure_scale) for ticker, weight in target_weights.items()}
            else:
                target_weights, ranked = {}, pd.DataFrame(columns=["ticker", "score", "rank", "selected"])

            prev_weights = current_weights.copy()
            current_weights = target_weights
            turnover = fp._weights_turnover(prev_weights, current_weights)
            cost = float(cfg.tcost) * float(turnover)
            last_rebalance_eval_counter = int(current_eval_counter)

            score_map = dict(zip(ranked["ticker"], ranked["score"])) if not ranked.empty else {}
            rank_map = dict(zip(ranked["ticker"], ranked["rank"])) if not ranked.empty else {}
            selected_map = dict(zip(ranked["ticker"], ranked["selected"])) if not ranked.empty else {}

            entry_pred_map: dict[str, float] = {}
            if fitted_entry is not None and not universe.empty:
                entry_pred_map = dict(zip(universe["ticker"].astype(str), fp.predict_scores(fitted_entry, universe)))

            buy_entry_bonus, buy_weight_added, buy_fill_weight, entry_improve_bps = _buy_entry_bonus_predicted_band(
                snapshot,
                prev_weights=prev_weights,
                current_weights=current_weights,
                next_ret_map=next_ret_map,
                entry_pred_map=entry_pred_map,
                cfg=band_cfg,
            )
            sell_exit_bonus, sell_weight_reduced, sell_fill_weight, exit_improve_bps = _sell_exit_bonus_predicted_band(
                snapshot,
                prev_weights=prev_weights,
                current_weights=current_weights,
                exit_pred_map={},
                cfg=band_cfg,
            )
            total_buy_entry_bonus += float(buy_entry_bonus)
            total_sell_exit_bonus += float(sell_exit_bonus)
            total_buy_weight += float(buy_weight_added)
            total_sell_weight += float(sell_weight_reduced)
            total_buy_fill_weight += float(buy_fill_weight)
            total_sell_fill_weight += float(sell_fill_weight)
            total_entry_improve_bps += float(entry_improve_bps)
            total_exit_improve_bps += float(exit_improve_bps)

            changed = set(prev_weights).union(current_weights)
            for ticker in sorted(changed):
                prev_w = float(prev_weights.get(ticker, 0.0))
                new_w = float(current_weights.get(ticker, 0.0))
                delta = float(new_w - prev_w)
                if abs(delta) <= 1e-12:
                    continue
                trade_rows.append(
                    {
                        "date": date,
                        "run_name": run_name,
                        "strategy": "ml_panel_band_exec",
                        "fold_id": fold_id,
                        "ticker": str(ticker),
                        "score": float(score_map.get(ticker, 0.0)),
                        "rank": int(rank_map.get(ticker, 0)),
                        "selected": int(selected_map.get(ticker, 1 if new_w > 0.0 else 0)),
                        "prev_weight": prev_w,
                        "target_weight": new_w,
                        "weight_change": delta,
                        "turnover_component": abs(delta),
                    }
                )

        port_ret_before_cost = fp._portfolio_return(current_weights, next_ret_map)
        strat_ret = float(port_ret_before_cost - cost + buy_entry_bonus + sell_exit_bonus)
        daily_rows.append(
            {
                "date": date,
                "run_name": run_name,
                "strategy": "ml_panel_band_exec",
                "fold_id": fold_id,
                "rebalance_day": int(rebalance),
                "model_refit": int(model_refit_flag),
                "n_holdings": int(sum(1 for w in current_weights.values() if abs(w) > 0.0)),
                "gross_exposure": float(sum(abs(w) for w in current_weights.values())),
                "turnover": float(turnover),
                "cost": float(cost),
                "buy_entry_bonus": float(buy_entry_bonus),
                "sell_exit_bonus": float(sell_exit_bonus),
                "strat_ret": strat_ret,
                "model_backend": effective_backend if effective_backend else "none",
                "regime_label": str(current_regime_policy["label"]),
                "regime_top_k": int(current_regime_policy["top_k"]),
                "regime_rebalance_every": int(current_regime_policy["rebalance_every"]),
                "regime_exposure_scale": float(current_regime_policy["exposure_scale"]),
                "regime_breadth": float(current_regime_policy["breadth"]),
                "regime_mean_mom": float(current_regime_policy["mean_mom"]),
                "regime_avg_vol": float(current_regime_policy["avg_vol"]),
            }
        )

    daily = pd.DataFrame(daily_rows)
    if daily.empty:
        raise ValueError(f"Evaluation rows are empty for run '{run_name}'.")
    daily = daily.sort_values("date").reset_index(drop=True)
    daily["equity"] = (1.0 + pd.to_numeric(daily["strat_ret"], errors="coerce").fillna(0.0)).cumprod()

    trades = pd.DataFrame(trade_rows)
    if trades.empty:
        trades = pd.DataFrame(
            columns=[
                "date",
                "run_name",
                "strategy",
                "fold_id",
                "ticker",
                "score",
                "rank",
                "selected",
                "prev_weight",
                "target_weight",
                "weight_change",
                "turnover_component",
            ]
        )
    else:
        trades["date"] = pd.to_datetime(trades["date"], errors="coerce")
        trades = trades.sort_values(["date", "rank", "ticker"]).reset_index(drop=True)
    trades = fp.ensure_trade_columns_no_nan(trades)

    metrics = fp.compute_metrics(
        daily,
        run_name=run_name,
        strategy="ml_panel_band_exec",
        model_backend=str(daily["model_backend"].iloc[-1]),
        feature_count=len(feature_cols),
        target_col=cfg.target_col,
    )
    metrics["model_refits"] = int(model_refits)
    metrics["signal_lag_days"] = int(band_cfg.signal_lag_days)
    metrics["band_model_backend"] = str(band_cfg.band_model_backend)
    metrics["total_buy_entry_bonus"] = float(total_buy_entry_bonus)
    metrics["total_sell_exit_bonus"] = float(total_sell_exit_bonus)
    metrics["buy_band_fill_rate"] = float(total_buy_fill_weight / total_buy_weight) if total_buy_weight > 0.0 else 0.0
    metrics["sell_band_fill_rate"] = float(total_sell_fill_weight / total_sell_weight) if total_sell_weight > 0.0 else 0.0
    metrics["avg_entry_improvement_bps"] = float(total_entry_improve_bps / total_buy_weight) if total_buy_weight > 0.0 else 0.0
    metrics["avg_exit_improvement_bps"] = float(total_exit_improve_bps / total_sell_weight) if total_sell_weight > 0.0 else 0.0
    metrics["entry_band_min"] = float(band_cfg.entry_band_min)
    metrics["entry_band_max"] = float(band_cfg.entry_band_max)
    metrics["exit_band_min"] = float(band_cfg.exit_band_min)
    metrics["exit_band_max"] = float(band_cfg.exit_band_max)
    metrics["regime_adaptive"] = bool(band_cfg.regime_adaptive)
    metrics["regime_count_trend"] = int(regime_counts.get("trend", 0))
    metrics["regime_count_mixed"] = int(regime_counts.get("mixed", 0))
    metrics["regime_count_stress"] = int(regime_counts.get("stress", 0))
    metrics["avg_regime_top_k"] = float(regime_top_k_sum / regime_obs) if regime_obs > 0 else float(cfg.top_k)
    metrics["avg_regime_rebalance_every"] = float(regime_rebalance_sum / regime_obs) if regime_obs > 0 else float(cfg.rebalance_every)
    metrics["avg_regime_exposure_scale"] = float(regime_exposure_sum / regime_obs) if regime_obs > 0 else 1.0
    metrics["stress_top_k"] = int(band_cfg.stress_top_k)
    metrics["stress_rebalance_every"] = int(band_cfg.stress_rebalance_every)
    metrics["stress_exposure_scale"] = float(band_cfg.stress_exposure_scale)
    return BandRunResult(run_name=run_name, daily=daily, trades=trades, metrics=metrics)


def main() -> int:
    args = _parse_args()
    np.random.seed(int(args.seed))

    bundle = fp.load_panel_dataset(
        panel_csv=args.panel_csv,
        date_col=args.date_col,
        ticker_col=args.ticker_col,
        start=args.start,
        end=args.end,
        target_col=args.target_col,
        mom_col=args.mom_col,
    )
    diagnostics = fp.diagnostics_payload(bundle, target_col=args.target_col)

    cfg = fp.PanelBacktestConfig(
        target_col=args.target_col,
        mom_col=args.mom_col,
        top_k=args.top_k,
        rebalance_every=args.rebalance_every,
        tcost=args.tcost,
        train_years=args.train_years,
        test_months=args.test_months,
        refit_every_months=args.refit_every_months,
        regime_blend=False,
        model_backend=args.model_backend,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        num_leaves=args.num_leaves,
        min_child_samples=args.min_child_samples,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        seed=args.seed,
        spy_ticker=args.spy_ticker,
    )
    band_cfg = BandExecConfig(
        signal_lag_days=args.signal_lag_days,
        band_model_backend=args.band_model_backend,
        entry_band_min=args.entry_band_min,
        entry_band_max=args.entry_band_max,
        exit_band_min=args.exit_band_min,
        exit_band_max=args.exit_band_max,
        regime_adaptive=str(args.regime_adaptive).strip().lower() == "yes",
        trend_top_k=args.trend_top_k,
        mixed_top_k=args.mixed_top_k,
        stress_top_k=args.stress_top_k,
        trend_rebalance_every=args.trend_rebalance_every,
        mixed_rebalance_every=args.mixed_rebalance_every,
        stress_rebalance_every=args.stress_rebalance_every,
        trend_exposure_scale=args.trend_exposure_scale,
        mixed_exposure_scale=args.mixed_exposure_scale,
        stress_exposure_scale=args.stress_exposure_scale,
    )

    feature_cols = bundle.feature_cols_no_text if args.primary_run == "ml_no_text" else bundle.feature_cols_with_text
    result = run_band_strategy(
        bundle.panel,
        cfg=cfg,
        feature_cols=feature_cols,
        run_name=args.primary_run,
        band_cfg=band_cfg,
    )

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trades = fp.ensure_trade_columns_no_nan(result.trades.copy())
    pairs = fp.build_buy_sell_pairs_with_prices(trades=trades, prices=bundle.panel)
    pairs.to_csv(out_dir / "buy_sell_pairs_with_prices.csv", index=False)
    final_equity = float(result.metrics.get("final_equity", 1.0))
    (out_dir / "final_equity.txt").write_text(f"{final_equity:.10f}\n", encoding="utf-8")

    payload = {
        "primary_run": args.primary_run,
        "primary_metrics": result.metrics,
        "diagnostics": diagnostics,
        "band_execution": {
            "signal_lag_days": band_cfg.signal_lag_days,
            "band_model_backend": band_cfg.band_model_backend,
            "entry_band_min": band_cfg.entry_band_min,
            "entry_band_max": band_cfg.entry_band_max,
            "exit_band_min": band_cfg.exit_band_min,
            "exit_band_max": band_cfg.exit_band_max,
            "regime_adaptive": band_cfg.regime_adaptive,
            "trend_top_k": band_cfg.trend_top_k,
            "mixed_top_k": band_cfg.mixed_top_k,
            "stress_top_k": band_cfg.stress_top_k,
            "trend_rebalance_every": band_cfg.trend_rebalance_every,
            "mixed_rebalance_every": band_cfg.mixed_rebalance_every,
            "stress_rebalance_every": band_cfg.stress_rebalance_every,
            "trend_exposure_scale": band_cfg.trend_exposure_scale,
            "mixed_exposure_scale": band_cfg.mixed_exposure_scale,
            "stress_exposure_scale": band_cfg.stress_exposure_scale,
        },
    }

    if args.output_mode == "full":
        result.daily.to_csv(out_dir / "equity_curve.csv", index=False)
        trades.to_csv(out_dir / "trades.csv", index=False)
        pd.DataFrame([{**result.metrics, "status": "ok", "note": ""}]).to_csv(out_dir / "baselines_summary.csv", index=False)
        (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "results_dir": str(out_dir),
                "primary_run": args.primary_run,
                "buy_sell_pairs_with_prices": str(out_dir / "buy_sell_pairs_with_prices.csv"),
                "final_equity_txt": str(out_dir / "final_equity.txt"),
                "final_equity": round(final_equity, 10),
                "output_mode": args.output_mode,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
