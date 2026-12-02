"""Exact MuniQuant Qualifier backtester matching server & muniquant_client.py mechanics."""
from __future__ import annotations

import math
import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
LOT_T = 25.0
START_CAPITAL = 1_000_000.0
SLIPPAGE = 0.00025  # 2.5 bps per side
POS_LIMIT = 20
MAX_CLIP = 5


def load_data(data_dir: str = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    h = pd.read_csv(os.path.join(data_dir, "prices_hourly.csv"), parse_dates=["timestamp", "bar_end"])
    d = pd.read_csv(os.path.join(data_dir, "prices_daily.csv"), parse_dates=["date"])
    n = pd.read_csv(os.path.join(data_dir, "news.csv"), parse_dates=["timestamp"])

    h = h.sort_values("timestamp").reset_index(drop=True)
    d = d.sort_values("date").reset_index(drop=True)
    n = n.sort_values("timestamp").reset_index(drop=True)

    h["bar_idx"] = np.arange(len(h))
    h["bar_str"] = h["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    h["date"] = h["timestamp"].dt.date
    h["hour"] = h["timestamp"].dt.hour
    h["ret"] = h["close"] / h["open"] - 1.0

    bar_to_idx = dict(zip(h["bar_str"], h["bar_idx"]))
    n["bar_idx"] = n["tradable_from_bar"].map(bar_to_idx)
    n = n.dropna(subset=["bar_idx"]).copy()
    n["bar_idx"] = n["bar_idx"].astype(int)
    n["tb_dt"] = pd.to_datetime(n["tradable_from_bar"])
    n["tb_date"] = n["tb_dt"].dt.date
    n["tb_wd"] = n["tb_dt"].dt.day_name().str[:3]
    return h, d, n


def simulate_slice(
    open_arr: np.ndarray,
    close_arr: np.ndarray,
    hour_arr: np.ndarray,
    target_exp: np.ndarray,
    start_bar: int = 0,
    end_bar: int | None = None,
    rebalance_tol: float = 1e-9,
) -> dict:
    """Simulate [start_bar, end_bar) with fresh $1,000,000 capital and 0 position.

    Timing: target_exp[t] is decided after bar t-1 closes and executes at open_arr[t] == close_arr[t-1] +- 2.5 bps,
    then earns bar t's return up to close_arr[t].
    """
    if end_bar is None:
        end_bar = len(open_arr)

    cash = 0.0
    pos = 0
    prev_exp = 0.0
    n_rebal = 0
    n_orders = 0
    bars_exposed = 0
    total_bars = end_bar - start_bar

    daily_eq = [START_CAPITAL]
    bar_eq = np.empty(total_bars, dtype=float)

    for idx_rel, t in enumerate(range(start_bar, end_bar)):
        price = float(open_arr[t])
        want = float(target_exp[t])
        # Clamp to [-1, 1]
        if want > 1.0:
            want = 1.0
        elif want < -1.0:
            want = -1.0

        do_trade = abs(want - prev_exp) > rebalance_tol or (abs(want) < 1e-9 and pos != 0)
        if do_trade:
            equity = START_CAPITAL + cash + pos * LOT_T * price
            if abs(want) < 1e-9:
                des_lots = 0
            else:
                side_px = price * (1.0 + SLIPPAGE if want > 0 else 1.0 - SLIPPAGE)
                max_l = min(POS_LIMIT, int(abs(want) * equity // (side_px * LOT_T)))
                des_lots = max_l if want > 0 else -max_l
            delta = des_lots - pos
            if delta != 0:
                exec_px = price * (1.0 + SLIPPAGE if delta > 0 else 1.0 - SLIPPAGE)
                cash -= delta * LOT_T * exec_px
                pos += delta
                n_rebal += 1
                n_orders += math.ceil(abs(delta) / MAX_CLIP)
            prev_exp = want

        if pos != 0:
            bars_exposed += 1

        c_px = float(close_arr[t])
        eq_close = START_CAPITAL + cash + pos * LOT_T * c_px
        bar_eq[idx_rel] = eq_close

        if hour_arr[t] == 19 or t == end_bar - 1:
            daily_eq.append(eq_close)

    daily_eq_arr = np.asarray(daily_eq, dtype=float)
    daily_rets = daily_eq_arr[1:] / daily_eq_arr[:-1] - 1.0
    n_days = len(daily_rets)
    final_eq = float(daily_eq_arr[-1])
    ret_pct = (final_eq / START_CAPITAL - 1.0) * 100.0
    ann_ret_pct = ((final_eq / START_CAPITAL) ** (252.0 / max(1, n_days)) - 1.0) * 100.0 if final_eq > 0 else -100.0

    sd = float(np.std(daily_rets, ddof=1)) if n_days > 1 else 0.0
    sharpe = float(np.sqrt(252.0) * np.mean(daily_rets) / sd) if sd > 1e-12 else 0.0

    peaks = np.maximum.accumulate(daily_eq_arr)
    dd = (daily_eq_arr - peaks) / peaks
    max_dd_pct = float(-np.min(dd) * 100.0)

    return {
        "final_eq": final_eq,
        "ret_pct": ret_pct,
        "ann_ret_pct": ann_ret_pct,
        "sharpe": sharpe,
        "max_dd_pct": max_dd_pct,
        "n_days": n_days,
        "n_rebal": n_rebal,
        "n_orders": n_orders,
        "exposure_pct": 100.0 * bars_exposed / max(1, total_bars),
        "daily_eq": daily_eq_arr,
        "daily_rets": daily_rets,
    }


def evaluate_strategy(
    name: str,
    h: pd.DataFrame,
    target_exp: np.ndarray,
    bh_sessions: list[dict] | None = None,
    session_days: int = 170,
    bars_per_day: int = 12,
    rolling_step_days: int = 20,
) -> dict:
    """Evaluate full-history, H1/H2, Q1..Q4, 33 non-overlapping 170d sessions, and rolling 170d sessions."""
    open_arr = h["open"].values
    close_arr = h["close"].values
    hour_arr = h["hour"].values
    N = len(h)
    half_day = (N // bars_per_day) // 2
    half_bar = half_day * bars_per_day
    q_bars = [((N // bars_per_day) * k // 4) * bars_per_day for k in range(5)]

    res_all = simulate_slice(open_arr, close_arr, hour_arr, target_exp, 0, N)
    res_h1 = simulate_slice(open_arr, close_arr, hour_arr, target_exp, 0, half_bar)
    res_h2 = simulate_slice(open_arr, close_arr, hour_arr, target_exp, half_bar, N)
    res_qs = [simulate_slice(open_arr, close_arr, hour_arr, target_exp, q_bars[k], q_bars[k + 1]) for k in range(4)]

    # Non-overlapping 170-day sessions
    sess_len = session_days * bars_per_day
    n_sess = N // sess_len
    sess_list = []
    for s in range(n_sess):
        sb, eb = s * sess_len, (s + 1) * sess_len
        r = simulate_slice(open_arr, close_arr, hour_arr, target_exp, sb, eb)
        r["session_idx"] = s
        r["is_h2"] = sb >= half_bar
        sess_list.append(r)

    # Rolling 170-day sessions (step = 20 days)
    roll_step = rolling_step_days * bars_per_day
    roll_list = []
    for sb in range(0, N - sess_len + 1, roll_step):
        r = simulate_slice(open_arr, close_arr, hour_arr, target_exp, sb, sb + sess_len)
        r["is_h2"] = sb >= half_bar
        roll_list.append(r)

    def summarize_sessions(slist: list[dict], bh_slist: list[dict] | None) -> dict:
        eqs = np.array([x["final_eq"] for x in slist])
        rets = np.array([x["ret_pct"] for x in slist])
        shs = np.array([x["sharpe"] for x in slist])
        dds = np.array([x["max_dd_pct"] for x in slist])
        ords = np.array([x["n_orders"] for x in slist])
        exps = np.array([x["exposure_pct"] for x in slist])
        beat_bh = np.nan
        if bh_slist is not None and len(bh_slist) == len(slist):
            bh_eqs = np.array([x["final_eq"] for x in bh_slist])
            beat_bh = float(np.mean(eqs > bh_eqs) * 100.0)
        return {
            "n": len(slist),
            "mean_eq": float(np.mean(eqs)),
            "med_eq": float(np.median(eqs)),
            "p10_eq": float(np.percentile(eqs, 10)),
            "p25_eq": float(np.percentile(eqs, 25)),
            "p75_eq": float(np.percentile(eqs, 75)),
            "p90_eq": float(np.percentile(eqs, 90)),
            "min_eq": float(np.min(eqs)),
            "max_eq": float(np.max(eqs)),
            "mean_ret": float(np.mean(rets)),
            "med_ret": float(np.median(rets)),
            "win_rate": float(np.mean(eqs > START_CAPITAL) * 100.0),
            "beat_bh": beat_bh,
            "mean_sharpe": float(np.mean(shs)),
            "med_sharpe": float(np.median(shs)),
            "avg_dd": float(np.mean(dds)),
            "max_dd": float(np.max(dds)),
            "avg_orders": float(np.mean(ords)),
            "avg_exp": float(np.mean(exps)),
        }

    bh_h2 = [x for x in bh_sessions if x["is_h2"]] if bh_sessions is not None else None
    bh_h1 = [x for x in bh_sessions if not x["is_h2"]] if bh_sessions is not None else None

    return {
        "name": name,
        "all": res_all,
        "h1": res_h1,
        "h2": res_h2,
        "qs": res_qs,
        "sessions": sess_list,
        "sum_all": summarize_sessions(sess_list, bh_sessions),
        "sum_h1": summarize_sessions([x for x in sess_list if not x["is_h2"]], bh_h1),
        "sum_h2": summarize_sessions([x for x in sess_list if x["is_h2"]], bh_h2),
        "roll_all": summarize_sessions(roll_list, None),
        "roll_h2": summarize_sessions([x for x in roll_list if x["is_h2"]], None),
    }


def format_eval(ev: dict) -> str:
    a, h1, h2 = ev["all"], ev["h1"], ev["h2"]
    s2 = ev["sum_h2"]
    sa = ev["sum_all"]
    r2 = ev["roll_h2"]
    q_sh = [round(q["sharpe"], 2) for q in ev["qs"]]
    lines = [
        f"[{ev['name']}]",
        f"  FULL: Ret={a['ret_pct']:+7.1f}% Ann={a['ann_ret_pct']:+5.2f}% Sh={a['sharpe']:+5.2f} DD={a['max_dd_pct']:5.1f}% Exp={a['exposure_pct']:4.1f}% Ord={a['n_orders']}",
        f"  H1  : Ret={h1['ret_pct']:+7.1f}% Ann={h1['ann_ret_pct']:+5.2f}% Sh={h1['sharpe']:+5.2f} DD={h1['max_dd_pct']:5.1f}% | "
        f"H2(OOS): Ret={h2['ret_pct']:+7.1f}% Ann={h2['ann_ret_pct']:+5.2f}% Sh={h2['sharpe']:+5.2f} DD={h2['max_dd_pct']:5.1f}% Q_Sh={q_sh}",
        f"  170d ALL (n={sa['n']:2d}): MeanEq=${sa['mean_eq']:,.0f} ({sa['mean_ret']:+5.2f}%) MedEq=${sa['med_eq']:,.0f} Win={sa['win_rate']:4.1f}% BeatBH={sa['beat_bh']:4.1f}% MeanSh={sa['mean_sharpe']:+.2f} AvgDD={sa['avg_dd']:4.1f}%",
        f"  170d H2  (n={s2['n']:2d}): MeanEq=${s2['mean_eq']:,.0f} ({s2['mean_ret']:+5.2f}%) MedEq=${s2['med_eq']:,.0f} p10=${s2['p10_eq']:,.0f} p90=${s2['p90_eq']:,.0f} Min=${s2['min_eq']:,.0f} Max=${s2['max_eq']:,.0f}",
        f"                   Win={s2['win_rate']:4.1f}% BeatBH={s2['beat_bh']:4.1f}% MeanSh={s2['mean_sharpe']:+.2f} MedSh={s2['med_sharpe']:+.2f} AvgDD={s2['avg_dd']:4.1f}% MaxDD={s2['max_dd']:4.1f}% AvgOrd={s2['avg_orders']:.0f} Exp={s2['avg_exp']:.1f}%",
        f"  170d ROLL H2(n={r2['n']:3d}): MeanEq=${r2['mean_eq']:,.0f} ({r2['mean_ret']:+5.2f}%) MedEq=${r2['med_eq']:,.0f} Win={r2['win_rate']:4.1f}% MeanSh={r2['mean_sharpe']:+.2f} AvgDD={r2['avg_dd']:4.1f}%",
    ]
    return "\n".join(lines)
