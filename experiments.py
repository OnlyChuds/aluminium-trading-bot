"""Strict walk-forward strategy ablation for MuniQuant Qualifier."""
from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from backtest import load_data, simulate_slice, evaluate_strategy, format_eval

warnings.filterwarnings("ignore")


def build_causal_features(h: pd.DataFrame, n: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Build strictly causal bar-t features using info known BEFORE bar t opens (<= bar t-1 close + news tradable at <= t)."""
    N = len(h)
    ret_s = pd.Series(h["ret"].values)
    close_s = pd.Series(h["close"].values)
    high_s = pd.Series(h["high"].values)
    vol_s = pd.Series(h["volume_lots"].values)
    spr_s = pd.Series(h["avg_spread_usd"].values)

    # Past returns known before bar t opens -> shift(1)
    past1 = ret_s.shift(1).fillna(0.0).values
    past3 = ret_s.shift(1).rolling(3, min_periods=1).sum().fillna(0.0).values
    past6 = ret_s.shift(1).rolling(6, min_periods=1).sum().fillna(0.0).values
    past8 = ret_s.shift(1).rolling(8, min_periods=1).sum().fillna(0.0).values
    past12 = ret_s.shift(1).rolling(12, min_periods=1).sum().fillna(0.0).values
    past24 = ret_s.shift(1).rolling(24, min_periods=1).sum().fillna(0.0).values
    past60 = ret_s.shift(1).rolling(60, min_periods=1).sum().fillna(0.0).values
    rv12 = ret_s.shift(1).rolling(12, min_periods=2).std().fillna(0.0025).values
    rv24 = ret_s.shift(1).rolling(24, min_periods=2).std().fillna(0.0025).values
    rv60 = ret_s.shift(1).rolling(60, min_periods=2).std().fillna(0.0025).values
    z_p6 = past6 / np.maximum(rv60 * np.sqrt(6.0), 1e-4)
    z_p12 = past12 / np.maximum(rv60 * np.sqrt(12.0), 1e-4)
    dd24 = (close_s.shift(1) / high_s.shift(1).rolling(24, min_periods=1).max() - 1.0).fillna(0.0).values
    vol12 = vol_s.shift(1).rolling(12, min_periods=1).mean().fillna(28.0).values
    vol60 = vol_s.shift(1).rolling(60, min_periods=1).mean().fillna(28.0).values
    vol_rel = vol12 / np.maximum(vol60, 1.0)
    spr12 = spr_s.shift(1).rolling(12, min_periods=1).mean().fillna(1.3).values
    spr24 = spr_s.shift(1).rolling(24, min_periods=1).mean().fillna(1.3).values

    # News features known at open of bar t (tradable_from_bar <= bar t)
    cats = sorted(n["category"].unique())
    cat_pos = {c: np.zeros(N) for c in cats}
    cat_neg = {c: np.zeros(N) for c in cats}
    cat_str_pos = {c: np.zeros(N) for c in cats}
    cat_str_neg = {c: np.zeros(N) for c in cats}
    for r in n.itertuples():
        if r.sentiment == "positive":
            cat_pos[r.category][r.bar_idx] += 1.0
            cat_str_pos[r.category][r.bar_idx] += r.strength
        else:
            cat_neg[r.category][r.bar_idx] += 1.0
            cat_str_neg[r.category][r.bar_idx] += r.strength

    # Friday aft_pos flag: PRODUCTION positive after_close on that trading date
    prod = n[n["category"] == "PRODUCTION"]
    aft_pos_dates = set(prod[(prod["window"] == "after_close") & (prod["sentiment"] == "positive")]["tb_date"])
    aft_neg_dates = set(prod[(prod["window"] == "after_close") & (prod["sentiment"] == "negative")]["tb_date"])
    is_fri = (h["weekday"].values == "Fri")
    is_mon = (h["weekday"].values == "Mon")
    is_thu = (h["weekday"].values == "Thu")
    fri_aft_pos = is_fri & h["date"].isin(aft_pos_dates).values
    fri_aft_neg = is_fri & h["date"].isin(aft_neg_dates).values

    # PRODUCTION neg Mon intraday (known from bar_idx onwards for 24 bars)
    prod_neg_mon_int = np.zeros(N)
    for r in prod[(prod["window"] == "intraday") & (prod["sentiment"] == "negative") & (prod["tb_wd"] == "Mon")].itertuples():
        prod_neg_mon_int[r.bar_idx] += 1.0
    geo_neg_pre = np.zeros(N)
    for r in n[(n["category"] == "GEOPOLITICS") & (n["sentiment"] == "negative") & (n["window"] == "pre_open")].itertuples():
        geo_neg_pre[r.bar_idx] += 1.0
    eng_neg_pre = np.zeros(N)
    for r in n[(n["category"] == "ENERGY_COSTS") & (n["sentiment"] == "negative") & (n["window"] == "pre_open")].itertuples():
        eng_neg_pre[r.bar_idx] += 1.0

    # Rolling news features
    macro_p72 = pd.Series(cat_pos["MACRO"]).rolling(72, min_periods=1).sum().values
    macro_p60 = pd.Series(cat_pos["MACRO"]).rolling(60, min_periods=1).sum().values
    macro_p84 = pd.Series(cat_pos["MACRO"]).rolling(84, min_periods=1).sum().values
    macro_n60 = pd.Series(cat_neg["MACRO"]).rolling(60, min_periods=1).sum().values
    phys_p48 = pd.Series(cat_pos["PHYSICAL_DEMAND"]).rolling(48, min_periods=1).sum().values
    phys_p60 = pd.Series(cat_pos["PHYSICAL_DEMAND"]).rolling(60, min_periods=1).sum().values
    ana_s120 = (pd.Series(cat_pos["ANALYST_RESEARCH"]) - pd.Series(cat_neg["ANALYST_RESEARCH"])).rolling(120, min_periods=1).sum().values
    ana_n240 = pd.Series(cat_neg["ANALYST_RESEARCH"]).rolling(240, min_periods=1).sum().values
    inv_p120 = pd.Series(cat_pos["INVENTORIES"]).rolling(120, min_periods=1).sum().values
    geo_s120 = (pd.Series(cat_pos["GEOPOLITICS"]) - pd.Series(cat_neg["GEOPOLITICS"])).rolling(120, min_periods=1).sum().values
    prod_neg_mon_24 = pd.Series(prod_neg_mon_int).rolling(24, min_periods=1).sum().values
    geo_neg_pre_12 = pd.Series(geo_neg_pre).rolling(12, min_periods=1).sum().values
    eng_neg_pre_6 = pd.Series(eng_neg_pre).rolling(6, min_periods=1).sum().values

    # Piecewise-linear tail features for Ridge crash detector
    tail_p6_15 = np.maximum(0.0, -past6 - 0.015)
    tail_p6_10 = np.maximum(0.0, -past6 - 0.010)
    tail_p12_20 = np.maximum(0.0, -past12 - 0.020)
    tail_zp6_25 = np.maximum(0.0, -z_p6 - 2.5)
    tail_up_p6_15 = np.maximum(0.0, past6 - 0.015)

    df = pd.DataFrame({
        "past1": past1, "past3": past3, "past6": past6, "past8": past8,
        "past12": past12, "past24": past24, "past60": past60,
        "rv12": rv12, "rv24": rv24, "rv60": rv60,
        "z_p6": z_p6, "z_p12": z_p12, "dd24": dd24,
        "vol12": vol12, "vol_rel": vol_rel,
        "spr12": spr12, "spr24": spr24,
        "tail_p6_10": tail_p6_10, "tail_p6_15": tail_p6_15,
        "tail_p12_20": tail_p12_20, "tail_zp6_25": tail_zp6_25, "tail_up_p6_15": tail_up_p6_15,
        "is_fri": is_fri.astype(float), "is_mon": is_mon.astype(float), "is_thu": is_thu.astype(float),
        "fri_aft_pos": fri_aft_pos.astype(float),
        "fri_no_aft_pos": (is_fri & (~fri_aft_pos)).astype(float),
        "macro_p60": macro_p60, "macro_p72": macro_p72, "macro_p84": macro_p84, "macro_n60": macro_n60,
        "phys_p48": phys_p48, "phys_p60": phys_p60,
        "ana_s120": ana_s120, "ana_n240": ana_n240,
        "inv_p120": inv_p120, "geo_s120": geo_s120,
        "prod_neg_mon_24": prod_neg_mon_24,
        "geo_neg_pre_12": geo_neg_pre_12,
        "eng_neg_pre_6": eng_neg_pre_6,
    })

    # Forward return targets for fitting models (strictly on train slices!)
    close_arr, open_arr = h["close"].values, h["open"].values
    targets = {}
    for k in [1, 6, 12, 24, 60]:
        arr = np.full(N, np.nan)
        arr[: N - k + 1] = close_arr[k - 1 :] / open_arr[: N - k + 1] - 1.0
        targets[f"fwd{k}"] = arr

    return df, targets


def crash_state_signal(feat: pd.Series, thr_in: float, thr_out: float, min_hold: int = 0) -> np.ndarray:
    arr = feat.values
    out = np.zeros(len(arr), dtype=float)
    active = False
    hold = 0
    for i in range(60, len(arr)):
        if arr[i] < thr_in:
            active = True
            hold = 0
        elif active:
            hold += 1
            if hold >= min_hold and arr[i] > thr_out:
                active = False
        if active:
            out[i] = -1.0
    return out


def hysteresis_exposure(score: np.ndarray, enter_long: float, exit_long: float, enter_short: float, exit_short: float,
                        size_long: float = 1.0, size_short: float = -1.0) -> np.ndarray:
    out = np.zeros(len(score), dtype=float)
    state = 0.0
    for i in range(len(score)):
        s = score[i]
        if state > 0:
            if s <= enter_short:
                state = size_short
            elif s < exit_long:
                state = 0.0
        elif state < 0:
            if s >= enter_long:
                state = size_long
            elif s > exit_short:
                state = 0.0
        else:
            if s >= enter_long:
                state = size_long
            elif s <= enter_short:
                state = size_short
        out[i] = state
    return out


def main() -> None:
    h, d, n = load_data()
    N = len(h)
    half_day = (N // 12) // 2
    half_bar = half_day * 12
    open_arr, close_arr, hour_arr = h["open"].values, h["close"].values, h["hour"].values

    feat, targets = build_causal_features(h, n)

    # -------------------------------------------------------------------------
    # 0. BASELINE: BUY & HOLD
    # -------------------------------------------------------------------------
    exp_bh = np.ones(N, dtype=float)
    ev_bh = evaluate_strategy("0_BuyAndHold", h, exp_bh)
    bh_sess = ev_bh["sessions"]

    results = [ev_bh]

    # -------------------------------------------------------------------------
    # 1. SLEEVE A: FRIDAY PRODUCTION after_close positive
    # -------------------------------------------------------------------------
    for short_sz in [-1.0, -0.7, -0.5, 0.0]:
        exp_a = np.zeros(N, dtype=float)
        exp_a[feat["fri_no_aft_pos"].values > 0.5] = 1.0
        exp_a[feat["fri_aft_pos"].values > 0.5] = short_sz
        results.append(evaluate_strategy(f"A_FriProd(short={short_sz:+.1f})", h, exp_a, bh_sess))

    # -------------------------------------------------------------------------
    # 2. SLEEVE B: CRASH / PERSISTENT DRIFT REGIME (FIT / TUNE STRICTLY ON H1)
    # -------------------------------------------------------------------------
    # B1: Parametric state machine tuned on H1 (pure mid price!)
    best_b1_sh, best_b1_cfg = -999.0, None
    for feat_col, grid_in, grid_out in [
        ("past6", [-0.0125, -0.015, -0.0175, -0.020], [-0.005, 0.0, 0.002]),
        ("z_p6", [-2.2, -2.5, -2.8, -3.0], [-1.0, -0.5, 0.0]),
        ("past8", [-0.015, -0.0175, -0.020, -0.0225], [-0.005, 0.0]),
    ]:
        for tin in grid_in:
            for tout in grid_out:
                sig = crash_state_signal(feat[feat_col], tin, tout)
                r_h1 = simulate_slice(open_arr, close_arr, hour_arr, sig, 0, half_bar)
                # Objective on H1: Sharpe (with min 15 trades so it's not 1 lucky trade)
                if r_h1["n_rebal"] >= 20 and r_h1["sharpe"] > best_b1_sh:
                    best_b1_sh = r_h1["sharpe"]
                    best_b1_cfg = (feat_col, tin, tout)

    b1_col, b1_in, b1_out = best_b1_cfg
    exp_b1 = crash_state_signal(feat[b1_col], b1_in, b1_out)
    results.append(evaluate_strategy(f"B1_ParamCrash({b1_col}<{b1_in},>{b1_out})", h, exp_b1, bh_sess))

    # B2: Walk-forward HGBR & Ridge on H1 -> H2 (pure mid+volume vs +spread)
    pure_cols = ["past1", "past3", "past6", "past8", "past12", "past24", "past60", "rv12", "rv24", "rv60", "z_p6", "z_p12", "dd24", "vol12", "vol_rel"]
    spr_cols = pure_cols + ["spr12", "spr24"]
    ridge_cols = ["past3", "past6", "past12", "past24", "z_p6", "tail_p6_10", "tail_p6_15", "tail_p12_20", "tail_zp6_25", "tail_up_p6_15"]

    tr_idx = np.arange(240, half_bar - 24)
    y_blend = 0.5 * targets["fwd12"] + 0.5 * targets["fwd6"] * 2.0  # scaled to ~12-bar bps

    # Fit HGBR pure
    hgbr_pure = HistGradientBoostingRegressor(max_depth=3, max_iter=60, learning_rate=0.05, min_samples_leaf=250, random_state=42)
    hgbr_pure.fit(feat[pure_cols].values[tr_idx], y_blend[tr_idx])
    pred_hgbr_pure = hgbr_pure.predict(feat[pure_cols].values)

    # Fit HGBR + spread
    hgbr_spr = HistGradientBoostingRegressor(max_depth=3, max_iter=60, learning_rate=0.05, min_samples_leaf=250, random_state=42)
    hgbr_spr.fit(feat[spr_cols].values[tr_idx], y_blend[tr_idx])
    pred_hgbr_spr = hgbr_spr.predict(feat[spr_cols].values)

    # Fit Ridge tail
    sc_r = StandardScaler()
    X_r_tr = sc_r.fit_transform(feat[ridge_cols].values[tr_idx])
    ridge_b = Ridge(alpha=500.0).fit(X_r_tr, y_blend[tr_idx])
    pred_ridge_b = ridge_b.predict(sc_r.transform(feat[ridge_cols].values))

    # Tune deadband on H1 for HGBR_pure (only short extreme negative predictions vs long+short)
    for label, p_arr in [("B2_HGBR_Pure", pred_hgbr_pure), ("B3_HGBR_Spread", pred_hgbr_spr), ("B4_Ridge_Tail", pred_ridge_b)]:
        best_sh, best_th = -999.0, None
        for es in [-0.0004, -0.0006, -0.0008, -0.0010, -0.0012]:
            for xs in [-0.0002, 0.0, 0.0001]:
                if xs < es: continue
                sig = hysteresis_exposure(p_arr, enter_long=999.0, exit_long=999.0, enter_short=es, exit_short=xs)
                r1 = simulate_slice(open_arr, close_arr, hour_arr, sig, 0, half_bar)
                if r1["n_rebal"] >= 20 and r1["sharpe"] > best_sh:
                    best_sh, best_th = r1["sharpe"], (es, xs)
        es, xs = best_th
        sig_short = hysteresis_exposure(p_arr, 999.0, 999.0, es, xs)
        results.append(evaluate_strategy(f"{label}_ShortOnly(es={es*1e4:.1f},xs={xs*1e4:.1f})", h, sig_short, bh_sess))

    # -------------------------------------------------------------------------
    # 3. SLEEVE C: MULTI-DAY NEWS DRIFT (FIT STRICTLY ON H1)
    # -------------------------------------------------------------------------
    # C1: Simple MACRO positive (window 72 bars)
    exp_c1 = (feat["macro_p72"].values > 0).astype(float)
    results.append(evaluate_strategy("C1_MacroPos72", h, exp_c1, bh_sess))

    # C2: Combined News Ridge fitted on H1 predicting fwd24
    news_cols = ["macro_p72", "macro_n60", "phys_p48", "ana_s120", "ana_n240", "inv_p120", "geo_s120", "prod_neg_mon_24", "geo_neg_pre_12", "eng_neg_pre_6"]
    sc_n = StandardScaler()
    X_n_tr = sc_n.fit_transform(feat[news_cols].values[tr_idx])
    ridge_c = Ridge(alpha=5000.0).fit(X_n_tr, targets["fwd24"][tr_idx])
    pred_news = ridge_c.predict(sc_n.transform(feat[news_cols].values))
    print("=== Ridge News (H1 fit) coefs (bps/sd on fwd24) ===")
    for nm, cf in zip(news_cols, ridge_c.coef_):
        print(f"  {nm:18s}: {cf*1e4:+.2f} bps")

    # Tune threshold on H1 for News Ridge
    best_c_sh, best_c_th = -999.0, None
    qs = np.quantile(pred_news[tr_idx], [0.2, 0.3, 0.5, 0.6, 0.7, 0.8])
    for el in qs[2:]:
        for es in [-999.0, qs[0], qs[1]]:
            sig = np.where(pred_news >= el, 1.0, np.where(pred_news <= es, -1.0, 0.0))
            r1 = simulate_slice(open_arr, close_arr, hour_arr, sig, 0, half_bar)
            if r1["sharpe"] > best_c_sh:
                best_c_sh, best_c_th = r1["sharpe"], (el, es)
    el, es = best_c_th
    exp_c2 = np.where(pred_news >= el, 1.0, np.where(pred_news <= es, -1.0, 0.0))
    results.append(evaluate_strategy(f"C2_NewsRidge(el={el*1e4:.1f},es={es*1e4:.1f})", h, exp_c2, bh_sess))

    # -------------------------------------------------------------------------
    # 4. COMBINED PORTFOLIOS (A + B + C)
    # -------------------------------------------------------------------------
    # P1: Priority overlay (Crash override -1.0 > Friday rule > News drift)
    exp_p1 = np.zeros(N, dtype=float)
    for i in range(N):
        if exp_b1[i] < 0:
            exp_p1[i] = -1.0
        elif feat["fri_aft_pos"].iloc[i] > 0.5:
            exp_p1[i] = -1.0
        elif feat["fri_no_aft_pos"].iloc[i] > 0.5:
            exp_p1[i] = 1.0
        elif feat["macro_p72"].iloc[i] > 0 or feat["phys_p48"].iloc[i] > 0 or feat["prod_neg_mon_24"].iloc[i] > 0:
            exp_p1[i] = 1.0

    results.append(evaluate_strategy("P1_Overlay(Crash+Fri+MacroPhysProdMon)", h, exp_p1, bh_sess))

    # P2: Priority overlay with gentler Friday short (-0.7) and Macro-only news (+1.0)
    exp_p2 = np.zeros(N, dtype=float)
    for i in range(N):
        if exp_b1[i] < 0:
            exp_p2[i] = -1.0
        elif feat["fri_aft_pos"].iloc[i] > 0.5:
            exp_p2[i] = -0.7
        elif feat["fri_no_aft_pos"].iloc[i] > 0.5:
            exp_p2[i] = 1.0
        elif feat["macro_p72"].iloc[i] > 0:
            exp_p2[i] = 1.0
    results.append(evaluate_strategy("P2_Overlay(Crash+Fri0.7+Macro72)", h, exp_p2, bh_sess))

    # P3: Priority overlay using HGBR_Pure crash + Friday + NewsRidge
    exp_b2_s = hysteresis_exposure(pred_hgbr_pure, 999.0, 999.0, -0.0008, 0.0)
    exp_p3 = np.zeros(N, dtype=float)
    for i in range(N):
        if exp_b2_s[i] < 0:
            exp_p3[i] = -1.0
        elif feat["fri_aft_pos"].iloc[i] > 0.5:
            exp_p3[i] = -1.0
        elif feat["fri_no_aft_pos"].iloc[i] > 0.5:
            exp_p3[i] = 1.0
        elif exp_c2[i] != 0:
            exp_p3[i] = exp_c2[i]
    results.append(evaluate_strategy("P3_Overlay(HGBRPure+Fri+NewsRidge)", h, exp_p3, bh_sess))

    # P4: Additive Expected-Return Combiner fitted strictly on H1 (Ridge over sleeve predictions)
    # Build orthogonal/clean 12-bar expected-return proxies per sleeve
    # Sleeve A signal: +22.2 bps on fri_no_aft_pos, -21.2 bps on fri_aft_pos (on 12-bar scale)
    sig_A = np.where(feat["fri_no_aft_pos"].values > 0.5, 1.0, np.where(feat["fri_aft_pos"].values > 0.5, -1.0, 0.0))
    # Sleeve B signal: pred_hgbr_pure centered at 0
    sig_B = pred_hgbr_pure - np.mean(pred_hgbr_pure[tr_idx])
    # Sleeve C signal: pred_news
    sig_C = pred_news - np.mean(pred_news[tr_idx])
    X_comb = np.column_stack([sig_A, sig_B * 1e4, sig_C * 1e4])
    ridge_comb = Ridge(alpha=100.0).fit(X_comb[tr_idx], targets["fwd12"][tr_idx])
    E_hat = ridge_comb.predict(X_comb)  # predicted 12-bar return
    print("\n=== Additive Combiner H1 weights ===")
    print(f"  intercept={ridge_comb.intercept_*1e4:+.2f}bps | w_A={ridge_comb.coef_[0]*1e4:+.2f}bps | w_B={ridge_comb.coef_[1]:+.2f} | w_C={ridge_comb.coef_[2]:+.2f}")

    # P4a: Aggressive +-1.0 with hysteresis deadband tuned on H1 (Sharpe & Equity)
    best_p4_sh, best_p4_th = -999.0, None
    best_p4_eq, best_p4_eq_th = -999.0, None
    for el in [0.0001, 0.0002, 0.0003, 0.0005]:
        for es in [-0.0001, -0.0002, -0.0004, -0.0006]:
            sig = hysteresis_exposure(E_hat, el, 0.0, es, 0.0)
            r1 = simulate_slice(open_arr, close_arr, hour_arr, sig, 0, half_bar)
            if r1["sharpe"] > best_p4_sh:
                best_p4_sh, best_p4_th = r1["sharpe"], (el, es)
            if r1["final_eq"] > best_p4_eq:
                best_p4_eq, best_p4_eq_th = r1["final_eq"], (el, es)

    exp_p4_sh = hysteresis_exposure(E_hat, best_p4_th[0], 0.0, best_p4_th[1], 0.0)
    results.append(evaluate_strategy(f"P4a_Comb_Sharpe(el={best_p4_th[0]*1e4:.1f},es={best_p4_th[1]*1e4:.1f})", h, exp_p4_sh, bh_sess))

    exp_p4_eq = hysteresis_exposure(E_hat, best_p4_eq_th[0], 0.0, best_p4_eq_th[1], 0.0)
    results.append(evaluate_strategy(f"P4b_Comb_Equity(el={best_p4_eq_th[0]*1e4:.1f},es={best_p4_eq_th[1]*1e4:.1f})", h, exp_p4_eq, bh_sess))

    # P5: Always-in-or-Crash+Friday + News (high exposure + drift capture: default +0.5 or +1.0 when macro/no-crash?)
    # Test default +0.5 long tilt when neutral (since market has +3.5%/yr drift), overridden by Crash(-1.0), Fri(-1.0/+1.0), Macro(+1.0)
    exp_p5 = np.full(N, 0.5, dtype=float)
    for i in range(N):
        if exp_b1[i] < 0:
            exp_p5[i] = -1.0
        elif feat["fri_aft_pos"].iloc[i] > 0.5:
            exp_p5[i] = -1.0
        elif feat["fri_no_aft_pos"].iloc[i] > 0.5:
            exp_p5[i] = 1.0
        elif feat["macro_p72"].iloc[i] > 0 or feat["phys_p48"].iloc[i] > 0:
            exp_p5[i] = 1.0
    results.append(evaluate_strategy("P5_Tilt0.5+Overlay(Crash+Fri+MacroPhys)", h, exp_p5, bh_sess))

    # P6: Pure Crash + Friday ONLY (zero weak-signal clutter, ultra-clean!)
    exp_p6 = np.zeros(N, dtype=float)
    for i in range(N):
        if exp_b1[i] < 0:
            exp_p6[i] = -1.0
        elif feat["fri_aft_pos"].iloc[i] > 0.5:
            exp_p6[i] = -1.0
        elif feat["fri_no_aft_pos"].iloc[i] > 0.5:
            exp_p6[i] = 1.0
    results.append(evaluate_strategy("P6_Clean(Crash+FriOnly)", h, exp_p6, bh_sess))

    # -------------------------------------------------------------------------
    # 5. EXPANDING WALK-FORWARD VERIFICATION FOR TOP CANDIDATE (Q2, Q3, Q4)
    # -------------------------------------------------------------------------
    # True expanding-window OOS for HGBR+NewsRidge+Combiner across Q2, Q3, Q4
    q_bars = [((N // 12) * k // 4) * 12 for k in range(5)]
    exp_wf_p3 = np.zeros(N, dtype=float)
    for q in [1, 2, 3]:
        s_tr, e_tr = 240, q_bars[q] - 24
        s_te, e_te = q_bars[q], q_bars[q + 1]
        m_b = HistGradientBoostingRegressor(max_depth=3, max_iter=60, learning_rate=0.05, min_samples_leaf=250, random_state=42)
        m_b.fit(feat[pure_cols].values[s_tr:e_tr], y_blend[s_tr:e_tr])
        pb = m_b.predict(feat[pure_cols].values[s_te:e_te])
        sig_b = hysteresis_exposure(pb, 999.0, 999.0, -0.0008, 0.0)

        sc = StandardScaler()
        Xn_tr = sc.fit_transform(feat[news_cols].values[s_tr:e_tr])
        mc = Ridge(alpha=5000.0).fit(Xn_tr, targets["fwd24"][s_tr:e_tr])
        pn = mc.predict(sc.transform(feat[news_cols].values[s_te:e_te]))
        el_q = np.quantile(mc.predict(Xn_tr), 0.7)
        for j, idx in enumerate(range(s_te, e_te)):
            if sig_b[j] < 0:
                exp_wf_p3[idx] = -1.0
            elif feat["fri_aft_pos"].iloc[idx] > 0.5:
                exp_wf_p3[idx] = -1.0
            elif feat["fri_no_aft_pos"].iloc[idx] > 0.5:
                exp_wf_p3[idx] = 1.0
            elif pn[j] >= el_q:
                exp_wf_p3[idx] = 1.0
    results.append(evaluate_strategy("WF_Expanding_HGBRPure+Fri+NewsTop30", h, exp_wf_p3, bh_sess))

    print("\n" + "=" * 90)
    print("WALK-FORWARD ABLATION RESULTS")
    print("=" * 90)
    for ev in results:
        print(format_eval(ev))
        print("-" * 90)

    # Also print session-by-session H2 OOS table comparing Buy&Hold vs top strategies
    print("\n=== H2 OOS 170-DAY SESSION-BY-SESSION COMPARISON (Sessions 17..33) ===")
    top_names = ["0_BuyAndHold", "A_FriProd(short=-1.0)", "P6_Clean(Crash+FriOnly)", "P1_Overlay(Crash+Fri+MacroPhysProdMon)", "P3_Overlay(HGBRPure+Fri+NewsRidge)", "P4a_Comb_Sharpe", "P5_Tilt0.5+Overlay"]
    sel = [ev for ev in results if any(ev["name"].startswith(tn) for tn in top_names)]
    header = f"{'Sess':>4s} {'StartDate':>10s} | " + " | ".join(f"{ev['name'][:16]:>16s}" for ev in sel)
    print(header)
    for s_idx in range(len(bh_sess)):
        if not bh_sess[s_idx]["is_h2"]:
            continue
        dt_str = str(h["date"].iloc[s_idx * 170 * 12])
        vals = " | ".join(f"${ev['sessions'][s_idx]['final_eq']:9,.0f}({ev['sessions'][s_idx]['sharpe']:+4.1f})" for ev in sel)
        print(f"{s_idx+1:4d} {dt_str:>10s} | {vals}")


if __name__ == "__main__":
    main()
