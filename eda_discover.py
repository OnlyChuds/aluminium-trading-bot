"""Exhaustive statistical discovery on MuniQuant Qualifier history data."""
from __future__ import annotations

import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def tstat(x: np.ndarray | pd.Series) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n < 5:
        return 0.0
    sd = arr.std(ddof=1)
    if sd <= 1e-12:
        return 0.0
    return float(arr.mean() / (sd / np.sqrt(n)))


def stats_row(arr: np.ndarray, q_idx: np.ndarray) -> dict:
    arr = np.asarray(arr, dtype=float)
    valid = ~np.isnan(arr)
    a = arr[valid]
    q = q_idx[valid]
    n = len(a)
    if n < 5:
        return {"n": n, "mean_bps": np.nan, "t": 0.0, "t_h1": 0.0, "t_h2": 0.0, "q_ts": [0, 0, 0, 0], "hit": np.nan}
    h1 = a[q < 2]
    h2 = a[q >= 2]
    q_ts = [round(tstat(a[q == k]), 2) for k in range(4)]
    return {
        "n": n,
        "mean_bps": float(a.mean() * 1e4),
        "t": tstat(a),
        "t_h1": tstat(h1),
        "t_h2": tstat(h2),
        "mean_h1": float(h1.mean() * 1e4) if len(h1) else np.nan,
        "mean_h2": float(h2.mean() * 1e4) if len(h2) else np.nan,
        "q_ts": q_ts,
        "hit": float((a > 0).mean()),
    }


def main() -> None:
    h = pd.read_csv(os.path.join(DATA_DIR, "prices_hourly.csv"), parse_dates=["timestamp", "bar_end"])
    d = pd.read_csv(os.path.join(DATA_DIR, "prices_daily.csv"), parse_dates=["date"])
    n = pd.read_csv(os.path.join(DATA_DIR, "news.csv"), parse_dates=["timestamp"])

    h = h.sort_values("timestamp").reset_index(drop=True)
    d = d.sort_values("date").reset_index(drop=True)
    n = n.sort_values("timestamp").reset_index(drop=True)

    N_bars = len(h)
    h["bar_idx"] = np.arange(N_bars)
    h["bar_str"] = h["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    h["date"] = h["timestamp"].dt.date
    h["hour"] = h["timestamp"].dt.hour
    h["month"] = h["timestamp"].dt.month
    h["dom"] = h["timestamp"].dt.day
    h["year"] = h["timestamp"].dt.year
    h["ret"] = h["close"] / h["open"] - 1.0
    h["log_ret"] = np.log(h["close"] / h["open"])
    h["range_pct"] = (h["high"] - h["low"]) / h["open"]
    rng = h["high"] - h["low"]
    h["cir"] = np.where(rng > 0, (h["close"] - h["low"]) / rng, 0.5)
    h["quarter_split"] = (np.arange(N_bars) * 4) // N_bars  # 0,1,2,3
    h["half"] = np.where(h["quarter_split"] < 2, 1, 2)

    bar_to_idx = dict(zip(h["bar_str"], h["bar_idx"]))
    n["bar_idx"] = n["tradable_from_bar"].map(bar_to_idx)
    unmapped = n["bar_idx"].isna().sum()
    print(f"Loaded: hourly={len(h)}, daily={len(d)}, news={len(n)}, unmapped_news={unmapped}")
    n = n.dropna(subset=["bar_idx"]).copy()
    n["bar_idx"] = n["bar_idx"].astype(int)
    n["tb_dt"] = pd.to_datetime(n["tradable_from_bar"])
    n["tb_hour"] = n["tb_dt"].dt.hour
    n["tb_wd"] = n["tb_dt"].dt.day_name().str[:3]
    n["tb_month"] = n["tb_dt"].dt.month
    n["pub_hour"] = n["timestamp"].dt.hour
    n["pub_minute"] = n["timestamp"].dt.minute
    n["pub_year"] = n["timestamp"].dt.year
    n["quarter_split"] = (n["bar_idx"].values * 4) // N_bars
    n["half"] = np.where(n["quarter_split"] < 2, 1, 2)

    close = h["close"].values
    open_ = h["open"].values
    ret_arr = h["ret"].values

    # Precompute cumulative forward returns from open[bar_idx]
    horizons = [1, 2, 3, 4, 6, 8, 12, 24, 36, 48, 60, 84, 120, 180, 240]
    for k in horizons:
        idx = n["bar_idx"].values
        end = idx + k - 1
        valid = end < N_bars
        out = np.full(len(n), np.nan)
        out[valid] = close[end[valid]] / open_[idx[valid]] - 1.0
        n[f"r{k}"] = out

    # Same-day close return
    day_last_idx = h.groupby("date")["bar_idx"].max().to_dict()
    n["day_end_idx"] = n["tb_dt"].dt.date.map(day_last_idx)
    n["r_eod"] = close[n["day_end_idx"].values] / open_[n["bar_idx"].values] - 1.0

    # Trailing returns before tradable_from_bar (ending at close[bar_idx - 1])
    for lb in [1, 2, 3, 6, 12, 24, 60]:
        idx = n["bar_idx"].values
        start = idx - lb
        valid = start >= 0
        out = np.full(len(n), np.nan)
        out[valid] = close[idx[valid] - 1] / open_[start[valid]] - 1.0
        n[f"pre_r{lb}"] = out

    # =========================================================================
    # 1. NEWS IMPULSE-RESPONSE CURVES (PRE & POST EVENT)
    # =========================================================================
    print("\n" + "=" * 90)
    print("SECTION 1: NEWS IMPULSE-RESPONSE CURVES (PRE-EVENT & POST-EVENT)")
    print("=" * 90)
    idx_all = n["bar_idx"].values
    q_all = n["quarter_split"].values

    # Bar-by-bar lag profile from -6 to +15 relative to bar_idx (0 = first tradable bar)
    print("\n--- 1A. Bar-by-bar lag returns (lag = bar - tradable_from_bar, in bps; t-stat in parens) ---")
    lags = [-6, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    for (cat, sent), g in n.groupby(["category", "sentiment"]):
        g_idx = g["bar_idx"].values
        parts = []
        for lag in lags:
            p = g_idx + lag
            v = (p >= 0) & (p < N_bars)
            r = ret_arr[p[v]]
            t = tstat(r)
            parts.append(f"L{lag:+d}:{r.mean()*1e4:+4.1f}({t:+4.1f})")
        print(f"{cat:18s} {sent:8s} | " + " ".join(parts))

    print("\n--- 1B. Cumulative forward returns up to 240 bars (20 days) with H1/H2 t-stats ---")
    cum_cols = ["r1", "r3", "r6", "r12", "r_eod", "r24", "r36", "r60", "r84", "r120", "r180", "r240"]
    for (cat, sent), g in n.groupby(["category", "sentiment"]):
        gq = g["quarter_split"].values
        best_col, best_abs_t = None, 0.0
        line_parts = []
        for col in cum_cols:
            sr = stats_row(g[col].values, gq)
            if abs(sr["t"]) > best_abs_t:
                best_abs_t = abs(sr["t"])
                best_col = (col, sr)
            if col in ["r1", "r6", "r12", "r24", "r60", "r120", "r240"]:
                line_parts.append(f"{col}:{sr['mean_bps']:+5.1f}({sr['t']:+5.1f}|H1:{sr['t_h1']:+4.1f},H2:{sr['t_h2']:+4.1f})")
        print(f"{cat:18s} {sent:8s} n={len(g):5d} | " + " ".join(line_parts))
        if best_abs_t >= 2.8:
            bc, bs = best_col
            print(f"   -> PEAK {bc}: mean={bs['mean_bps']:+.2f}bps t={bs['t']:+.2f} H1={bs['t_h1']:+.2f} H2={bs['t_h2']:+.2f} Q={bs['q_ts']} hit={bs['hit']:.3f}")

    # =========================================================================
    # 2. DISSECT THE PRODUCTION ANOMALY
    # =========================================================================
    print("\n" + "=" * 90)
    print("SECTION 2: DISSECT THE PRODUCTION ANOMALY")
    print("=" * 90)
    prod = n[n["category"] == "PRODUCTION"].copy()
    print(f"PRODUCTION total={len(prod)} | pos={(prod['sentiment']=='positive').sum()} ({(prod['sentiment']=='positive').mean():.3f}) | neg={(prod['sentiment']=='negative').sum()}")

    for col in ["window", "tb_wd", "tb_hour"]:
        ct = pd.crosstab(prod[col], prod["sentiment"], normalize="index")
        counts = prod.groupby(col).size()
        print(f"\nPRODUCTION by {col}:")
        for k in ct.index:
            print(f"  {str(k):12s}: total={counts[k]:5d} pos_share={ct.loc[k, 'positive']:.4f}")

    print("\nPRODUCTION by pre_r12 / pre_r60 decile (does trailing return drive PRODUCTION sentiment/frequency?):")
    prod["pre_r12_q"] = pd.qcut(prod["pre_r12"].dropna(), 5, labels=False)
    for qv, g in prod.groupby("pre_r12_q"):
        print(f"  pre_r12 quintile {int(qv)}: n={len(g):4d}, mean_pre_r12={g['pre_r12'].mean()*1e4:+6.1f}bps, pos_share={(g['sentiment']=='positive').mean():.4f}, mean_strength={g['strength'].mean():.4f}")

    print("\nPRODUCTION pos_share by year:")
    yr_stats = prod.groupby("pub_year").agg(
        total=("sentiment", "size"),
        pos_share=("sentiment", lambda s: (s == "positive").mean()),
        mean_str=("strength", "mean"),
    )
    print(yr_stats.to_string())

    # Bar-level PRODUCTION counts/imbalance
    prod_pos = np.zeros(N_bars)
    prod_neg = np.zeros(N_bars)
    prod_pos_str = np.zeros(N_bars)
    prod_neg_str = np.zeros(N_bars)
    for row in prod.itertuples():
        if row.sentiment == "positive":
            prod_pos[row.bar_idx] += 1
            prod_pos_str[row.bar_idx] += row.strength
        else:
            prod_neg[row.bar_idx] += 1
            prod_neg_str[row.bar_idx] += row.strength
    h["prod_pos"] = prod_pos
    h["prod_neg"] = prod_neg
    h["prod_net"] = prod_pos - prod_neg
    h["prod_tot"] = prod_pos + prod_neg
    print("\nBar-level PRODUCTION distribution:")
    print(pd.Series(h["prod_tot"]).value_counts().sort_index().to_string())

    # Check PRODUCTION by weekday & hour
    print("\nPRODUCTION x sentiment x tb_wd (all cells with |t|>=2.5 across r1..r120):")
    for (sent, wd), g in prod.groupby(["sentiment", "tb_wd"]):
        gq = g["quarter_split"].values
        for col in ["r1", "r6", "r12", "r_eod", "r24", "r60", "r120"]:
            sr = stats_row(g[col].values, gq)
            if abs(sr["t"]) >= 2.5:
                print(f"  PROD {sent:8s} {wd:4s} {col:5s} n={sr['n']:4d} mean={sr['mean_bps']:+6.2f}bps t={sr['t']:+5.2f} H1={sr['t_h1']:+4.2f} H2={sr['t_h2']:+4.2f} Q={sr['q_ts']}")

    print("\nPRODUCTION x sentiment x tb_hour (all cells with |t|>=2.8 across r1, r3, r6, r12, r24):")
    for (sent, hr), g in prod.groupby(["sentiment", "tb_hour"]):
        gq = g["quarter_split"].values
        for col in ["r1", "r3", "r6", "r12", "r24"]:
            sr = stats_row(g[col].values, gq)
            if abs(sr["t"]) >= 2.8:
                print(f"  PROD {sent:8s} h={hr:02d} {col:5s} n={sr['n']:4d} mean={sr['mean_bps']:+6.2f}bps t={sr['t']:+5.2f} H1={sr['t_h1']:+4.2f} H2={sr['t_h2']:+4.2f} Q={sr['q_ts']}")

    # =========================================================================
    # 3. NEWS DISTRIBUTIONS, STRENGTH, AND EXHAUSTIVE INTERACTION SCAN
    # =========================================================================
    print("\n" + "=" * 90)
    print("SECTION 3: NEWS DISTRIBUTIONS, STRENGTH & EXHAUSTIVE INTERACTION SCAN")
    print("=" * 90)

    print("\n--- 3A. Strength, window, weekday distributions by (category, sentiment) ---")
    for (cat, sent), g in n.groupby(["category", "sentiment"]):
        wc = g["window"].value_counts(normalize=True).to_dict()
        print(f"  {cat:18s} {sent:8s} n={len(g):5d} str_mean={g['strength'].mean():.3f} str_std={g['strength'].std():.3f} "
              f"min={g['strength'].min():.3f} max={g['strength'].max():.3f} "
              f"win={{pre:{wc.get('pre_open',0):.2f}, intr:{wc.get('intraday',0):.2f}, aft:{wc.get('after_close',0):.2f}}}")

    print("\n--- 3B. Strength correlation and high-vs-low strength split ---")
    for (cat, sent), g in n.groupby(["category", "sentiment"]):
        gq = g["quarter_split"].values
        hi = g[g["strength"] >= 0.7]
        lo = g[g["strength"] < 0.3]
        for col in ["r1", "r6", "r12", "r24", "r60"]:
            sub = g[["strength", col]].dropna()
            corr = sub["strength"].corr(sub[col])
            t_corr = corr * np.sqrt(len(sub) - 2) / np.sqrt(max(1e-12, 1 - corr**2))
            sr_hi = stats_row(hi[col].values, hi["quarter_split"].values)
            if abs(t_corr) >= 2.5 or (abs(sr_hi["t"]) >= 3.0 and sr_hi["t_h1"] * sr_hi["t_h2"] > 0):
                print(f"  {cat:18s} {sent:8s} {col:4s}: corr(str,ret)={corr:+.4f} (t={t_corr:+.2f}) | str>=0.7: n={sr_hi['n']:4d} mean={sr_hi['mean_bps']:+6.1f}bps t={sr_hi['t']:+5.2f} (H1={sr_hi['t_h1']:+4.2f},H2={sr_hi['t_h2']:+4.2f})")

    def run_scan(label: str, group_cols: list[str], ret_cols: list[str], min_t: float = 3.3, min_half_t: float = 1.4):
        print(f"\n--- Scan: {label} (|t|>={min_t}, same sign H1/H2, min(|tH1|,|tH2|)>={min_half_t}) ---")
        hits = []
        for keys, g in n.groupby(group_cols):
            if len(g) < 30:
                continue
            gq = g["quarter_split"].values
            for col in ret_cols:
                sr = stats_row(g[col].values, gq)
                if abs(sr["t"]) >= min_t and sr["t_h1"] * sr["t_h2"] > 0 and min(abs(sr["t_h1"]), abs(sr["t_h2"])) >= min_half_t:
                    hits.append((abs(sr["t"]), keys, col, sr))
        hits.sort(reverse=True, key=lambda x: x[0])
        for _, keys, col, sr in hits[:40]:
            print(f"  {str(keys):45s} {col:5s} n={sr['n']:4d} mean={sr['mean_bps']:+6.2f}bps t={sr['t']:+6.2f} | H1={sr['t_h1']:+5.2f} H2={sr['t_h2']:+5.2f} Q={sr['q_ts']} hit={sr['hit']:.3f}")

    run_scan("category x sentiment x window", ["category", "sentiment", "window"], ["r1", "r3", "r6", "r12", "r_eod", "r24", "r60"], min_t=3.0, min_half_t=1.2)
    run_scan("category x sentiment x tb_wd", ["category", "sentiment", "tb_wd"], ["r1", "r6", "r12", "r_eod", "r24", "r60"], min_t=3.2, min_half_t=1.3)
    run_scan("category x sentiment x tb_hour", ["category", "sentiment", "tb_hour"], ["r1", "r3", "r6", "r_eod", "r12"], min_t=3.2, min_half_t=1.3)
    run_scan("category x sentiment x tb_month", ["category", "sentiment", "tb_month"], ["r12", "r24", "r60"], min_t=3.4, min_half_t=1.3)
    n["str_hi"] = n["strength"] >= 0.65
    run_scan("category x sentiment x str>=0.65 x window", ["category", "sentiment", "str_hi", "window"], ["r1", "r6", "r12", "r_eod", "r24", "r60"], min_t=3.3, min_half_t=1.3)
    run_scan("category x sentiment x str>=0.65 x tb_wd", ["category", "sentiment", "str_hi", "tb_wd"], ["r1", "r6", "r12", "r24", "r60"], min_t=3.5, min_half_t=1.4)

    # =========================================================================
    # 4. SIMULTANEOUS HEADLINES & ROLLING NEWS FACTORS
    # =========================================================================
    print("\n" + "=" * 90)
    print("SECTION 4: SIMULTANEOUS HEADLINES & ROLLING NEWS FACTORS")
    print("=" * 90)
    bar_news_cnt = n.groupby("bar_idx").size().reindex(range(N_bars), fill_value=0).values
    h["news_cnt"] = bar_news_cnt
    print("Headlines per tradable_from_bar distribution:")
    print(pd.Series(bar_news_cnt).value_counts().sort_index().head(12).to_string())

    # Build bar-level signed & count series per category
    cats = sorted(n["category"].unique())
    cat_signed = {c: np.zeros(N_bars) for c in cats}
    cat_pos = {c: np.zeros(N_bars) for c in cats}
    cat_neg = {c: np.zeros(N_bars) for c in cats}
    cat_str_signed = {c: np.zeros(N_bars) for c in cats}
    for row in n.itertuples():
        sgn = 1.0 if row.sentiment == "positive" else -1.0
        cat_signed[row.category][row.bar_idx] += sgn
        cat_str_signed[row.category][row.bar_idx] += sgn * row.strength
        if sgn > 0:
            cat_pos[row.category][row.bar_idx] += 1.0
        else:
            cat_neg[row.category][row.bar_idx] += 1.0

    # Forward bar-level returns from open[t] to close[t+k-1]
    fwd = {}
    for k in [1, 6, 12, 24, 60]:
        arr = np.full(N_bars, np.nan)
        arr[: N_bars - k + 1] = close[k - 1 :] / open_[: N_bars - k + 1] - 1.0
        fwd[k] = arr

    print("\n--- Rolling news factor correlations with forward returns (|t_all|>=4.0 & same sign H1/H2) ---")
    half_mask1 = np.arange(N_bars) < (N_bars // 2)
    half_mask2 = ~half_mask1
    rolling_hits = []
    for c in cats:
        for kind_name, base_arr in [("signed_cnt", cat_signed[c]), ("pos_cnt", cat_pos[c]), ("neg_cnt", cat_neg[c]), ("str_signed", cat_str_signed[c])]:
            s = pd.Series(base_arr)
            for w in [1, 3, 6, 12, 24, 60, 120, 240]:
                roll = s.rolling(w, min_periods=1).sum().values
                for k in [1, 6, 12, 24, 60]:
                    y = fwd[k]
                    v = ~np.isnan(y)
                    r_all = np.corrcoef(roll[v], y[v])[0, 1]
                    t_all = r_all * np.sqrt(v.sum() - 2) / np.sqrt(max(1e-12, 1 - r_all**2))
                    # Note: overlapping forward returns inflate naive t; check H1/H2 correlation & non-overlapping if k>1
                    v1 = v & half_mask1
                    v2 = v & half_mask2
                    r1 = np.corrcoef(roll[v1], y[v1])[0, 1]
                    r2 = np.corrcoef(roll[v2], y[v2])[0, 1]
                    if r1 * r2 > 0 and min(abs(r1), abs(r2)) >= 0.015:
                        rolling_hits.append((abs(r_all), c, kind_name, w, k, r_all, r1, r2, t_all))
    rolling_hits.sort(reverse=True)
    for _, c, kn, w, k, r_all, r1, r2, t_all in rolling_hits[:35]:
        print(f"  {c:18s} {kn:10s} roll={w:3d} -> fwd={k:2d}: corr={r_all:+.4f} (H1={r1:+.4f}, H2={r2:+.4f}) naive_t={t_all:+.1f}")

    # =========================================================================
    # 5. PRICE, OHLC, VOLUME, SPREAD, AUTOCORR & CALENDAR DYNAMICS
    # =========================================================================
    print("\n" + "=" * 90)
    print("SECTION 5: PRICE, OHLC, VOLUME, SPREAD, AUTOCORR & CALENDAR DYNAMICS")
    print("=" * 90)

    # 5A: Lag correlation by hour-of-day (especially why lag 6 had t=+3.62!)
    print("\n--- 5A. Hourly return autocorrelation lag k=1..14 by target hour (08..19) ---")
    for hr in range(8, 20):
        mask = (h["hour"].values == hr)
        sigs = []
        for lag in range(1, 15):
            r_cur = h["ret"].values[mask]
            idx_cur = np.where(mask)[0]
            valid = idx_cur >= lag
            x = h["ret"].values[idx_cur[valid] - lag]
            y = r_cur[valid]
            c_all = np.corrcoef(x, y)[0, 1]
            t_all = c_all * np.sqrt(len(x) - 2)
            # H1 / H2
            mid = len(x) // 2
            c1 = np.corrcoef(x[:mid], y[:mid])[0, 1]
            c2 = np.corrcoef(x[mid:], y[mid:])[0, 1]
            if abs(t_all) >= 2.5:
                sigs.append(f"L{lag}({c_all:+.3f},t={t_all:+.1f},H1={c1:+.3f},H2={c2:+.3f})")
        if sigs:
            print(f"  Hour {hr:02d}: " + " | ".join(sigs))

    # 5B: Multi-day momentum / mean reversion on daily bars
    print("\n--- 5B. Daily momentum / mean-reversion (lookback L days -> forward F days) ---")
    d["ret"] = d["close"] / d["open"] - 1.0
    d_close = d["close"].values
    d_mid = len(d) // 2
    for L in [1, 2, 3, 5, 10, 20, 40, 60, 120, 250]:
        past = np.full(len(d), np.nan)
        past[L:] = d_close[L:] / d_close[:-L] - 1.0
        # Shift past by 1 so it is known before day t open (= close[t-1] / close[t-1-L] - 1)
        sig = np.roll(past, 1)
        sig[: L + 1] = np.nan
        for F in [1, 2, 5, 10, 20]:
            fut = np.full(len(d), np.nan)
            fut[: len(d) - F] = d_close[F:] / d_close[: len(d) - F] - 1.0
            v = (~np.isnan(sig)) & (~np.isnan(fut))
            # Use non-overlapping step F for honest t-stat
            idx_no = np.where(v)[0][::F]
            c_all = np.corrcoef(sig[idx_no], fut[idx_no])[0, 1]
            t_no = c_all * np.sqrt(len(idx_no) - 2)
            m1 = idx_no < d_mid
            m2 = idx_no >= d_mid
            c1 = np.corrcoef(sig[idx_no[m1]], fut[idx_no[m1]])[0, 1]
            c2 = np.corrcoef(sig[idx_no[m2]], fut[idx_no[m2]])[0, 1]
            if abs(t_no) >= 2.2:
                print(f"  Daily L={L:3d} -> F={F:2d} (non-ovl n={len(idx_no):4d}): corr={c_all:+.4f} t={t_no:+.2f} (H1={c1:+.4f}, H2={c2:+.4f})")

    # 5C: Volume, spread, range, CIR, realized vol
    print("\n--- 5C. Volume, spread, range, CIR, realized vol predictors ---")
    h["rv12"] = h["ret"].rolling(12).std()
    h["rv60"] = h["ret"].rolling(60).std()
    h["vol_ratio24"] = h["volume_lots"] / h["volume_lots"].rolling(24).mean()
    h["signed_vol"] = h["ret"] * h["vol_ratio24"]
    for feat in ["volume_lots", "avg_spread_usd", "range_pct", "cir", "rv12", "rv60", "vol_ratio24", "signed_vol", "ret"]:
        x = h[feat].values
        for k in [1, 6, 12, 24]:
            # predict return starting NEXT bar: open[t+1]..close[t+k]
            y = np.roll(fwd[k], -1)
            y[-1] = np.nan
            v = (~np.isnan(x)) & (~np.isnan(y))
            idx_v = np.where(v)[0][::k]
            c_all = np.corrcoef(x[idx_v], y[idx_v])[0, 1]
            t_all = c_all * np.sqrt(len(idx_v) - 2)
            m1 = idx_v < (N_bars // 2)
            m2 = ~m1
            c1 = np.corrcoef(x[idx_v[m1]], y[idx_v[m1]])[0, 1]
            c2 = np.corrcoef(x[idx_v[m2]], y[idx_v[m2]])[0, 1]
            if abs(t_all) >= 2.5:
                print(f"  Feat {feat:15s} -> next {k:2d} bars (non-ovl n={len(idx_v):5d}): corr={c_all:+.4f} t={t_all:+.2f} (H1={c1:+.4f}, H2={c2:+.4f})")

    # 5D: Yearly summary & calendar sweeps
    print("\n--- 5D. Yearly price & return summary ---")
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    d["dom"] = d["date"].dt.day
    d["td_m"] = d.groupby(d["date"].dt.to_period("M")).cumcount() + 1
    d["td_m_end"] = d.groupby(d["date"].dt.to_period("M")).cumcount(ascending=False)
    d["quarter_split"] = (np.arange(len(d)) * 4) // len(d)
    yr_d = d.groupby("year").agg(days=("ret", "size"), start=("open", "first"), end=("close", "last"), vol_ann=("ret", lambda s: s.std() * np.sqrt(252)))
    yr_d["ret_pct"] = (yr_d["end"] / yr_d["start"] - 1) * 100
    print(yr_d.to_string())

    print("\n--- 5E. Weekday x Hour (all 60 cells with |t|>=2.0) ---")
    hq = h["quarter_split"].values
    wh_hits = []
    for (wd, hr), g in h.groupby(["weekday", "hour"]):
        sr = stats_row(g["ret"].values, g["quarter_split"].values)
        if abs(sr["t"]) >= 2.0:
            wh_hits.append((abs(sr["t"]), wd, hr, sr))
    wh_hits.sort(reverse=True)
    for _, wd, hr, sr in wh_hits:
        print(f"  {wd} {hr:02d}:00 n={sr['n']:4d} mean={sr['mean_bps']:+5.2f}bps t={sr['t']:+5.2f} (H1={sr['t_h1']:+4.2f}, H2={sr['t_h2']:+4.2f}) Q={sr['q_ts']}")

    print("\n--- 5F. Month x Weekday & Turn of Month (|t|>=2.5) ---")
    for (mo, wd), g in d.groupby(["month", "weekday"]):
        sr = stats_row(g["ret"].values, g["quarter_split"].values)
        if abs(sr["t"]) >= 2.5:
            print(f"  Month {mo:02d} {wd}: n={sr['n']:3d} mean={sr['mean_bps']:+6.2f}bps t={sr['t']:+5.2f} (H1={sr['t_h1']:+4.2f}, H2={sr['t_h2']:+4.2f})")

    for label, col in [("td_from_start", "td_m"), ("td_from_end", "td_m_end")]:
        for k, g in d.groupby(col):
            sr = stats_row(g["ret"].values, g["quarter_split"].values)
            if abs(sr["t"]) >= 2.2:
                print(f"  {label}={k:2d}: n={sr['n']:3d} mean={sr['mean_bps']:+6.2f}bps t={sr['t']:+5.2f} (H1={sr['t_h1']:+4.2f}, H2={sr['t_h2']:+4.2f})")

    # =========================================================================
    # 6. NEWS x PRICE INTERACTIONS & WALK-FORWARD ML BENCHMARK (H1 -> H2)
    # =========================================================================
    print("\n" + "=" * 90)
    print("SECTION 6: NEWS x PRICE INTERACTIONS & H1 -> H2 ML CHECK")
    print("=" * 90)

    print("\n--- 6A. News x trailing return sign (pre_r12 > 0 vs < 0) ---")
    for (cat, sent), g in n.groupby(["category", "sentiment"]):
        for regime, mask in [("after_up12", g["pre_r12"] > 0), ("after_dn12", g["pre_r12"] <= 0)]:
            sub = g[mask]
            for col in ["r1", "r6", "r12", "r24", "r60"]:
                sr = stats_row(sub[col].values, sub["quarter_split"].values)
                if abs(sr["t"]) >= 3.5 and sr["t_h1"] * sr["t_h2"] > 0 and min(abs(sr["t_h1"]), abs(sr["t_h2"])) >= 1.5:
                    print(f"  {cat:18s} {sent:8s} {regime:10s} {col:4s} n={sr['n']:4d} mean={sr['mean_bps']:+6.2f}bps t={sr['t']:+5.2f} (H1={sr['t_h1']:+4.2f}, H2={sr['t_h2']:+4.2f})")

    # 6B: Build bar-level feature matrix and fit Ridge & HGBR on H1, evaluate on H2
    print("\n--- 6B. Bar-level Multivariate Ridge & HGBR (fit on H1, OOS eval on H2) ---")
    feat_dict = {}
    # Calendar dummies
    for hr in range(8, 20):
        feat_dict[f"hr_{hr}"] = (h["hour"].values == hr).astype(float)
    for wd in ["Mon", "Tue", "Wed", "Thu", "Fri"]:
        feat_dict[f"wd_{wd}"] = (h["weekday"].values == wd).astype(float)
    # Past returns & micro features (known BEFORE bar t opens -> shift by 1!)
    ret_s = pd.Series(h["ret"].values)
    for lag in [1, 2, 3, 6, 12, 24, 60]:
        feat_dict[f"past_ret_sum_{lag}"] = ret_s.shift(1).rolling(lag).sum().fillna(0.0).values
    feat_dict["lag1_ret"] = ret_s.shift(1).fillna(0.0).values
    feat_dict["lag6_ret"] = ret_s.shift(6).fillna(0.0).values
    feat_dict["prev_vol_ratio"] = pd.Series(h["vol_ratio24"].values).shift(1).fillna(1.0).values
    feat_dict["prev_spread"] = pd.Series(h["avg_spread_usd"].values).shift(1).fillna(1.0).values
    feat_dict["prev_rv12"] = pd.Series(h["rv12"].values).shift(1).fillna(0.0).values
    feat_dict["prev_cir"] = pd.Series(h["cir"].values).shift(1).fillna(0.5).values

    # News known at open of bar t (arrived on tick t-1, i.e. tradable_from_bar == bar t)
    for c in cats:
        cs = pd.Series(cat_signed[c])
        css = pd.Series(cat_str_signed[c])
        cp = pd.Series(cat_pos[c])
        cn = pd.Series(cat_neg[c])
        feat_dict[f"news_{c}_now"] = cs.values
        feat_dict[f"news_{c}_str_now"] = css.values
        feat_dict[f"news_{c}_pos_now"] = cp.values
        feat_dict[f"news_{c}_neg_now"] = cn.values
        for w in [6, 12, 24, 60, 120]:
            feat_dict[f"news_{c}_s{w}"] = cs.rolling(w, min_periods=1).sum().values
            feat_dict[f"news_{c}_p{w}"] = cp.rolling(w, min_periods=1).sum().values
            feat_dict[f"news_{c}_n{w}"] = cn.rolling(w, min_periods=1).sum().values

    X_df = pd.DataFrame(feat_dict)
    X_mat = X_df.values
    feat_names = list(X_df.columns)
    split = N_bars // 2

    for k in [1, 6, 12, 24, 60]:
        y = fwd[k]
        tr = np.arange(240, split)
        te = np.arange(split, N_bars - k)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_mat[tr])
        X_te = scaler.transform(X_mat[te])
        y_tr = y[tr]
        y_te = y[te]

        ridge = Ridge(alpha=1000.0).fit(X_tr, y_tr)
        p_ridge = ridge.predict(X_te)
        ic_r = np.corrcoef(p_ridge, y_te)[0, 1]
        # Non-overlapping t-stat for p_ridge
        te_no = np.arange(0, len(y_te), k)
        ic_r_no = np.corrcoef(p_ridge[te_no], y_te[te_no])[0, 1]
        t_r_no = ic_r_no * np.sqrt(len(te_no) - 2)

        hgbr = HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=200, random_state=42)
        hgbr.fit(X_mat[tr], y_tr)
        p_hgbr = hgbr.predict(X_mat[te])
        ic_h = np.corrcoef(p_hgbr, y_te)[0, 1]
        ic_h_no = np.corrcoef(p_hgbr[te_no], y_te[te_no])[0, 1]
        t_h_no = ic_h_no * np.sqrt(len(te_no) - 2)

        print(f"  Fwd {k:2d} bars | Ridge OOS IC={ic_r:+.4f} (non-ovl IC={ic_r_no:+.4f}, t={t_r_no:+.2f}) | HGBR OOS IC={ic_h:+.4f} (non-ovl IC={ic_h_no:+.4f}, t={t_h_no:+.2f})")
        top_idx = np.argsort(-np.abs(ridge.coef_))[:10]
        top_str = ", ".join(f"{feat_names[i]}:{ridge.coef_[i]*1e4:+.2f}" for i in top_idx)
        print(f"     Top Ridge coefs (bps/sd): {top_str}")


if __name__ == "__main__":
    main()
