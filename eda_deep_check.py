"""Targeted forensic completion check for MuniQuant Qualifier history."""
from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def tstat(x) -> float:
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) < 5:
        return 0.0
    sd = a.std(ddof=1)
    return 0.0 if sd <= 1e-12 else float(a.mean() / (sd / np.sqrt(len(a))))


def main() -> None:
    h = pd.read_csv(os.path.join(DATA_DIR, "prices_hourly.csv"), parse_dates=["timestamp", "bar_end"]).sort_values("timestamp").reset_index(drop=True)
    d = pd.read_csv(os.path.join(DATA_DIR, "prices_daily.csv"), parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    n = pd.read_csv(os.path.join(DATA_DIR, "news.csv"), parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    N = len(h)
    h["bar_idx"] = np.arange(N)
    h["bar_str"] = h["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    h["date"] = h["timestamp"].dt.date
    h["hour"] = h["timestamp"].dt.hour
    h["ret"] = h["close"] / h["open"] - 1.0
    h["q4"] = (np.arange(N) * 4) // N
    h["half"] = np.where(h["q4"] < 2, 1, 2)

    d["date_d"] = d["date"].dt.date
    d["ret"] = d["close"] / d["open"] - 1.0
    d["ret_2d"] = d["close"].shift(-1) / d["open"] - 1.0
    d["ret_5d"] = d["close"].shift(-4) / d["open"] - 1.0
    d["month"] = d["date"].dt.month
    d["dom"] = d["date"].dt.day
    d["wom"] = (d["dom"] - 1) // 7 + 1
    d["td_m"] = d.groupby(d["date"].dt.to_period("M")).cumcount() + 1
    d["td_m_end"] = d.groupby(d["date"].dt.to_period("M")).cumcount(ascending=False)
    d["td_q"] = d.groupby(d["date"].dt.to_period("Q")).cumcount() + 1
    d["td_q_end"] = d.groupby(d["date"].dt.to_period("Q")).cumcount(ascending=False)
    d["q4"] = (np.arange(len(d)) * 4) // len(d)
    d["half"] = np.where(d["q4"] < 2, 1, 2)

    # Half-day returns
    h_am = h[h["hour"] <= 13].groupby("date")["ret"].sum()
    h_pm = h[h["hour"] >= 14].groupby("date")["ret"].sum()
    h_8_10 = h[h["hour"] <= 10].groupby("date")["ret"].sum()
    h_11_19 = h[h["hour"] >= 11].groupby("date")["ret"].sum()
    d["am_ret"] = d["date_d"].map(h_am)
    d["pm_ret"] = d["date_d"].map(h_pm)
    d["h8_10"] = d["date_d"].map(h_8_10)
    d["h11_19"] = d["date_d"].map(h_11_19)

    bar_to_idx = dict(zip(h["bar_str"], h["bar_idx"]))
    n["bar_idx"] = n["tradable_from_bar"].map(bar_to_idx)
    n = n.dropna(subset=["bar_idx"]).copy()
    n["bar_idx"] = n["bar_idx"].astype(int)
    n["tb_dt"] = pd.to_datetime(n["tradable_from_bar"])
    n["tb_date"] = n["tb_dt"].dt.date
    n["tb_wd"] = n["tb_dt"].dt.day_name().str[:3]
    n["q4"] = (n["bar_idx"].values * 4) // N
    n["half"] = np.where(n["q4"] < 2, 1, 2)

    prod = n[n["category"] == "PRODUCTION"]
    for w, s, nm in [
        ("after_close", "positive", "aft_pos"),
        ("after_close", "negative", "aft_neg"),
        ("pre_open", "positive", "pre_pos"),
        ("intraday", "positive", "int_pos"),
    ]:
        s_set = set(prod[(prod["window"] == w) & (prod["sentiment"] == s)]["tb_date"])
        d[nm] = d["date_d"].isin(s_set).astype(int)

    # =========================================================================
    # 1. CALENDAR & SUB-DAY CHECKS
    # =========================================================================
    print("=" * 90)
    print("1. CALENDAR & SUB-DAY CHECKS (H1/H2 & Q1-Q4 STABILITY)")
    print("=" * 90)

    print("\n--- 1A. week_of_month x weekday (|t|>=2.5) ---")
    for (wom, wd), g in d.groupby(["wom", "weekday"]):
        t = tstat(g["ret"])
        if abs(t) >= 2.5:
            t1, t2 = tstat(g.loc[g["half"] == 1, "ret"]), tstat(g.loc[g["half"] == 2, "ret"])
            qts = [round(tstat(g.loc[g["q4"] == k, "ret"]), 1) for k in range(4)]
            print(f"  wom={wom} {wd}: n={len(g):3d} mean={g['ret'].mean()*1e4:+6.2f}bps t={t:+5.2f} (H1={t1:+4.2f},H2={t2:+4.2f}) Q={qts}")

    print("\n--- 1B. Turn of month (td_m <= 3, td_m_end <= 2) & Turn of quarter (td_q <= 3, td_q_end <= 2) ---")
    for lbl, mask in [
        ("td_m==1", d["td_m"] == 1), ("td_m==2", d["td_m"] == 2), ("td_m==3", d["td_m"] == 3),
        ("td_m_end==0", d["td_m_end"] == 0), ("td_m_end==1", d["td_m_end"] == 1), ("td_m_end==2", d["td_m_end"] == 2),
        ("td_q==1", d["td_q"] == 1), ("td_q_end==0", d["td_q_end"] == 0), ("td_q_end<=1", d["td_q_end"] <= 1),
    ]:
        g = d[mask]
        t = tstat(g["ret"])
        t1, t2 = tstat(g.loc[g["half"] == 1, "ret"]), tstat(g.loc[g["half"] == 2, "ret"])
        print(f"  {lbl:12s}: n={len(g):3d} mean={g['ret'].mean()*1e4:+6.2f}bps t={t:+5.2f} (H1={t1:+4.2f},H2={t2:+4.2f})")

    print("\n--- 1C. Half-day (AM 08-13 vs PM 14-19) by weekday & by (flag, weekday) with |t|>=2.5 ---")
    for wd in ["Mon", "Tue", "Wed", "Thu", "Fri"]:
        g = d[d["weekday"] == wd]
        for half_col in ["am_ret", "pm_ret"]:
            t = tstat(g[half_col])
            t1, t2 = tstat(g.loc[g["half"] == 1, half_col]), tstat(g.loc[g["half"] == 2, half_col])
            if abs(t) >= 2.0:
                print(f"  {wd} {half_col}: n={len(g):4d} mean={g[half_col].mean()*1e4:+6.2f}bps t={t:+5.2f} (H1={t1:+4.2f},H2={t2:+4.2f})")

    print("\n--- 1D. (PRODUCTION flag, weekday) -> am_ret, pm_ret, ret_2d, ret_5d (|t_diff|>=2.8) ---")
    for nm in ["aft_pos", "aft_neg", "pre_pos", "int_pos"]:
        for wd in ["Mon", "Tue", "Wed", "Thu", "Fri"]:
            sub = d[d["weekday"] == wd]
            for target in ["am_ret", "pm_ret", "ret", "ret_2d", "ret_5d"]:
                g1 = sub[sub[nm] == 1][target].dropna()
                g0 = sub[sub[nm] == 0][target].dropna()
                diff = (g1.mean() - g0.mean()) * 1e4
                t = diff / (np.sqrt(g1.var() / len(g1) + g0.var() / len(g0)) * 1e4)
                if abs(t) >= 2.8:
                    # H1 / H2 diff
                    s1, s2 = sub[sub["half"] == 1], sub[sub["half"] == 2]
                    d1 = (s1[s1[nm] == 1][target].mean() - s1[s1[nm] == 0][target].mean()) * 1e4
                    d2 = (s2[s2[nm] == 1][target].mean() - s2[s2[nm] == 0][target].mean()) * 1e4
                    print(f"  {nm:7s} {wd} {target:6s}: diff={diff:+6.2f}bps t={t:+5.2f} (H1={d1:+5.1f},H2={d2:+5.1f})")

    print("\n--- 1E. Dissect Wed within-day momentum corr(h8_10, h11_19) ---")
    wed = d[d["weekday"] == "Wed"].dropna(subset=["h8_10", "h11_19"]).copy()
    for lbl, sub in [
        ("Wed ALL", wed),
        ("Wed H1", wed[wed["half"] == 1]),
        ("Wed H2", wed[wed["half"] == 2]),
        ("Wed excl |h8_10|>1%", wed[wed["h8_10"].abs() <= 0.01]),
        ("Wed excl |h8_10|>0.75%", wed[wed["h8_10"].abs() <= 0.0075]),
    ]:
        c = sub["h8_10"].corr(sub["h11_19"])
        t = c * np.sqrt(len(sub) - 2)
        print(f"  {lbl:24s}: n={len(sub):4d} corr={c:+.4f} t={t:+.2f}")
    # Also check Wed by quantiles of h8_10 -> h11_19
    wed["q"] = pd.qcut(wed["h8_10"], 5)
    for qv, g in wed.groupby("q", observed=True):
        print(f"    Wed h8_10 {str(qv):24s}: h11_19={g['h11_19'].mean()*1e4:+5.1f}bps (t={tstat(g['h11_19']):+4.1f}, H1={g.loc[g['half']==1,'h11_19'].mean()*1e4:+5.1f}, H2={g.loc[g['half']==2,'h11_19'].mean()*1e4:+5.1f})")

    # =========================================================================
    # 2. EXACT CRASH REGIME ANATOMY (WITH vs WITHOUT avg_spread_usd)
    # =========================================================================
    print("\n" + "=" * 90)
    print("2. EXACT CRASH REGIME ANATOMY (PURE MID+VOLUME vs +SPREAD)")
    print("=" * 90)
    ret_s = pd.Series(h["ret"].values)
    close, open_ = h["close"].values, h["open"].values
    for k in [1, 3, 6, 12, 24, 36, 48, 60]:
        arr = np.full(N, np.nan)
        arr[: N - k + 1] = close[k - 1 :] / open_[: N - k + 1] - 1.0
        h[f"fwd{k}"] = arr

    h["past3"] = ret_s.shift(1).rolling(3).sum()
    h["past6"] = ret_s.shift(1).rolling(6).sum()
    h["past8"] = ret_s.shift(1).rolling(8).sum()
    h["past12"] = ret_s.shift(1).rolling(12).sum()
    h["past24"] = ret_s.shift(1).rolling(24).sum()
    h["rv60"] = ret_s.shift(1).rolling(60).std()
    h["z_p6"] = h["past6"] / (h["rv60"] * np.sqrt(6))
    h["z_p12"] = h["past12"] / (h["rv60"] * np.sqrt(12))
    h["dd24"] = pd.Series(close).shift(1) / pd.Series(h["high"].values).shift(1).rolling(24).max() - 1.0
    h["dd48"] = pd.Series(close).shift(1) / pd.Series(h["high"].values).shift(1).rolling(48).max() - 1.0
    h["vol12"] = pd.Series(h["volume_lots"].values).shift(1).rolling(12).mean()
    h["vol60"] = pd.Series(h["volume_lots"].values).shift(1).rolling(60).mean()
    h["vol_rel"] = h["vol12"] / h["vol60"]
    h["spr12"] = pd.Series(h["avg_spread_usd"].values).shift(1).rolling(12).mean()

    print("\n--- 2A. Distinct entry triggers (spaced >= 24 bars) predicting fwd6, fwd12, fwd24, fwd48 ---")
    triggers = [
        ("past6 < -1.5%", h["past6"] < -0.015),
        ("past6 < -1.75%", h["past6"] < -0.0175),
        ("past6 < -2.0%", h["past6"] < -0.020),
        ("past8 < -2.0%", h["past8"] < -0.020),
        ("past12 < -2.0%", h["past12"] < -0.020),
        ("past12 < -2.5%", h["past12"] < -0.025),
        ("past24 < -3.0%", h["past24"] < -0.030),
        ("z_p6 < -2.5", h["z_p6"] < -2.5),
        ("z_p6 < -3.0", h["z_p6"] < -3.0),
        ("z_p12 < -2.5", h["z_p12"] < -2.5),
        ("dd24 < -2.5%", h["dd24"] < -0.025),
        ("dd48 < -3.5%", h["dd48"] < -0.035),
        ("past6<-1.5% & vol_rel<0.9", (h["past6"] < -0.015) & (h["vol_rel"] < 0.9)),
        ("past6<-1.5% & spr12>1.5", (h["past6"] < -0.015) & (h["spr12"] > 1.5)),
    ]
    for name, mask in triggers:
        cand = np.where(mask.fillna(False).values)[0]
        ep = []
        last = -999
        for i in cand:
            if i - last >= 24:
                ep.append(i)
                last = i
        sub = h.iloc[ep]
        s1, s2 = sub[sub["half"] == 1], sub[sub["half"] == 2]
        print(f"  {name:26s} n={len(ep):3d} (H1={len(s1):3d},H2={len(s2):3d}) | "
              f"f6={sub['fwd6'].mean()*1e4:+5.1f}({tstat(sub['fwd6']):+4.1f}) "
              f"f12={sub['fwd12'].mean()*1e4:+6.1f}({tstat(sub['fwd12']):+4.1f}|H1:{s1['fwd12'].mean()*1e4:+.0f},H2:{s2['fwd12'].mean()*1e4:+.0f}) "
              f"f24={sub['fwd24'].mean()*1e4:+6.1f}({tstat(sub['fwd24']):+4.1f}) "
              f"f48={sub['fwd48'].mean()*1e4:+6.1f}({tstat(sub['fwd48']):+4.1f})")

    print("\n--- 2B. Bar-by-bar average return after crossing past6 < -1.5% (first crossing per cluster >= 24b) ---")
    cand = np.where((h["past6"] < -0.015).fillna(False).values)[0]
    ep = []
    last = -999
    for i in cand:
        if i - last >= 24:
            ep.append(i)
            last = i
    ep = np.array(ep)
    ret_arr = h["ret"].values
    for blk in range(0, 60, 6):
        vals = []
        for idx in ep:
            if idx + blk + 6 <= N:
                vals.append(close[idx + blk + 5] / open_[idx + blk] - 1.0)
        vals = np.array(vals)
        print(f"  bars [{blk:2d}..{blk+5:2d}]: mean={vals.mean()*1e4:+6.2f}bps (t={tstat(vals):+5.2f}, H1={vals[:len(vals)//2].mean()*1e4:+5.1f}, H2={vals[len(vals)//2:].mean()*1e4:+5.1f})")

    print("\n--- 2C. When does crash end? While in crash (past6 < -1.5% started), exit when past6 > thr vs fixed hold ---")
    # Check hourly bar ret when current trailing past6 is in buckets after an entry
    in_crash = np.zeros(N, dtype=bool)
    active = False
    for i in range(24, N):
        if h["past6"].iloc[i] < -0.015:
            active = True
        elif h["past6"].iloc[i] > 0.0:
            active = False
        in_crash[i] = active
    for thr_exit in [-0.005, 0.0, 0.002, 0.005]:
        act = np.zeros(N, dtype=bool)
        st = False
        for i in range(24, N):
            if h["past6"].iloc[i] < -0.015:
                st = True
            elif h["past6"].iloc[i] > thr_exit:
                st = False
            act[i] = st
        r_in = ret_arr[act]
        print(f"  State(enter past6<-1.5%, exit past6>{thr_exit*100:+.1f}%): bars={act.sum():4d} ({act.mean()*100:.2f}%), "
              f"mean_bar={r_in.mean()*1e4:+6.2f}bps (t={tstat(r_in):+5.2f}), H1={ret_arr[act & (h['half'].values==1)].mean()*1e4:+5.2f}, H2={ret_arr[act & (h['half'].values==2)].mean()*1e4:+5.2f}")

    # =========================================================================
    # 3. EXACT MACRO POSITIVE & NEWS DRIFT KERNEL SHAPE
    # =========================================================================
    print("\n" + "=" * 90)
    print("3. NEWS DRIFT KERNELS (12-BAR BUCKETS OVER 0..143) + STRENGTH / STACKING")
    print("=" * 90)
    base_12 = h["fwd12"].mean() * 1e4
    for (cat, sent) in [("MACRO", "positive"), ("PHYSICAL_DEMAND", "positive"), ("ANALYST_RESEARCH", "negative"), ("ANALYST_RESEARCH", "positive"), ("INVENTORIES", "positive")]:
        idx = n[(n["category"] == cat) & (n["sentiment"] == sent)]["bar_idx"].values
        parts = []
        for b in range(0, 144, 12):
            p = idx + b
            v = p < N - 12
            ex = h["fwd12"].values[p[v]] * 1e4 - base_12
            parts.append(f"[{b:3d}..{b+11:3d}]:{ex.mean():+4.1f}({tstat(ex):+4.1f})")
        print(f"  {cat:18s} {sent:8s} (excess/12b bps): " + " | ".join(parts))

    # Check MACRO positive stacking & strength/window interaction
    mac = n[(n["category"] == "MACRO") & (n["sentiment"] == "positive")].copy()
    mac["f60_ex"] = (h["fwd60"].values[mac["bar_idx"].values] - h["fwd60"].mean()) * 1e4
    print("\nMACRO positive f60_ex by strength terciles:")
    mac["str_q"] = pd.qcut(mac["strength"], 3)
    for sq, g in mac.groupby("str_q", observed=True):
        print(f"  strength {str(sq):18s}: n={len(g):3d} f60_ex={g['f60_ex'].mean():+6.1f}bps (t={tstat(g['f60_ex']):+4.2f})")
    print("MACRO positive f60_ex by window:")
    for w, g in mac.groupby("window"):
        print(f"  window {w:11s}: n={len(g):3d} f60_ex={g['f60_ex'].mean():+6.1f}bps (t={tstat(g['f60_ex']):+4.2f})")


if __name__ == "__main__":
    main()
