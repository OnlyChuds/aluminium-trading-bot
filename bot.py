"""Live trading bot for MuniQuant Qualifier (Ref5_CrashDual_Fri1.0_Macro72_ShortDrought).

Usage:
    python3 bot.py https://qualifier.muniquant.org <api_key>
    python3 bot.py --verify
"""
from __future__ import annotations

import math
import os
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np
import pandas as pd

from muniquant_client import Client, APIError, Rejected, RateLimited, ServerUnavailable

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
LOT_T = 25.0
SLIPPAGE = 0.00025


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


class StrategyEngine:
    """Strictly causal online state machine for Ref5_CrashDual_Fri1.0_Macro72_ShortDrought."""

    def __init__(self, data_dir: str = DATA_DIR, warm_start: bool = True, max_hist_bars: int | None = None) -> None:
        self.data_dir = data_dir
        self.returns: deque[float] = deque(maxlen=120)
        self.last_close: float | None = None
        self.bar_counter: int = -1
        self.seen_bars: set[str] = set()
        self.seen_steps: set[int] = set()
        self.seen_news: set[tuple] = set()

        self.crash_p8: bool = False
        self.crash_p6: bool = False

        self.macro_pos_bars: deque[int] = deque()
        self.phys_pos_bars: deque[int] = deque()
        self.aft_pos_dates: set[str] = set()

        if warm_start:
            self._warm_start(max_hist_bars=max_hist_bars)

    def _news_key(self, n: dict) -> tuple:
        return (
            str(n.get("timestamp", "")),
            str(n.get("category", "")),
            str(n.get("sentiment", "")),
            str(n.get("window", "")),
            str(n.get("tradable_from_bar", "")),
            round(float(n.get("strength", 0.0) or 0.0), 4),
        )

    def _ingest_news_item(self, n: dict, bar_idx: int) -> None:
        key = self._news_key(n)
        if key in self.seen_news:
            return
        self.seen_news.add(key)

        cat = n.get("category")
        sent = n.get("sentiment")
        win = n.get("window")
        tb = str(n.get("tradable_from_bar") or "")

        if cat == "MACRO" and sent == "positive":
            self.macro_pos_bars.append(bar_idx)
        elif cat == "PHYSICAL_DEMAND" and sent == "positive":
            self.phys_pos_bars.append(bar_idx)
        elif cat == "PRODUCTION" and sent == "positive" and win == "after_close":
            if len(tb) >= 10:
                self.aft_pos_dates.add(tb[:10])

    def _update_crash(self) -> None:
        if len(self.returns) >= 8:
            p8 = sum(list(self.returns)[-8:])
        else:
            p8 = sum(self.returns)
        if len(self.returns) >= 6:
            p6 = sum(list(self.returns)[-6:])
        else:
            p6 = sum(self.returns)

        if p8 < -0.0225:
            self.crash_p8 = True
        elif p8 > 0.0:
            self.crash_p8 = False

        if p6 < -0.0175:
            self.crash_p6 = True
        elif p6 > -0.002:
            self.crash_p6 = False

    def _prune_news(self, next_bar_idx: int) -> None:
        while self.macro_pos_bars and next_bar_idx - self.macro_pos_bars[0] >= 72:
            self.macro_pos_bars.popleft()
        while self.phys_pos_bars and next_bar_idx - self.phys_pos_bars[0] >= 48:
            self.phys_pos_bars.popleft()

    def _warm_start(self, max_hist_bars: int | None = None) -> None:
        h_path = os.path.join(self.data_dir, "prices_hourly.csv")
        n_path = os.path.join(self.data_dir, "news.csv")
        h = pd.read_csv(h_path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        n = pd.read_csv(n_path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

        if max_hist_bars is not None:
            h = h.iloc[:max_hist_bars].reset_index(drop=True)

        h["bar_str"] = h["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
        h["ret"] = h["close"] / h["open"] - 1.0
        bar_to_idx = dict(zip(h["bar_str"], np.arange(len(h))))

        n["bar_idx"] = n["tradable_from_bar"].map(bar_to_idx)
        n = n.dropna(subset=["bar_idx"]).copy()
        n["bar_idx"] = n["bar_idx"].astype(int)

        # Replay last 300 bars for exact crash state + returns + news
        start_replay = max(0, len(h) - 300)
        for i in range(start_replay, len(h)):
            bstr = str(h["bar_str"].iloc[i])
            self.seen_bars.add(bstr)
            self.returns.append(float(h["ret"].iloc[i]))
            self.last_close = float(h["close"].iloc[i])
            self.bar_counter = i
            self._update_crash()

        # Ingest all relevant historical news from start_replay onwards (plus aft_pos dates)
        n_rel = n[n["bar_idx"] >= max(0, len(h) - 100)]
        for r in n_rel.itertuples():
            self._ingest_news_item(
                {
                    "timestamp": str(r.timestamp),
                    "category": r.category,
                    "sentiment": r.sentiment,
                    "window": r.window,
                    "tradable_from_bar": r.tradable_from_bar,
                    "strength": r.strength,
                },
                int(r.bar_idx),
            )
        self._prune_news(self.bar_counter + 1)

    def compute_decision(self, next_bar_idx: int, next_wd: str, next_date: str) -> tuple[float, str]:
        self._prune_news(next_bar_idx)
        macro_p72 = sum(1 for b in self.macro_pos_bars if 0 <= next_bar_idx - b < 72)
        phys_p48 = sum(1 for b in self.phys_pos_bars if 0 <= next_bar_idx - b < 48)
        p8 = sum(list(self.returns)[-8:]) if self.returns else 0.0
        p6 = sum(list(self.returns)[-6:]) if self.returns else 0.0

        if self.crash_p8 or self.crash_p6:
            return -1.0, f"CRASH(p8={p8*100:.2f}%,p6={p6*100:.2f}%)"
        if next_wd == "Fri":
            if next_date in self.aft_pos_dates:
                return -1.0, "FRI_PROD_AFT_POS_SHORT"
            return 1.0, "FRI_NO_AFT_POS_LONG"
        if macro_p72 > 0:
            return 1.0, f"MACRO72({macro_p72})"
        if phys_p48 == 0:
            return -0.5, "DROUGHT_SHORT"
        return 0.0, f"NEUTRAL(phys48={phys_p48})"

    def on_tick(self, msg: dict, pending_news: list[dict] | None = None) -> tuple[float | None, str]:
        """Process one tick closing a bar and return (target_exposure, reason) for next_bar."""
        mid = msg.get("mid")
        if mid is None:
            return None, "NO_MID"
        mid = float(mid)

        clock = msg.get("qualifier") or {}
        bar_str = str(clock.get("bar") or "")
        step = msg.get("step")

        if bar_str and bar_str in self.seen_bars:
            return None, "DUP_BAR"
        if not bar_str and step is not None and int(step) in self.seen_steps:
            return None, "DUP_STEP"

        if bar_str:
            self.seen_bars.add(bar_str)
        if step is not None:
            self.seen_steps.add(int(step))

        ret = (mid / self.last_close - 1.0) if (self.last_close and self.last_close > 0) else 0.0
        self.returns.append(ret)
        self.last_close = mid
        self.bar_counter += 1
        self._update_crash()

        next_bar_idx = self.bar_counter + 1
        for n in (pending_news or []) + list(msg.get("news") or []):
            tb = str(n.get("tradable_from_bar") or "")
            # Step=-1 pre-start news were tradable from the just-closed first bar (bar_counter)
            if bar_str and tb == bar_str:
                b_idx = self.bar_counter
            else:
                b_idx = next_bar_idx
            self._ingest_news_item(n, b_idx)

        next_wd = str(clock.get("next_weekday") or "")
        next_bar = str(clock.get("next_bar") or "")
        next_date = next_bar[:10]
        if not next_wd and next_date:
            try:
                next_wd = datetime.strptime(next_date, "%Y-%m-%d").strftime("%a")
            except ValueError:
                pass

        return self.compute_decision(next_bar_idx, next_wd, next_date)


def run_verify() -> None:
    """Verify 100% exact bar-by-bar parity between StrategyEngine and vectorized Ref5 over last 3000 bars."""
    from backtest import load_data
    from experiments import build_causal_features, crash_state_signal

    h, _, n = load_data(DATA_DIR)
    N = len(h)
    feat, _ = build_causal_features(h, n)

    c_p8 = crash_state_signal(feat["past8"], -0.0225, 0.0)
    c_p6 = crash_state_signal(feat["past6"], -0.0175, -0.002)
    c_dual = np.minimum(c_p8, c_p6)

    vec_exp = np.zeros(N, dtype=float)
    for i in range(N):
        if c_dual[i] < 0:
            vec_exp[i] = -1.0
        elif feat["fri_aft_pos"].iloc[i] > 0.5:
            vec_exp[i] = -1.0
        elif feat["fri_no_aft_pos"].iloc[i] > 0.5:
            vec_exp[i] = 1.0
        elif feat["macro_p72"].iloc[i] > 0:
            vec_exp[i] = 1.0
        elif feat["phys_p48"].iloc[i] == 0:
            vec_exp[i] = -0.5

    # Warm-start StrategyEngine up to N - 3001, then feed last 3000 ticks bar-by-bar
    test_len = 3000
    split_idx = N - test_len
    engine = StrategyEngine(DATA_DIR, warm_start=True, max_hist_bars=split_idx)

    news_by_bar: dict[int, list[dict]] = {}
    for r in n.itertuples():
        news_by_bar.setdefault(int(r.bar_idx), []).append({
            "timestamp": str(r.timestamp),
            "category": r.category,
            "sentiment": r.sentiment,
            "window": r.window,
            "tradable_from_bar": r.tradable_from_bar,
            "strength": float(r.strength),
        })

    mismatches = 0
    for i in range(split_idx, N - 1):
        # Tick after bar i closes decides exposure for bar i+1
        msg = {
            "step": i,
            "mid": float(h["close"].iloc[i]),
            "news": news_by_bar.get(i + 1, []),
            "qualifier": {
                "bar": str(h["bar_str"].iloc[i]),
                "weekday": str(h["weekday"].iloc[i]),
                "next_bar": str(h["bar_str"].iloc[i + 1]),
                "next_weekday": str(h["weekday"].iloc[i + 1]),
            },
        }
        want, reason = engine.on_tick(msg)
        expected = float(vec_exp[i + 1])
        if abs((want or 0.0) - expected) > 1e-9:
            mismatches += 1
            if mismatches <= 5:
                print(f"MISMATCH at bar {i+1} ({h['bar_str'].iloc[i+1]}): got {want} ({reason}) vs expected {expected}")

    assert mismatches == 0, f"Parity check failed with {mismatches} mismatches!"
    print(f"PARITY CHECK PASSED: 0 mismatches across {test_len - 1} bars! Last bar state: macro72={len(engine.macro_pos_bars)}, phys48={len(engine.phys_pos_bars)}, crash=({engine.crash_p8},{engine.crash_p6})")


def get_pos_from_account(acct: dict) -> int:
    if "bot" in acct and isinstance(acct["bot"], dict):
        return int(acct["bot"]["position"])
    return int(acct["position"])


def execute_exposure(
    c: Client,
    want: float,
    mid: float,
    bid: float | None,
    ask: float | None,
    pos_limit: int,
    max_clip: int,
) -> tuple[bool, int, float]:
    """Execute target exposure quickly with minimal REST calls and rate-limit safety.

    Returns (reached_target, final_pos, latest_equity).
    """
    acct = c.account()
    equity = float(acct["equity"])
    pos = get_pos_from_account(acct)
    pos_limit = int(acct.get("position_limit", pos_limit))
    max_clip = int(acct.get("max_clip", max_clip))

    if abs(want) < 1e-9:
        des_lots = 0
    else:
        side_px = (ask if want > 0 else bid) or (mid * (1.0 + SLIPPAGE if want > 0 else 1.0 - SLIPPAGE))
        max_l = min(pos_limit, int(abs(want) * equity // (side_px * LOT_T)))
        des_lots = max_l if want > 0 else -max_l

    if pos == des_lots:
        return True, pos, equity

    clip = max_clip
    while pos != des_lots:
        side = "buy" if des_lots > pos else "sell"
        qty = min(abs(des_lots - pos), clip)
        try:
            res = c.order(side, qty)
            filled = int(res.get("filled", 0))
            if filled <= 0:
                log(f"WARN: 0 filled for {side} {qty}, stopping early at pos={pos}")
                return False, pos, equity
            pos += filled if side == "buy" else -filled
        except Rejected as exc:
            if qty > 1:
                clip = max(1, qty // 2)
                continue
            log(f"REJECTED order {side} {qty} at pos={pos}: {exc.detail}")
            return False, pos, equity
        except RateLimited as exc:
            log(f"RATE_LIMITED at pos={pos}/{des_lots}: {exc.detail}")
            return False, pos, equity
        except ServerUnavailable as exc:
            log(f"SERVER_UNAVAILABLE during order at pos={pos}/{des_lots}: {exc.detail}")
            return False, pos, equity

    return True, pos, equity


def run_live(url: str, api_key: str) -> None:
    engine = StrategyEngine(DATA_DIR, warm_start=True)
    log(
        f"Warm-started StrategyEngine: last_close={engine.last_close}, "
        f"macro72={len(engine.macro_pos_bars)}, phys48={len(engine.phys_pos_bars)}, "
        f"crash=({engine.crash_p8}, {engine.crash_p6})"
    )

    with Client(url, api_key, timeout=5.0, retries=3, backoff=0.2) as c:
        acct = c.account()
        mkt = c.market()
        pos = get_pos_from_account(acct)
        equity = float(acct["equity"])
        pos_limit = int(acct.get("position_limit", 20))
        max_clip = int(acct.get("max_clip", 5))
        bot_info = acct.get("bot")
        key_kind = f"bot:{bot_info.get('name')}" if isinstance(bot_info, dict) else "personal"
        log(
            f"Authenticated ({key_kind}) | equity=${equity:,.2f} pos={pos} "
            f"limits=+/-{pos_limit} max_clip={max_clip} | market state={mkt.get('state')} "
            f"step={mkt.get('step')} next_bar={(mkt.get('qualifier') or {}).get('next_bar')}"
        )

        current_target: float | None = None
        incomplete_target: bool = False
        need_resync: bool = False
        pending_news: list[dict] = []
        last_logged_day: int = -1

        for msg in c.stream(reconnect=True, idle_timeout=30.0):
            kind = msg.get("type")

            if kind == "finished":
                try:
                    acct_end = c.account()
                    log(
                        f"SESSION FINISHED | equity=${acct_end['equity']:,.2f} "
                        f"pnl=${acct_end.get('pnl', 0.0):+,.2f} trades={acct_end.get('trades')} "
                        f"pos={get_pos_from_account(acct_end)}"
                    )
                except APIError as exc:
                    log(f"SESSION FINISHED (could not fetch final account: {exc})")
                break

            if kind == "snapshot":
                state = msg.get("state")
                q = msg.get("qualifier") or {}
                log(
                    f"SNAPSHOT state={state} step={msg.get('step')} "
                    f"next_bar={q.get('next_bar')} feed_account={c.feed_account}"
                )
                # Merge /news to make sure we don't miss pre-start or earlier headlines
                all_news = list(msg.get("news") or [])
                try:
                    all_news = c.news() or all_news
                except APIError:
                    pass

                if state == "ready":
                    pending_news = [n for n in all_news if n.get("step") == -1]
                    log(f"Queued {len(pending_news)} pre-start (step=-1) news items")
                elif state == "running":
                    # Mid-session start/resync: replay any missed history prices + news
                    hist = list(msg.get("history") or [])
                    news_by_step: dict[int, list[dict]] = {}
                    for n_item in all_news:
                        st = n_item.get("step")
                        if st is not None:
                            news_by_step.setdefault(int(st), []).append(n_item)
                    for st_idx, px in enumerate(hist):
                        if st_idx not in engine.seen_steps and px is not None:
                            engine.on_tick(
                                {"step": st_idx, "mid": float(px), "news": news_by_step.get(st_idx, []), "qualifier": {}},
                            )
                    pending_news = []
                    need_resync = True
                continue

            if kind == "hello":
                log(f"RECONNECTED hello state={msg.get('state')} — recovering gap")
                need_resync = True
                continue

            if kind == "status":
                log(f"STATUS state={msg.get('state')} step={msg.get('step')} reason={msg.get('reason')}")
                continue

            if kind != "tick":
                continue

            is_recovered = bool(msg.get("recovered"))
            want, reason = engine.on_tick(msg, pending_news)
            pending_news = []

            if is_recovered or want is None:
                continue

            if need_resync:
                try:
                    acct = c.account()
                    pos = get_pos_from_account(acct)
                    equity = float(acct["equity"])
                    need_resync = False
                    log(f"Resynced after reconnect: equity=${equity:,.2f} pos={pos}")
                except APIError as exc:
                    log(f"WARN: resync failed: {exc}")

            clock = msg.get("qualifier") or {}
            bar = str(clock.get("bar") or "")
            day = msg.get("day", -1)
            mid = float(msg["mid"])

            need_trade = (
                current_target is None
                or abs(want - current_target) > 1e-9
                or incomplete_target
                or (abs(want) < 1e-9 and pos != 0)
            )

            if need_trade:
                prev_pos = pos
                ok, pos, equity = execute_exposure(
                    c, want, mid, msg.get("bid"), msg.get("ask"), pos_limit, max_clip
                )
                current_target = want
                incomplete_target = not ok
                log(
                    f"TRADE step={msg.get('step')} bar={bar} next={clock.get('next_bar')} "
                    f"mid={mid:.2f} | {reason} | target={want:+.0%} pos={prev_pos}->{pos} "
                    f"eq=${equity:,.2f}" + ("" if ok else " [INCOMPLETE]")
                )
            elif day != last_logged_day and bar.endswith("08:00"):
                last_logged_day = int(day)
                log(
                    f"DAY {int(day)+1} step={msg.get('step')} bar={bar} mid={mid:.2f} "
                    f"| hold={want:+.0%} ({reason}) pos={pos} eq=${equity:,.2f}"
                )


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "--verify":
        run_verify()
        return
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 bot.py https://qualifier.muniquant.org <api_key>  OR  python3 bot.py --verify")
    run_live(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()
