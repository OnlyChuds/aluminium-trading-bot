# Aluminium Trading Bot (muniQuant Qualifier)

An event-driven and momentum-overlay trading bot for a synthetic aluminium commodity market (`qualifier.muniquant.org`), built from 22 years of hourly price and news data (`2004-11-29` to `2026-12-01`: `5,742` trading days, `68,904` hourly bars, `45,937` news headlines).

---

## Live Strategy (`bot.py` — `Ref5_CrashDual_Fri1.0_Macro72_ShortDrought`)

`StrategyEngine` runs as a strictly causal online state machine with a 300-bar historical warm-start and evaluates a target portfolio exposure at each bar close in priority order:

1. **Dual Crash Momentum Short (`-1.0`)**: Enters short when the cumulative 8-bar return drops below `-2.25%` or the 6-bar return drops below `-1.75%`, holding until recovery (`> 0.0%` on 8-bar or `> -0.2%` on 6-bar).
2. **Friday Production Effect (`-1.0` / `+1.0`)**: On Fridays, shorts (`-1.0`) if a positive `after_close` `PRODUCTION` headline occurred for that date; otherwise goes long (`+1.0`).
3. **Macro Drift Long (`+1.0`)**: Goes long (`+1.0`) when a positive `MACRO` headline arrived within the past `72` bars.
4. **Physical Demand Drought Short (`-0.5`)**: Goes short (`-0.5`) when zero positive `PHYSICAL_DEMAND` headlines arrived within the past `48` bars; otherwise stays flat (`0.0`).

---

## Walk-Forward Backtest Highlights (`experiment_results.txt`)

Evaluated across `2004–2026` (`H1` in-sample vs `H2` out-of-sample, plus `170`-day live-length rolling windows starting at `$1,000,000` capital):

| Strategy | Full Ann. Return | Full Sharpe | Max DD | H2 OOS 170d Mean Equity | H2 170d Win Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0_BuyAndHold` | `+2.30%` | `0.23` | `40.8%` | `$1,012,350` (`+1.24%`) | `56.2%` |
| `A_FriProd(short=-1.0)` | `+6.27%` | `1.02` | `11.7%` | `$1,047,770` (`+4.78%`) | `81.2%` |
| `P6_Clean(Crash+FriOnly)` | `+7.54%` | `1.27` | `9.0%` | `$1,084,762` (`+8.48%`) | `87.5%` |
| `P1_Overlay(Crash+Fri+MacroPhysProdMon)` | `+9.05%` | `1.09` | `13.1%` | `$1,118,122` (`+11.81%`) | `93.8%` |
| `P2_Overlay(Crash+Fri0.7+Macro72)` | `+9.14%` | `1.19` | `11.9%` | `$1,108,914` (`+10.89%`) | `93.8%` |

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `bot.py` | Live trading bot (`StrategyEngine`) with historical warm-start and `--verify` parity test |
| `backtest.py` | Vectorized backtesting engine and 170-day rolling evaluation framework |
| `experiments.py` | Walk-forward ablation suite comparing rule overlays, Ridge, and HGBR models |
| `experiment_results.txt` | Recorded full-sample, H1/H2, and 170-day rolling backtest outputs |
| `eda_discover.py` / `eda_report.txt` | Initial statistical discovery script & report on prices and news effects |
| `eda_deep_check.py` / `eda_deep_report.txt` | Deep-dive verification script & report checking weekday, window, and crash effects |
| `muniquant_client.py` | HTTP/WebSocket API client for the muniQuant qualifier server |
| `qualifier_bot_template.py` | Official starter bot template |
| `AI_BOT_GUIDE.md` | Competition specification and API guide |
| `prices_hourly.csv` | `68,904` hourly OHLCV + spread bars (`2004-11-29` to `2026-12-01`) |
| `prices_daily.csv` | `5,742` daily OHLCV bars |
| `news.csv` | `45,937` timestamped synthetic news headlines with category, sentiment, and strength |

---

## How to Run

```bash
# Verify 100% bar-by-bar parity between StrategyEngine and vectorized backtest
python3 bot.py --verify

# Run live against the qualifier server
python3 bot.py https://qualifier.muniquant.org <api_key>
```
