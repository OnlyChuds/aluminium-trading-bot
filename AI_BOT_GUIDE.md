**For the qualifier only (December 2026).** The championship finals have different rules (an order book with limit
orders, the Official Mark, ranking by score, not by capital); this guide does not apply to them.

# muniQuant Qualifier – guide for your AI assistant

**To the participant:** give this whole file (and, if your AI can read files, the whole folder) to an AI assistant such
as Claude. Then just tell it what to analyse or which strategy you want, in plain words. You need no coding experience.

**To the AI:** read this file completely before you answer. You help one participant of a trading competition to
(1) analyse the history data in this folder and (2) turn their strategy idea into a working Python bot. You must
follow the output rules in section 10 every time you deliver a bot. Everything here is about the qualifier; if the
participant asks for a bot for the finals, say that this guide does not cover the finals and point them to the finals
server's guide page (`<server>/api/guide`).

Server of this download: `https://qualifier.muniquant.org`

---

## 1. The game in one minute

- A synthetic commodity market (aluminium-like, price in USD per tonne). Everything is simulated; the calendar dates
  are fictitious.
- **History (this ZIP):** 22 years of hourly prices and every news headline with its exact time. The live data is never
  in it.
- **Live session:** 170 trading days × 12 hourly bars, played at 0.5 s per bar, so about 17 minutes. Every player sees
  the same price path at the same second. The live session continues right after the last day of the history.
- **Start capital:** 1,000,000 USD. **Ranking:** final capital (equity). The leaderboard also shows return,
  exposure (share of the hourly bars with a position) and the full-path Sharpe ratio.
- **The edge:** the history contains statistically significant effects, e.g. how the price moves after certain
  headlines (category, sentiment, weekday, time of day) or on certain calendar days. The same rules hold in the live
  session. The participant's job is to find them and let a bot trade them live.

## 2. Files in this folder

| File | What it is |
|---|---|
| `prices_hourly.csv` | One row per hourly bar: `timestamp` (bar start, 08:00 … 19:00), `bar_end`, `weekday`, `open`, `high`, `low`, `close`, `volume_lots`, `avg_spread_usd`. |
| `prices_daily.csv` | The same as daily bars: `date`, `weekday`, `open`, `high`, `low`, `close`, `volume_lots`. |
| `news.csv` | `news_id`, `timestamp` (exact publication time), `weekday`, `window`, `category`, `sentiment`, `strength`, `headline`, `tradable_from_bar`. |
| `README.md` | Period and size of this download. |
| `muniquant_client.py` | The Python client (talks to the server). Keep it next to the bot file. |
| `qualifier_bot_template.py` | The bot template. Start every bot from it. |
| `AI_BOT_GUIDE.md` | This file. |

**Data details:**

- The day has 12 bars: 08:00, 09:00, …, 19:00. The day closes at 20:00.
- The 08:00 bar contains the overnight move. Its `open` is the previous day's close.
- `window`: `pre_open` (00:00–07:59), `intraday` (08:00–19:59) or `after_close` (20:00–23:59).
- `sentiment`: `positive` or `negative`. `strength`: 0 to 1.
- Categories: `PRODUCTION`, `TRADE_POLICY`, `SUPPLY_DISRUPTION`, `PHYSICAL_DEMAND`, `INVENTORIES`, `GEOPOLITICS`,
  `ENERGY_COSTS`, `ANALYST_RESEARCH`, `MACRO`.
- `tradable_from_bar` is the first bar at whose **open** you can react to the headline. Examples: a headline on
  Tuesday at 21:30 → Wednesday 08:00; at 10:40 → 11:00 the same day.

## 3. Trading rules (the server enforces them)

| Rule | Value |
|---|---|
| Lot size | 25 tonnes. 1 lot at 4,000 USD/t = 100,000 USD. |
| Order type | Market orders only. |
| Lots per order | At most 5. Larger positions need several orders; the client does this for you. |
| Position limit | ±20 lots. |
| Capital limit | Position value at most 100 % of your equity (long or short). |
| Cost | Every order fills at the current price + 2.5 bps (buy) or − 2.5 bps (sell). |
| Fills | Always complete, no order book race: everybody gets the same price in the same bar. |
| Order rate | At most 5 order actions per second per account. |
| End | Open positions are closed at the last price when the session ends. |

**100 % exposure** means `lots = floor(equity / (price × 25))`, for example about 9 lots at 4,300 USD/t with
1,000,000 USD. Do not compute this by hand: `Client.set_exposure(x)` with `x` from −1.0 to +1.0 does it. It also
splits the order into pieces of at most 5 lots and respects all limits.

## 4. Timing: when does my order fill?

- The server sends one **tick** per hourly bar, right after the bar closes.
- An order sent right after the tick of bar *X* fills at the close of *X*, which is the open of the next bar.
- A headline is published with the tick **just before** its `tradable_from_bar`. Reacting immediately is therefore
  exactly on time.
- **Holding a whole day (open to close):**
  - Enter when the tick says the next bar is that day's 08:00: `clock["next_bar"]` ends with `08:00`.
  - Exit at the tick of that day's 19:00 bar: `clock["bar"]` ends with `19:00`. The exit fills at the 20:00 close.
- Headlines published before the session starts (tradable from the first bar) come in the first `snapshot`. The
  template trades them on the first tick.

## 5. The client (`muniquant_client.py`)

```python
from muniquant_client import Client
with Client(SERVER, KEY) as c:
    c.market()            # {"mid", "bid", "ask", "step", "qualifier": {...}, ...}
    c.account()           # {"equity", "position", "cash", ..., "bot": {...}} (position = whole account)
    c.position()          # this bot's lots (negative = short); with a personal key: the account's lots
    c.set_exposure(1.0)   # long with 100 % of the capital; -0.5 = short with 50 %; 0 = flat
    c.max_lots(1.0)       # how many lots 100 % would be right now
    c.target_position(6)  # trade to exactly 6 lots (in clips of 5)
    c.download_history("qualifier_history")   # the CSV files of this ZIP
    for msg in c.stream():                    # live feed
        ...
```

**Messages from `c.stream()`:**

- `{"type": "snapshot", "state": "ready"|"running"|..., "news": [...], "qualifier": {...}}`: first message.
- `{"type": "tick", "step": k, "mid": price, "news": [new headlines], "qualifier": {...}}`: one per bar.
  The `qualifier` clock holds:
  - `bar`: the bar that just closed, e.g. `"2026-12-03 19:00"`;
  - `weekday`, `bar_end`;
  - `next_bar` and `next_weekday`: where an order sent now fills.
- `{"type": "finished"}`: the session is over.
- After a dropped connection the client reconnects by itself; the bars missed in between come as ticks with
  `"recovered": True`: they have `step`, `mid` and `news`, but `bid` and `ask` are None and there is no `qualifier`
  clock, so read fields with `msg.get(...)`.
- A headline dict has `category`, `sentiment`, `strength`, `window`, `weekday`, `timestamp`, `tradable_from_bar`,
  `headline`.

Install once: `pip install httpx websockets` (add `pandas` for analysis).

## 6. Bot keys and the "My bots" panel

- In the trading screen, find the card **My bots**:
  1. Type a name and click **Create bot**.
  2. Copy the bot's key with **Copy key**, or the whole command with **Copy command**.
  3. Start the bot with that key.
- Every bot has its own key. The panel shows each bot:
  - whether it is connected (green dot);
  - whether it is active;
  - its trades and its own PnL.
- **Deactivate** blocks the bot's orders immediately. **Activate** allows them again. A deactivated bot keeps its
  position; close it in the trading screen if needed.
- All bots of a participant trade **the same account** and share its capital. With a bot key, `c.position()`,
  `c.set_exposure()` and `c.target_position()` act on **that bot's own lots**, so two bots do not undo each other.
  Their sum still has to fit the account limits: two bots at +100 % each cannot both get filled. Split the capital,
  e.g. `set_exposure(0.5)` each, or run one bot at a time.
- Keys are private. Never post them anywhere. The participant's personal key (top of the trading screen) also works,
  but a bot key is better because it shows up separately and can be switched off.

## 7. Building a bot from the template

Open `qualifier_bot_template.py`. Only two functions matter:

- `on_headline(n, clock)`:
  - called for every new headline;
  - returns the exposure to hold from the next bar on, or `None`;
  - a headline trade is closed automatically after the 19:00 bar of the day it became tradable (change `hold_until`
    for other holding periods).
- `on_bar(clock)`:
  - called after every bar, for calendar or time rules;
  - returns the exposure to hold from the next bar on, or `None` to keep it.

**Pattern A, headline rule.** "After a negative ENERGY_COSTS headline in the morning, short with all capital for the
rest of the day":

```python
def on_headline(n, clock):
    if n["category"] == "ENERGY_COSTS" and n["sentiment"] == "negative" and n["window"] == "pre_open":
        return -1.0
    return None
```

**Pattern B, calendar rule.** "Every Monday long from open to close":

```python
def on_bar(clock):
    if clock.get("next_weekday") == "Mon" and (clock.get("next_bar") or "").endswith("08:00"):
        return 1.0     # fills at Monday's 08:00 open
    if clock.get("weekday") == "Mon" and (clock.get("bar") or "").endswith("19:00"):
        return 0.0     # fills at Monday's 20:00 close
    return None
```

**Pattern C, both together.** Use both functions. If both fire on the same tick, `on_bar` wins; reorder it in `run()`
if the participant wants the opposite.

**Rules for the AI when writing a bot:**

- Set `USE_EXAMPLES = False` and replace the example rules; do not leave them in.
- Keep `run()` unchanged unless the strategy needs it, e.g. holding for several days or scaling in and out.
- Never trade more often than needed. 5 order actions per second is the limit, and one `set_exposure` call can be up
  to 4 orders.
- The bot must survive missing fields: use `.get()`.
- Print one short line per action, so the participant sees what happens.

## 8. Analysing the history (pandas recipes)

```python
import pandas as pd
h = pd.read_csv("prices_hourly.csv", parse_dates=["timestamp"])
d = pd.read_csv("prices_daily.csv", parse_dates=["date"])
n = pd.read_csv("news.csv", parse_dates=["timestamp"])
d["oc"] = d["close"] / d["open"] - 1                 # open-to-close return of each day
d["wd"] = d["date"].dt.day_name().str[:3]
print(d.groupby("wd")["oc"].agg(["mean", "std", "count"]))   # weekday effect

# headline effect for ONE condition the participant names: from the open of the tradable bar to that day's close
h["date"] = h["timestamp"].dt.date
close = h.groupby("date")["close"].last()
openp = h.set_index(h["timestamp"].dt.strftime("%Y-%m-%d %H:%M"))["open"]
n["entry"] = n["tradable_from_bar"].map(openp)
n["exit"] = pd.to_datetime(n["tradable_from_bar"]).dt.date.map(close)
n["ret"] = n["exit"] / n["entry"] - 1

def effect(mask):
    r = n.loc[mask, "ret"].dropna()
    return {"count": len(r), "mean_%": 100 * r.mean(), "t": r.mean() / (r.std() / len(r) ** 0.5), "hit_rate": (r > 0).mean()}

print(effect((n["category"] == "MACRO") & (n["sentiment"] == "negative") & (n["window"] == "intraday")))
```

Analyse what the participant asks for, and explain the numbers in plain words.

**Statistical care:**

- Many combinations are tested, so a few look good by chance. Trust only large and stable effects:
  - |t| above about 3.5;
  - present in both halves of the history;
  - still positive after costs (2 × 2.5 bps per round trip).
- Check that a neighbouring condition does not show the same effect. If every weekday shows it, the weekday is not the
  reason.
- Offer the participant a simple backtest of their final rule on the history, with costs and full-capital sizing,
  before going live.

## 9. Step-by-step for the participant (adapt to their operating system)

**macOS**
1. Open the Terminal: press `Cmd + Space`, type `Terminal`, press Enter.
2. Check Python: `python3 --version`. If it is missing, install it from https://www.python.org/downloads/ and open a
   new Terminal.
3. Install the packages: `python3 -m pip install httpx websockets pandas`
4. Go to the unzipped folder, e.g. `cd ~/Downloads/muniquant_qualifier_history`
5. Save the bot as `my_bot.py` in this folder.
6. Start it: `python3 my_bot.py https://qualifier.muniquant.org <bot key>`

**Windows**
1. Open PowerShell: Start menu, type `PowerShell`, press Enter.
2. Check Python: `py --version`. If it is missing, install it from https://www.python.org/downloads/ and **tick
   "Add python.exe to PATH"**. Then open a new PowerShell.
3. Install the packages: `py -m pip install httpx websockets pandas`
4. Go to the unzipped folder, e.g. `cd $HOME\Downloads\muniquant_qualifier_history`
5. Save the bot as `my_bot.py` in this folder. In Notepad choose "All files", not `.txt`.
6. Start it: `py my_bot.py https://qualifier.muniquant.org <bot key>`

**Linux:** like macOS. Packages via `python3 -m pip install --user httpx websockets pandas`.

**While it runs:**
- Keep the window open. The bot prints a line for each action.
- `Ctrl + C` stops it.
- A second Terminal window is needed for any other command.
- Start the bot any time before or during the session. Before the start it waits silently.

## 10. Output rules for the AI (every time you deliver a bot)

1. **Restate the strategy** in one or two sentences, exactly:
   - when it enters;
   - long or short;
   - how much capital;
   - when it exits.

   If something is ambiguous, choose the most natural reading, say so, and continue. Do not stop to ask unless the
   rule makes no sense.
2. **The complete file** `my_bot.py`, based on the template, in one code block, ready to save. No missing parts.
   The only thing the participant fills in is the bot key, on the command line.
3. **Numbered steps with copy-paste commands** for the participant's operating system (section 9). If you do not know
   it, give macOS and Windows. Put every command in its own code block.
4. **How to check it works:**
   - The Terminal shows "connected, waiting for the session ...".
   - In "My bots" the bot has a green dot and the status Active.
   - Trades appear in the panel and in History.
5. Optionally, a **backtest** of the rule on the history, with the result: return, number of trades and hit rate.

If you can run commands on the participant's computer (an AI agent with a terminal), you may do these steps yourself
after the participant agrees. Never put keys into public places, files you upload, or URLs.

Fair play: one account per person, no sharing of keys, no attempts to overload or attack the server.
