# Personal-Portfolio-Analyzer

Personal portfolio analyzer for:
- analyzing a personal stock portfolio,
- running sentiment analysis on current stock news,
- generating different update types (daily/weekly/alerts).

## Project Structure

```
Personal-Portfolio-Analyzer/
├── configs/                     # settings.yaml: thresholds, news sources, sentiment and catalyst options
├── data/
│   ├── portfolio_raw/           # Raw portfolio inputs (CSV/JSON exports)
│   ├── news_raw/                # Cached SEC ticker -> CIK map
│   └── processed/               # portfolio.db (SQLite): snapshots, news, sentiment, IV history
├── docs/                        # Product notes, data dictionary, workflow docs
├── models/
│   ├── trained/                 # Saved model artifacts
│   └── registry/                # Model version tracking metadata
├── notebooks/
│   ├── exploration/             # EDA and idea validation notebooks
│   └── experiments/             # Sentiment/model experiment notebooks
├── reports/
│   ├── daily/                   # Daily portfolio/news updates
│   ├── weekly/                  # Weekly summary updates
│   ├── alerts/                  # Risk/event-based update outputs
│   ├── ideas/                   # Add / hold / trim / sell ideas (Stage 4)
│   └── logs/                    # run.log from the scheduled job
├── scripts/                     # schedule.ps1: Windows Task Scheduler setup for `run`
├── src/
│   ├── data_pipeline/           # Robinhood/CSV ingestion, market data, news providers, storage
│   ├── sentiment_pipeline/      # FinBERT and Claude scoring, per-ticker aggregation
│   ├── portfolio_analysis/      # Metrics, technicals, options, catalysts and ideas
│   └── update_engine/           # Daily/weekly reports, alerts and notifications (Stage 3)
└── tests/                       # Offline unit tests
```

## Stage 1: Portfolio data (done)

```bash
pip install -r requirements.txt
cp .env.example .env        # add your Robinhood login
python -m src.cli snapshot  # login, pull holdings/options/history, enrich, save
python -m src.cli snapshot --csv path/to/robinhood_activity.csv   # no-login fallback
python -m src.cli history   # past snapshots
python -m src.cli position NVDA   # full deep dive on one holding, incl. tax lots
```

Each snapshot captures, per holding:
- **Position:** shares, average cost, value, weight, unrealized P/L, FIFO tax lots
- **Price behavior:** 1W/1M/3M/YTD/1Y returns, volatility, max drawdown, RSI, 50/200-day trend, beta
- **Valuation & quality:** P/E (ttm/fwd), PEG, P/S, EV/EBITDA, margins, growth, free cash flow, debt/equity
- **Street & positioning:** analyst rating and target range, short interest, institutional/insider ownership
- **Events:** next earnings, last EPS surprise, dividend yield, ex-dividend date

Portfolio level: sector mix, portfolio beta and volatility, highly correlated pairs, realized short/long-term gains and dividend income for the year, plus risk flags.

Performance: net deposits, gain and money-weighted (XIRR) return since your first deposit, next to what the same deposits would be worth in each benchmark (SPY, QQQ by default).

Tax lots are rebuilt FIFO from order history, with stock splits applied from yfinance and trade dates in New York time. If a holding's lots don't add up to its share count (ACATS transfers, stock rewards, spinoffs), it's flagged and its lot dates and gains shouldn't be trusted. A snapshot only uses transactions from its own source, so mixing `snapshot` and `snapshot --csv` doesn't double-count.

- Robinhood access uses the unofficial `robin_stocks` library and is **read-only**: only read functions are imported.
- The first login will likely ask you to approve the device in the Robinhood app; the session is cached after that.
- Snapshots go to `data/processed/portfolio.db` (SQLite). `data/`, `reports/`, `.env`, `*.csv` and `*.db` are gitignored.
- Thresholds for risk flags live in `configs/settings.yaml`.

## Stage 2: News, sentiment, catalysts and options (done)

```bash
pip install -r requirements-sentiment.txt   # optional: FinBERT and/or Claude sentiment
python -m src.cli news                # fetch + score news for every holding
python -m src.cli news NVDA --why     # one ticker, with the LLM's reason per headline
python -m src.cli catalysts --moves   # next 30 days of events, with implied earnings moves
python -m src.cli options             # IV, realized vol, expected moves, earnings vs history
```

With no tickers, each command uses the latest snapshot's holdings (and option underlyings).

**News** comes from every provider you have set up, de-duplicated across them:

| Source | Key | What it adds |
|---|---|---|
| Yahoo Finance RSS | none | latest ~20 headlines per ticker |
| SEC EDGAR | none (set `SEC_USER_AGENT`) | 8-K (item codes decoded), 10-Q/10-K, Form 4 insider trades, 13D/G, S-3 |
| Finnhub | `FINNHUB_API_KEY` | company news with summaries |
| Alpha Vantage | `ALPHAVANTAGE_API_KEY` | articles with its own per-ticker sentiment and relevance (25 calls/day, capped per run) |

**Sentiment** gives each article one score from -1 to +1, using the best model available: Claude (`ANTHROPIC_API_KEY`), then local FinBERT, then Alpha Vantage's own score. Filings aren't scored. Claude reads all of a ticker's headlines in one request, judges the effect on that stock rather than the article's tone, and gives a one-line reason. Each article is only scored once per model. A ticker's read is a weighted average: newer articles count more (48h half-life), and so do relevant ones. Headlines that never mention the company, like Yahoo's market roundups, count for 10%.

**Catalysts:** earnings (with before/after-market timing and EPS estimate from Finnhub), ex-dividend dates, expiries of options you hold, tax lots turning long-term, and macro dates you list under `catalysts.macro_events` in `configs/settings.yaml`.

**Options** (from yfinance chains):
- Expected move to an expiry is the at-the-money straddle price.
- 30-day IV is interpolated across expiries, next to 30-day realized volatility.
- The earnings move isolates the event: the post-earnings straddle minus the variance of ordinary days. It's shown next to the stock's average actual move over recent reports.
- Each run stores that day's 30-day IV, so IV rank appears once 20+ days have built up. `run` does this every day.

News, scores and IV history live in the same SQLite file as the snapshots.

## Stage 3: Reports (done)

```bash
python -m src.cli snapshot          # today's holdings
python -m src.cli news              # fetch and score today's headlines
python -m src.cli report daily      # write reports/daily/YYYY-MM-DD.md
python -m src.cli report daily --print   # ...and show it in the terminal
python -m src.cli report weekly     # write reports/weekly/YYYY-Www.md
python -m src.cli report alerts     # what needs attention today, to reports/alerts/
```

The daily report only reads what's already stored, so it's fast and makes no news requests. The one exception is the Finnhub earnings calendar, used when a key is set. It covers:
- **Summary:** equity and cash, today's move, and the gain since the last snapshot from an earlier day, with deposits and withdrawals taken out.
- **Biggest movers:** the positions with the largest dollar impact. On the first snapshot this falls back to the move from the previous close.
- **Position changes:** positions opened, added to, trimmed or closed since the last snapshot.
- **News sentiment:** each holding's read from the last 36 hours, with the headline behind each bullish or bearish call.
- **Coming up:** catalysts in the next 7 days, plus the risk flags from Stage 1.

The weekly report has the same sections, measured against the last snapshot before this Monday (the end of last week). It shows the top 10 movers, a week of news and the next 14 days of catalysts.

**Alerts** cover what's new, not standing conditions:
- a 5%+ move today
- a holding at its 52-week high or low
- a position 20%+ below cost
- earnings within 2 days
- an option you hold expiring within 2 days
- clearly bearish news across 3+ articles
- an 8-K filed in the last day

Alerts in positions of 5%+ are marked "high". Thresholds are under `alerts` in settings.

Window sizes are under `reports` in `configs/settings.yaml`, with weekly overrides under `reports.weekly`. Reports are gitignored.

### Insider trades, earnings calls and macro

These use Alpha Vantage's free key (`ALPHAVANTAGE_API_KEY`, 25 calls a day). Its news endpoint now needs a paid plan, but these three still work for free:

```bash
python -m src.cli insiders               # open-market buys and large sales, last 90 days
python -m src.cli insiders --all         # every Form 4, including option exercises
python -m src.cli earnings-call NFLX     # a few bullets on the latest call
python -m src.cli macro                  # 10-year yield, Fed funds, CPI inflation
```

- **Insider trades:** only open-market **buys** of $25K+ and **sales** of $1M+ are shown. Option exercises, tax withholding and awards are paperwork and are skipped. A filing's many fills are merged into one trade per person per day. A buy that's newly filed is an alert, marked "high" in a 5%+ position. Large sales are "watch" alerts, since insiders sell for many reasons.
- **Earnings calls:** when Finnhub's calendar shows a holding reported in the last 7 days, the run fetches the transcript. Claude (Haiku, a fraction of a cent per call) summarizes it into 4–6 bullets: guidance, tone, risks and analyst pushback. If the transcript isn't out yet, the run retries the next day. A new summary is an alert and gets its own section in the daily report.
- **Macro:** the 10-year Treasury yield with its weekly and monthly change, the Fed funds rate, and CPI inflation year over year. This is shown in the daily and weekly reports.

`run` refreshes all three after the news step. Everything is stored, and each fetch is logged, so a second run on the same day spends no calls. A normal day uses about 10 calls: one per holding plus three for macro. Thresholds and limits are under `alphavantage`, `insiders` and `earnings_calls` in settings.

### Running it on a schedule

`run` does the whole day in one go: snapshot, news, Alpha Vantage extras, option IV readings (for IV rank), the daily report, the weekly report on Fridays, alerts and ideas. Then it sends a notification. When a notification goes out, its last line sums up the ideas (for example `Ideas: trim BIG; add TSM; buy $275 TSM`). Ideas never send one on their own: a trim that stands for weeks would otherwise ping you every day. Pass `--no-ideas` to skip them. If a step fails, the error is logged and the remaining steps carry on with stored data. The failure is included in the notification, and the command exits with code 1. It does nothing on weekends unless you pass `--force`.

```bash
python -m src.cli run                    # what the scheduled job runs
python -m src.cli run --force --no-snapshot --no-news --no-notify   # try it on stored data
python -m src.cli notify --test          # send a sample alert to your channels
python -m src.cli notify                 # send today's alerts from the latest snapshot
```

**Daily commit.** With `run.daily_commit` on, `run` writes that day's market odds to `journal/odds/<date>.md`, then commits and pushes only that file. This happens every day, weekends included, which keeps a GitHub contribution streak going. The odds are public Kalshi prices with nothing about your portfolio, so they're safe in a public repo. Anything else you have staged or changed is left out of the commit, though the push also sends any unpushed commits you have on `main`. It only commits on `main` (`run.commit_branch`), since commits on other branches don't count toward the streak. A failed push shows up in the notification like any other failed step.

To run it every day after the close, register a Windows scheduled task. On weekends it only does the daily commit:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\schedule.ps1 -Time 16:30   # local time
powershell -ExecutionPolicy Bypass -File scripts\schedule.ps1 -Remove
```

The task only runs while you're logged in. If the PC was asleep at the scheduled time, it runs on wake. Output is appended to `reports/logs/run.log`. The job reuses your saved Robinhood login, which it asks to last 30 days (`robinhood.session_days`; Robinhood may cap it). When the login expires, Robinhood sends a push to approve it in its app. The job waits 10 minutes (`robinhood.login_timeout_min`). If you don't approve in time, the snapshot step fails, the reports use the last snapshot, and you're notified. If your account has authenticator-app 2FA, put its secret in `ROBINHOOD_TOTP_SECRET` and no approval is ever needed.

**Notifications** go to the channels listed under `notify.channels` in settings:
- `desktop`: a Windows toast. No setup needed; this is the default.
- `ntfy`: push to your phone through [ntfy](https://ntfy.sh). Set `NTFY_TOPIC` to a long random name and subscribe to it in the ntfy app. Anyone who knows the topic name can read it, so make it hard to guess.
- `email`: over SMTP. For Gmail, set `SMTP_USERNAME` and an [app password](https://myaccount.google.com/apppasswords) as `SMTP_PASSWORD`.

Nothing is sent on a quiet day unless `notify.always` is true. Set `notify.min_level: high` to only hear about alerts in large positions.

## Stage 4: Ideas (done)

```bash
python -m src.cli ideas             # every stock holding, saved to reports/ideas/
python -m src.cli ideas TSM INTC    # just these, not saved
python -m src.cli ideas MSFT        # a ticker you don't own is scored like a watchlist one
python -m src.cli odds              # prediction market odds on rates, inflation and recession
```

Each holding gets **add**, **hold**, **trim** or **sell** from a points score, with every reason listed next to the points it added:

| Signal | Points |
| --- | ---: |
| Uptrend (price above 50-day above 200-day) / downtrend | +1 / -1 |
| RSI 30 or below / 70 or above | +0.5 / -0.5 |
| Mean analyst target 20%+ above the price / 5%+ below (3+ analysts) | +1 / -1 |
| Bullish / bearish news (3+ articles in the last 72 hours) | +0.5 / -0.5 |
| Open-market insider buying of $25K+ in the last 90 days | +1 |

A score of 2 or more is an add, -2 or less a trim, and -3 (every bearish signal at once) a sell. Position size overrides the score. Anything above `risk.max_position_weight` gets a trim, with the dollar amount that brings it back to the limit. Anything at 80% of the limit can't get an add.

Some things are deliberately left out of the score:
- **Your cost basis.** A stock doesn't know what you paid. Losses only show up as a tax note on a trim or sell, with the deductible amount and a wash-sale reminder.
- **Insider sales.** People sell for too many reasons to read anything into them.
- **Upcoming earnings** within 7 days, and gains lots turning long-term within 45 days. Both are notes on timing, not on direction.

Analyst targets lag the price. After a sharp selloff every holding can look 50%+ below target, and that signal stops telling holdings apart. Thresholds are under `ideas` in settings. ETFs are skipped.

### Watchlist

List tickers you don't own under `watchlist.tickers` in settings. Each one is looked up on yfinance and scored with the same points as a holding. A score of 2 or more is a **new long** (`ideas.buy_score`), -2 or less a **short** (`ideas.short_score`), and anything in between stays on the watchlist. Robinhood doesn't let you short stock, so a short is a note that a put is the way to act on it. With `watchlist.news` on, `news` and `run` fetch and score their headlines too. Insider buys rarely count for them: `run` only fetches insider trades for holdings, to stay within Alpha Vantage's daily limit.

### Cash

The saved report ends with a cash plan. It keeps `ideas.cash_reserve` (5% of equity) in cash and splits the rest across the add ideas and new longs in proportion to their scores. No buy takes a position past the add ceiling (80% of the size limit), and a new long starts at no more than `ideas.start_weight` (3% of equity). Cash a capped position can't take goes to the other adds, and anything left after that stays in cash. Buys under `ideas.min_buy` ($100) are dropped, and amounts are rounded down to whole dollars. With no add ideas the cash stays put; the plan won't force a pick. Proceeds from trims and sells aren't counted, so sell first and the next run plans that cash. `ideas TICKER ...` leaves the cash plan out.

### Options

After the cash plan, the report suggests options that fit the stock ideas. Prices come from yfinance chains at mid. The strike is picked by delta (Black-Scholes on each contract's own IV), which is roughly the chance the option ends in the money. The expiry is about a month out (21–50 days), ending before the next earnings when the chain allows it.

- **Covered calls** go on hold and trim ideas with at least 100 shares not already covered by a short call, at about 25 delta. Never on adds: you want more of those, so capping the upside works against you. Notes cover earnings before expiry, shares that would still be short-term if called away, and low IV rank (from the history `options` stores).
- **Cash-secured puts** go on adds and new longs at about 30 delta, one contract each, when the cash above the reserve covers the collateral. A put's note gives the net price if you're assigned, and whether assignment would take the position over the size limit. When the collateral is more than your cash, the report says so instead of leaving the idea out. Each put uses the same cash the plan would spend, so do one or the other.

Premiums under 5% a year are skipped. Settings are under `option_ideas`, and `ideas --no-options` skips the chain lookups.

### Market odds

The report ends with what prediction markets expect for the macro events that move stocks, from Kalshi's public market data (no account or key). By default it covers the next two Fed decisions, CPI, the unemployment rate, and recession. Add any Kalshi series ticker under `odds.series`. Each contract's price is read as a probability, using the bid/ask midpoint, or the last trade when the spread is wider than 20 cents.

- **Pick-one events** (the Fed cuts, holds or hikes) list every outcome at 5% or more.
- **Ladders** ("CPI above 3.4%?", at several strikes) are turned into the market's median and 80% range by finding where the odds cross 50%, 90% and 10%.

Each day's odds are stored, and the report notes moves of 5+ points since about a week ago (`odds.compare_days`). For ladders, a moved median. These are context, not a score signal: nothing in the ideas above changes with them. `ideas --no-odds` skips them.

## Roadmap
- Stages 1–4 are done. Ideas for later: score signals from the market odds (say, rate-sensitive holdings when a hike gets likelier), and options ideas for the shorts (buying puts).
