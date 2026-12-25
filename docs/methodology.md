# norn methodology

> **Status:** written during planning (2026-12-06). Phase A's methods in full;
> Phases B and C outlined, to be specified in their ADRs. Where an accepted ADR
> disagrees, the ADR governs and this document is corrected in the same pull request.
> Every number that changes an output is in [Appendix A](#appendix-a-version-1-parameters),
> named in the text by its configuration key (`ewma_lambda`).

## 1. What norn computes and what it does not

norn turns fafnir's point-in-time prices, rates and statements into four families of
numbers, each stamped with an origin (the close it was known at) and, for forecasts, a
horizon. It scores every forecast against what happened and against its benchmark (§9),
and diagnoses every fit (§10).

| Family | What | Levels | Model name |
|---|---|---|---|
| Realized estimates | trailing returns; close-to-close, EWMA, range-based and downside volatility | security, aggregate | none (definition-versioned) |
| Volatility forecasts | EWMA (benchmark), GARCH(1,1)-t, GJR(1,1)-skew-t, HAR-RV; 1–252 sessions; VaR and ES | security, aggregate, ETF proxy | `us_vol_v1` |
| Security-return benchmarks | James–Stein shrunk mean; CAPM-implied; 21–252 sessions, month-end, with a predictive standard deviation | security | `us_ret_v1` |
| Long horizon | volatility at 3, 5, 10 years; CMAs; bands; asset-class covariance; reverse-optimization cross-check | aggregate, asset class | `us_cma_v1` |

**What norn does not compute.** No security-level covariance: that is fu's (portable ADR
0058); norn's only covariances are between asset classes (§8.7) and, in Phase B, the term
structure F(h) of fu's factor covariance (§12). No alpha models: Phase A's return
forecasts are benchmarks, so that anything later claiming to forecast returns has
something honest to beat; below 21 sessions the stated excess-return forecast is zero
(§7.4). No macro forecasts: inflation and real growth are fixed, stated assumptions until
Phase C. No repair: a matrix that is not positive semi-definite, a failed fit, a short
window is refused or replaced only by the recorded fallback rule, and counted; nothing is
clipped, zero-filled or interpolated silently.

## 2. Conventions

### 2.1 The project's conventions

Copied from the master roadmap; this document repeats them and never redefines them.

| Item | Convention |
|---|---|
| Units | Decimal everywhere (0.012, never 1.2) |
| Returns | Total returns from fafnir's one definition (`panel_prices.total_return`). Models use **log** total returns, r = ln(1+R). Excess returns subtract ln(1 + `rf_return`) from `mart.fn_risk_free` |
| Origin | The close of session t. A forecast with origin t uses only data known at that close |
| Horizon | XNYS sessions: 1, 5, 21, 63, 126, 252; long horizons 3, 5, 10 years = 756, 1,260, 2,520 sessions |
| Target window | Sessions t+1 … t+h |
| Variance | Stored, per session, of log returns. A horizon's variance is the sum of its sessions' variances |
| Annualization | Volatility × √252 when shown. Returns annualized by compounding (geometric). CMAs report the geometric and arithmetic forms |
| Delisting | A delisting inside the window is part of the realized target, with fu's imputed return (Q11) |
| Provenance | Every forecast row is `live` (made on its origin's night) or `backfilled` (reconstructed later) |

### 2.2 Symbols

Defined once here and used with these meanings throughout.

| Symbol | Meaning |
|---|---|
| t, s, m | the origin session; a session; a calendar month (XNYS sessions only) |
| h, k, Y | a horizon in sessions; a step 1 … h in the target window; a horizon in years, h = 252·Y |
| n_s | `sessions_spanned` of the bar at s (1 for consecutive sessions) |
| R_s, r_s | `panel_prices.total_return` at s (simple, decimal); r_s = ln(1 + R_s) |
| ρ_s | ln(1 + `rf_return`_s), the session's log risk-free return |
| x_s | r_s − ∑ ρ over the n_s sessions the bar spans: the excess log return |
| O_s, H_s, L_s, C_s | adjusted open, high, low, close from `panel_bars` |
| σ²_{t+k\|t} | the conditional variance of x_{t+k} given information at the close of t |
| V_t(h) | ∑_{k=1}^{h} σ²_{t+k\|t}, the horizon's variance |
| ε_s, z_s | the GARCH residual x_s − μ and its standardized value ε_s / σ_s |
| ω, α, β, γ, μ; ν, ζ | GARCH-family parameters in decimal units; Student-t degrees of freedom and Hansen's skewness (`lambda` in arch) |
| κ | E[z²·1{z<0}], the asymmetry weight |
| φ, V_L | persistence α + β + γκ; the model's long-run variance ω / (1 − φ) |
| V̄ | the peer-shrunk long-run per-session variance (§6.10) |
| λ; a | an EWMA decay; a tail probability (0.05 or 0.01) |
| μ_Y, s²_Y | an expected annualized log return; the annualized variance of log returns |

### 2.3 Returns

- **Log total return** r_s = ln(1 + R_s), with R_s fafnir's `close_adj / previous
  close_adj − 1`. norn never rebuilds a return from prices and dividends.
- **Excess log return** x_s = r_s − ∑ ρ_j over the n_s sessions j the bar's return covers.
  `rf_return` is the simple return of a 91-day bill at the DTB3 rate published before the
  session, over the calendar days since the previous session (fafnir migration 0050). If
  `rf_return` is NULL, x_s is NULL, never r_s.
- **Cumulative** returns are sums of log returns, stored as such; the simple form exp(∑) −
  1 is derived on read.
- **Variance is of excess log returns** in every model and target. The risk-free return is
  known a session ahead; ignoring its variance changes a variance by about 10⁻⁴ relative,
  stated, not corrected.

### 2.4 Origin, target window, maturity

The origin is the close of session t; an input is usable at t only if dated on or before
t and knowable then (§3.5). The target window is sessions t+1 … t+h of the XNYS calendar,
traded or not. A target **matures** at the close of t+h and is read only by a scoring run
as of t+h or later with that session loaded (§9.2). A **month-end** is the last XNYS
session of a calendar month.

### 2.5 Variance per session and horizon aggregation

Each model stores σ²_{t+1|t} and implies σ²_{t+k|t} for k > 1 (§6); a horizon's variance
is V_t(h) = ∑_{k=1}^{h} σ²_{t+k|t}. The sum assumes serially uncorrelated daily excess
returns: an assumption, tested by Ljung–Box on z (§10) and stated (§14).

### 2.6 Annualization

Volatility: σ_ann(h) = √(252 · V_t(h)/h). Returns: an expected h-session log return M(h)
is annualized geometrically, exp(M(h) · 252/h) − 1, only for h ≥ 252; a return over less
than a year is never annualized.

### 2.7 Geometric and arithmetic forms (CMAs)

A CMA is computed as an expected annualized **log** return μ_Y and an annualized log
variance s²_Y = 252 · V_t(h)/h at h = 252·Y. Under the lognormal assumption that the
annual log return is N(μ_Y, s²_Y), norn reports the **geometric** form (the compound
growth rate, the median outcome) G_Y = exp(μ_Y) − 1 and the **arithmetic** form (the
expected one-year simple return) A_Y = exp(μ_Y + s²_Y/2) − 1. A ≈ G + s²/2 is their
first-order approximation; norn computes the exact forms and never the approximation. A
building block stated as a rate is converted to ln(1 + rate) before summing (§8.2).

## 3. Inputs and point-in-time rules

### 3.1 Reads

norn reads fafnir only through `duk`, only in `norn.data` (ADR 0006). Every read returns a
lineage block, copied into the manifest.

| Read | What norn takes | Notes |
|---|---|---|
| `panel_prices` | `total_return`, `prev_trade_date`, `sessions_spanned`, `close_raw`, `close_adj`, `volume`, `volume_factor`, `market_cap`, `mcap_known_from` | the one definition of return; market cap point in time |
| `panel_bars` (new, VM-A3, fafnir ADR 0041) | adjusted O, H, L, C on today's factors, `ohlc_degenerate` | for the range estimators and HAR's realized measure |
| `panel_rates` | `rf_return`, `rate_pct`, `vintage_date`, `days` | DTB3 per session, published before the session |
| `panel_treasury_rates` (`duk yc --as-of`) | DGS1MO–DGS30, each at its latest vintage on or before the origin | its lineage block added in fafnir 3.41.0 (fafnir#396); read since norn 0.23.0 |
| `panel_indicator_vintages` | DFII5, DFII7 and HQMCB7YR, every vintage available before the origin | the ETF classes' CMAs (§8.11); the series must be in fafnir's indicator registry and loaded, else the read is refused |
| `panel_universe` | first and last trade dates, delisting date, reason and event date, share-class role, the `*_current` attributes | lifecycle events carry their dates |
| `panel_attribute_snapshots` | instrument attributes point in time, from fafnir ADR 0030's first snapshot (2026) | before it, `*_current` (§11.4) |
| `panel_statements` | the SF1 items of §8.2, every version with `known_from`, `known_to` | joined as of each origin in memory |
| `panel_classification` | SIC intervals | sector aggregates only, gated on fafnir ADR 0028 (§4.4) |
| `factor_specific` (`duk factor specific`) | rows with `return_imputed` true: fu's imputed delisting return | targets only (§9.1), never an input to a forecast |
| `factor_models`, `factor_specific`, `factor_exposures`, `factor_covariance` | the version of fu's model in production, its one-day specific risk and specific return, a session's industry and style exposures, and the daily factor covariance made at that close | scored in the evaluation report (§9.9), never an input to a forecast |
| the XNYS calendar | sessions, month-ends, window ends | |

### 3.2 Valid one-session returns

A return is **valid one-session** when the bar exists, `total_return` is not NULL, n_s =
1, −1 < R_s ≤ `return_screen_upper` (5.0, fu's screen), the return is not the reversal
of a screened print, and `rf_return` is not NULL. A return above the screen is a data
error, a bad print. The next bar's return is computed from the same bad close, so it is
the print's **reversal** and is wrong too, though it usually falls inside the screen
(a +600% print reverses at about −86%). The pair is invalid: both are excluded
everywhere, flagged and counted as screened, and a cumulative window containing either
is refused (`screened_return`). A reversal that is NULL is missing, not counted twice;
the bar after a reversal is not touched, since its close is a good one. The rule is
`norn.universe.screen_pairs`, the one place the screen is applied *(decided by the owner
on 2026-12-07, norn#51; before it, the reversal passed as a valid return)*. A NULL
`rf_return` excludes the session wherever excess returns are used.

### 3.3 Gap returns (n_s > 1)

A return across a halt or a missing session is the return over n_s sessions, not a
one-session return. It is:

- **excluded** from every daily model's likelihood, from the daily filter's update (§6.4)
  and from every realized estimate built from daily returns or ranges (§5), each exclusion
  counted (`gap_returns`, `gap_sessions`);
- **included** in cumulative returns (§5.1, §7.1, the return targets of §9.1);
- in **variance targets**, excluded from the sum of squares, with the forecast restricted
  to the sessions the sum covers (§9.1);
- in **aggregates**, entered on the member's reopening session with its carried weight
  (§4.3), so the aggregate's return stays a one-session return.

A forecast within `gap_recent_sessions` (5) sessions after a gap return is flagged
`gap_recent`: the move across the gap did not update the state. A NULL `total_return`
(previous bar more than 400 days earlier) is missing, not a gap; a cumulative window that
needs it is refused (`return_missing`).

### 3.4 Halts, first bars, stale prices

A first bar has no return; history counts start there. Full-session halts are gap returns
(§3.3); intraday halts are invisible. More than `stale_run_max` (10) consecutive valid
returns exactly zero inside a fit window refuses the fit (`stale_input`, ADR 0005);
realized estimates are produced and flagged.

### 3.5 Point-in-time rules

| Input | Usable at origin t when |
|---|---|
| A bar and its return | trade date ≤ t |
| `rf_return` | its session ≤ t (its rate was published before the session) |
| A Treasury yield | its vintage date ≤ t (fafnir's `as_of` read) |
| Market cap | `mcap_known_from` ≤ t, as `panel_prices` already serves it |
| A statement value | `known_from` ≤ t < `known_to` (or `known_to` NULL) |
| A delisting | its event dates ≤ t, for membership; its return is a target, never an input |
| Classification | the interval containing t, with `knowledge_source = filed` (§4.4) |
| Fitted parameters | `training_end` ≤ t (ADR 0005) |
| A peer or cross-sectional statistic | computed at t from inputs usable at t |

Input DQ: an open error-level flag on a bar in a fit window or at the origin is carried
as `input_dq`, ids in lineage, never used to drop the row (memo Q4). The window is the
trailing 2,520 sessions to t, t included. A live run reads a flag as open at t when it
was detected before 09:30 New York on the day after t and not resolved before then; a
backfilled run reads today's queue with today's repaired bars (fafnir ADR 0042 §1), a
stated limitation (ADR 0006, amendment of 2026-12-11).

### 3.6 Bars

`panel_bars` serves adjusted O, H, L, C on today's factors, so a split or dividend leaves
the overnight ratio O_s/C_{s−1} clean, as it leaves the adjusted close. A bar has **no
range** (counted by cause) when `ohlc_degenerate` is true (open = high = low = close, as a
fund's NAV: `no_range`); when a price is ≤ 0, H_s < max(O_s, C_s) or L_s > min(O_s, C_s)
(`bad_range`); or when |ln(C_s / `close_adj`_s)| > `bar_match_tol` (10⁻⁹) against
`panel_prices`, or the bar has no `panel_bars` row (`bar_mismatch`: both reads must
describe the same bar). A degenerate bar of a security that is not a fund priced at NAV
(a stock's occasional one-trade bar) is **used as printed**, with its zero range, and
counted (ADR 0004 decision 3), unless the window refuses it (§5.4).

The overnight log return is defined from the total return, so that range and
close-to-close estimators describe one return: o_s = r_s − c_s, with intraday terms u_s =
ln(H_s/O_s), d_s = ln(L_s/O_s), c_s = ln(C_s/O_s). Range terms are of log total returns
(§2.3).

## 4. Coverage universe and aggregates

### 4.1 The coverage universe and eligibility

A security is **covered** at origin t when it is common stock, an ETF or a fund in
fafnir's coverage, has a bar on t, and t lies between its first and last bar (ADR 0004).
Its type is read from `panel_attribute_snapshots` from the first snapshot and from the
`*_current` attributes before (§11.4); the vendor categories mapped to each type are fixed
in configuration at VM-A4. Eligibility, in valid one-session returns since the first bar:

| Output | Requirement |
|---|---|
| A realized estimate over n sessions | `min_valid_fraction` (0.90) of the window's sessions valid |
| Trailing return over m months | a bar on or before the anchor (§5.1); no missing or screened return inside |
| EWMA forecast | 63 valid returns (`history_min_ewma_har`) |
| HAR | 63 valid returns and `har_min_obs` (40) usable rows per regression (§6.8) |
| GARCH-t, GJR-skew-t | 504 valid returns in the fit window (`history_min_garch`) |
| Security-return benchmarks | 252 sessions since the first bar and 12 monthly returns |

A security short of a requirement gets no value for that output, never one from a shorter
window, and the shortfall is counted by reason.

### 4.2 Aggregate members

Aggregates are of **common stock only** (ETFs and funds would double count and have no
market cap in fafnir). A member for session s is, at the close of s − 1, covered common
stock with `share_class_role = own` (the primary class carries the issuer's whole cap),
trading in USD, with point-in-time market cap > 0.

Made exact at A4-9 (`norn.aggregates`), where this paragraph was silent:

- *USD* is the bar's `panel_prices.currency` on s − 1 (`aggregate_currency`); *point-in-
  time market cap* is one with `mcap_known_from` ≤ the bar's date, and a read that serves
  a cap before it was known is refused (exit 3).
- A class that is not `own` (a secondary class with no cap of its own) is **not a
  member**: excluded and counted (`share_class_role`), never given a cap. This is the
  rule for a covered security with no market cap; no other is applied.
- A close whose return was **screened** (§3.2) is a bad print: its cap is not used, so the
  member is not a member on the next session (counted `screened_close`), and the print's
  reversal never enters the aggregate.
- `share_class_role` is read as `panel_universe` serves it today (§11.4), stated on every
  aggregate as a limitation.
- Every exclusion is counted by session and reason: `share_class_role`, `currency`,
  `no_market_cap`, `screened_close`, `carry_expired`, `delisted`.

### 4.3 Aggregate returns

- **The market** is cap-weighted over all members: R_{A,s} = ∑_i w_{i,s} R_{i,s}, w_{i,s}
  = MC_{i,s−1} / ∑_j MC_{j,s−1}.
- **A halted member** keeps its weight with its last price carried (zero return), and its
  gap return enters in full on the session it reopens: the index's own buy-and-hold
  return. It is carried for at most `halt_carry_max_days` (400 calendar days) after its
  last bar, then dropped (`carry_expired`); without a limit a security that stops
  trading with no recorded delisting would hold its weight for ever.
- **A member's screened or missing return** on s is excluded from that session's sum and
  the other members' weights renormalized, counted, never zero (§3.2–§3.3, by the one
  validity rule of the realized module).
- **A delisting is known** on its `delist_event_date`, or its `delisted_date` when no event
  date is recorded (§3.5). Until it is known, a member without a bar is a halted member;
  on the first session without a bar on which it is known, the member leaves.
- **Size buckets:** five, by count quintile of members' market cap at each month-end (ties
  by `security_id`; bucket 1 smallest), effective from the next session until the next
  month-end, cap-weighted within. Count quintiles put microcaps in buckets 1–2; NYSE
  breakpoints are not available point in time (exchange is `*_current`).
- **Aggregates have no range:** range estimators are refused for them (`no_range`), and
  HAR's measure is the squared return (§6.8).
- **A member that delists** gives two versions of each aggregate, because what is known at
  the origin and what is scored differ:
  - the **input aggregate**, for every estimate and forecast, is point in time: a member's
    last bar is its last return and its weight is then redistributed. The delisting
    return, known only later and only as fu's imputation, is not in it. This omits small
    cap-weighted delisting losses (§14), the price of keeping Phase A's inputs independent
    of fu (RV14);
  - the **target aggregate**, for scoring only, includes fu's `return_imputed` on fu's
    landing session with the member's carried weight; a window containing a delisting
    whose imputed return is not loaded is **pending** (ADR 0003, decision 11).

### 4.4 Sectors

SIC sector aggregates wait until fafnir ADR 0028's history is loaded and reviewed; a
configuration asking for them exits 3 and names the gate, and today's classification is
never used. The ADR that adds them decides `carried_back` intervals. Until then every peer
group (§6.10, §7) is the size bucket.

## 5. Realized estimates

Model-independent measurements at the close of t, with a `definition_version`, from
1999-01-04; each needs `min_valid_fraction` of its window valid, divisor n_v.

### 5.1 Trailing returns

For m ∈ {1, 3, 6, 12, 36, 60} months, the anchor a is the last session on or before t's
date minus m calendar months; the return is ∑ r over every bar in (a, t], gap returns
included, and the excess form subtracts ∑ ρ over (a, t]. Refused if the security has no
bar on or before a, or a return inside is missing or screened. Stored as cumulative log
returns; the annualized form exp(∑r · 12/m) − 1 exists only for m ≥ 12.

### 5.2 Close-to-close volatility

For n ∈ {21, 63, 252}: σ̂²_CC = (1/n_v) ∑ x_s² over the valid one-session returns among
the last n sessions. **Zero mean:** over these windows a daily mean of a few basis points
is far below its own standard error, and the zero-mean form is the one the forecasts and
targets use (RiskMetrics 1996).

### 5.3 EWMA volatility

σ²_{t+1} = λσ²_t + (1 − λ)x_t², zero mean, λ = `ewma_lambda` = 0.94 (RiskMetrics 1996).
Seeded at the 63rd valid return with the mean of x² over those 63; the seed's weight 63
sessions later is 0.94⁶³ ≈ 0.02. Carried unchanged across a gap (§6.4). The realized EWMA
estimate is this σ²_{t+1}, the same number as the EWMA forecast's state, published in the
realized family under its own window rule.

### 5.4 Range-based estimators

For n ∈ {21, 63}, over the window's valid one-session bars with a range, a stock's
one-trade bar included as printed (§3.6). Refused (`no_range`, counted, never zero) for a
fund priced at NAV, by its type on t (§4.1); for a window whose `ohlc_degenerate` bars
are more than `range_degenerate_max_share` (0.10) of its n sessions (ADR 0004 decision
3); and for fewer than `min_valid_fraction` of n such bars. Fewer than
`min_valid_fraction` of n valid one-session returns is a short window, as for §5.2.

- **Parkinson (1980):** σ̂²_P = (1/(4 ln 2 · n_v)) ∑ (ln(H_s/L_s))².
- **Garman–Klass (1980):** σ̂²_GK = (1/n_v) ∑ [½(ln(H_s/L_s))² − (2 ln 2 − 1) c_s²].
- **Rogers–Satchell (1991):** σ̂²_RS = (1/n_v) ∑ [u_s(u_s − c_s) + d_s(d_s − c_s)].
- **Yang–Zhang (2000):** σ̂²_YZ = σ̂²_o + k σ̂²_c + (1 − k) σ̂²_RS, with σ̂²_o = (1/(n_v −
  1)) ∑ (o_s − ō)², σ̂²_c = (1/(n_v − 1)) ∑ (c_s − c̄)² and k = 0.34/(1.34 + (n_v +
  1)/(n_v − 1)) (`yz_alpha` = 1.34); k = 0.139 at n_v = 21.

Parkinson, Garman–Klass and Rogers–Satchell measure the open-to-close session only and are
labelled so; Yang–Zhang adds the overnight term and is the one comparable with §5.2. All
are biased low by discrete sampling of the high and low (stated). Stored: Yang–Zhang and
Parkinson; the other two are components. One factor adjusts all four prices of a bar and
o_s comes from the total return, so split and ex-dividend days add no artificial overnight
jump.

### 5.5 Downside semideviation

For n ∈ {63, 252} (`semidev_windows`), target **zero excess return**: σ̂²_D = (1/n_v) ∑
min(x_s, 0)², divided by all valid observations (Sortino and van der Meer 1991).

## 6. Volatility forecasts

### 6.1 The models

| Series | Variance recursion | Innovation | Benchmark role |
|---|---|---|---|
| EWMA | σ²_{t+1} = λσ²_t + (1−λ)x_t² | Normal (for VaR) | **the benchmark** |
| GARCH(1,1)-t | σ²_{t+1} = ω + α ε_t² + β σ²_t | Student t, ν estimated | challenger |
| GJR(1,1)-skew-t | σ²_{t+1} = ω + (α + γ·1{ε_t<0}) ε_t² + β σ²_t | Hansen skewed t, ν and ζ estimated | challenger |
| HAR-RV | direct regressions, §6.8 | none | challenger |

### 6.2 EWMA

The state of §5.3; flat term structure, V_t(h) = hσ²_{t+1}. The benchmark is never capped
or blended: it is the square-root-of-time rule the challengers must beat.

### 6.3 Fitting GARCH-t and GJR-skew-t

- **Engine:** `arch`, pinned (ADR 0002): `ConstantMean`, `GARCH(p=1, o=0|1, q=1)`,
  `StudentsT` or `SkewStudent`, maximum likelihood. `arch` estimates parameters only; norn
  owns the filter, the state and every horizon.
- **Data:** the fit window's valid one-session excess returns in session order (§6.9).
  Removing gap, screened and missing returns concatenates the returns either side of a
  gap, for the fit only; norn's filter respects the gap (§6.4).
- **Mean: `ConstantMean`, estimated jointly**, rather than S2's demeaning: under t and
  skew-t errors the likelihood's location resists the outliers that dominate a sample
  mean; and the likelihood stays exact instead of treating an estimated mean as known.
  arima-garch v1.4.0 estimates no mean at ARIMA(0,0,0), so layer 2 of the cross-check
  hands `ag` the series less norn's μ̂ (ADR 0002, A4-13 amendment). μ enters ε_s = x_s − μ and is **never** a return forecast
  (§6.11, §7.4).
- **Scaling:** the optimizer sees y = 100·x; μ = μ₁₀₀/100, ω = ω₁₀₀/10⁴, the rest are
  scale-free; the stored log-likelihood is in decimal units, LL = LL₁₀₀ + T ln 100.
- **Initialization, arch's backcast:** ε²₀ = σ²₀ = b = ∑_{j<τ} w_j e_j², w_j ∝ 0.94^j
  normalized, τ = min(75, T), with e_j = x_j − x̄ the fit's returns about their **sample
  mean** (arch's starting value for `ConstantMean`), not about the fitted μ; GJR's
  asymmetric term starts at ½b. (arch 9.0.0, confirmed against the pin at VM-A4: `fit` and
  `fix` both compute b from the residuals at the mean model's starting value. Held by a
  test of norn's filter against `fix()`, and by layer 1 of the cross-check.) It moves
  long horizons materially near unit persistence (S2); §6.6 bounds that.
- **Constraints, arch's:** ω > 0, α ≥ 0, α + γ ≥ 0, β ≥ 0, α + ½γ + β < 1 (the symmetric
  weight ½, hence norn's own check of φ, §6.7); ν ∈ (2.05, 500) for t and (2.05, 300) for
  skew-t; ζ ∈ (−1, 1).
- **Determinism:** arch's own starting values, no warm start (a fit depends only on its
  window), at most `fit_maxiter` (1,000) iterations; byte-identical across runs (S2).
- **The optimizer** *(A4-18, norn#69)*: arch fits by SciPy's SLSQP on −LL₁₀₀ with
  forward-difference gradients. Two of SciPy's defaults made a fit one arbitrary point
  on a flat likelihood, so a rounding-level change to the returns moved ν̂ by up to 39%
  and changed 20 of the golden fixture's 1,572 fits' outcomes:
  - the gradient's step, √eps ≈ 1.5·10⁻⁸, is so small that the likelihood's rounding
    error swamps the difference in a direction the likelihood is flat in (ν above about
    50, φ near 1): SLSQP saw a zero gradient and stopped short of the maximum, by up to
    0.03 in LL. norn sets the step, `fit_grad_step`, to 10⁻⁶;
  - SLSQP stops when one step lowers −LL₁₀₀ by less than `ftol`. At SciPy's 10⁻⁶ it can
    stop early on a ridge; at 10⁻⁹ from arch's starting values it can instead cycle on a
    constraint's boundary to the iteration limit. So norn fits at `fit_ftol` (10⁻⁶) and
    then **refines**: a second fit from the first's solution at `fit_refine_ftol`
    (10⁻⁹), kept if it converged and its likelihood is no lower, else the first is
    kept. The refining fit starts from the solution put back inside arch's constraints
    and bounds (α, β, α + γ ≥ 0 and α + ½γ + β ≤ 1; it may lie a rounding error outside
    them), because arch would otherwise start from its own values, silently; a start
    arch still refuses is an error, not a fallback. The refinement costs about 38% more
    per fit (A4-18's measurement; `docs/performance-budgets.md`).

  `scripts/fit_stability.py` measures this on the golden fixture (§6.7).

### 6.4 The daily filter and the stored state

At each refit norn runs **its own** recursion with the accepted parameters from arch's
backcast b over the fit window, then forward one session a day until the next refit; the
state stored for origin t is σ²_{t+1|t}. A valid one-session return updates the state by
the model's recursion. A session without one (no bar, a gap or screened return) advances
it by its expectation, σ²_{s+1} = ω + φσ²_s (EWMA: unchanged). Layer 1 of the cross-check
holds this filter equal to arch's `fix()` on gap-free series to 10⁻¹⁰ relative (ADR 0002).

### 6.5 The asymmetry weight κ and the term structure

For a standardized innovation z (mean 0, variance 1), κ = E[z²·1{z<0}]; κ = ½ for any
symmetric distribution. Hansen's skewed t with (ν, ζ) has density

```text
f(z) = b c [1 + ((b z + A) / (1 − ζ))² / (ν − 2)]^(−(ν+1)/2)   for z < −A/b
f(z) = b c [1 + ((b z + A) / (1 + ζ))² / (ν − 2)]^(−(ν+1)/2)   for z ≥ −A/b
```

with c = Γ((ν+1)/2)/(√(π(ν−2)) Γ(ν/2)), A = 4ζc(ν−2)/(ν−1), b = √(1 + 3ζ² − A²). κ is
computed per fit by adaptive quadrature over (−∞, −A/b) and (−A/b, 0) to `kappa_tol`
(10⁻¹⁰) and stored with the parameters; tests check κ = ½ at ζ = 0 to 10⁻¹² and κ against
a seeded simulation of 10⁷ draws at skewed values. GARCH-t has γ = 0.

Since E_t[ε²_{t+j}·1{ε_{t+j}<0}] = κσ²_{t+j|t}, for k ≥ 2 σ²_{t+k|t} = ω + φσ²_{t+k−1|t}
with **φ = α + β + γκ**, and with V_L = ω/(1 − φ):

```text
σ²_{t+k|t} = V_L + φ^(k−1) (σ²_{t+1|t} − V_L)
V_t(h)     = h V_L + (σ²_{t+1|t} − V_L) (1 − φ^h) / (1 − φ)
```

This is the exact term structure **for h ≤ 63**. arch's analytic GJR forecast uses ½ in
place of κ and is not used (memo S1/S2). A deviation's half-life is ln ½/ln φ.

### 6.6 The persistence cap and the long-horizon blend (h > 63)

Near unit persistence V_L = ω/(1 − φ) is ill-conditioned: fits differing only in
initialization disagreed by up to 47% at 252 sessions in S2 (persistence 0.9917 against
0.9966). And one security's ten years say little about its long-run level. Above 63
sessions every challenger's term structure is therefore capped and blended, in a closed
form (derivable on read, fafnir ADR 0038) whose cumulative variance always increases with
h.

**Cap.** φ_d = min(φ, `phi_cap`), `phi_cap` = 0.995 (half-life 138 sessions). When it
binds, V_{L,d} = V̄ (§6.10) replaces V_L, and the row is flagged `persistence_capped`;
otherwise V_{L,d} = V_L.

**Blend.** For k > 63:

```text
σ²_{t+k} = (1 − w_k) m_k + w_k V̄                          k > 63
m_k      = V_{L,d} + φ_d^{k−1} (σ²_{t+1|t} − V_{L,d})
w_k      = 1 − δ^{k−63}                                     δ = blend_delta = 0.998
```

Each such session's variance is a convex combination of positive numbers, so V_t(h)
increases with h even where the cap makes the per-session rate jump at k = 64. With j = h
− 63 and V_t(63) from §6.5, uncapped:

```text
V_t(h) = V_t(63) + j V̄ + (V_{L,d} − V̄) · δ (1 − δ^j) / (1 − δ)
                 + (σ²_{t+1|t} − V_{L,d}) · δ φ_d^63 (1 − (δ φ_d)^j) / (1 − δ φ_d)
```

The weight on V̄ is 0.12 at k = 126, 0.32 at 252, 0.75 at 756, 0.91 at 1,260 and 0.99 at
2,520 (half-life 346 sessions).

**Why these numbers.** Up to 63 sessions the fitted model is untouched: the current state
dominates (φ^62 ≈ 0.73 even at the cap), and that is where conditional models earn their
keep. The cap takes persistence above 0.995 (S2's worst
case fitted 0.9966) out of the horizons where initialization gaps compound, and leaves
ordinary daily equity fits (about 0.97–0.99) alone. δ = 0.998 takes a third of each session's variance at one year,
three quarters at three years and nearly all at ten from the shrunk long-run level, as
cross-sectional pooling and slow mean reversion of volatility suggest. The values are a
priori; the pilot (G3) validates them walk-forward against the uncapped model and EWMA at
126 and 252 sessions, and they change only by a new model version (§11.2).

**Which rows.** Every challenger row, fallback rows included: a row carrying the EWMA
state has φ = 1, so above 63 it uses φ_d = `phi_cap` and V̄. The EWMA benchmark is never
capped or blended (§6.2). HAR, with no per-session path, is blended on its stored
cumulative horizons: V_t(h) = (1 − w̄_h) V_HAR(h) + w̄_h h V̄, with w̄_h = (1/h)
∑_{k=64}^{h} w_k. A daily origin uses the latest month-end's V̄.

### 6.7 Fit acceptance and the fallback rule

A fit is **accepted** only if every check passes. Reason codes are ADR 0005's closed list;
three conditions needed codes it lacked, proposed here (marked *) for ADR 0005 before
VM-A4, since an unknown condition is never mapped to the nearest code. `hessian` joined
the list at VM-A4 (ADR 0005, amendment); `singular_design` and `nonpositive_forecast`
joined it with HAR at A4-8 (ADR 0005, second amendment). The GARCH checks run in this order and the first that fails names the
reason: history; convergence; a finite likelihood and parameters; the bounds (ν, ζ, ω,
arch's sign constraints α ≥ 0, β ≥ 0, α + γ ≥ 0 within `constraint_tol`, and the ARCH
response); κ finite; stationarity under κ; the Hessian; the state finite. Anything else
is an error.

| Check | Fails when | Reason |
|---|---|---|
| History | fewer than 504 valid one-session returns in the window | `short_history` |
| Stale prices | §3.4 | `stale_input` |
| Convergence | arch's `convergence_flag` ≠ 0 | `not_converged` |
| Finite | a non-finite log-likelihood, parameter, κ or state | `non_finite` |
| Stationarity | φ = α + β + γκ ≥ 1 − `constraint_tol` (κ = ½ for t) | `nonstationary` |
| Degrees of freedom | ν̂ ≤ `nu_min_accept` = 2.10: within 0.05 of arch's bound 2.05, a boundary solution with barely a finite variance | `bound` |
| Skewness | \|ζ̂\| ≥ `zeta_max_accept` = 0.99 | `bound` |
| Intercept | ω̂ ≤ `omega_min` = 10⁻¹² (decimal units) | `bound` |
| Sign constraints | α̂ < 0, β̂ < 0 or α̂ + γ̂ < 0 by more than `constraint_tol` = 10⁻⁶ | `bound` |
| ARCH response | max(α̂, α̂ + γ̂) < `alpha_min_accept` = 10⁻⁴: no shock moves the variance | `bound` |
| Hessian | arch's parameter covariance (`robust`, arch's default) non-finite, not positive definite or not computable | `hessian` |

**Boundaries and cliffs** *(A4-18, norn#69)*. A check whose threshold sits where fits
pile up turns a rounding error into an outcome. Three did:

- SLSQP returns a solution on a constraint's boundary up to about 10⁻⁷ either side of
  it; arch's sign constraints were held exactly, so α̂ + γ̂ = −10⁻¹⁷ was `bound` and
  +10⁻¹⁷ accepted. They are held to `constraint_tol` (10⁻⁶): a fit outside by no more
  is on the boundary, and its parameters are put there (α and β at 0, γ at −α) before
  anything is filtered; norn's filter is checked against arch's variances at arch's own
  point.
- arch's α + ½γ + β ≤ 1 is held to the same precision, and for GARCH-t it is φ < 1, so
  φ = 1 ± 10⁻¹⁴ fell either side. φ within `constraint_tol` of 1 is on that boundary,
  an integrated model: `nonstationary`.
- A fit with **no ARCH response**, max(α̂, α̂ + γ̂) below `alpha_min_accept` (10⁻⁴), is
  `bound`. Its variance is the backcast's deterministic decay, β is not identified,
  and arch's variance bounds put a kink in the likelihood, so where SLSQP stops is
  arbitrary: on the golden fixture such a fit's 1% ES moved 0.8% under a rounding-level
  change. Such fits are α̂ = 0 or nearly; none on the fixture lies between 10⁻⁴ and
  10⁻³, so the threshold is not a new cliff. The owner chose this refusal over
  accepting those fits with their VaR and ES fragile to about 1% (2026-12-12).

**Fit stability**, the rule held by `scripts/fit_stability.py`: each golden fixture
fit's window refitted with every return multiplied by 1 + 2⁻⁵⁰u, u uniform on (−1, 1),
changes no fit's outcome and moves no forecast, σ_{t+1|t}, √V_t(21) or the one-session
1% VaR and ES, by more than **10⁻³ relative**. At A4-18, over five seeds (0 to 4): no outcome
changed, and the largest move was 3.3·10⁻⁴ (GJR-skew-t) and 1.2·10⁻⁴ (GARCH-t); before,
20 outcomes changed and the one-day variance forecast moved by up to 0.3%. ν̂ itself still moves by up to 3% where the likelihood is flat in it:
the data barely identify ν there, and what is served moves by little. ν, φ and the
log-likelihood are reported by the script, not held.

φ in (`phi_cap`, 1) is accepted and flagged (§6.6). An unaccepted refit follows ADR 0005:
(1) the previous accepted parameters, if at most `fallback_max_age_months` (3) old, are
carried forward and filtered; else (2) the EWMA state is served under the challenger's
series; else (3) no value. Rows under (1) or (2) carry `fallback`, the reason code, the
step and a reason string; rows under (3) are absent and counted under the refused refit's
code. The age in (1) is counted in calendar months, from the month of the carried
parameters' `training_end` to the month of the refused refit: parameters fitted at the end
of January are carried at the April refit and not at the May one *(made exact at
A4-10)*. A failure no check names (`UnknownFitFailure`, or any other exception from a fit)
is an error (exit 1), never a fallback. HAR's own cases are in §6.8.

The stale-price check (§3.4) runs second, after history: a refit whose fit window (the
most recent `fit_window_max` sessions to the refit origin) holds more than
`stale_run_max` (10) consecutive valid returns exactly zero is refused `stale_input` and
takes the steps above, for GARCH-t, GJR-skew-t and every HAR regression alike. The run
is counted among valid returns only (a session with no valid return breaks it), and a
run that began before the window counts only its sessions inside it. A window short of
history names `short_history`, not `stale_input`, because history is checked first: per
model, so HAR, which needs 63 valid returns, can be refused `stale_input` where GARCH,
which needs 504, is refused `short_history`, and a HAR horizon short of usable rows keeps
`short_history`. The fit is never called on a stale window
(`norn.realized.longest_zero_run`) *(built at A4-16, norn#56; ADR 0005, A4-16
amendment)*.

### 6.8 HAR-RV (Corsi 2009)

**Realized measure.** For a valid one-session bar with a range, RV_s = o_s² + GK_s, the
squared overnight return plus the Garman–Klass term GK_s = ½(ln(H_s/L_s))² − (2 ln 2 −
1)c_s². **One proxy per window:** the window uses x_s² throughout, flagged, for an
aggregate, for a fund (its type at the refit origin), and when more than
`har_degenerate_switch` (10%) of its valid one-session bars lack a range
(`ohlc_degenerate`, `bad_range` or `bar_mismatch`, §3.6); otherwise the range measure.
In a range window a stock's one-trade bar is used as printed, with its zero range (ADR
0004 decision 3), and a bar with a bad or mismatched range has **no** measure: refused
`no_range` and counted, never replaced by x², which would mix two proxies in one window.
The daily values between refits use their refit's proxy. *(Corrected at A4-8: this
paragraph said both "without a range, RV_s = x_s²" bar by bar and "one proxy per
window"; the second governs.)* **Regressors:** RV^(d)_s = RV_s, RV^(w)_s = mean of RV over
s−4 … s, RV^(m)_s = mean over s−21 … s, each over the sessions among its lags that have a
measure. A row is usable when it has its daily lag and misses at most
`har_lags_missing_max` (1) monthly lag; a session before the fit window counts as
missing. A **target** (1/h)∑RV_{s+k} is usable when ⌈`min_valid_fraction` · h⌉ of its h
sessions have a measure (the rule of every realized window, §4.1) and s + h ≤ the refit
origin.

**Direct regressions**, for h ∈ {1, 5, 21} (daily state) and {63, 126, 252} (month-end,
stored per fafnir ADR 0038), by OLS on the rows whose target window lies inside the fit
window:

```text
(1/h) ∑_{k=1..h} RV_{s+k} = b₀ + b_d RV^(d)_s + b_w RV^(w)_s + b_m RV^(m)_s + e_{s,h}
V_HAR(h) = h · (b̂₀ + b̂_d RV^(d)_t + b̂_w RV^(w)_t + b̂_m RV^(m)_t)
```

Coefficients are re-estimated at each month-end (§6.9) and held fixed between. Failures:
fewer than `history_min_ewma_har` (63) valid returns in the window (every horizon), or
fewer than `har_min_obs` (40) usable rows (that horizon) → no value (`short_history`);
X′X condition number above `har_cond_max` (10¹²) → §6.7's steps (1)–(2), reason
`singular_design`. The condition number is that of the design with each column scaled to
unit length: unscaled, decimal variances near 10⁻⁴ beside the column of ones put a
well-posed design above 10¹² by units alone *(made exact at A4-8)*. **A forecast ≤ 0 or
non-finite is never clipped**: that origin and horizon take the EWMA state, flagged
`nonpositive_forecast`. At a daily origin, a bar without a range in a range window is
refused `no_range`, and a row that cannot be formed (no valid return on the origin, or
more than `har_lags_missing_max` monthly lags missing) is refused `lags_missing`, a
HAR-local code that is not in ADR 0005's list. Both have no value and no fallback: the
row is absent and counted under its code. For `lags_missing` that is the most
conservative reading, built at A4-10; the alternative, the EWMA state under a new
fallback code, is named in ADR 0005's A4-10 amendment *(made exact at A4-10; confirmed by
the owner, 2026-12-08)*. A HAR refit refused `stale_input` (§6.7) takes §6.7's steps
(1)–(2), like `singular_design`. HAR has no distribution, so no VaR or ES in v1.

Q6 lets HAR start at 63 sessions; with 22 monthly lags and the first row allowed its one
missing lag, that window gives 42 rows at h = 1, 38 at h = 5 and 22 at h = 21, so
`har_min_obs` delays HAR at h = 5 to 65 sessions, at h = 21 to 81, and at h ≥ 63 until the
window supplies 40 rows. Stated, not hidden. *(Corrected at A4-8 from "about 41 and 21
rows" and "about 82 sessions".)*

### 6.9 Walk-forward schedule

GARCH-t, GJR-skew-t and HAR are **refit** at each month-end t_m on the most recent
`fit_window_max` (2,520) sessions ending at t_m, needing 504 valid returns; the fit serves
origin t_m itself (it uses nothing after it) and records `training_start` and
`training_end` = t_m. Origins t_m + 1 … t_{m+1} − 1 are **filtered daily** with fixed
parameters (§6.4). Before the first month-end with 504 valid returns, GARCH-family rows
are served by the fallback rule (`short_history`) from the EWMA state once it
exists. Forecast origins start 2001-01-02; earlier fits only supply state. A test asserts
`training_end ≤ origin` on every stored row (ADR 0005).

*(Made exact at A4-10.)* A month-end is read from the published XNYS calendar, so a month
whose last weekday is a holiday ends on the session before it (2024-03-28, before Good
Friday). The window is the `fit_window_max` sessions ending at t_m, whatever their
validity; a security's refits begin with its first bar. A run starting a security cold
replays the EWMA recursion from its first bar (or `realized_start`) and the refits of the
`fallback_max_age_months` month-ends before the one in force at its first origin, so its
first origins see the parameters a longer run would; inputs too short for that, or for a
refit's window, are refused (exit 3), never computed short. A run over [a, m], m a
month-end, hands its final state (EWMA, the GARCH filter state, the last accepted
parameters and HAR's coefficients) to a run over (m, b], and the two equal one run over
[a, b] exactly. HAR's stored month-end value at 63 sessions is V_HAR(63) as §6.8 defines
it, final since its §6.6 blend weight is zero. At 126 and 252 it is V_HAR(h) blended
toward the month-end's V̄ (§6.10); where V̄ is refused the value is absent, counted under
the refusal's code, never served unblended. The EWMA fallback (step 2) above 63 is capped
and blended toward the same V̄ *(made exact at A4-10; V̄ built at A4-15, norn#55)*.

### 6.10 The long-run anchor V̄ and its peer shrinkage

At each month-end t_m, per security, from the valid one-session excess log returns x of
its fit window (the refits', §6.9: the `fit_window_max` sessions ending at t_m):

- V^LR_i = (1/N_i) ∑ x_s², the own long-run variance (zero mean, as §5.2), from at least
  `history_min_lr` = 63 valid returns (the EWMA and HAR minimum; else `short_history`);
- k̂_i = ((1/N_i) ∑ x_s⁴)/(V^LR_i)², the sample kurtosis about the same zero mean, clamped
  to [3, 30], and v_i = (k̂_i − 1)/N_i, the delta-method sampling variance of ln V^LR_i;
- the peers are the members of the security's size bucket at the review of t_m (§4.3: the
  buckets that hold from t_m + 1, as known at the close of t_m) that have a V^LR, itself
  included. With at least `peer_min` = 5 of them, V^peer is the median of their V^LR **in
  levels** (the mean of the middle two for an even count) and τ² = max(0, Var(ln V^LR) −
  mean(v)) over them, Var the sample variance (divisor n − 1): the dispersion of true
  levels;
- ln V̄_i = (1 − s_i) ln V^LR_i + s_i ln V^peer, with the empirical-Bayes intensity s_i =
  v_i/(v_i + τ²) clamped to [`shrink_lr_min`, 1] = [0.20, 1] (τ² = 0 gives s_i = 1).

Shrinking in logs keeps V̄ positive and matches the median as centre. The floor 0.20 says
sampling error understates the error of a ten-year level used for ten years: regimes
change; the pilot validates it. A security outside every bucket (an ETF, a fund, a
secondary class, a stock that is not a member at the review) or in a bucket of fewer than
`peer_min` peers takes s_i = 0, V̄ = V^LR, flagged `no_peer`. Aggregates and asset-class
proxies have no peer and use an expanding window from their first return
(`lr_window_aggregate`), since their long horizons want all the history there is.

V̄ is **refused** — no value, counted under the code — when the window is short
(`short_history`), holds a stale price (`stale_input`, the refits' check of §6.7: its
V^LR is not the security's), or gives V^LR or k̂ that is not positive and finite
(`non_finite`). A refused security is nobody's peer. The peers are every bucket member,
walked or not: the run reads every member's window, and a member it cannot read stops the
run (exit 3), since a median over the members that happened to be read is not the
bucket's. A run that ends on t_m reads the review at t_m from the published calendar's
next session; nothing else is read past t_m. Sums are exact (`math.fsum`).

V̄, s_i and their inputs are set at each month-end refit, accepted or not, and stored
with its parameters in `security_param` (`long_run_var_shrunk`, norn ADR 0006): GARCH's
horizons above 63 are derived from it on read. The walk-forward result keeps them as
the `anchors` table, one row per security and month-end, refusals included
(`norn.volatility.longrun`) *(made exact at A4-15; `history_min_lr` and `peer_min`
confirmed by the owner, 2026-12-09)*.

### 6.11 VaR and ES

For a ∈ {0.05, 0.01}, losses positive in log-return units (simple form 1 − exp(−VaR) on
read). **Mean: zero excess** (§7.4), not the fitted μ, a ten-year average about as large
as its standard error. **Standardized constants**, stored per fit (fafnir ADR 0038): q_a
the a-quantile of z and e_a = −E[z | z ≤ q_a]:

- Normal (EWMA): q_a = Φ⁻¹(a); e_a = φ_N(Φ⁻¹(a))/a.
- Student t: with t_a = t_ν⁻¹(a) and density g_ν, q_a = √((ν−2)/ν) t_a and e_a =
  √((ν−2)/ν) · [g_ν(t_a)/a] · (ν + t_a²)/(ν − 1) (McNeil, Frey and Embrechts 2015).
- Hansen skew-t: q_a from the inverse distribution function; e_a = −(1/a) ∫ z f(z) dz over
  z ≤ q_a by quadrature (10⁻¹⁰), tested against the t form at ζ = 0.

**One day:** VaR_a = −(F_t(1) + q_a σ_{t+1|t}), ES_a = e_a σ_{t+1|t} − F_t(1), with F_t(h)
the risk-free log return over the horizon (§7.4). **Ten days, labelled an
approximation:** the same constants times √V_t(10), about F_t(10); it ignores the change of shape under
aggregation and is backtested as what it is (§9.4). Fallback rows take the Normal
constants, flagged.

## 7. Security-return benchmarks

`us_ret_v1`, month-end, h ∈ {21, 63, 126, 252}: the **expected cumulative log total
return** over t+1 … t+h, its excess form, and a predictive standard deviation. Both
methods are benchmarks (ADR 0003).

### 7.1 Monthly returns

A monthly log return sums the month's bar returns, gap returns included (assigned to the
month of the session they end on); the excess form subtracts the month's ∑ ρ; the simple
excess return is exp(∑ r) − exp(∑ ρ). A month with a missing or screened return is
missing. **Expected risk-free return over a window:** the DTB3 rate d_t in force for t
held flat, P_t = 1 − d_t/100 · 91/360 (fafnir's bill rule), F_t(h) = (date(t+h) − date(t))
· ln(1/P_t)/91 over calendar days.

*Made exact at A5-1 (norn#19):* a month counts only if it has a bar, every bar in it has
a summable return (none NULL or screened), every session in it has a ρ, and **the month
before it has a bar**. The last rule keeps a month to a month's return: a first bar's
month is partial (refused `short_history`), and after a halt through a whole month the
reopening gap return would carry two months, so that month and the next are both
missing. Each missing month is counted by its reason (`short_history`, `return_missing`,
`screened_return`), never filled. A month is listed only once the calendar shows its
last session; the windows of §7.2 and §7.3 are calendar months ending with the origin's,
so a missing month uses up its place in the window.

### 7.2 James–Stein shrunk mean

Over the last `js_window_months` (60) monthly excess log returns, at least 12: m̂_i, the
sample mean, and s²_i = σ̂²_i/T_i its sampling variance. Within the peer group p (size
bucket, common stock): m̄_p the equal-weighted mean of m̂_j and τ²_p = max(0, Var_p(m̂_j)
− mean_p(s²_j)). The heteroskedastic positive-part James–Stein form (Efron and Morris
1975) is

μ̂_i = m̄_p + (1 − B_i)(m̂_i − m̄_p), B_i = s²_i/(s²_i + τ²_p) clamped to
[`js_intensity_min`, `js_intensity_max`] = [0.50, 1.00] (τ²_p = 0 gives B_i = 1),

per month, and M_JS(h) = F_t(h) + μ̂_i · h·12/252, already a log expectation. The floor
means own history never carries more than half the weight: for a 30%-volatility stock over
60 months s_i is about 1.1% a month (13% a year), far above the dispersion of true means,
so B_i is near 1 almost always. The peer group is point in time but conditions on survival
through the window, which biases past means up (§14). **ETFs and funds** have no peer of
like securities in v1 (bond, equity, leveraged and commodity funds would shrink toward one
another): refused (`no_peer`); they get the CAPM-implied benchmark only.

*Made exact at A5-1:* σ̂²_i and Var_p take the divisor T − 1 and n − 1. The peers are the
members of the security's size bucket at the review of t (§4.3) that have an m̂, the
security included; a bucket with fewer than `peer_min` (5, as §6.10) of them gives its
members no value, refused `no_peer`, as does a common stock that is not a bucket member at
the review (a secondary class, or one excluded from the aggregates): an unshrunk mean
would break the floor on B_i.

### 7.3 CAPM-implied, with a Vasicek β

**β:** OLS of the monthly simple excess return on the input market aggregate's, over the
last `beta_window_months` (60) months, at least 12, giving β̂_i and se_i (simple returns,
because the CAPM is about expected simple returns). **Vasicek (1973):** β_i = (β̄/S² +
β̂_i/se²_i)/(1/S² + 1/se²_i), with β̄ and S² the equal-weighted mean and variance of β̂
across the cross-section at t, computed separately for common stock and for ETFs and funds
pooled. S² includes sampling noise, so the prior is a little wide; that is Vasicek's
practical form, stated.

**ERP:** from `us_cma_v1` at the same month-end, at `erp_cma_horizon` (3 years) in the
**ex-valuation** form (§8.2), with μ_m, s²_m the market's and μ_c cash's: ERP_a(h) =
exp((μ_m + s²_m/2) h/252) − exp(μ_c h/252). Ex-valuation because the valuation term exists
only from about 2014 and the benchmark must have one definition over the whole backfill.

**Expected log return.** E[1 + R_i(h)] = exp(F_t(h)) + β_i ERP_a(h), and under the
lognormal assumption M_CAPM(h) = ln(exp(F_t(h)) + β_i ERP_a(h)) − ½V_i(h), V_i(h) the
predictive variance (§7.5). The −½V term is not optional: for a 60%-volatility stock it is
−18% a year, and without it an arithmetic forecast would be scored against a log target. A
non-positive argument is refused (`non_finite`). `us_ret_v1` reads `us_vol_v1` and
`us_cma_v1`; its configuration names their versions and is hashed with them.

*Made exact at A5-1:* the OLS has an intercept; its months are those of the window in
which both returns are valid, at least 12; se²_i = (SSR/(T − 2))/∑(x − x̄)². The
Vasicek form is computed as β_i = β̄ + S²/(S² + se²_i) · (β̂_i − β̄), the same number, which
is defined when S² = 0 (β_i = β̄). β̄ and S² (divisor n − 1) are over the securities of
the cross-section with a β̂ at t; one with fewer than `peer_min` (5) gives its members no
value (`no_peer`). A market whose monthly excess return does not vary over the window
refuses the β (`non_finite`).

**Refusals** (`norn.errors.ReturnRefusal`), per security, origin and horizon, each counted
and never a zero: `short_history` (under 252 sessions, or under 12 valid months),
`no_peer`, `non_finite`, `variance_missing` (§7.5's series serves no positive variance at
the origin and horizon: neither benchmark is stored without its standard deviation),
`rate_missing` (no DTB3 rate in force on t) and `erp_missing` (no `us_cma_v1` assumptions
at the month-end).

### 7.4 Short horizons: zero excess

Below 21 sessions the stated forecast of expected excess log return is **zero**, M(h) =
F_t(h): used as VaR's mean (§6.11) and as the baseline of R²_OS (§9.5), and not stored,
being determined by the risk-free rate.

### 7.5 Predictive standard deviation

sd_i(h) = √V_i(h) from `us_vol_v1`'s GARCH-t series as served (fallback rows included,
flagged; capped and blended above 63): a fixed source, so the benchmark does not change
when a promotion does. Parameter uncertainty in μ̂ and β is excluded; the interval is too
narrow by that amount, which coverage (§9.5) measures.

### 7.6 The return run

*Made exact with `us_ret_v1`'s run (norn#19, norn#29), `norn.ret_run`:*

- **No state.** The origins are the month-end sessions from the run's first date to its
  last, none before `forecast_origin_start`. Each reads the months its windows hold, none
  before `ret_history_start`, and the one before them (§7.1), so a run of one month gives, bit for bit, the rows a run of years gives at that month; a backfill is
  `norn compute --run-type backfill` over a range.
- **Two models' runs, read from their artifacts** and never recomputed: a run of
  `ret_variance_model` for V_i(h) and one of `ret_cma_model` for the ERP. Every origin
  must be in exactly one given run of each; an origin in none, or in two, refuses the
  run (exit 3), as does a run whose configuration is not its named version's. Each run
  read is in the manifest (`norn_run`: run id, manifest sha256, model, provenance) and so
  in the run id.
- **V_i(h)** is §6.6's sum from the run's stored state: the row's v₁, the parameters of
  the refit the row was filtered with (α + β = 1 and ω = 0 on the EWMA state), and above
  63 sessions the V̄ of **the origin's own month-end**, whether that month's refit was
  accepted or not. A carried fit's refit is found in any run given of that model; one in
  none, or in two with different parameters, refuses the run. A row with no v₁, or a
  horizon above 63 without a V̄, is `variance_missing`.
- **ERP_a(h)** from the `cma` rows of `ac_cma_building_block_exval` (US equity) and
  `ac_cma_cash` at the same origin and `erp_cma_horizon`: μ and s² as their
  `assumptions` hold them. Either absent: `erp_missing` for every security there.
- **The peers and the market** are §4.3's aggregates, built in the run with the variance
  model's bars, screen, coverage and aggregate rules, which come with its version; the
  bucket is the review of t itself.
- **The rows** go to `security_monthend`: M(h) as `exp_log_return`, √V(h) `pred_sd`, F(h)
  `rf_component`, and for the CAPM-implied return `beta` and ERP_a(h) `erp`. `variance` is
  null (it is another model's). `flags`' fallback bit and `input_dq` are the variance
  row's, whose fit window holds every month used here. Each value not made has no row and
  is counted by its reason, one per security, series, origin and horizon.

## 8. Capital market assumptions

`us_cma_v1`, month-end, Y ∈ {3, 5, 10}. Every CMA table lists the fixed assumptions as
assumptions, the classes absent at the origin, and each figure's components.

### 8.1 Classes and proxies

| Class | Proxy | Expected return in v1 |
|---|---|---|
| US equity | the input market aggregate (§4.3) | building blocks (§8.2) |
| US Treasuries, short / intermediate / long | constant-maturity buckets at `treasury_key_maturities` 2, 5 and 20 years, from the curve | yield and roll-down (§8.3) |
| Cash | DTB3 | path to a long-run level (§8.4) |
| International developed, emerging | one ETF each: EFA, EEM | the fund's payout yield, a stated growth per share and inflation (§8.11) |
| US core bonds, TIPS, US municipal bonds | one ETF each: AGG, TIP, MUB | the Treasury curve with a corporate spread; the real curve; a ratio of the Treasury curve, before tax (§8.11) |
| Commodities | one ETF: DBC | cash plus a stated excess (§8.11) |
| Investment-grade credit, high yield, REITs | one ETF each: LQD, HYG, IYR | **none**: outside the class list the owner agreed on 2026-12-25 |

The long bucket uses DGS20, not DGS30, because FRED's 30-year series has no values from
February 2002 to February 2006; VM-A5 confirms DGS20 is continuous from 1999 through `duk
yc`. Nothing is spliced: a class enters on its proxy's first bar plus warm-up and is
absent before. Every ETF class carries volatility, covariance and, where the reference
weights give it one, the reverse-optimization implied return (§8.8), labelled as implied,
never as a CMA. Investment-grade credit, high yield and REITs carry nothing else.

*Made exact at A5-2 (norn#20):*

- **The ETFs** are §8.1's candidates, confirmed through `duk` on 2026-12-13, by
  `security_id` and first bar: EFA 15973 (2001-08-17), EEM 16016 (2003-04-14), LQD 16013
  (2002-07-30), HYG 16052 (2007-04-11), TIP 16068 (2003-12-05), IYR 16231 (2000-06-19),
  DBC 16418 (2006-02-03); and, with the class list of 2026-12-25, AGG 15941 (2003-09-29)
  and MUB 15994 (2007-09-10). An ETF class is **present** from `class_warmup_sessions` (504)
  sessions after its proxy's first bar, the model's two years of warm-up (ADR 0004
  decision 10) and the history its GARCH volatility needs (§8.5), until its delisting is
  known (§4.3); before, it is absent (`not_listed`, `warm_up`), after it `delisted`.
- **DGS20** is continuous in fafnir from 1999-01-04, with no missing day (`duk yc`,
  2026-12-13). fafnir's DGS30 also has values from 2002 to 2006; the long bucket stays at
  20 years.
- **The curve as known at t** is, per tenor, the latest observation dated on or before t
  whose vintage is on or before t: usually t − 1's, since FRED publishes a day late. One
  older than `curve_max_age_days` (7 calendar days) is no curve. A bucket is present when
  that curve gives y_M and y_{M−1}, else `curve_missing`; cash when a DTB3 rate is in force
  on t, else `rate_missing`; US equity always.
- **Monthly returns** (for §8.5 and §8.7): equity and each ETF by §7.1's rule; cash ∑ ρ; a
  bucket by §8.3's par bond, its coupon y_M from the curve as known at the previous
  month-end and its price at y_{M−1/12} from the curve as known at this one. The dirty
  price is ∑_{j=0}^{2M−1} (c/2)·v^{2T−j} + v^{2T}, T = M − 1/12, v = 1/(1 + y/2); the month's
  log return is its logarithm, and at an unchanged yield it is ln(1 + y/2)/6, a month's
  carry. Every month without a return is counted by its reason, never filled.
- Every origin lists each class as present or absent, with the reason
  (`norn.errors.ClassAbsence`): the list every CMA table carries.

### 8.2 US equity: building blocks (Grinold and Kroner 2002)

Over the aggregate members (§4.2) at month-end t, statements as known at t:

| Block | Definition | SF1 line item (`ref.statement_line_item`) |
|---|---|---|
| Dividend yield DY_t | −∑ DIV_i / ∑ MC_i | `cash_flow.dividends_paid` (`ncfdiv`; outflow negative) |
| Net buyback yield NBY_t | −∑ NEI_i / ∑ MC_i | `cash_flow.net_equity_issuance` (`ncfcommon`; buyback negative) |
| Earnings, for EY | ∑ NI_i | `income.net_income_common` (`netinccmn`) |

DIV, NEI and NI are trailing-twelve-month sums of the four latest fiscal quarters known at
t, the latest ending at most `ttm_max_age_months` (15) before t: fu's written TTM rule,
re-implemented and checked against fu's at VM-A5. Non-USD reporters are excluded (no FX in
fafnir), counted. A block whose members with a value hold less than `cma_min_cap_coverage`
(0.90) of the members' cap is refused; numerator and denominator cover the same members.

**Fixed assumptions**, stated in every CMA table as assumptions, not data, set by the
owner at VM-A5, each change a new model version: π, inflation, `cma_inflation` = 0.025,
and g, real growth of **aggregate** earnings (the share count is in NBY),
`cma_real_growth` = 0.020, both confirmed by the owner on 2026-12-14.

**Valuation.** fafnir holds no CPI, so the earnings yield uses **nominal** ten-year
average earnings, scaled to the total-return index as in Jivraj and Shiller's total-return
CAPE (fafnir has total returns, not a price-only index): EY_m = ∑ NI / ∑ MC at month-end
m; e_m = EY_m · I_m, I the input market's total-return index; EY10_t = mean(e over the
last 120 month-ends) / I_t (`ey_window_months`); the long-run level EY*_t = exp(mean of ln
EY10 over all month-ends ≤ t), needing `ey_lr_min_months` (60) values; reversion linear in
logs over T_rev = `ey_reversion_years` (10): ln EY_T = ln EY10_t + min(1, Y/T_rev)(ln
EY*_t − ln EY10_t). The annualized term v_Y = (1/Y) ln(EY10_t / EY_T) = (min(1,
Y/T_rev)/Y) ln(EY10_t / EY*_t) is negative when the market is expensive.

```text
μ_Y = ln(1 + DY_t) − ln(1 − NBY_t) + ln(1 + g) + ln(1 + π) + v_Y
```

the Grinold–Kroner identity in logs, exact under constant yields, growth and share-count
change. Two totals are stored: **full** and **ex-valuation** (without v_Y). SF1 knowledge
starts about 1999, so EY10 exists from about 2009 and EY* from about 2014: before then the
full total is refused (`valuation_history_short`) and the ex-valuation total covers every
origin. EY* comes from at most one or two post-1999 regimes, and nominal averaging lags
current earnings by about five years of nominal growth; sharing the definition, the
long-run level cancels that bias only insofar as nominal growth was steady (§14). **Size
buckets** get their blocks and EY10 as descriptive estimates but **no total**: migration
between buckets makes a bucket's earnings growth unidentifiable, and an invented growth
per bucket would be a fudge.

### 8.3 Treasuries: yield and roll-down (an approximation)

For key maturity M, from the curve as known at t, interpolated linearly in maturity
between the DGS tenors present: y_M the bond-equivalent par yield, y_cc = 2 ln(1 + y_M/2),
D_M = (1/y_M)(1 − (1 + y_M/2)^{−2M}) the modified duration of a semiannual par bond, and
RD_M = D_M (y_M − y_{M−1}) the gain from ageing a year down an unchanged curve. μ_Y = y_cc
+ RD_M for every Y, **labelled an approximation**: static curve, no convexity, no change
of duration; the yield-only figure is shown beside it. **Monthly returns** (for volatility
and covariance): a par bond with coupon y_{M,m−1} repriced at month-end m at the
interpolated yield for maturity M − 1/12, semiannual discounting with fractional periods,
accrued coupon included; return = dirty price − 1 (after Swinkels 2019).

### 8.4 Cash

r₀ = ln(1/P_t) · 365/91 from the DTB3 rate in force at t (§7.1), reverting exponentially
to r_LR with time constant τ_c: μ_Y = r_LR + (r₀ − r_LR)(τ_c/Y)(1 − e^{−Y/τ_c}), with r_LR
= `cma_cash_long_run` = 0.030 and τ_c = `cma_cash_tau_years` = 2.0, both confirmed by the
owner on 2026-12-14. The matching-maturity DGS yield is shown beside it. Cash's monthly
return is ∏(1 + `rf_return`) − 1.

### 8.5 Long-horizon volatility

US equity and the ETF proxies: V_t(h) at 756, 1,260 and 2,520 sessions by §6.6, from the
GJR-skew-t series as served (fallback rows take φ_d = `phi_cap`), with V̄ over an
expanding window and no peer; at these horizons w_k ≥ 0.75, so the figure is mostly the
long-history variance with the current state decaying into it. Treasury buckets and cash:
12 × the sample variance of monthly log returns, expanding. s²_Y = 252 · V_t(h)/h. No
serial correlation over years is assumed (§14).

*Made exact at A5-5 (norn#23):*

- **The source** is `long_vol_source`, `us_vol_v1@1`'s `sec_vol_gjr_skewt`, fixed as
  `return_sd_source` is: its row at month-end t gives σ²_{t+1|t}, φ = α + β + γκ and ω of
  the parameters in force, and a fallback row φ = 1 and ω = 0. The cap, the blend and
  V̄'s minimum are that model version's (§6.6, §6.10), so in its hash; `us_cma_v1`'s
  configuration names the version and series.
- **V̄** is V^LR over every valid one-session excess log return from the proxy's first to
  t (`lr_window_aggregate`): no peer, so no shrinkage. For an aggregate it is the anchor
  its served row already holds; for an ETF it is not the served one, which is over the
  fit window. Fewer than `history_min_lr` returns (`short_history`), a stale price in the
  window (`stale_input`, §3.4) or a V^LR that is not positive and finite (`non_finite`)
  and there is no figure at t, listed by its code.
- **V_t(h)** at h = 252·Y for each Y in `cma_horizons` is §6.6's closed form, unchanged;
  s²_Y = 252·V_t(h)/h. A fallback row takes φ_d = `phi_cap` and V_{L,d} = V̄, and every
  figure says whether the row was a fallback and whether the cap bound.
- **A Treasury bucket and cash:** 12 × the sample variance, divisor n − 1, of the class's
  monthly log returns (§8.1's A5-2 note) from its first through t, a month without a
  return left out and never filled; fewer than `cov_min_months` (60) returns, the
  covariance's minimum and one number with it, and it is refused (`short_history`). The
  same s²_Y at every Y.
- **Labelled.** Every figure carries the label "track record; no claim of significance"
  (ADR 0003): it is scored by its record, not tested. The ratio to §8.7's diagonal is
  s²_Y over 12 × the class's monthly Ledoit–Wolf variance at the same origin, none when
  the matrix does not hold the class.

### 8.6 Geometric, arithmetic and bands

G_Y and A_Y per §2.7. **Bands**, two kinds, never merged: **outcome bands**, the quantiles
of the realized annualized geometric return if the CMA were exactly right under iid
lognormal returns, Q_p = exp(μ_Y + z_p s_Y/√Y) − 1 for p ∈ {0.05, 0.25, 0.75, 0.95}
(`cma_band_probs`: central 50% and 90%), which describe randomness, not uncertainty about
μ_Y; and **assumption bands**, the range of G_Y as π and g each move by
±`cma_assumption_band` (0.01) and the valuation term runs from none to full, with the
setting behind each end.

*Made exact at A5-3 (norn#21), the figures, forms and bands:*

- **Every figure is an annualized log return** μ_Y at Y ∈ `cma_horizons`, horizon 252·Y
  sessions. A rate is a log rate before it is summed (§2.7): ln(1 + π), ln(1 + g),
  ln(1 + DY_t), −ln(1 − NBY_t), and for cash r_LR = ln(1 + `cma_cash_long_run`), so r₀ and
  the level it reverts to are in one unit.
- **A Treasury bucket** takes y_M and y_{M−1} from the curve as known at t (§8.1's note),
  linear in maturity between the tenors present; a curve that gives neither is the
  bucket's absence (`curve_missing`). D_M at y_M = 0 is its limit M. y_cc + RD_M sums a log
  yield and a price gain, as written: part of the approximation, labelled. The figure
  lists y_M, y_{M−1}, D_M, y_cc and RD_M.
- **Cash's** matching DGS yield at Y years is shown as a log rate, 2 ln(1 + y/2), when the
  curve as known at t reaches Y; otherwise nothing is shown beside it.
- **Equity's** two totals share every block; the full total adds v_Y. Without EY10 or EY*
  only the ex-valuation total is made, and the full total's refusal
  (`valuation_history_short`, `norn.errors.CmaRefusal`) is listed. Each figure lists its
  blocks as log terms and states π and g as assumptions.
- **z_p** is the standard normal quantile, computed in the standard library
  (`statistics.NormalDist`), so the same on every CPU.
- **The assumption band** is the lowest and highest G_Y over every corner of π ± b, g ± b
  (b = `cma_assumption_band`) and the valuation term none or full. μ is monotone in each,
  so the low end is π − b, g − b and the valuation term if it is negative (none if
  positive), and the high end the opposite. Each end names its setting. Without EY10 or
  EY* the valuation term is none at both ends, and the band says so. It is equity's
  alone: cash and the buckets have no π or g.
- The arithmetic form and the outcome bands take s²_Y from §8.5 (made exact at A5-5).
- **The version in force** at t is §3.5's: `known_from` ≤ t < `known_to`, the latest
  `known_from`, then the highest `version_no`. fu reads the latest `known_from` ≤ t and
  never `known_to`; the two differ only for a version withdrawn without a successor.
- **The TTM** is fu's rule: the four latest quarters in force, when all have a value and
  each ends 60 to 120 days after the one before; else, or when it ends later, the latest
  fiscal year with a value; a missing quarter is never filled. A member then has none,
  counted by reason (`norn.errors.TtmExclusion`), when there is neither (`no_ttm`), when a
  value it sums is not in USD (`non_usd`) or when it ends more than
  `ttm_max_age_months` before t (`ttm_stale`, same day 15 months earlier). Checked against
  fu's `_ttm` at A5-3: all 4,320 cases of the golden fixture agree.
- **The members** at month-end t are the market's members for the next session as known
  at t's close, with their caps then: the size buckets' review (§4.3). A member's
  statements are read under its `statements_security_id`. Each block is refused at t
  (`cap_coverage`, or `no_members`) on its own; without DY or NBY there are no blocks at
  t.
- **The index** I is the input market's: its month is ∑ ln(1 + R_s) over the month's
  sessions, and none when a session has no return. EY10_t needs EY_m at every one of the
  last `ey_window_months` month-ends and the market's return in every month after the
  first of them through t; otherwise there is none (`valuation_history_short`), and a
  non-positive one is refused (`earnings_not_positive`). EY*_t averages ln EY10 over the
  month-ends on or before t that have one, at least `ey_lr_min_months` of them; the
  history starts at the first month-end the run's history holds, so a run computes it
  from the same first month every time.

### 8.7 Asset-class covariance

Over the classes present at t except cash (the risk-free asset), from monthly log total
returns, annualized ×12. A class with fewer than `cov_min_months` (60) returns is excluded
and listed; the window is common, from the latest inception among those included.

- **Ledoit–Wolf (2004), constant correlation, the benchmark (ADR 0003):** demeaned returns
  y, sample S (divisor T), mean sample correlation r̄, target f_ii = s_ii, f_ij = r̄√(s_ii
  s_jj); Σ̂_LW = δ*F + (1 − δ*)S, δ* = max(0, min(1, (π̂ − ρ̂)/(γ̂T))) with π̂ = ∑_{ij}
  (1/T)∑_t (y_it y_jt − s_ij)², γ̂ = ∑_{ij} (f_ij − s_ij)², ρ̂ = ∑_i π̂_ii + ∑_{i≠j}
  (r̄/2)(√(s_jj/s_ii) θ̂_ii,ij + √(s_ii/s_jj) θ̂_jj,ij), θ̂_ii,ij = (1/T)∑_t (y_it² −
  s_ii)(y_it y_jt − s_ij).
- **EWMA, the challenger:** finite-window and normalized, so no seed: Σ̂_E = ∑_{j<T} λ_m^j
  y_{t−j} y′_{t−j} / ∑_{j<T} λ_m^j, demeaned with the same weights, λ_m =
  `cov_ewma_lambda` = 0.97 (RiskMetrics monthly; half-life about 23 months).
- **PSD, refused not repaired:** in float64 the symmetrized matrix needs λ_min ≥
  −`psd_tol` · λ_max (10⁻¹²) and every variance > 0; otherwise it is refused for the
  origin, counted, never eigenvalue-clipped.

Its diagonal and §8.5's volatilities are different estimates; their ratio is reported.

*Made exact at A5-4 (norn#22):*

- **The window.** A present class other than cash with fewer than `cov_min_months` (60)
  monthly returns up to t is excluded (`short_history`). The window runs from the latest
  first return among the classes kept to t; a month in which any kept class has no return
  is dropped and counted, never filled. Fewer than `cov_min_months` months left, or no
  class kept, and no matrix is made at t (`short_window`, `no_class`), listed. A return
  after t is never read.
- **Ledoit–Wolf** is as written above, with r̄ the mean of the off-diagonal sample
  correlations. With one class, γ̂ = 0 and δ* = 0; a class whose returns do not vary over
  the window is refused as input (exit 3).
- **EWMA** weights the latest month 1 and each earlier one λ_m times the next, over the
  window's T months, normalized; the mean is the same weighted mean.
- **PSD is an invariant, not a data condition.** S and Σ̂_E are weighted Gram matrices and
  Σ̂_LW a convex combination of S and a PSD target, so a matrix that fails the check is a
  defect: the run stops with exit 4 rather than counting the origin as refused. The check
  also refuses a non-symmetric matrix and a variance that is not positive.
- **Units and layout.** The artifact holds the **monthly** covariance, as fafnir stores it
  (`forecast.asset_class_covariance`, annualized ×12 by its reader); the ×12 matrix is
  computed for §8.5's ratio and §8.8. The dataset `asset_class_covariance` is flat: one row
  per cell of the packed upper triangle, row-major in class order, (0,0), (0,1) … (0,n−1),
  (1,1) …, keyed by series (`ac_cov_lw`, `ac_cov_ewma`), origin and position, each row
  with its two class codes, the number of classes and months, the shrinkage δ* (LW only)
  and the smallest eigenvalue.

### 8.8 Reverse-optimization cross-check

Π = δ_RO Σ̂_LW w_ref, the annual arithmetic excess returns that make the reference weights
mean-variance optimal (Black and Litterman 1992; He and Litterman 1999). `ro_delta` (2.5)
and `ro_reference_weights` were confirmed by the owner on 2026-12-15: fafnir has no
asset-class market caps, so the weights are stated. Absent classes are dropped and the weights renormalized,
disclosed. Π is reported **beside** each class's A_Y − A_cash, never in its place, with
the CMA's own implied δ, (A_equity − A_cash)/s²_equity.

*Made exact at A5-5 (norn#23):*

- **Σ̂_LW** is §8.7's annualized matrix, 12 × the monthly one, at the same origin, over the
  classes it holds (cash never). The weights are the stated ones of those classes divided
  by their sum; every stated class the matrix does not hold, absent or excluded, is
  listed. `ro_reference_weights` names every class but cash once, each non-negative,
  summing to one (within 10⁻⁹).
- **Refused, never zero:** no Π at t when the matrix is refused (`no_covariance`, with its
  own reason) or the classes it holds all have weight zero (`no_reference_weight`)
  (`norn.errors.ReverseOptimizationRefusal`).
- **Beside, never instead.** Each class's row holds its weight, Π_i and, where it has a
  CMA at t and Y (US equity, the buckets), A_Y − A_cash; an ETF class's row holds Π_i
  alone. Every row and table is labelled implied, never a CMA, and names the stated
  weights. The CMA's δ uses equity's s²_Y from §8.5 at the same Y; without equity's or
  cash's A_Y there is none.

### 8.9 The trailing-history benchmark

ADR 0003 names the CMAs' and the long horizons' benchmark as each class's trailing
historical figures, a track record. At month-end t and Y ∈ `cma_horizons`, over the last
12·Y monthly log total returns of the class up to t (§8.1's months): μ_Y = 12 × their mean
and s²_Y = 12 × their sample variance (divisor n − 1). G_Y, A_Y, s_Y and the outcome bands
follow by §2.7 and §8.6 from the same μ_Y and s²_Y; there is no assumption band. Every
class present at t has one, the ETF classes included, which have no other CMA in v1.

*Made exact with A5-3's run (norn#21):*

- **The window** is the 12·Y month-ends ending at t. Fewer months from the class's first
  return to t (`short_history`) or a month in the window without a return
  (`missing_month`, `norn.errors.TrailingRefusal`) and there is no figure at t and Y,
  counted; a month is never filled and a shorter window never used. Nothing after t is
  read.
- **Labelled** a track record, with no claim of significance, as §8.5's figures are.

### 8.10 A CMA run

*Made exact with A5-3's run (norn#21), `norn.cma_run`:*

- **No state.** Every run reads the classes' history from `cma_history_start` (1999-03,
  so that 1999-01, `realized_start`'s month, is a complete month before the first), and
  its origins are the month-end sessions from its first date to its last, none before
  `forecast_origin_start`. A run of one month gives, bit for bit, the rows a run of years
  gives at that month; a backfill is one `norn compute --run-type backfill` over the
  range.
- **The walk.** §8.5's served states are the GJR-skew-t rows of `long_vol_source`'s
  configuration, walked in the run for the market, the five size buckets and the ETF
  proxies from a cold start at the first origin (`norn.walkforward`'s, which sees every
  refit a longer walk would have used at that origin). The ETFs are read as that model version's run
  reads them, so their rows are its rows; an aggregate (no bars, no fund) is covered
  from its first return. Until a `us_vol_v1` run walks the aggregates (ADR 0008's
  amendment of 2026-12-10) this walk is the only one, and nothing of it is written: its
  rows are the source's series, not this model's.
- **The datasets** (`norn.artifacts.datasets`): `cma`, one row per series, class, origin,
  horizon and statistic, G_Y as `exp_return_geo`, A_Y `exp_return_arith`, s_Y
  `volatility`, Q_p `outcome_p05` … `outcome_p95`, equity's band `assumption_low` and
  `assumption_high` on both its totals; each row's `assumptions` holds μ_Y, the
  components, the assumptions (source `assumption`), the figures beside, the variance
  it used (series, method, n, V̄, capped, fallback) and the classes absent at t with
  their reasons. A CMA's s²_Y is its own class's §8.5 figure (US equity's GJR-skew-t,
  a bucket's and cash's sample variance); without it only G_Y is stored.
  `aggregate_forecast` holds the long horizons, `level` `asset_class` or `aggregate`,
  `variance` V_t(h) = s²_Y · h/252 (fafnir's cumulative variance), `long_run_variance`
  V̄ and `blend_weight` 1 − δ^(h−63) for a GJR-skew-t figure, both null for a sample
  variance, `flags` bit 0 for a fallback row. `cma_implied` holds §8.8's Π per class
  the weights name, each origin; A_Y − A_cash and the CMA's δ are the reader's, from
  `cma` at the same origin and Y. `asset_class_covariance` is §8.7's.
- **input_dq** on a long horizon is the ETF proxy's own, from the DQ flags in its fit
  window, as a volatility run sets it; an aggregate's and a sample variance's rows carry false, stated
  in the manifest's limitations.
- **Counted.** A value not made has no row and is counted in the manifest's `refused`
  by its reason: one per series, class or aggregate, origin and horizon (equity without
  blocks counts both totals), a class absent at t once per origin, a covariance or
  cross-check refusal once per origin, an excluded class once per origin. `universe`
  is the classes present per origin.

### 8.11 The classes held through an ETF

*Added on 2026-12-25 (norn#95), when the owner agreed the class list and asked that the
CMAs reflect it. The classes are the owner's; the four stated numbers marked "proposed" in
Appendix A are not confirmed yet, and `us_cma_v1@1` is not published before they are.*

Each class takes one method, its own series, so a reader sees what a figure rests on. All
are annualized log returns μ_Y (§2.7), the same at every horizon but commodities', with
the class's own s²_Y (§8.5) for A_Y, s_Y and the outcome bands (§8.6). A fund's
distribution yield is **not** used for a bond class: it lags the market's by years, since
it pays the coupons of bonds bought before (on 2026-12-24 IEI's was about a point under
the 5-year Treasury's yield).

- **International developed and emerging equity** (`ac_cma_payout_growth`): μ_Y = ln(1 +
  PY_t) + ln(1 + g) + ln(1 + π).
  - PY_t is the proxy's payouts over the `payout_window_months` (36) calendar months to t,
    per year, over its raw close at t. Three years, because these funds pay twice a year
    or less, unevenly. A session's payout is read from the total return: P_{s−1} − P_s/(1 +
    R_s), in the terms of one of t's shares, which inverts fafnir's R_s = P_s/(P_{s−1} −
    D_s) − 1 exactly. The window must be led by a bar and hold every return, else
    `payout_history_short`; a negative total is refused (`payout_negative`): the returns and
    the prices disagree.
  - g is real growth **per share**, `cma_payout_real_growth`: 0.015 developed, 0.020
    emerging, the figures AQR uses for payout-based equity assumptions. It is not
    `cma_real_growth`, aggregate growth, which §8.2 pairs with a net buyback yield.
  - There is **no valuation term**: fafnir holds no foreign earnings. The figure's
    variant is `ex_valuation`, and it compares with US equity's ex-valuation total, not its
    full one. PY is after the fund's costs and withholding tax. Currency is not forecast:
    the figure is a US-dollar one only if exchange rates offset inflation differences.
  - Its band (§8.6) is the corners of π ± b and g ± b, valuation `none`.
- **TIPS** (`ac_cma_real_yield`): §8.3's y_cc + RD_M at M = 7 on the real par curve, plus
  ln(1 + π). The curve is DFII5 and DFII7, y_6 linear between them, on the latest day known
  at t with both, at most `real_yield_max_age_days` (14) old, else `real_yield_missing`.
- **US core bonds** (`ac_cma_credit_spread`): §8.3 at M = 7 on the Treasury par curve as
  known at t, y_7 and y_6 each raised by w · (y^corp − ȳ_7). y^corp is HQMCB7YR, the US
  Treasury's 7-year high-quality corporate yield, of its latest month known at t; ȳ_7 the
  mean 7-year Treasury yield **over that same month**, because the corporate figure is a
  monthly average; w = `core_spread_share` = 0.50, for a class about half in Treasuries
  and half in corporate and agency mortgage bonds, whose spreads are of the same order. An
  approximation, more than §8.3's: the corporate figure is a spot rate, agency spreads are
  not observed, prepayment and default losses are not taken off. The month must end at
  most `corporate_yield_max_age_days` (120) before t, else `corporate_yield_missing`.
- **US municipal bonds** (`ac_cma_yield_ratio`): §8.3 at M = 7 on the Treasury par curve
  times `municipal_yield_ratio` = 0.75. **The figure is before any tax and is the
  tax-exempt yield itself**: it is not grossed up to a taxable equivalent, so for a
  taxable account it compares with core bonds' return *after* tax. The ratio is stated
  because no free point-in-time municipal yield exists; it was about 0.68 at five years
  and 0.71 at ten in December 2026, 0.72 to 0.79 on average over ten years, and 0.80 to
  0.85 over the longer run.
- **Commodities** (`ac_cma_cash_excess`): 1 + A_Y = (1 + A_cash,Y)(1 + x), x =
  `commodity_excess_return` = 0. The assumption is on the **arithmetic** return: collateral
  earns the bill rate and the futures nothing expected beyond it. So μ_Y = μ_cash,Y +
  s²_cash,Y/2 + ln(1 + x) − s²_Y/2, and G_Y is under cash's by about half the variance.
  Without s²_Y or s²_cash,Y it is refused (`no_volatility`), without a cash CMA
  `cash_missing`. The proxy's fee is not taken off.

*What is known at t.* DFII5, DFII7 and HQMCB7YR are series of fafnir's indicator registry,
read by vintage as of t (`panel_indicator_vintages`): an observation is taken at its latest
vintage available **before** t, a day stricter than the Treasury curve's rule (§8.1). A core
or municipal figure whose Treasury curve lacks y_7 or y_6 is refused (`curve_short`). Every
refusal is counted per horizon. `ro_reference_weights` gives core and municipal bonds zero:
the Treasuries and credit in it are what core bonds hold.

## 9. Scoring and evaluation

### 9.1 Realized targets

For origin t and horizon h, from sessions t+1 … t+h:

- **Variance:** RV^sq = ∑ x² over the window's valid one-session returns, and the range
  proxy RV^rg = ∑ (o² + GK) where every such bar has a range (§6.8). Gap returns are
  excluded (§3.3), and the forecast is restricted to the same sessions: V^c = ∑_{k
  covered} σ²_{t+k|t}, or n_c V_HAR(h)/h. A window whose covered sessions are below
  `target_min_coverage` (0.90) of h is refused (`gap_in_window`), counted.
- **Return:** the cumulative log total return over the window, every bar's return
  including gaps, and its excess form.
- **A delisting in the window:** if the last bar falls inside it, fu's imputed return
  (`return_imputed`) is one more return, whatever its landing session, and nothing
  follows; for variance its square stands for the sessions after the last bar, which then
  count as covered. **Pending** until fu's value is loaded. A closing fund or ETF gets
  zero after its last bar; another uncovered security is refused, counted. Aggregates use
  the target aggregate (§4.3).
- **Long horizons:** the realized annualized log return over Y years and the realized
  volatility from monthly returns.

Made exact at A8-1 (`norn.realized.realized_targets`, `norn.aggregates.aggregate_targets`),
where this section was silent:

- *A delisting in the window* is a recorded `delisted_date` with the last bar in [t, t+h):
  the window holds the session after it. The last bar is `panel_universe.last_trade_date`,
  and `pending_target.delisting_date` is that bar. The type that decides the rule is the
  one on the last bar (§4.1's rule: the snapshot in force, else `*_current`): common stock
  is fu's, and is pending until fu's return is loaded; a fund or ETF gets zero; any other
  type is refused (`not_covered_by_fu`). norn's read of fu (`duk factor specific`, the
  `return_imputed` rows) cannot tell a fu run that is not loaded from one that does not
  hold the security, so a common stock without fu's return stays pending; fafnir's
  `forecast_pending_age` check reports the ones that wait too long (fafnir ADR 0042).
- *fu's return for the variance:* x = ln(1 + R) − ∑ρ over the window's sessions after the
  last bar, and x² stands for those sessions. With a NULL ρ among them they stay
  uncovered.
- *Each measure is refused on its own.* A security target with one measure refused
  is written with the other, and the refused one is null and counted by measure and
  reason. An aggregate target holds both values or neither (fafnir's `aggregate_target`).
  A request whose measures are both refused writes no row. The return is refused
  `screened_return` or `return_missing` when the window holds such a return (§5.1's rule
  for a cumulative window), and `no_bar_at_maturity` when t+h has no bar and no delisting
  is recorded: the window's end is not priced (a halt across t+h). An aggregate session
  with no contributing member refuses the return (`no_members`).
- *The target aggregate* puts fu's return R on fu's landing session D with the member's
  carried weight. If the member is still carried on D, R replaces its zero return,
  R_A + wR. If it has left, it rejoins for D alone at its carried cap MC,
  (S R_A + MC R)/(S + MC), with S the contributing cap. A window is pending while a
  member of its aggregate has its last bar in [t, t+h) and no return. Once the return is
  loaded, it enters on D, whether or not D is inside that window. A member is common
  stock, which fu covers, so ADR 0003 decision 11's refused member does not arise in
  Phase A.
- The return's excess form subtracts ∑ρ over the window's sessions. The artifact stores
  the total form (`realized_log_return`); a score run uses both.

### 9.2 Maturity and the pending rule

A target is built only by a `norn score` run with as-of ≥ t+h and t+h loaded (invariant 9;
earlier refuses, exit 4). Status `scored`, `pending` (re-examined by every later run;
accuracy recomputed when it resolves) or `refused` (with reason). Every accuracy row
carries the three counts; live and backfilled are never pooled.

### 9.3 Volatility measures

- **QLIKE** (Patton 2011): L_Q = RV/σ̂² − ln(RV/σ̂²) − 1, reported where RV > 0; model
  comparisons use L_Q′ = ln σ̂² + RV/σ̂², which differs by a term common to both models
  and exists at RV = 0. QLIKE and MSE = (RV − σ̂²)² are robust to proxy noise in Patton's
  sense; QLIKE is primary.
- **Mincer–Zarnowitz** (1969): RV = c₀ + c₁σ̂² + e, in levels and logs; HAC Wald test of
  c₀ = 0, c₁ = 1.
- **Bias statistic:** b = standard deviation of z = X(h)/√V(h) over non-overlapping
  origins, X(h) the window's cumulative excess log return; 1 ± √(2/T) (Menchero, Wang and
  Orr 2012).
- **Diebold–Mariano** (1995): per origin, the cross-sectional mean d̄_t of L_Q′(A) −
  L_Q′(B) over securities both models scored (absorbing cross-sectional correlation); DM =
  mean(d̄)/√(Ω̂_NW/T), Newey–West (1987) with Bartlett kernel and lag ℓ = max(ℓ_min,
  ⌊4(T/100)^{2/9}⌋) (Newey and West 1994), with the Harvey–Leybourne–Newbold (1997)
  correction and t_{T−1} critical values.
- **HAC lag floor ℓ_min** = the number of origin steps over which target windows overlap:
  h − 1 for daily origins, ⌈h/21⌉ − 1 for month-end origins. This is ADR 0007's "at least
  h − 1 lags" in units of the origin grid, passed explicitly (the generic layer has no
  default) and recorded.

### 9.4 VaR and ES backtests

Hits I_t = 1{X_{t+1} < −VaR_t}, N of T (ten-day on non-overlapping origins). **Kupiec
(1995):** LR_POF = −2 ln[(1−a)^{T−N} a^N] + 2 ln[(1−N/T)^{T−N}(N/T)^N] ~ χ²(1).
**Christoffersen (1998):** independence from the hit transition counts, χ²(1); conditional
coverage LR_POF + LR_ind, χ²(2). **ES, Acerbi–Székely Z2 (2014):** Z2 = ∑ X_{t+1} I_t/(T a
ES_t) + 1, zero under the null and negative when ES understates the tail; p-value
simulated under each origin's forecast distribution (`es_sim_draws` 10,000, seed
recorded). **PIT:** u_t = F_t(x_{t+1}); Kolmogorov–Smirnov against U(0,1); **Berkowitz
(2001):** y_t = Φ⁻¹(u_t), AR(1) y_t − μ = ϱ(y_{t−1} − μ) + e_t, LR of (μ, σ², ϱ) = (0, 1,
0), χ²(3).

Made exact at A8-4 (`norn.scoring`): VaR_t = −(F_t(1) + q_a σ_{t+1|t}) is about the
risk-free return, and F_t(1) is the session's ρ, so the hit X_{t+1} < −VaR_t is the
excess return x_{t+1} < q_a σ_{t+1|t}; the score run passes −q_a σ and the target's
excess form, and a target whose ρ is NULL has no hit (refused). q_a is the fit's for a
GARCH-family row filtered with its parameters, and the Normal quantile for EWMA and for
every fallback row (§6.11). A score run reads each row's σ²_{t+k|t} back from the run's
files: the state σ²_{t+1|t}, and for a GARCH-family row the parameters of the refit its
`__refit` names (§6.5's closed form, φ = α + β + γκ; φ = 1 for a row served from the
EWMA state); HAR's stored V(h) is spread evenly (§9.1's n_c V_HAR(h)/h). It scores the
horizons up to 63 sessions that the daily state determines; above 63 the blend needs
the month-end's V̄, and those horizons are scored on month-end origins (§9.6).

Made exact at A8-6 (`norn.evaluation.model`):

- *Ten days.* The same constants times √V_t(10), on every tenth session counted from the
  model's `forecast_origin_start`, so that no two windows of a series overlap whatever
  the months given. A transition is between two origins ten sessions apart. Its figures
  carry no threshold: they test a stated approximation (§6.11).
- *Z2* reads the excess return about the risk-free return, as the hit does, with
  ES_t = e_a √V_t(h), and is pooled over the cell's T forecasts scored.
- *Its p-value* is P(Z2 ≤ observed) over `es_sim_draws` histories. In a history each
  origin has one uniform draw u, and every forecast of that origin has the return
  F⁻¹(u) √V_t(h) under its own law. For one entity this is the simulation Acerbi and
  Székely describe. Over many securities it takes the cross-section as moving together:
  independent draws would treat 5,000 correlated returns as 5,000 observations, and find
  evidence that is not there. The p-value is therefore conservative. Kupiec's and
  Christoffersen's pool securities as independent, and are not.
- The draws are seeded by a fixed seed, the horizon and the origin, so a history is the
  same in every cell and run; the manifest states the draws and the seed. The tail of
  each law is computed at 65 points from 10⁻⁷a to a, and interpolated in ln u.

### 9.5 Return measures

On month-end origins, forecast M̂ and realized cumulative log return y:

- **R²_OS** (Campbell and Thompson 2008) = 1 − ∑(y − M̂)²/∑(y − M̂_base)², baseline
  stated: zero excess (§7.4) for each benchmark; the James–Stein benchmark for the
  CAPM-implied and for Phase B.
- **Clark–West (2007)**, baseline nested in the model: f = (y − M̂_base)² − [(y − M̂)² −
  (M̂_base − M̂)²], one-sided HAC t-test of mean f > 0; for a non-nested pair (CAPM
  against James–Stein) DM on squared errors beside it.
- **MSFE, MAE**; **IC and rank IC** (cross-sectional Pearson and Spearman of forecast and
  realized excess per origin), mean with a HAC t-statistic, and **decay** over the k-th
  following non-overlapping window, k = 1 … 4.
- **Hit rate** of the sign of excess, **Pesaran–Timmermann** (1992): PT = (P̂ −
  P*)/√(V̂(P̂) − V̂(P*)), P* = p_y p_x + (1 − p_y)(1 − p_x).
- **Interval coverage** of M̂ ± z·sd for z ∈ {1, 1.96} against 0.683 and 0.95.

Made exact at A8-6 (`norn.evaluation.returns`):

- M̂ is `exp_log_return`, sd `pred_sd` and M̂_base for zero excess `rf_component`, F(h),
  of the run's row; y is the realized cumulative log total return (§9.1). The excess of
  both is about F(h), known at the origin: the hit is sign(M̂ − F) = sign(y − F).
- *A test's observation is an origin*: the mean over its securities of f, or of the
  difference of squared errors, which absorbs their correlation as d̄_t does (§9.3). The
  lags are max(⌈h/21⌉ − 1, ⌊4(T/100)^{2/9}⌋). Zero excess is nested in both benchmarks
  and is judged by Clark–West; the James–Stein mean is not nested in the CAPM-implied
  return, and is judged by Diebold–Mariano.
- *R²_OS* pools the pairs both forecasts have. A month's accuracy rows hold it
  (`oos_r2_vs_zero_excess`, `oos_r2_vs_<series>`) with `msfe`, `mae`, `hit_rate`, `ic`,
  `rank_ic` and `interval_coverage_68|95`, and no test: a month has one origin. The
  report and the score run's whole-run statistics hold the tests.
- *IC* needs three securities at the origin and a forecast and a return that vary.
- *A month is whole with its month-end.* The slices are the variance model's (§7.6): its
  market, size buckets and screen.
- The IC's decay and the Pesaran–Timmermann test are not computed yet, and the run says
  so (`return_measures_partial`).

### 9.6 Long horizons

CMAs and 3–10-year volatility are scored on rolling month-end vintages: errors, mean error
and RMSE, with Newey–West (lag 12Y − 1) and Hansen–Hodrick (1980) errors **reported
without significance claims** (a ten-year target from 2001 has about two independent
observations by 2026), against the trailing figure over the previous Y years (or since
inception, labelled).

Made exact at A8-6 for the volatility models (`norn.scoring`): the horizons above 63
sessions, and HAR's stored 63, 126 and 252, are scored on month-end origins alone, where
the refit that gives V̄ is the origin's own. A challenger's σ²_{t+k|t} is §6.6's capped
and blended path, fallback rows included; a forecast whose V̄ was refused is not served
and is not scored; the EWMA benchmark stays flat; HAR's V(h) is spread evenly (§9.1).
Their accuracy rows hold the loss measures and no Diebold–Mariano row. The report states
each mean QLIKE′, the difference, and the windows that do not overlap,
⌈origins/⌈h/21⌉⌉, and gives no test, no verdict and no promotion result.

Made exact at A8-6 for the CMAs and the 3–10-year volatilities (`norn.cma_scoring`,
`norn.evaluation.track_record`):

- *The figures.* Annualized log returns μ_Y = ln(1 + G_Y) and annualized volatilities s_Y,
  √(252·V_t(h)/h) of a stored variance, of every class and, for the volatility, of every
  aggregate. A class's volatility is scored once, from its own series, not again from the
  CMAs' rows that repeat it.
- *Realized* are §8.9's figures at the month-end 12·Y months after t: 12 × the mean and
  the root of 12 × the sample variance of the window's monthly log total returns. So the
  forecast, its benchmark and the outcome are in one definition. A month without a
  return refuses both, counted by reason; none is filled.
- *Maturity.* 12·Y months end a few sessions from t + h. A figure is scored once both have
  closed; the later is its `matured_on`.
- *Delistings.* The market and the size buckets are the target aggregates (§4.3), and a
  window with a member's return missing is pending, US equity's with the market's. The
  aggregates are read past the windows' end by the longest carry of a halted member
  (`halt_carry_max_days`), or to the as-of if that is sooner, so that a member that left
  in a window is known to have. An ETF proxy that closed has zero in every month after its
  last bar's.
- *Errors* are realized − forecast. Per series, class or aggregate, horizon and provenance
  the report gives the mean error with both standard errors at 12·Y − 1 lags, the RMSE,
  and over the origins the trailing figure was scored at too, both RMSEs and the mean
  difference of the squared errors with its two. Hansen and Hodrick's is Newey and West's
  without the Bartlett weights; it can be negative, and there is then no standard error,
  as with no more vintages than lags. The vintages are taken in order of origin. The
  windows that do not overlap are ⌈origins/12Y⌉.
- *The benchmark* is the trailing figure over the whole previous Y years, as §8.9 made it
  exact: where there is none, the vintage is reported alone. A figure since inception is
  not made.
- *The aggregates' variance* is also scored as a volatility model's is, on daily returns:
  §9.3's measures of V_t(h) spread evenly over the window against §9.1's RV^sq, without
  a Diebold–Mariano row, for it has no benchmark.
- *Slices* are the row's input flag and fallback, where its dataset holds them (`cma` does
  not). There is no regime slice: an origin's regime says little of the ten years after
  it, and would split a record of about two independent windows.
- *Not scored:* the covariances and the reverse-optimization cross-check (§9.8).

### 9.7 Slices

- **Regime:** the input market's 63-session volatility at t (§5.2) ranked against its own
  history to t, expanding: **crisis** at or above the `regime_crisis_pctile` (0.80)
  quantile, **calm** below, **unclassified** with fewer than 252 values.
- **Size:** the bucket at t; `no_bucket` for ETFs and funds. **Liquidity:** month-end
  quintile of 63-session median dollar volume (`close_raw` × `volume`); `no_volume` for
  NAV-only funds. **Sector** once §4.4 allows.
- Also provenance, `input_dq` and fallback (with, without).

Grain: model × series × horizon × level × slice × month of origin, stored as aggregates,
never per forecast (ADR 0007).

Made exact at A8-3 (`norn.evaluation.model`), where §9.3–§9.7 left the stored grain open:

- *A cell* is series × horizon × level × entity (null when pooled over securities) ×
  slice × month of origin × provenance. The slices are `all`, `input_clean` /
  `input_flagged`, `fallback_without` / `fallback_with`, and regime, size and liquidity
  (below). Provenance is the forecast's, `live` or `backfilled`. Every row states `n` (the pairs its value uses),
  `n_pending` and `n_refused` (the cell's forecasts whose target is pending or refused
  for that measure), `n_flagged_input` (among the `n`) and `complete_through` (the
  latest maturity in the cell). A value that does not exist is null.
- *Variance measures per cell:* `qlike` (mean L_Q over RV > 0), `qlike_prime` (mean L_Q′),
  `mse_var`, and the pooled levels Mincer–Zarnowitz coefficients `mz_alpha`, `mz_beta`,
  `mz_r2` (no p-value is stored: the HAC Wald test is the report's, over origins). For a
  challenger, `dm_stat_vs_benchmark` and `dm_p_vs_benchmark`: DM over the cell's origins
  on d̄_t, one-sided (the challenger's loss lower), with ℓ = max(ℓ_min, ⌊4(T/100)^{2/9}⌋).
  The value is null when ℓ ≥ T, which makes a monthly DM at long daily horizons undefined.
  The report pools the months.
- *VaR per cell:* one-session VaR on daily origins, at each tail a: `var_hit_rate_95|99`,
  `kupiec_p_95|99`, and `christoffersen_p_95|99` (conditional coverage). For securities
  the transition counts are pooled over securities, and a transition is counted only
  between consecutive sessions of one security. The hit is r_{t+1} < −VaR_t, with r the
  log total return (VaR is about the risk-free log return, §6.11).

Made exact at A8-6 (`norn.slices`), where the regime, size and liquidity slices were open:

- *Regime.* σ̂²_CC,63 (§5.2) of the input market on every session from `realized_start`;
  the values up to and including t, with the 0.80 quantile by linear interpolation
  between order statistics: `regime_crisis` when t's value is at or above it,
  `regime_calm` below. `regime_unclassified` with fewer than 252 values, or when t has
  none. One regime for every forecast of t.
- *Size.* The bucket (§4.3) at the latest month-end review on or before t: at a month-end,
  that session's own review, known at its close. `size_1` (the smallest) to `size_5`;
  `no_bucket` for an ETF, a fund and any security that is not a member at that review.
- *Liquidity.* At the same review t_m, the median of `close_raw` × `volume` over the
  security's bars in the 63 sessions to t_m, which needs as many of them with a volume as
  a 63-session window needs valid returns (§4.1). Every security covered at t_m that has
  one is ranked, ETFs included, in count quintiles as the size buckets are (ties by
  `security_id`): `liquidity_1` (the least traded) to `liquidity_5`. `no_volume` for the
  rest, a median of zero included.
- An aggregate has a regime, and no size or liquidity slice.
- *The market's history.* The regime needs the market's return on every session since
  `realized_start`, about 45 s of computing a year of it, so it is made once into a file
  (`norn market-history`) and extended by the months completed since. A score run given no
  file makes no regime slices and states it (`regimes_not_sliced`). It depends on the
  universe, aggregates and realized configurations alone, and a file made under others is
  refused.

### 9.8 The promotion rule

The sample is every out-of-sample origin from 2001-01-02, as served (fallback rows
included; fit-only beside). A volatility challenger beats EWMA at a level and horizon when
(1) its mean QLIKE is lower; (2) the one-sided DM test rejects at `promote_alpha` (0.05);
(3) its mean QLIKE is lower in at least `promote_slice_share` (0.70) of the regime × size
cells (2 × 5 for securities, 2 for aggregates) with at least `promote_slice_min_origins`
(24) origin months; and (4) in no cell is it worse with one-sided DM p < 0.05. A return
model beats its baseline when R²_OS > 0 and Clark–West p < 0.05, with (3)–(4) on squared
error. Covariance and CMAs are reported, not tested (ADR 0003). The owner decides at G3
and G6; the rule is evidence, not a switch. These numbers are evaluation configuration,
outside the model hash.

Made exact at A8-5 (`norn report`, `norn.report`): the report tests the whole period, not
a pool of the monthly rows: the losses are recomputed from the runs month by month, and
for each challenger cell (series × horizon × level × entity × slice × provenance) the
per-origin mean differences d̄_t of L_Q′ over the forecasts both scored are kept, so the
test runs once over every origin of the period, with ℓ = max(ℓ_min, ⌊4(T/100)^{2/9}⌋).
Over the same pairs the difference of mean L_Q′ is the difference of mean QLIKE (L_Q −
L_Q′ is a function of RV alone), so condition (1) reads L_Q′, which exists at RV = 0 too.
A verdict is `beats` (conditions 1 and 2), `does_not_beat`, or `not_testable` (fewer
than two origins, ℓ ≥ T, or d̄_t that does not vary, as for fallback rows served from the
benchmark's state). `promote_alpha` is the report's `--alpha`, recorded in it.

Made exact at A8-6 (`norn.evaluation.model.promotion`): the cells of (3) and (4) are
crisis and calm by `size_1` … `size_5` for securities, crisis and calm for an aggregate; an
unclassified origin and a security without a bucket are in none. A cell votes when the
origins at which both forecasts were scored fall in at least 24 calendar months; (3) is
the share of the voting cells with a lower mean L_Q′, and (4) that no voting cell has a
higher mean with 1 − p < `promote_alpha`, p the cell's own one-sided test. The rule is
judged as served (slice `all`), per challenger, horizon, level, entity and provenance. The
result is `does_not_meet` when any condition fails, `not_evaluated` when none fails and one
cannot be judged (no test, no market history, no voting cell), else `meets`. A return
model is judged against each of its baselines apart: (1) is R²_OS > 0, (2) the baseline's
test (§9.5), and (3) and (4) read squared error, (4) by Diebold–Mariano.

### 9.9 fu's one-day risk forecasts

Read, never produced, and scored in a volatility model's evaluation report alone
(`norn.fu_risk`, `fu_risk` in the report; A8-6). At the close of t fu's model gives each
security it covers a specific risk s_t (daily), exposures x_t and a daily factor
covariance F_t. x is 1 on the market, 1 on the security's industry, and its final style
exposures.

- **The total variance**, x_t′F_t x_t + s_t², is the forecast of the return's variance as
  fu composes it. It is scored as a one-session volatility forecast is (§9.3): L_Q′
  against x²_{t+1}, beside the model's EWMA over the same origins and securities, with
  the one-sided Diebold–Mariano test over origins and the slices of §9.7.
  `fallback_with` holds fu's structural specific risks (a short own history).
- **The specific variance**, s_t², is a forecast of the specific part of the return
  alone, so against the squared total return it would be too low by the factor part for
  every security. It is compared with fu's own specific return on t + 1, e_{t+1}: the
  ratio ∑ e² / ∑ s², the bias statistic √mean(e²/s²), both 1 if the risk is right, and
  mean L_Q′. It has no benchmark, since EWMA forecasts the whole return, and no test.
- **What fu does not forecast is counted, never zero.** Of the security-origins with a
  matured one-session EWMA forecast, those without a fu forecast are counted by the
  first of: no row of fu's, out of its coverage, no specific risk, no exposures, no
  covariance made at that close (an older one is not used in its place). A forecast
  whose next session fu has not loaded, or has no specific return for, is counted too:
  a delisting is among the latter, since fu imputes the total return and no specific
  one, so the calibration leaves delistings out.
- **An absent run is reported.** The report states how many of its origins have a fu
  run, and that none has, or that no version is in production, when that is so.
- **The version** is the one in production, or the one `--fu-model` names. Its rows are
  each session's current run, and `duk` does not say when a run was made: `live` and
  `backfilled` are norn's forecast's provenance.

It is evidence on fu's model, not a condition of §9.8 for norn's: which risk forecast
serves which use is Phase B's to decide (§12).

## 10. Model-fit diagnostics

Per fit, in `norn.evaluation.model`, on z_s = ε_s/σ_s over the fit window: **Ljung–Box**
(1978) on z and z² at `lb_lags` {10, 22}, Q = T(T+2)∑_{j≤L} ρ̂_j²/(T − j) against χ²(L)
with no correction for estimated parameters (stated; autocorrelation in z also questions
§2.5); **ARCH-LM** (Engle 1982), T·R² of z² on 5 lags, χ²(5); **Engle–Ng** (1993) sign and
size bias, z² on 1{z_{s−1}<0}, 1{z_{s−1}<0}z_{s−1} and 1{z_{s−1}≥0}z_{s−1}, three t-tests
and the joint χ²(3); **KS** on the PIT of z; **parameter checks:** positivity, φ and
half-life ln ½/ln φ, ν > 2 (ν > 4 reported), |ζ|, convergence and iterations, and the
condition number of the correlation matrix of arch's parameter covariance. **Across
fits:** convergence and fallback rates by reason; distributions of φ, κ and ν; parameter
change between refits; HAR coefficient signs; the `persistence_capped` share;
term-structure consistency where stored and derived horizons coexist. **Nyblom** (1989):
deferred (ADR 0003).

Stored as aggregates by model × level × month (rejection rates, quantiles); per fit only
for aggregates and asset classes. Thresholds live in `DiagnosticsConfig`, outside the
model hash and inside the run id (ADR 0007), set at VM-A8 and reviewed at G3.

Made exact at A8-3 (`norn.evaluation.model.fit_diagnostics`):

- z is norn's filter from the fit's initial state over the fit window, evaluated at the
  valid sessions. A session without a valid return advances the filter by its
  expectation (§6.4) and gives no z. The PIT is the fitted law's F: the standardized t,
  or Hansen's skew-t in the closed form §6.5's quantile inverts.
- The month is the refit date, since refits fall on month-ends. Pooled rows have a null
  entity. The rows built are `n_fits`; `nonconverged_share` (of the fits the optimizer
  reported on); `fallback_share` and `fallback_share_<reason>`; `<test>_reject_share`
  at 5% for Ljung–Box on z and z² at each `lb_lags`, ARCH-LM, Engle–Ng's joint test (GJR)
  and KS on the PIT; `phi|kappa|nu_q05|q50|q95`; `persistence_capped_share`;
  `phi_change_median` (|Δφ| against each entity's previous accepted refit); and HAR's
  `har_negative_share_bd|bw|bm`. Aggregate fits also get their per-fit statistics. The
  rejection level (5%) is evaluation configuration (`FitDiagnosticsConfig`), outside the
  model hash.
- The test statistics: ARCH-LM is T·R² with T the regression's observations, T − L.
  Engle–Ng uses OLS standard errors. `term_structure_gap` is the largest
  |stored − derived|/derived where both exist.

## 11. Look-ahead controls

### 11.1 Nothing selected on the full sample

Orders, distributions, windows, λ, the cap and blend, the shrinkage floors and every CMA
assumption are fixed before any forecast is evaluated; no security's model is chosen by
its own full-history fit. Peer statistics, breakpoints, β priors, regime percentiles and
long-run levels are computed at each origin from inputs usable then (§3.5).

### 11.2 Changing a number after looking

The pilot (G3) is a look at out-of-sample results. If a hashed parameter changes after it,
that is a new model version whose pilot origins are labelled **in-sample** in every
accuracy report, and promotion (§9.8) is judged outside them.

### 11.3 The leakage test

For an origin t*, perturb every input dated after t*: returns and ranges, rates, curve
vintages, statement versions with `known_from` > t*, universe and delisting events, fu's
imputed returns. Every output with origin ≤ t* and every target whose window ends by t*
must be byte-identical; an injected look-ahead (a fit window ending at t* + 1) must fail
the test. A new input path joins the test in the same commit.

*(Built at A4-12, `tests/test_leakage.py`.)* t* is 2024-06-28 on the golden fixture, a
month-end refit with the attribute snapshots beginning on t* + 1 and two delistings after
it. Coverage, the realized estimates, the aggregates and the walk-forward are compared
table by table, each cut at the column that dates its rows; V̄ (§6.10) joins as the
walk-forward's `anchors`; the return run (§7.6) joins with the runs it reads, their rows
of a later origin or refit rewritten too; and the aggregates' own test holds the review at a run's last
month-end, read from t_m alone. A later row has its values
scaled, its flags flipped and its labels changed, and later lifecycle events move later
still. Three things are held, each with its reason in the test: identifiers and the
columns that tie a row to the calendar; the published XNYS schedule, from which a
month-end is read (§6.9); and the current-only attributes of §11.4. The injected
look-ahead keeps `training_end` at the origin, so the driver's own check (exit 4) cannot
see it and only the comparison can. Reads that no computing path makes yet (the curve,
statements, DQ flags, fu's delisting returns, classification) are held to their as-of
semantics at the reader. A statement version known after t* is not read as of t*, and a
reader joining on period end is caught. A path that starts making one of those reads
fails the test until its outputs join the comparison. No target exists before A8-1, so
"every target whose window ends by t*" joins with it.

### 11.4 Residual look-ahead, known and stated

Instrument type, fund flags, currency and exchange are current-only before fafnir ADR
0030's first snapshot (2026), so coverage and aggregate membership read today's values;
`share_class_role`, which decides aggregate membership (§4.2), is current-only throughout.
Prices are not bitemporal; pre-framework DQ flags are today's; risk-free vintages are
`estimated`; statement restatements before fafnir's 2026 SF1 backfill are dated to it;
fu's delisting return uses reasons recorded later, in targets only.

## 12. Phase B outline

Each item is **to be specified in its ADR at VM-B0**, once fu's M9 is loaded; nothing here
binds those ADRs.

- **F(h) (VM-B1):** per-factor EWMA and GARCH-family variances on fu's factor returns with
  §6.5–6.6's term structure, a correlation model (EWMA; DCC deferred), F(h) = D(h)^½ C
  D(h)^½ with C held over the horizon, PSD checked; benchmark fu's F × h.
- **Specific variance (VM-B2):** EWMA, GARCH and HAR on fu's specific returns, fu's
  structural fallback for short histories; s²(h) by §6.
- **Composed variance:** x′F(h)x + s²(h), fu's exposures at the origin held over the
  horizon (drift stated); primary only where it beats the univariate models (§9.8).
- **Factor premia and factor-implied returns (VM-B3):** per-factor premia (shrunk
  pure-factor means, or zero, by family), x′π(h), scored against §7 by R²_OS and
  Clark–West.
- **ETF look-through (VM-B5):** N-PORT units, refused below 95% covered weight, w′Dw plus
  a stated residual; returns-based exposures as cross-check and before 2019.

## 13. Phase C outline

Each a new version of `us_cma_v1` or `us_vol_v1`, read by vintage, in its own ADR:
**VM-C1** breakeven and survey inflation replace `cma_inflation`; **VM-C2** VIX as the
market's volatility benchmark (VIX² scaled to h, scored with its variance risk premium in
it) and as a HAR regressor; **VM-C3** real-growth inputs replace `cma_real_growth`.

## 14. Known limitations

**From the master roadmap:** prices are not bitemporal (live and backfilled accuracy
reported apart); DQ flags before the DQ framework are today's queue; risk-free vintages
are all `estimated`; delisting returns are fu's imputation, pending until loaded, and a
closing fund is assumed liquidated at NAV; fund attributes are point in time only from
2026; sector aggregates wait on fafnir ADR 0028; asset-class proxies start between 2001
and 2007, nothing is spliced and absent classes are listed; CMA inflation and real growth
are fixed until Phase C; long horizons are a track record without significance; ten-day
VaR and ES scale the one-day distribution; the reverse-optimization check uses stated
weights; NAV bars have no range; arima-garch has no GJR; no origin before 2001-01-02.

**Added by this methodology:** horizon aggregation assumes serially uncorrelated daily
returns, and long horizons no mean reversion over years (§2.5, §8.5); the input
aggregates omit delisting returns, which targets include (§4.3), read `share_class_role`
as of today, and drop a halted member after `halt_carry_max_days` (§4.2–§4.3); the fit concatenates
returns across gaps while the filter respects them (§6.3–6.4); arch's GJR stationarity
bound uses ½, so some fits it accepts fall back as non-stationary under κ (§6.7); three
range estimators omit the overnight move, all are biased low by discrete sampling, and
aggregates have none (§5.4); HAR is thin at short histories (§6.8); predictive standard
deviations exclude parameter uncertainty (§7.5); the CAPM's log conversion assumes
lognormal returns and Vasicek's prior is a little wide (§7.3); return benchmarks
condition on survival through their window (§7.2); in the building blocks,
`dividends_paid` includes preferred and other distributions, `net_equity_issuance`
misses stock-financed dilution and may include preferred (confirmed at VM-A5), non-USD
reporters are excluded, and the valuation term starts about 2014 with a long-run level
from a short post-1999, nominal history (§8.2); Treasuries assume a static curve, no
convexity and constant-maturity par yields, with a 20-year long bucket (§8.3); foreign
equity has no valuation term and no currency forecast, core bonds' spread is a stated
share of a corporate one with no loss taken off, municipal bonds are a stated ratio of
Treasuries before tax, commodities a stated excess over cash, and investment-grade
credit, high yield and REITs have no CMA (§8.11); variance
targets with gaps below 90% coverage are refused, slightly under-representing halted
securities, counted (§9.1).

## 15. References

- Acerbi, C. and Székely, B. (2014). Backtesting expected shortfall. *Risk*, December.
- AQR Capital Management. Capital market assumptions for major asset classes (annual). *Alternative Thinking*.
- Berkowitz, J. (2001). Testing density forecasts, with applications to risk management. *Journal of Business & Economic Statistics* 19(4), 465–474.
- Black, F. and Litterman, R. (1992). Global portfolio optimization. *Financial Analysts Journal* 48(5), 28–43.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics* 31(3), 307–327.
- Bollerslev, T. (1987). A conditionally heteroskedastic time series model for speculative prices and rates of return. *Review of Economics and Statistics* 69(3), 542–547.
- Campbell, J. Y. and Thompson, S. B. (2008). Predicting excess stock returns out of sample: can anything beat the historical average? *Review of Financial Studies* 21(4), 1509–1531.
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review* 39(4), 841–862.
- Clark, T. E. and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics* 138(1), 291–311.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics* 7(2), 174–196.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics* 13(3), 253–263.
- Efron, B. and Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. *Journal of the American Statistical Association* 70(350), 311–319.
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica* 50(4), 987–1007.
- Engle, R. F. and Ng, V. K. (1993). Measuring and testing the impact of news on volatility. *Journal of Finance* 48(5), 1749–1778.
- Garman, M. B. and Klass, M. J. (1980). On the estimation of security price volatilities from historical data. *Journal of Business* 53(1), 67–78.
- Glosten, L. R., Jagannathan, R. and Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance* 48(5), 1779–1801.
- Grinold, R. C. and Kroner, K. F. (2002). The equity risk premium: analyzing the long-run prospects for the stock market. *Investment Insights* 5(3), Barclays Global Investors.
- Hansen, B. E. (1994). Autoregressive conditional density estimation. *International Economic Review* 35(3), 705–730.
- Hansen, L. P. and Hodrick, R. J. (1980). Forward exchange rates as optimal predictors of future spot rates: an econometric analysis. *Journal of Political Economy* 88(5), 829–853.
- Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting* 13(2), 281–291.
- He, G. and Litterman, R. (1999). The intuition behind Black–Litterman model portfolios. Goldman Sachs Investment Management Research.
- James, W. and Stein, C. (1961). Estimation with quadratic loss. *Proceedings of the Fourth Berkeley Symposium on Mathematical Statistics and Probability* 1, 361–379.
- Jivraj, F. and Shiller, R. J. (2017). The many colours of CAPE. Yale International Center for Finance working paper.
- J.P. Morgan and Reuters (1996). *RiskMetrics — Technical Document*, 4th edition.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives* 3(2), 73–84.
- Ledoit, O. and Wolf, M. (2004). Honey, I shrunk the sample covariance matrix. *Journal of Portfolio Management* 30(4), 110–119.
- Ljung, G. M. and Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika* 65(2), 297–303.
- McNeil, A. J. and Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach. *Journal of Empirical Finance* 7(3–4), 271–300.
- McNeil, A. J., Frey, R. and Embrechts, P. (2015). *Quantitative Risk Management: Concepts, Techniques and Tools*, revised edition. Princeton University Press.
- Menchero, J., Wang, J. and Orr, D. J. (2012). Improving risk forecasts for optimized portfolios. *Financial Analysts Journal* 68(3), 40–50.
- Mincer, J. and Zarnowitz, V. (1969). The evaluation of economic forecasts. In J. Mincer (ed.), *Economic Forecasts and Expectations*, NBER, 3–46.
- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3), 703–708.
- Newey, W. K. and West, K. D. (1994). Automatic lag selection in covariance matrix estimation. *Review of Economic Studies* 61(4), 631–653.
- Nyblom, J. (1989). Testing for the constancy of parameters over time. *Journal of the American Statistical Association* 84(405), 223–230.
- Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business* 53(1), 61–65.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics* 160(1), 246–256.
- Pesaran, M. H. and Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business & Economic Statistics* 10(4), 461–465.
- Rogers, L. C. G. and Satchell, S. E. (1991). Estimating variance from high, low and closing prices. *Annals of Applied Probability* 1(4), 504–512.
- Sheppard, K. *arch*: ARCH models and other tools for financial econometrics in Python. Software; the version is pinned by ADR 0002 (9.0.0 in spikes S1/S2).
- Sortino, F. A. and van der Meer, R. (1991). Downside risk. *Journal of Portfolio Management* 17(4), 27–31.
- Swinkels, L. (2019). Treasury bond return data starting in 1962. *Data* 4(3), 91.
- Vasicek, O. A. (1973). A note on using cross-sectional information in Bayesian estimation of security betas. *Journal of Finance* 28(5), 1233–1239.
- Yang, D. and Zhang, Q. (2000). Drift-independent volatility estimation based on high, low, open, and close prices. *Journal of Business* 73(3), 477–491.

## Appendix A: Version-1 parameters

The contents of each model's configuration. **Scope:** `def` — a realized-estimate or
target definition (`definition_version`); `vol`, `ret`, `cma` — in the hash of
`us_vol_v1`, `us_ret_v1`, `us_cma_v1`; `eval` — evaluation configuration, outside every
model hash. A change to any `def` or model-scoped value is a new definition or model
version (ADR 0008). No value is a placeholder any more: the last ones, set by the owner
at VM-A5, were confirmed by 2026-12-15.

| Name | Value | Scope | Where used | Rationale |
|---|---|---|---|---|
| `calendar` | XNYS | all | §2 | the master's convention |
| `sessions_per_year` | 252 | all | §2.6 | the master's convention |
| `realized_start` | 1999-01-04 | def | §5 | first panel and rate session (Q6) |
| `forecast_origin_start` | 2001-01-02 | vol, ret, cma | §6.9 | survivorship floor plus two years' warm-up (Q6) |
| `return_screen_upper` | 5.0 | def, vol, ret | §3.2 | fu's screen; one rule across the ecosystem |
| `min_valid_fraction` | 0.90 | def | §4.1, §5 | refuse a window mostly missing rather than estimate from scraps |
| `stale_run_max` | 10 sessions | vol | §3.4 | ten exact zero returns in a row is a stale price, not a quiet stock |
| `gap_recent_sessions` | 5 | vol | §3.3 | a week after a gap the unseen move may still matter |
| `trailing_return_months` | 1, 3, 6, 12, 36, 60 | def | §5.1 | the catalog |
| `cc_vol_windows` | 21, 63, 252 | def | §5.2 | the catalog |
| `range_vol_windows` | 21, 63 | def | §5.4 | the catalog |
| `semidev_windows` | 63, 252 | def | §5.5 | the catalog leaves windows open; one quarter and one year |
| `ewma_lambda` | 0.94 | def, vol | §5.3, §6.2 | RiskMetrics daily; the catalog's value |
| `ewma_seed_n` | 63 | def, vol | §5.3 | the EWMA history floor (Q6) |
| `yz_alpha` | 1.34 | def | §5.4 | Yang–Zhang's k = 0.34/(α + (n+1)/(n−1)), i.e. (α − 1)/(α + (n+1)/(n−1)) |
| `range_degenerate_max_share` | 0.10 | def | §3.6, §5.4 | ADR 0004 decision 3's limit, named at A4-4: 1 − `min_valid_fraction`, and `har_degenerate_switch`'s value, as the ADR applies the same rule to HAR; confirmed by the owner, 2026-12-07 |
| `bar_match_tol` | 10⁻⁹ | def | §3.6 | both reads describe one bar; the text's number, named at A4-4; confirmed by the owner, 2026-12-07 |
| `history_min_ewma_har` | 63 | vol | §4.1, §6.8 | Q6 |
| `history_min_garch` | 504 | vol | §4.1, §6.9 | Q6, Q8 |
| `history_min_returns` | 252 sessions, 12 months | ret | §4.1, §7 | ADR 0004 |
| `fit_window_max` | 2,520 sessions | vol | §6.9 | Q8 |
| `refit_schedule` | each month-end | vol | §6.9 | Q8 |
| `arch_version` | pinned by ADR 0002 | vol | §6.3 | determinism; an upgrade may be a new version |
| `garch_mean` | ConstantMean, joint | vol | §6.3 | §6.3's reasons |
| `fit_scale` | 100 | vol | §6.3 | optimizer conditioning; converted back exactly |
| `backcast` | arch's: 75 residuals about the sample mean, weights 0.94^j | vol | §6.3 | as used in the likelihood; confirmed against arch 9.0.0 at VM-A4 |
| `fit_maxiter` | 1,000 | vol | §6.3 | ample against S4's 0.2–0.4% non-convergence; confirmed at VM-A4 |
| `fit_ftol` | 10⁻⁶ | vol | §6.3 | SLSQP's stopping tolerance on −LL₁₀₀, SciPy's default; robust from arch's starting values (A4-18) |
| `fit_refine_ftol` | 10⁻⁹ | vol | §6.3 | the refining fit's: on to the maximum where the first stopped on a ridge (A4-18) |
| `fit_grad_step` | 10⁻⁶ | vol | §6.3 | the gradient's forward-difference step; SciPy's √eps is below the likelihood's rounding noise (A4-18) |
| `constraint_tol` | 10⁻⁶ | vol | §6.7 | SLSQP holds arch's constraints to about 10⁻⁷ (A4-18) |
| `alpha_min_accept` | 10⁻⁴ | vol | §6.7 | below it no shock moves the variance and β is not identified (A4-18); confirmed by the owner, 2026-12-12 |
| `kappa_tol` | 10⁻¹⁰ absolute | vol | §6.5, §6.11 | far below float32 storage precision |
| `nu_min_accept` | 2.10 | vol | §6.7 | within 0.05 of arch's 2.05 bound is a boundary solution |
| `zeta_max_accept` | 0.99 | vol | §6.7 | arch's bound is ±1 |
| `omega_min` | 10⁻¹² (decimal²) | vol | §6.7 | V_L of zero is not a model |
| `fallback_max_age_months` | 3 | vol | §6.7 | ADR 0005 (proposed there) |
| `phi_cap` | 0.995 | vol, cma | §6.6 | half-life 138 sessions; removes S2's worst regime from long horizons |
| `blend_start_h` | 63 | vol, cma | §6.6 | the master: cap and blend above 63 |
| `blend_delta` | 0.998 | vol, cma | §6.6 | blend half-life 346 sessions: w = 0.32 at 1 y, 0.75 at 3 y, 0.99 at 10 y |
| `shrink_lr_min` | 0.20 | vol, cma | §6.10 | sampling error understates the error of a long-run level |
| `kurtosis_clamp` | [3, 30] | vol | §6.10 | keeps the sampling-variance estimate finite and not below Normal |
| `history_min_lr` | 63 valid returns | vol | §6.10 | the EWMA and HAR minimum; one number with `history_min_ewma_har`; confirmed by the owner, 2026-12-09 |
| `peer_min` | 5 peers | vol | §6.10 | a median and a variance of logs from fewer are noise; confirmed by the owner, 2026-12-09 |
| `lr_window_security` | the fit window (≤ 2,520) | vol | §6.10 | the same history the fit uses |
| `lr_window_aggregate` | expanding from first return | vol, cma | §6.10, §8.5 | long horizons want all history |
| `cma_history_start` | 1999-03-01 | cma | §8.10 | the first month every run reads, a complete month after `realized_start`'s; set with A5-3's run |
| `long_vol_source` | `us_vol_v1@1` `sec_vol_gjr_skewt`, as served | cma | §8.5 | fixed, not "the promoted model"; set at A5-5 |
| `peer_group` | size bucket (sector after ADR 0028) | vol, ret | §6.10, §7.2 | Q6 |
| `har_lags` | 1, 5, 22 | vol | §6.8 | Corsi (2009) |
| `har_horizons` | 1, 5, 21 daily; 63, 126, 252 month-end | vol | §6.8 | fafnir ADR 0038 |
| `har_min_obs` | 40 rows | vol | §6.8 | ten rows per coefficient |
| `har_cond_max` | 10¹² | vol | §6.8 | a singular design is refused, not solved |
| `har_degenerate_switch` | 0.10 | vol | §6.8 | one consistent proxy per window |
| `har_lags_missing_max` | 1 monthly lag | vol | §6.8 | the text's "more than one monthly lag", named at A4-8; confirmed by the owner, 2026-12-07 |
| `min_valid_fraction` (HAR targets) | 0.90 | vol | §6.8 | the `def` value applied to a HAR target window at A4-8, so also in `us_vol_v1`'s hash; confirmed by the owner, 2026-12-07 |
| `var_levels` | a = 0.05, 0.01 | vol | §6.11 | the catalog |
| `var_horizons` | 1, 10 sessions | vol | §6.11 | the catalog |
| `size_buckets` | 5, count quintiles, month-end | vol, ret, cma | §4.3 | Q6 |
| `aggregate_share_class_role` | `own` | vol, ret, cma | §4.2 | the text's rule, named at A4-9 |
| `aggregate_currency` | USD | vol, ret, cma | §4.2 | the text's rule, named at A4-9 |
| `halt_carry_max_days` | 400 calendar days | vol, ret, cma | §4.3 | added at A4-9: a halt longer than a year without a recorded delisting is not a halt; confirmed by the owner, 2026-12-07 |
| `js_window_months` | 60 | ret | §7.2 | the catalog |
| `js_intensity_min`, `js_intensity_max` | 0.50, 1.00 | ret | §7.2 | own history never carries more than half the weight |
| `peer_min` (returns) | 5 | ret | §7.2, §7.3 | a mean and a variance of fewer than five are noise: §6.10's value, set at A5-1 for the size bucket of the shrunk mean and the cross-section of the Vasicek prior; confirmed by the owner, 2026-12-13 |
| `beta_window_months` | 60 | ret | §7.3 | the catalog |
| `erp_cma_horizon` | 3 years, ex-valuation | ret | §7.3 | the shortest CMA horizon; one definition over the whole backfill |
| `bill_rule` | 91 days, 360-day basis | ret, cma | §7.1, §8.4 | fafnir's rule for DTB3, a 91-day bill's discount rate (migration 0050); named at A5-1 |
| `return_sd_source` | `us_vol_v1` GARCH-t as served | ret | §7.5 | fixed, not "the promoted model" |
| `return_horizons` | 21, 63, 126, 252 | ret | §7 | the catalog |
| `ret_history_start` | 1999-03-01 | ret | §7.6 | `cma_history_start`'s value and reason: the first month a window may hold, with the month before it read |
| `ret_variance_model`, `ret_cma_model` | `us_vol_v1@1`, `us_cma_v1@1` | ret | §7.6 | the versions whose runs it reads; a new version of either is a new version of this |
| `cma_horizons` | 3, 5, 10 years | cma | §8 | the catalog |
| `cma_inflation` | 0.025 | cma | §8.2 | confirmed by the owner, 2026-12-14; Phase C replaces it |
| `cma_real_growth` | 0.020 | cma | §8.2 | confirmed by the owner, 2026-12-14; aggregate, not per share |
| `cma_min_cap_coverage` | 0.90 | cma | §8.2 | a block from a tenth of the market is refused |
| `ttm_max_age_months` | 15 | cma | §8.2 | fu's rule, re-implemented |
| `ey_window_months` | 120 | cma | §8.2 | the ten-year average of CAPE |
| `ey_lr_min_months` | 60 | cma | §8.2 | a long-run level from fewer than five years is refused |
| `ey_reversion_years` | 10 | cma | §8.2 | full reversion over the longest horizon |
| `treasury_key_maturities` | 2, 5, 20 years | cma | §8.3 | three duration buckets; DGS30's 2002–2006 gap avoided |
| `asset_classes` | equity, three buckets, cash, EFA, EEM, LQD, HYG, TIP, IYR, DBC by `security_id` | cma | §8.1 | ADR 0004 decision 8; the ETFs' ids and first bars confirmed through `duk` at A5-2 |
| `class_warmup_sessions` | 504 | cma | §8.1 | an ETF class's warm-up: ADR 0004 decision 10's two years, `history_min_garch`; set at A5-2, confirmed by the owner, 2026-12-13 |
| `curve_max_age_days` | 7 calendar days | cma | §8.1, §8.3 | a curve older than a week is stale, not the curve as known at t; set at A5-2, confirmed by the owner, 2026-12-13 |
| `cma_cash_long_run` | 0.030 | cma | §8.4 | confirmed by the owner, 2026-12-14 |
| `cma_cash_tau_years` | 2.0 | cma | §8.4 | confirmed by the owner, 2026-12-14 |
| `cma_band_probs` | 0.05, 0.25, 0.75, 0.95 | cma | §8.6 | central 50% and 90% outcome bands |
| `cma_assumption_band` | ±0.01 | cma | §8.6 | one point on π and g |
| `cov_min_months` | 60 | cma | §8.7 | the brief's minimum; fewer is excluded and disclosed |
| `cov_ewma_lambda` | 0.97 monthly | cma | §8.7 | RiskMetrics monthly; half-life about 23 months |
| `psd_tol` | 10⁻¹² relative | cma | §8.7 | float64 noise, not a repair |
| `cma_payout_real_growth` | developed 0.015, emerging 0.020 | cma | §8.11 | **proposed**: AQR's payout-based assumptions, per share; for the owner to confirm |
| `payout_window_months` | 36 | cma | §8.11 | funds pay twice a year or less, unevenly |
| `real_yield_series` | DFII5 (60 months), DFII7 (84), M = 7 | cma | §8.11 | the constant-maturity real yields around the proxy's maturity |
| `real_yield_max_age_days` | 14 calendar days | cma | §8.11 | a real curve older than two weeks is stale |
| `corporate_yield_series` | HQMCB7YR, M = 7 | cma | §8.11 | the US Treasury's corporate yield, public domain, by vintage |
| `core_spread_share` | 0.50 | cma | §8.11 | **proposed**: about half the class is not Treasuries; for the owner to confirm |
| `corporate_yield_max_age_days` | 120 calendar days | cma | §8.11 | its longest publication lag was 80 days from the month's start |
| `municipal_yield_ratio` | 0.75, M = 7 | cma | §8.11 | **proposed**: near the ten-year average; for the owner to confirm |
| `commodity_excess_return` | 0 | cma | §8.11 | **proposed**: collateral earns the bill rate, futures nothing more; for the owner to confirm |
| `ro_delta` | 2.5 | cma | §8.8 | He and Litterman's value; confirmed by the owner, 2026-12-15 |
| `ro_reference_weights` | US equity 0.40, intl developed 0.15, emerging 0.05, Treasuries 0.05 / 0.10 / 0.05 (short / intermediate / long), IG credit 0.10, high yield 0.03, TIPS 0.03, REITs 0.02, commodities 0.02; US core and municipal bonds 0 (added 2026-12-25) | cma | §8.8 | fafnir has no class market caps; confirmed by the owner, 2026-12-15 |
| `target_min_coverage` | 0.90 | def | §9.1 | a variance target mostly missing is refused |
| `es_sim_draws` | 10,000, seed recorded | eval | §9.4 | Z2 p-values |
| `lb_lags` | 10, 22 | eval | §10 | two weeks and a month |
| `archlm_lags` | 5 | eval | §10 | one week |
| `regime_crisis_pctile` | 0.80 | eval | §9.7 | the top fifth of market volatility, walk-forward |
| `regime_min_values` | 252 | eval | §9.7 | a percentile needs a year of values |
| `promote_alpha` | 0.05 | eval | §9.8 | one-sided |
| `promote_slice_share` | 0.70 | eval | §9.8 | consistent, not one regime's luck |
| `promote_slice_min_origins` | 24 months | eval | §9.8 | a cell too small to judge does not vote |
