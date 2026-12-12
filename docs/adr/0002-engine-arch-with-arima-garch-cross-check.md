# ADR 0002: `arch` is the GARCH engine, and arima-garch cross-checks it in CI

- Status: Accepted (G1, 2026-12-06)
- Date: 2026-12-06
- Decided at: G0, 2026-12-06 (memo Q1, option D′; Q1 reconfirmation, sub-decisions
  Q1-a to Q1-d, after spikes S1 and S2)
- Related: [ADR 0001](0001-package-and-release.md),
  [ADR 0005](0005-walk-forward-cadence-and-fallback.md) (refits and the filter),
  [ADR 0007](0007-evaluation-and-diagnostics.md), [test strategy](../test-strategy.md);
  methodology, the volatility-model and term-structure sections; arima-garch ADR 0001
  (its role as a reference); fafnir ADR 0037
- RV-IDs: RV1, RV2, RV10, RV11

## Context

The Phase A catalog has three GARCH-family models: GARCH(1,1) with Student-t errors,
GJR(1,1) with Hansen's skewed-t, and, for the cap and blend above 63 sessions, their
long-run variances. EWMA and HAR are simple enough to write in norn. The GARCH family
needs a maximum-likelihood fit that is correct, deterministic and fast enough for
about 1.6 M fits per model in the backfill.

The spikes of 2026-12-06 (memo, "Q1 — reconfirmation") measured both candidates on
50 real securities (2010–2024, from `panel_prices`) and 20 simulated GARCH-t series:

| Question | `arch` 9.0.0 | arima-garch `493d6c9` (`ag`) |
|---|---|---|
| Models | GARCH, GJR, EGARCH; t, Hansen skew-t, GED | GARCH(p,q); Normal or t |
| Degrees of freedom | estimated | fixed by the user |
| Fit time, one core | GARCH-t ~20 ms; GJR-t ~28 ms; GJR-skew-t 34–57 ms | library as fast; `ag fit` 0.85–1.8 s (bootstrap cannot be skipped) |
| Backfill on 4 cores | ~2.2 h, ~3.2 h, ~4.4–5 h per model | 4–9.5 days through the CLI |
| Recovery on simulated GARCH-t | bias ≤ 0.004, RMSE ~0.014–0.022 | equivalent |
| Parameters on real series | agree in median to ~1e-3 | |
| Log-likelihood | agree within 1e-3 relative on all 50, once `ag`'s missing −½·log 2π per observation is added | |
| Long horizons | 30 of 50 differ by > 1% at some horizon; worst 47% at 252 sessions | |
| Determinism | byte-identical across runs and processes | differs at ~1e-5 (clock-seeded restarts) |
| Exit codes | n/a (library) | always 0 |
| Variance targeting | **absent** | absent |

Two findings shape the decision beyond the choice of tool:

- **The long-horizon gaps are not errors.** `arch` starts the variance recursion from
  a backcast; `ag` from the unconditional variance with ε²₋₁ = 0. Each tool's
  parameters maximise its own likelihood, and the forecast gaps track the difference
  in persistence (correlation 0.83). Comparing fitted forecasts would test the
  initialisation, not the code. The one genuine disagreement was `ag`'s: a local
  optimum, worse under both definitions.
- **`arch`'s analytic multi-step GJR forecast assumes a symmetric distribution.** It
  uses 0.5 for the asymmetry weight. Under a skewed-t the weight is
  κ = E[z²·1{z<0}], which is not 0.5, so every horizon beyond one session would be
  silently wrong.

## Decision

1. **`arch`, pinned to one exact version, fits the GARCH family.** The pin is in
   `pyproject.toml` and recorded in every manifest (`code.arch_version`). An upgrade is
   a pull request that re-runs the cross-check, the synthetic recovery and the golden
   test, and a release of at least a minor version. If the golden values move, it is
   also a new model version ([ADR 0008](0008-versions-registry-and-lifecycle.md)).
2. **norn owns everything after the fit.** The daily fixed-parameter filter, the
   stored state, κ, the term structure, the cap and blend, VaR and ES are norn's
   code, written from the methodology. `arch` is called to estimate parameters and
   nothing else in production; its forecast functions are not used for stored values.
3. **No variance targeting in v1.** Persistence near one is controlled by the cap and
   blend rule above 63 sessions (methodology, the long-horizon section), whose numbers
   are in the model configuration. A variance-targeted variant would be a new model
   family with its own ADR.
4. **κ is computed for each fit and stored with its parameters.** For GJR-skew-t, norn
   computes κ = E[z²·1{z<0}] numerically from the fit's skew-t parameters and stores
   it in `security_param` beside them. Every horizon is derived from the exact
   persistence α + β + γκ, on read in `duk` (fafnir ADR 0044) and in norn's own
   scoring. For a symmetric distribution κ = 0.5 exactly, which is a test.
5. **Fit-level checks are norn's.** A fit is accepted only if it converged, its
   persistence is below one, and its parameters are inside the bounds stated in the
   model configuration; otherwise the fallback rule applies
   ([ADR 0005](0005-walk-forward-cadence-and-fallback.md)). `arch`'s convergence flag
   is read, never assumed.
6. **arima-garch is the independent cross-check, in two layers, in CI.**
   - **Layer 1, fixed parameters.** For a committed set of series and parameter
     vectors (GARCH(1,1) under Normal and t), norn's filter run with arima-garch's
     initialisation and `ag`'s filter-only path (VM-A0) agree on every filtered
     variance and every horizon's forecast, 1 to 252 sessions, to **1e-10
     relative**. norn's filter run with `arch`'s backcast agrees with `arch` at the
     same parameters (`fix()`) to the same tolerance. The initialisation is matched,
     so any difference is code.
   - **Layer 2, fit level.** On the same series, each tool fits; then each tool's
     parameters are evaluated under **both** likelihood definitions. Under its own
     definition a tool's parameters must score at least as well as the other's,
     within a stated tolerance (proposed 1e-6 relative to the log-likelihood, fixed
     when VM-A4 is built). A shortfall by either tool is a **finding**: reported by
     series, never averaged away, and either explained in an issue or a failure.
   - **What it cannot cover.** arima-garch has no GJR and no skewed-t. GJR-skew-t is
     checked by synthetic recovery, closed forms and the κ tests
     ([test strategy](../test-strategy.md)), not by the cross-check.
   - **How it runs.** CI builds `ag` at a pinned arima-garch release (cached by tag)
     and runs both layers in a job of its own, required for merge. The cross-check
     cannot run before VM-A0's fixes are released: exit codes, a deterministic restart
     seed, the Normal log-likelihood constant, no wall-clock in the model file,
     full-precision forecasts and a filter-only path. It is blocked by VM-A0 and is a
     G2 criterion.

## Consequences

- One pinned third-party dependency on the critical path, checked by an independent
  implementation on every pull request.
- norn's own recursion is the stored truth; `arch` is a fitter. The cost is that norn
  maintains the filter and the term structure, and tests them against closed forms.
- κ adds one float64 column to `security_param` and one numerical integral per
  GJR-skew-t fit, negligible beside the fit.
- Long-horizon forecasts depend on the initialisation when persistence is near one.
  That is stated in the methodology and is why the cap and blend rule exists.
- arima-garch gains a clear, lasting role, its first ADR log and a roadmap (VM-A0).
  Its six defects found in Phase 0 are filed as its issues after G1, never patched
  from norn.

## Alternatives considered

- **arima-garch as the engine, `arch` as the oracle (Q1 option B).** About ten changes
  on the critical path before G2, a subprocess per fit, and features `arch` already
  has. Neither revert condition of Q1 held: `arch` was not wrong where `ag` was right,
  and it fits the backfill in hours.
- **Variance targeting as a small `arch` subclass (Q1-b option 2).** Its own
  closed-form tests and a second fitting path for a problem the cap and blend already
  bound. Deferred.
- **Simulation forecasts for GJR-skew-t (Q1-c option 2).** Slow, seed-dependent, and
  not derivable on read.
- **Dropping skew-t (Q1-c option 3).** Loses the asymmetry that motivates GJR's VaR.
- **Comparing fitted forecasts directly with a loose tolerance (Q1-d option 2).** It
  would hide the initialisation difference rather than control it, and a 47% gap would
  need a tolerance that hides real errors too.
- **Implementing the GARCH likelihood in norn.** A third implementation, with none of
  `arch`'s years of use.

## Amendment (VM-A4, A4-13, 2026-12-07): the cross-check as built, and layer 2's tolerance

Decision 6 is built against arima-garch **v1.4.0** (commit `36f9fce`), VM-A0's release.
The pin is `tests/crosscheck/arima-garch.pin`, tag and commit, and nowhere else:
`scripts/build_ag.sh` builds `ag` from it (refusing a tag that no longer names the
commit), `make crosscheck` and CI's `crosscheck` job run both layers against that
binary, and a test refuses any `ag` that reports another version. CI caches the
binary by the pin, the runner image and the build script. Moving the pin is a pull
request that runs the cross-check on the new release.

**The committed set** is `tests/crosscheck/series/`: three GARCH(1,1)-t series simulated
from stated truths (typical, persistence 0.99, a short 756-session one) and four
real-shaped synthetic ones (GJR dynamics with t errors, jumps, a quadrupled variance
intercept, persistence near 0.995, and sessions without a valid return). No real data.
`scripts/make_crosscheck_series.py` writes them from fixed seeds through NumPy's PCG64
bit stream and its own transforms; a test regenerates them byte for byte.

**Layer 1** compares every session's variance, and V_t(h) and σ²_{t+h|t} for h = 1 …
252 from the last session, for three parameter vectors on every series, under Normal
and t, from both initialisations (arima-garch's own, and arch's backcast stated to
`ag filter`). A session without a valid return is checked against `ag forecast` from
the state before it, then `ag filter` resumes from the gap's last variance stated as
h₀ = ε²₀, which is the expectation step of methodology §6.4. At arch's backcast,
`ag filter`'s log-likelihood equals `arch`'s `fix()` to 1e-10 relative under both
laws: the two likelihood definitions differ only in their initialisation. Agreement
found at the build: 2.2e-16 on variances, 3.3e-13 on σ²_{t+h|t}. `ag` floors every
variance at 1e-10 and norn does not; every compared variance is held above 100 times
that floor.

**Layer 2, as specified.** arima-garch v1.4.0 estimates no intercept at ARIMA(0,0,0)
and fixes Student t's degrees of freedom (its roadmap, "Later"). So `ag fit` is handed
norn's μ̂ (the series less μ̂) and ν̂, at norn's fit scale y = 100·x, and fits ω, α
and β. The problems are then nested: norn's parameters are feasible for `ag`'s
problem and `ag`'s, with μ̂ and ν̂, for arch's. Each definition is evaluated by its own
tool: arch's by `fix()`, arima-garch's by `ag filter` from a fresh model. Each series
and definition is a test of its own, and the margins are printed for every series.

**The tolerance is 1e-4 nats of log-likelihood, absolute** (`LL_TOLERANCE`): under its
own definition, a tool's parameters may score at most 1e-4 below the other tool's.
It replaces the 1e-6 *relative* proposed in decision 6, for these reasons:

- **Relative is not unit-free.** A difference of log-likelihoods at two parameter
  vectors on the same data does not depend on the units of the data; a log-likelihood
  does, by T·ln(scale). The same ten-year fit is about −4,200 in the fit's units and
  about +7,400 in decimal units, so "1e-6 relative" means 4e-3 or 7e-3 nats depending
  on a convention that has nothing to do with the optimizers.
- **The optimizers' own precision is about 1e-6 nats.** `arch` stops SLSQP at a change
  of 1e-6 in the total negative log-likelihood; `ag`'s Nelder–Mead at a spread of 1e-6
  in it and in every parameter. Measured at the build by polishing each tool's
  optimum of its own definition with a tight Nelder–Mead (1e-10 on both), every fit
  of the committed set was within 4e-7 nats of its definition's maximum (`ag` at most
  3.9e-7, `arch` at most 1.4e-7).
- **1e-4 is 250 times that slack, and small beside a real fault.** The smallest
  margin by which one tool's own optimum beat the other's on the committed set was
  9.6e-4 nats, ten times the tolerance; a local optimum, a wrong likelihood term or
  a mis-scaled parameter moves the log-likelihood by more than that. 1e-4 nats is a
  likelihood-ratio statistic of 2e-4, statistically nothing. The 1e-6 relative
  proposed would have tolerated 4e-3 nats, ten thousand times the optimizers' slack,
  and more than the smallest real difference measured.

At the build every margin was positive, each tool scoring better under its own
definition: by 9.6e-4 to 2.0 nats under arch's and 1.0e-3 to 10.7 nats under
arima-garch's, the largest where persistence is nearest one (`shape_calm_fund`),
where the initialisation matters most. No shortfall was found.

What the cross-check does not cover is unchanged: GJR and skew-t, which arima-garch
lacks. Methodology §6.3, which expected `ag` to gain a mean term in VM-A0, is
corrected.

## Amendment (VM-A6, A6-3, 2026-12-11): one set of code paths, and NumPy and SciPy pinned

**What was found.** NumPy, OpenBLAS and Arrow each choose vectorised code by the CPU
they run on. The results differ in the last place or so. Most of norn cannot tell: its
EWMA and HAR forecasts were identical, or within one part in a million.

A GARCH fit can tell. `arch` maximises a likelihood that, for many securities, is
almost flat in some direction, above all the t distribution's ν. Two runs on the golden
fixture, NumPy's AVX-512 paths against its AVX2 ones, with the same code, data and
libraries, gave:

- maximised likelihoods within 7 parts in a million at worst;
- for fits accepted in both, ν 4% apart at the 99th percentile and 54% at most;
- 18 of 4,816 fits with another outcome: accepted against rejected at a bound
  (`nu_min_accept`, `zeta_max_accept`, `omega_min`), or against nonstationary, at
  persistence 1.000;
- since a fit stands until the next refit, a few hundred rows' forecasts, fallbacks
  and flags moved:
  - GJR-skew-t's one-day variance moved by more than 1% on 3.5% of rows and by more
    than 10% on 0.7%;
  - GARCH-t's moved by more than 1% on 0.5% of rows.

The fallback counts read 484, 438 or 611 depending on the machine. CI passed or failed
by the runner it was given.

**Decision** (the owner's, 2026-12-11).

1. **norn fixes the code paths before any of the three loads.**
   `norn/__init__.py` writes `norn._numerics.SETTINGS` into the process's environment,
   and every worker process inherits it:
   - NumPy: its baseline only (`NPY_DISABLE_CPU_FEATURES` naming every feature it
     dispatches above `X86_V2`);
   - OpenBLAS: one thread, on the `NEHALEM` kernels;
   - Arrow: no runtime SIMD.

   A process that loaded NumPy or Arrow before norn is refused. The settings are
   constants in source, not configuration, so the commit in the manifest's code block
   names them. The contract's code block takes no further keys, and none were added.
2. **NumPy and SciPy are pinned exactly beside `arch`** (ADR 0001's amendment). A move
   of any of the three, or of `SETTINGS`, is a minor release with the golden expected
   outputs made again and the cross-check passing.
3. **The golden comparison treats two values both below 1e-15 as zero.** A flat
   price's trailing return is 0 on one path and 1e-17 on another. Nothing else is
   loosened: the smallest stored quantity that is not zero, ω, is about 1e-8.

**What this does not fix.** On these paths the development machine (AVX-512) and both
CI jobs gave the golden fixture's outputs to the byte. One of those jobs had given 611
bound fallbacks against 484 before; which CPU each run had is not recorded. glibc's `libm`, which the baseline paths
call for `exp` and `log`, is not covered by the settings; a difference there would
show as a golden test failing on one machine and passing on another. But a fit on a flat likelihood is still one arbitrary point on it, and its
forecast is as fragile as before, only the same everywhere. That is A4-18
([norn#69](https://github.com/rtrimble13/norn/issues/69)), to be settled before
`us_vol_v1@1` is published. It is a draft, so its outputs may still
change without a new version.

**Cost.** The golden run took 23.7 s against 24.1 s before. The production timing run
is measured again with A6-4's chunk measurement.

## Amendment (VM-A4, A4-18, 2026-12-12): fits that do not turn on the optimizer's arithmetic

**Context.** A6-3 made the outputs the same on every machine; the fits stayed fragile
([norn#69](https://github.com/rtrimble13/norn/issues/69)). `scripts/fit_stability.py`
refits each of the golden fixture's 1,572 GARCH fits with its returns multiplied by
1 + 2⁻⁵⁰u (about four units in the last place). On arch 9.0.0 with SciPy's defaults,
20 fits changed outcome, ν̂ moved by up to 39% and the one-day variance forecast by up
to 0.3%. A tighter `tol` alone, or restarting from the solution, changed nothing. The
causes, found by profiling the likelihood of the worst fits:

1. **The gradient.** SLSQP's forward differences step √eps ≈ 1.5·10⁻⁸; the likelihood's
   rounding error over two thousand terms, divided by that step, exceeds its slope in ν
   above about 50, or along φ near 1. SLSQP sees a zero gradient and stops: on one fit
   at ν̂ = 77 where the maximum is at 120, 0.011 higher in LL.
2. **The stopping rule.** At `ftol` 10⁻⁶ SLSQP can stop on such a ridge; at 10⁻⁹ from
   arch's starting values it can cycle on a constraint's boundary until the iteration
   limit, `not_converged` on one side of a rounding error and accepted on the other.
3. **Checks at the boundary.** SLSQP returns a boundary solution up to about 10⁻⁷ either
   side of it. norn held arch's sign constraints, and φ < 1, exactly, so every fit on
   α + γ = 0 (all 26 of `bound`'s rejections) and GARCH-t's on α + β = 1 fell either way.
4. **No ARCH response.** With α̂ = 0 (GARCH-t) or α̂ = α̂ + γ̂ = 0 (GJR) the variance is the
   backcast's deterministic decay, β is not identified, and arch's variance bounds put a
   kink in the likelihood: the forward and central differences in β differ in sign.
   Where SLSQP stops is arbitrary; one such fit's 1% ES moved 0.8%.

**Decision.**

1. arch is given `options={"maxiter", "ftol", "eps"}` from the configuration:
   `fit_ftol` 10⁻⁶, `fit_grad_step` 10⁻⁶. After a converged fit, a **refining fit**
   starts from its solution at `fit_refine_ftol` 10⁻⁹ and replaces it only if it
   converged with a likelihood no lower. Its start is the solution put back inside
   arch's constraints and bounds; if arch still refuses it (a `StartingValueWarning`,
   after which arch would silently start from its own values) the fit is an error.
2. arch's sign constraints are held to `constraint_tol` 10⁻⁶; a fit within it is put on
   the boundary (α, β at 0, γ at −α) before norn filters it. norn's filter is checked
   against arch's variances at arch's own, unprojected point. φ ≥ 1 − `constraint_tol`
   is `nonstationary`.
3. max(α̂, α̂ + γ̂) < `alpha_min_accept` 10⁻⁴ is `bound` (ADR 0005's code: a parameter at
   its bound). On the fixture such fits are 0 to rounding, and none lies in (10⁻⁴, 10⁻³).
   The owner chose this refusal over accepting such fits' fragility (2026-12-12).
4. The five numbers are in `GarchConfig`, so in the model hash; `us_vol_v1@1` is a draft
   and takes them without a new version. Its pinned draft hash moves.
5. The rule (methodology §6.7): on the golden fixture, a rounding-level perturbation
   changes no fit's outcome and moves no served forecast — σ_{t+1|t}, √V_t(21), the
   one-session 1% VaR and ES — by more than 10⁻³ relative. Over five seeds (0 to 4): no outcome
   changed; the largest move was 3.3·10⁻⁴. ν̂ still moves by up to 3% where the data
   barely identify it. The script is run by hand, not in `make check` (about two
   minutes), and again whenever `arch`, NumPy, SciPy or these numbers change.

**Consequences.** On the golden fixture 27 GARCH-t and 5 GJR-skew-t fits are now `bound`
for no ARCH response, and the 26 sign-constraint rejections are accepted: the fallback
rows of `bound` go from 504 to 668, nothing else moves. The cross-check passes as
before. A fit costs about 38% more (463 of the fixture's fits: 21.7 s against 15.7 s),
about 30% more compute overall since refits are about three quarters of it: within every
budget on A6-4's measurement (the year chunk about 65 min of 120, a refit night about
7.3 min of 15), and about 19 h of the full backfill's 24, which the pilot measures.

**Alternatives considered.** Multiple starting points: three to five times the cost,
and the cliffs remain. A custom distribution with ν reparameterized (1/ν): arch's
`StudentsT` and `SkewStudent` are what layer 2 of the cross-check compares, so a
reparameterization changes what is checked. Accepting the fragility with a wider
tolerance: 20 outcomes, each of which decides between a fit and a fallback, are not
a tolerance.
