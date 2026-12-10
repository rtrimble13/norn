# ADR 0008: Model versions, the series registry and the lifecycle

- Status: Accepted (G1, 2026-12-06)
- Date: 2026-12-06
- Decided at: G0, 2026-12-06 (memo Q3 (e), series as registry definitions; Q10,
  names; Q9, fixed CMA assumptions)
- Related: [ADR 0003](0003-catalog-benchmarks-and-promotion.md),
  [ADR 0006](0006-data-in-artifacts-out.md),
  [ADR 0007](0007-evaluation-and-diagnostics.md),
  [ADR 0009](0009-agent-operability.md); fu ADR 0009 and its amendment (the pattern);
  fafnir ADR 0038 (the registry tables and retention), ADR 0039 (registry sync, load,
  promote, purge)
- RV-IDs: RV4, RV7, RV9, RV11

## Context

Series will be added and removed at any time (RV7), and never by a schema change. Three
facts shape how:

- A fitted forecast depends on its whole configuration: the model, the window, the
  fallback rule, the cap and blend, the distribution. Editing any of it in place
  silently rewrites history that backtests have already read.
- Realized estimates and realized targets depend only on their definition and the
  data, like fu's raw descriptors. They do not belong to a model.
- Storage is bounded: about 6.6 GB of security-level data per new model version (memo
  Q5), and the volumes are sized for production plus one prior version.

The memo's Q3 (e) defined a **series** as a definition, not an instrument: a target ×
model × horizon set × level row in the registry. Instruments enter and leave by the
coverage rule ([ADR 0004](0004-coverage-universe-aggregates-and-asset-classes.md)),
never by registration.

## Decision

### Models and series

1. **Three model names in Phase A, each with its own versions:**

   | Model | Holds |
   |---|---|
   | `us_vol_v1` | volatility: EWMA (benchmark), GARCH-t, GJR-skew-t, HAR; VaR and ES |
   | `us_ret_v1` | security-return benchmarks: shrunk mean, CAPM-implied |
   | `us_cma_v1` | long horizons, CMAs, bands, the reverse-optimization cross-check, asset-class covariance |

   A version is named `NAME@N` (`us_vol_v1@1`). Phase B's series join new model
   names or new versions under their own ADRs.
2. **A series is a registry row**: target (variance, return, covariance; VaR and ES are
   not separate series: they are derived from a variance series and its stored
   distribution constants, and scored as that series' quantile forecasts),
   model name and version, method, horizon set, level (`security`, `aggregate`,
   `asset_class`), role (`benchmark` or `challenger`), and, for Phase B, the fu model
   version it reads. Its code is never reused.
3. **Realized estimates and targets are model-independent.** Their definitions carry
   their own `definition_version`; they are computed and kept once, whatever the
   models. Changing a definition is a new definition version and a new series, never
   an edit.
4. **A model version is identified by its hash**, computed in one place,
   `norn.artifacts.registry.config_hash`, by fafnir's rule (fafnir ADR 0039): the model
   document (model name, family, start date, the full configuration and the series
   list in order) as canonical JSON, sha256. The configuration includes every number
   that changes an output: windows, minimums, the fallback rule, the cap and blend,
   distribution choices, aggregate breakpoints, asset-class proxies, and the CMAs'
   fixed inflation and real-growth assumptions. Diagnostics thresholds are not in it
   ([ADR 0007](0007-evaluation-and-diagnostics.md)).
5. **Published model versions are immutable.** Any change that alters outputs is a new
   version: a parameter, a series added or removed, a definition, the pinned `arch`
   version where the golden test moves. A change that cannot alter outputs is not, and
   the golden test is what shows it. norn refuses to run a published version whose
   configuration no longer hashes to its recorded value (exit 3).

### States

6. **Series states**, held by fafnir in its registry and moved by files norn writes:

   | State | Meaning |
   |---|---|
   | `research` | defined and computable; research runs only |
   | `candidate` | in a model version, draft or published, evaluated against its benchmark; computed, stored and scored, never served as the default |
   | `active` | in a published model version and eligible to be served: the benchmark, or a challenger that beat it |
   | `deprecated` | in a published version, marked for removal in the next |
   | `retired` | in no current model version; history kept |

   **Model states**: `draft` and `published` are written by norn; `production` and
   `superseded` only by `fafnir forecast promote`.
7. **A challenger becomes `active` only by beating its benchmark out of sample**
   ([ADR 0003](0003-catalog-benchmarks-and-promotion.md), decision 6), in a version
   published after that evidence, with the evaluation report and an ADR. Benchmarks
   are `active` from their first published version. `duk forecast` serves an active
   challenger as its family's default for that horizon and level, and the benchmark
   otherwise (fafnir ADR 0044).

### Lifecycle

8. **Adding a series** is a definition, a `norn series add` that writes a series-only
   registry file (state `research`), research runs and an evaluation, then a new model
   version through `norn model new --add`, published by `norn model publish --yes`
   (the owner's decision) and promoted by fafnir.
9. **Retiring a series** is soft. `norn series retire` writes the registry change; a
   series of the production version is first removed in a new version (`norn model new
   --remove`), held `deprecated` until that version is production, then `retired`.
   Definitions, stored history, manifests and lineage stay.
10. **Purging is fafnir's operator act**, never norn's: `fafnir forecast purge` removes
    a model version's security-level files once it is no longer retained, with a dry
    run, `--yes` and the owner's confirmation. `norn series retire --purge` refuses
    (exit 2) and names the command.
11. **Retention is fafnir's policy** (fafnir ADR 0038): security-level data for the
    production version and one prior; small tables, manifests and accuracy for every
    version; model-independent realized data once. norn requires only that the
    current run of each retained version, and its state, exist.
12. **Forecasts are never overwritten.** A recomputation is a new run with its own id.
    A live forecast is never replaced by a backfilled one: both are kept, labelled,
    and served by `--provenance`.

## Consequences

- Research proceeds without touching production numbers; promotion is explicit and
  evidenced.
- Each new model version costs a full-history recomputation and about 6.6 GB on the
  backup volume until purged; publishing is therefore the owner's decision.
- A change to a CMA assumption is a new `us_cma_v1` version, so every CMA states the
  assumption it was made under.
- Adding sector aggregates, a horizon or a Phase B series is a registry change and a
  version, never a migration.

## Alternatives considered

- **One model for everything.** A CMA assumption change would recompute every
  security's volatility.
- **Editing a version in place.** Rewrites what backtests already read.
- **Series per instrument.** Millions of registry rows that the coverage rule already
  decides.
- **Hard deletion on retirement.** Destroys lineage that reports cite.

## Amendment (VM-A6, A6-6, 2026-12-10): `us_vol_v1@1`, the series library and model files as built

The owner decided on 2026-12-10 that A6-6 is built for `us_vol_v1` before A6-3, so that a
run can name its model; `us_ret_v1` and `us_cma_v1` follow VM-A5, and resolving them
raises `NotImplementedError` naming A5-1 (norn#19) and A5-3 (norn#21).

1. **The configuration in the model document is the engine's own.** `norn.model`'s
   `config_to_dict` writes `WALK_FORWARD_V1`, the object the walk-forward runs from,
   field by field and section by section (dates `YYYY-MM-DD`, tuples as lists), and
   `config_from_dict` reads it back strictly: every key present, no other, each value
   of its field's type, and each section's own checks applied (exit 3 otherwise). A
   number cannot change an output without being in the document and its hash, and a
   test moves one number in each section and sees the hash move. Numbers that sections
   share (the fit window, the history minimums, the return screen) appear in each, as
   the sections hold them, and the sections' checks keep them equal.
2. **`start_date` is `forecast_origin_start`**, one date stated once; a model file whose
   two disagree is refused.
3. **`us_vol_v1@1` is a draft**: EWMA (`sec_vol_ewma`, the benchmark), GARCH-t
   (`sec_vol_garch_t`), GJR-skew-t (`sec_vol_gjr_skewt`) and HAR (`sec_vol_har_rv`) at
   the security level, on `WALK_FORWARD_V1`. A draft may still change; a test pins its
   hash so that any change is seen and made deliberately. The aggregate-level series
   (decision 1: `us_vol_v1` holds volatility at every level ADR 0003 names) join the
   draft when a run walks the aggregates, before the owner publishes it. A
   **published** version carries the hash it was published with, and `resolve_model`
   refuses (exit 3) one whose document no longer hashes to it (decision 5).
4. **The series library** is `norn.library.SERIES`: the four volatility series, with
   the horizons `duk forecast` serves (fafnir ADR 0044) and 10 for VaR and ES, HAR's
   63, 126 and 252 stored at month-ends; and every realized estimate as a definition
   of its own (`definition_version` 1), coded `sec_ret_total_{m}m`,
   `sec_ret_excess_{m}m`, `sec_rv_cc_{n}`, `sec_rv_ewma`, `sec_rv_pk_{n}`,
   `sec_rv_yz_{n}` and `sec_rv_semidev_{n}` (`norn.library.realized_code`; `sec_rv_yz_21`
   is fafnir's example's). These codes name the realized estimates in
   `security_realized`'s columns from A6-3.
5. **Statuses in a registry export** (decisions 6-7). A draft's series are
   `candidate`; a published version's benchmark is `active` and its challengers
   `candidate`, until a later version published on the evidence of an evaluation makes
   one active. The realized definitions are `research` beside a draft and `active`
   beside a published version: they go live with the first published model, and a
   status only moves forward.
6. **A model file** is the registry's model row under `model_file_version` 1. Reading
   one refuses (exit 3) a file that names a series the library does not define, a
   definition version other than the library's, or a configuration that no longer
   hashes to the `config_hash` it records: it was edited and is not the version it
   names.
7. **`norn registry export --model NAME@VERSION | --model-file F --out F`** writes the
   model's series, every realized definition and the model row. It refuses (exit 4)
   to write a file that fafnir's schema rejects or that breaks a rule the schema's
   description states and the sync enforces (codes unique, horizons ascending with
   stored horizons among them, positions 0 to n-1, every named series and benchmark
   present, `config_hash` the hash of the model's document). `generated_by` names
   norn's version and commit: the commit is `NORN_GIT_SHA` where norn is installed
   without a checkout, else the checkout's `HEAD`.
