# ADR 0008: Model versions, the series registry and the lifecycle

- Status: Accepted (G1, 2026-12-06)
- Status note (2026-12-15, norn#21): `us_cma_v1@1` is a draft model version (norn
  0.25.0) with its eleven series. Its run walks the market and the size buckets by
  `us_vol_v1@1`'s configuration for the long horizons, and writes nothing of that walk:
  the amendment's point 3 stands, and the aggregate series join `us_vol_v1`'s draft
  when a `us_vol_v1` run walks the aggregates.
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
run can name its model; `us_ret_v1` and `us_cma_v1` follow VM-A5. (Both are built:
`us_cma_v1@1` in 0.25.0 and `us_ret_v1@1` in 0.33.0, each a draft.)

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

## Amendment (VM-A6, A6-7, 2026-12-12): the lifecycle commands as built

`norn series add`, `norn series retire`, `norn model new` and `norn model publish` are
`norn.library`'s `add_series`, `retire_series`, `new_model` and `publish_model`. Building
them settled what follows, as fu's amendment of ADR 0009 settled the same for factors.

1. **norn writes files; fafnir holds the states.** Each command writes a registry file
   (`registry_version` 1, the vendored schema) that the operator applies with `fafnir
   forecast registry sync`. A file that names series and no model (`series add`,
   `series retire`) changes no model version: the sync adds or moves only the series
   it names. A benchmark such a file names may be one fafnir already holds, as the
   schema's description allows: the library's series, which every registry export
   writes, or a series of the registry file `series retire` was given.
2. **What a series can be is what a run computes** (decision 2, made precise). `norn
   series add CODE --method M --horizons H --name N --description D [--benchmark B]`
   defines a security-level variance series of one of the walk-forward's methods
   (`ewma`, `garch_t`, `gjr_skewt`, `har_rv`). What the method reads, stores and needs
   (its reads, stored horizons, minimum history, unit and the module that defines it)
   is the method's, copied from the library series of that method, and a series file
   that states otherwise is refused (exit 3). Its horizons are the ones it serves: any
   up to the 252 sessions EWMA and the GARCH families derive on read, and for HAR
   among its stored horizons, the month-end ones included. Its benchmark is a library
   benchmark of the same target and level. A new method is code first, in a release.
   - A code the library defines is never reused (exit 3).
   - A return series is VM-A5's, and so is an asset-class series: refused with
     `NotImplementedError` naming them.
   - An aggregate series waits for a run that walks the aggregates (the A6-6
     amendment, point 3).
   - A realized definition is `norn.realized`'s code and the library's, and is not
     defined this way.

   The command writes `series.json`, the definition, and `registry.json`, the series
   at `research`. The production version and its hash do not move.
3. **A draft holds its research series' definitions in its configuration.**
   - `norn model new --from NAME@VERSION|FILE --version V [--name N] [--add DIR|CODE]
     [--remove CODE] [--set SECTION.PARAM=VALUE] --out F` writes the draft's model file
     and its registry file (`F.registry.json`, or `--registry-out`).
   - A series the library does not define is written into the configuration under
     `research_series`, its definition whole. So it is in the model document and in
     its hash: two definitions under one code are two hashes. The key is written only
     when there are any, so no other version's document or hash changed.
   - A run reads a series' method from the version's definitions first
     (`norn.library.definition_of`), and its columns are named by its code.
4. **What `model new` refuses.**
   - **The source's name and version.** A version is never edited, and the source is
     only read.
   - **An output file that holds a published version, or another version.**
   - **Removing a benchmark that a remaining series is scored against**, and an added
     series whose benchmark the version lacks.
   - **Two series of one method.** The walk-forward computes each method once in a
     version, so a second GARCH-t definition replaces the first (`--remove` it). The
     engine could compute both only with a change to its own shape, which is not this
     command's.
   - **A configuration identical to the source's.** The same model document is the
     same version.
   - **A bad `--set`** (exit 2). `--set` changes the configuration as the document
     holds it, by section, and the configuration's own checks read it back. So the
     numbers sections share must be set in each, together.
5. **A status never moves back.** fafnir's sync refuses a file that would move one, so
   a draft made from a published version records the statuses its series and the
   realized definitions reached there (`status_floor`), with the version it was made
   from (`predecessor`). Its registry file writes each status at no less. Neither key is
   in the hash, and neither is written for a version with nothing to record, so the
   model files A6-6 wrote read as before (`model_file_version` 1). A status moved since
   by `series retire` is fafnir's to hold; a sync that would move it back refuses, by
   name.
6. **`norn model publish FILE` requires `--yes` or `--dry-run`** (exit 2 otherwise):
   publishing is the owner's decision. Only the file's status changes, and the file
   carries its hash from then on.
   - A published file is never rewritten. Publishing it again, or a `model new` whose
     `--out` names it, is refused (exit 3).
   - A version with research series is refused. A published version runs nightly from
     the released norn, so its series are the library's, reviewed and released first:
     the definition moves into `norn.library` and the version is made again from it.
     The same rule binds fu's research descriptor modules.
   - The registry file that tells fafnir is `norn registry export --model-file FILE`.
7. **`norn series retire CODE --registry F --status deprecated|retired
   --production-model M [--replacement-model F] [--out F]`** writes the series' row
   from `F` at its new status, and prints the file without `--out`.
   - **A series the production version names** needs a replacement made from
     production without it (its `predecessor` is production's name, version and hash).
     It can then only be `deprecated`, and it is `retired` once the replacement is
     production (decision 9).
   - **A status moves only forward**, and a series already at the status asked is
     refused.
   - **`--purge` exits 2** and names `fafnir forecast purge` (decision 10).

## Amendment (VM-A6, 2026-12-18): the aggregates and asset classes a registry file states

fafnir stores a forecast, target or accuracy row of an aggregate or an asset class
against `forecast.aggregate_def` or `forecast.asset_class_def`, which only `fafnir
forecast registry sync` fills. Decision 7's file stated neither, so no row at those
levels could load. `norn registry export` now writes them (`norn.library.aggregate_rows`
and `asset_class_rows`):

1. **Every file states the aggregates its model's run builds**: the market and the size
   buckets of the configuration's `AggregatesConfig`, `us_market` and `us_size_1` …
   `us_size_5` in version 1, each `active`, with its membership rule (methodology
   §4.2-§4.3) as its `definition`, `definition_version` 1. A volatility model's are its
   own: the realized set and its aggregate targets travel with it. A CMA model's are
   its long-volatility source's, whose configuration its run walks (§8.5), so the two
   files state the same rows and one sync leaves each unchanged by the other. Sectors
   are gated (ADR 0004 decision 6) and have no row until they are built.
2. **A CMA model's file states its asset classes**, in the configuration's order, each
   `active`: US equity as `aggregate` (`us_market`); each Treasury bucket as
   `treasury_curve`, its `duration_bucket` short, intermediate and long by key maturity
   and its `curve_series` the DGS tenors that bracket the key maturity and the one a year
   shorter, which its yield and roll-down read when every tenor is present (§8.3); cash
   as `risk_free` (DTB3); each ETF class as `proxy_security` by its `security_id`.
   `inception_date` and `first_origin` are left null: they are the data's, not the
   configuration's, and a file states only what the configuration fixes.
3. **The rules the sync enforces on them are checked before writing** (exit 4): codes
   unique, and every proxy aggregate in the file.

## Amendment (2026-12-25): `us_ret_v1@1` names the versions it reads (norn#19, norn#29)

1. **`us_ret_v1@1` is a draft** of the shrunk mean (`sec_ret_shrunk_mean`) and the
   CAPM-implied return (`sec_ret_capm`), both benchmarks (ADR 0003), at 21, 63, 126 and
   252 sessions at month-ends.
2. **Its configuration holds `variance_model` and `cma_model`**, as `NAME@VERSION`, so
   both are in its hash: a new version of either read by the returns is a new version of
   `us_ret_v1`. It holds none of their numbers: a run takes the variance model's bars,
   coverage and aggregate rules from the version named, which is immutable once
   published. **`us_ret_v1@1` is therefore published after the two it names**, or with
   them: a draft it reads may still change under its hash.
3. **Its registry file** states the aggregates its variance model's file states: its
   peers are their size buckets and its market is theirs. When a version it reads is in
   a file, `--input-model-file` gives it.
4. `norn series add` defines no return series: a return method is code in
   `norn.returns` and an entry of the series library, so the command refuses a
   definition of one (exit 3).

## Amendment (2026-12-29): a CMA's default series come from the owner's review (norn#107)

Decision 7 makes a challenger `active` only when it has beaten its benchmark out of
sample. ADR 0003, decision 7, says the CMAs are reported and not tested, so for them that
evidence never comes. A published `us_cma_v1` would have had one `active` CMA series, the
trailing history, and `duk forecast cma` would have served each class's past average.

1. **A CMA version is published on the owner's recorded review, and the review names the
   one series each class serves by default.** Those challengers are `active` in the
   published version's registry file; every other stays `candidate`, read by name. This
   is the one exception to decision 7, and only for a series of target `cma`. A
   volatility or return version cannot carry a review.
2. **Each class that has a CMA serves exactly one.** Refused (exit 3) when a version is
   published, read from its file or exported:
   - a published CMA version without a review;
   - a class whose CMA series are all left out, which would serve its past average;
   - two active series of one class, which fafnir refuses to choose between. US equity has
     two, `ac_cma_building_block` and `ac_cma_building_block_exval`;
   - a series that is no class's CMA: the trailing history, the cross-check, a volatility.

   A class without a CMA (investment-grade credit, high yield, REITs) has no default.
3. **The review is held with the version and is not in its hash.** It is where the review
   is filed and the codes it serves: `ModelVersion.review`, and `owner_review` in a model
   file. It changes no figure, and a status was never in the hash. The registry file
   states only the statuses, so fafnir's contract does not change. `fafnir forecast
   promote --owner-review` records the same review when the version goes to production.
4. **`norn model publish FILE --owner-review "WHERE FILED" --serves CODE …`** publishes a
   CMA model file, and prints each class's default; `--dry-run` prints it before the owner
   decides. The built-in `us_cma_v1@1` is published in a release that sets its status,
   its hash and its review.
5. **A default does not change in place.** A status never moves back (the A6-7 amendment,
   point 5), so a later version that serves another series of a class must leave out the
   one served before.
6. **Unchanged:** the long-horizon volatilities stay `candidate` and are read by name. The
   covariance's EWMA is tested against Ledoit–Wolf as decision 7 says.

## Amendment (2026-12-30): how a built-in version is published, and on what evidence (norn#38)

The three version 1 drafts are built in (`norn.model.MODELS`). None has a model file, and
`norn model new` writes none: under the draft's own name and version it refuses, and under
another version the configuration is identical (the A6-7 amendment, point 4). So `norn
model publish` cannot reach them. Two more rules could not be carried out as written:

- Decision 7 and the A6-6 amendment, point 5, make a challenger `active` in a *later*
  version. A challenger that wins changes no configuration, so that later version is the
  same version, which norn and fafnir's sync both refuse.
- The A6-6 amendment, point 3, has the aggregate-level series join `us_vol_v1`'s draft
  before it is published. No run walks the aggregates for it, and fafnir loads no such run.

1. **A built-in version is published in a release.** The release's pull request sets, in
   `norn.model`, the version's status, its `published_hash` (the draft's hash, which does
   not move) and its evidence: `review` for a CMA version, `evaluation` for another if a
   challenger won. Its dry run is `norn registry export` from the branch and `fafnir
   forecast registry sync --dry-run` on the file. **The owner's merge is the decision to
   publish**; the sync that publishes stays the owner's to authorize (fafnir, level B).
   This extends to every built-in version what the amendment of 2026-12-29, point 4, says
   of `us_cma_v1@1`. `norn model publish` given a built-in name refuses (exit 2) and says so.
2. **A version that will be production is built in.** fafnir's nightly names a model as
   `NAME@VERSION` and passes no model file, so it can compute only a built-in version. A
   version made with `norn model new` is studied, published and backfilled from its file,
   and joins `MODELS` in a release, under the same hash, before it is promoted.
3. **A challenger becomes `active` by a recorded evaluation**: the evaluation report's
   `report_id` and the challengers it makes the default (`ModelVersion.evaluation`;
   `evaluation` in a model file; `norn model publish FILE --evaluation REPORT_ID --serves
   CODE`). It is refused on a CMA version or a draft, and for a series that is no challenger.
   It is not in the hash: it changes no figure.
4. **It may be recorded when the version is published, or in a later release** (G6), on the
   same version. This replaces "in a version published after that evidence" (decision 7).
   A status still only moves forward: a default is not withdrawn in place, and needs a new
   version without the series.
5. **At most one challenger is the default for a read.** Two active challengers of one
   target and level that share a horizon are refused (exit 3), since `duk forecast`
   refuses to choose. The three volatility challengers share horizons, so at most one is
   active.
6. **It must meet the promotion rule (methodology §9.8) at every horizon the report tests.**
   A status belongs to a series, not to a horizon, so a challenger that wins at 21 sessions
   and loses at 1 would be served at both. Then it stays `candidate`, read by name, and the
   benchmark is served. ADR 0003 decision 6's "at 21 sessions and not at 252" waits for a
   status by horizon, a change to fafnir's contract. norn does not read the report: the
   release's reviewer checks this.
7. **`us_vol_v1@1` is published without aggregate-level series.** Adding them would change
   its hash and void the pilot's runs. They join a later version, or a model of their own,
   which would not recompute the securities; that is decided when a run walks the
   aggregates. The long-horizon aggregate volatility stays in `us_cma_v1`.
8. **Order.** `us_vol_v1@1` is published before `us_cma_v1@1` and `us_ret_v1@1`, or in the
   same release: both read it, and `us_ret_v1@1` reads `us_cma_v1@1` too. A test holds
   `MODELS` to it. The files are synced in the order volatility, CMA, returns.
9. **Nothing is published by this amendment.** The pilot's runs keep their model hash, but a
   `research` run is designated for no origin, so the published versions need their
   backfill (G5).
