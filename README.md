<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Time-Series Anomaly Detection — Motifs, Discords & Change Points in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-anomaly/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-anomaly/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-anomaly/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-anomaly?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/anomaly/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-anomaly</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

A [VGI](https://query.farm) worker that brings **time-series anomaly detection**
into DuckDB/SQL. It finds the anomalous and the repeated structure in a numeric
series — **matrix-profile motifs & discords**, **change points**, and a light
**z-score** outlier check — as SQL table functions over ordered rows, with
array-based scalar calls also available, backed by
battle-tested libraries: [`stumpy`](https://pypi.org/project/stumpy/) (BSD-3,
matrix profile), [`ruptures`](https://pypi.org/project/ruptures/) (BSD-2,
change-point detection) and [`numpy`](https://numpy.org/) (BSD-3).

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/anomaly/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'anomaly' AS anomaly (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-anomaly@v0.6.0 vgi-anomaly-worker'
);

-- Full matrix profile of a 10-point series with window 4 (7 nearest-
-- neighbour distances).
SELECT anomaly.main.matrix_profile(
  [1.0,
  2.0,
  3.0,
  4.0,
  3.0,
  2.0,
  1.0,
  2.0,
  3.0,
  4.0]::DOUBLE[],
  4
);

-- Start index of the top discord (the most anomalous window-4 subsequence)
-- — the spike at 18 gives 16.
SELECT anomaly.main.discord_index(
  [1.0,
  2.0,
  3.0,
  4.0,
  3.0,
  2.0,
  1.0,
  2.0,
  3.0,
  4.0,
  3.0,
  2.0,
  1.0,
  2.0,
  3.0,
  4.0,
  3.0,
  2.0,
  50.0,
  2.0,
  3.0,
  4.0,
  3.0,
  2.0,
  1.0]::DOUBLE[],
  4
);

-- Start index of the top motif (the most repeated window-5 subsequence) —
-- the two triangles give 0.
SELECT anomaly.main.motif_index(
  [0.0,
  2.0,
  4.0,
  2.0,
  0.0,
  0.1,
  0.116,
  0.133,
  0.15,
  0.166,
  0.183,
  0.2,
  0.0,
  2.0,
  4.0,
  2.0,
  0.0,
  0.3,
  0.4,
  0.5]::DOUBLE[],
  5
);
```

## Documentation

- **[Orchard: Time-Series Anomaly Detection — Motifs, Discords & Change Points](https://query.farm/products/orchard/connectors/anomaly/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/anomaly/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make test-unit   # pytest (pure logic + scalar and buffered VGI calls)
make test-sql    # end-to-end DuckDB SQL tests (haybarn-unittest)
make lint        # ruff format + ruff check + mypy
make check       # everything CI runs
```

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm
