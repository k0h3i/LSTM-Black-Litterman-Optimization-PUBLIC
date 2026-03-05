# WRDS SQL Directory

`scripts/import_wrds_bundle.py --online` reads SQL files from this directory.

Required files:
- `stock_prices.sql`
- `stock_profile.sql`

Optional files:
- `stock_shares_outstanding.sql`
- `stock_statement.sql`
- `stock_split_events.sql`
- `stock_dividend_events.sql`

Each SQL file should return columns compatible with downstream pipeline expectations.
The importer writes query results directly to parquet with these canonical filenames.

If online extraction fails and `--bundle <path>` is provided, importer falls back to local bundle import.
