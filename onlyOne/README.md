# onlyOne

Standalone test runner for one fixed commodity series: Brent crude (`POILBREUSDM`).

Run:

```powershell
.venv\Scripts\python.exe onlyOne\run_only_one.py --no-deep
```

What it writes into this folder:

- `raw_data/fred/brent_crude/` for downloaded Brent CSV and metadata
- `benchmark/` for whole-year and periodic-year benchmark artifacts
- `trump_posts/` for downloaded Donald Trump post archive in JSON/CSV
- `run_summary.json` for one compact summary of the run
