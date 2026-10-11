# Data folder

`raw/` is intentionally empty in the source bundle.

The application downloads official IMD annual Tmax files directly from the IMD Pune archive and caches them here as:

```text
raw/IMD_TMAX_YYYY.grd
```

This avoids packaging third-party data files inside the code archive while preserving provenance.

To fetch data:

```bash
python scripts/fetch_imd.py --start 2010 --end 2024
```
