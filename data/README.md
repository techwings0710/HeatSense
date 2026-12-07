# Data folder

`raw/` contains the checked-in IMD daily maximum-temperature GRDs for 2010–2024,
named `IMD_TMAX_YYYY.grd`. These are original annual files from the
[IMD 1-degree maximum temperature archive](https://imdpune.gov.in/cmpg/Griddata/Max_1_Bin.html).

The research CLI reads the local files directly and records their SHA-256 checksums in its
outputs. Write derived CSV and JSON files outside the raw directory. For the local example,
see the [repository README](../README.md).
