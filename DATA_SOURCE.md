# Data source

Raw inputs are the CDC Youth Risk Behavior Survey (YRBS) national high-school data, 2023 and 2025 waves
(the "XXH" ASCII files and their SAS programs), from https://www.cdc.gov/yrbs/data/index.html.

| File | Size (bytes, as checked out with CRLF) | Downloaded (file mtime) |
|---|---:|---|
| `XXH2023_YRBS_Data.dat` | 8 503 569 | 2026-12-08 |
| `XXH2025_YRBS_Data.dat` | 4 594 590 | 2026-12-08 |
| `2023XXH-SAS-Input-Program.sas` | 18 559 | 2026-12-08 |
| `2023XXH-Formats-Program.sas` | 18 033 | 2026-12-08 |
| `2025XXH-SAS-Input-Program.sas` | 18 876 | 2026-12-08 |
| `2025XXH-Formats-Program.sas` | 18 092 | 2026-12-08 |

The files sit in the repository root. The column layout, variable labels and code labels are read
from the SAS programs and checked by `outputs/eda.py` and `outputs/data_loader.py`.

License: YRBS data are produced by the U.S. Centers for Disease Control and Prevention and are in the
public domain.

Integrity: SHA-256 hashes are in `SHA256SUMS`; check with `sha256sum -c SHA256SUMS`. The loaders
also verify the hash before reading a `.dat` file. `.gitattributes` checks these files out with CRLF
line endings on every OS, so the hashes match on Windows and Linux.
