# Result directories

This note maps the archived `results/` directories to the manuscript.
Paths are relative to this deposit.
`summary.csv` lists the runs kept in this archive.
Its `output_dir` column is relative.

The manuscript uses the directories below.
A capped run that still wrote a history is kept, because the tables report those runs.

## Used in the manuscript

| Directory | Manuscript use |
|---|---|
| `results/v1/` | One-dimensional consolidation, Section 4.1 |
| `results/v2/` | Mandel problem, Section 4.2 |
| `results/v3/` | Prefabricated-crack scan at `mechanics_floor = 1e-2`, Section 4.3. All 26 directories are in Tables of that section. |
| `results/v3_mono/consolidation-monolithic-b3533ddb77a4/` | Prefabricated-crack consolidation reference. Mean iterations `4.37`. |
| `results/v3_mono/injection-monolithic-db8474cfd6c6/` | Prefabricated-crack injection reference. Mean iterations `3.99`. |
| `results/v3_mono/injection-Lk-1e-2-monolithic-d4b7a3f00b9e/` | Same-constitutive injection comparison for `Lk`, `k = 1e-2` |
| `results/v3_mono/injection-Lmatch-b0-monolithic-edddc6190c10/` | Same-constitutive injection comparison for `Lmatch`, `b = 0` |
| `results/v4/` | Static Sneddon opening scan, 48 tasks, Section 4.4 |
| `results/v4b/` | Injected stationary crack with no matrix storage, Section 4.5 |
| `results/v4b_mono/monolithic-d5b556556da1/` | No-storage fully coupled reference |
| `results/v4b_dt/` | Halved time step for `kappa = 1e-1` and `Lstar` |
| `results/v4b_storage/` | Storage injection scan |
| `results/v4b_storage_mono/` | Storage fully coupled reference |

## Failure records cited in the manuscript

These directories have `ERROR.txt` and no history.
The manuscript reports the zero pivot.
Local absolute paths in the archived traceback were replaced by relative paths.

| Directory | Manuscript statement |
|---|---|
| `results/v4b/L0-e39fa861d104/` | No-storage `L0` stopped with a zero pivot on the first step |
| `results/v4b_storage/L0-472e75266035/` | Storage `L0` stopped with a zero pivot |
| `results/v4b_storage/Lkappa-1e-1-e37725b0fe74/` | Storage `kappa = 1e-1` stopped with a zero pivot |

## Kept, not used as manuscript results

`results/v5/` contains the completed KGD runs.
The manuscript does not report KGD curves or KGD tables.
Those directories are retained as calculation records.

## Left out of this archive

The working directory `experiment/` still holds the omitted records.
They were left out because the manuscript does not use them.

- Older prefabricated-crack runs at `mechanics_floor = 1e-4`, stored outside `experiment/results/`
- `results/v3_mono/consolidation-monolithic-0218159ad614/` and `results/v3_mono/injection-monolithic-50616841013a/`, the earlier fully coupled runs at `mechanics_floor = 1e-4`
- V5 failure and stopped directories with no history
- `results/batch_logs/`

The archived result directories keep `history.csv`, `steps.csv`, `metrics.json`, and the other CSV and JSON records.
The field files `final_fields.h5` and `final_fields.xdmf` are not included.
The manuscript tables and curves are checked from the CSV and JSON records.

`effective_config.json` is the configuration snapshot written when each run finished.
Some of those snapshots still contain the Chinese `source` notes used at that time.
The current configuration files in `configs/` are the English versions.
