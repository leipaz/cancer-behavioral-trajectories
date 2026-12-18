# Clinical dates (CNIO)

## By DB (Oct 2 2026 dumps — original clinic dates)

| Path | n | Role |
|------|--:|------|
| [`DB1/fechas_cnio_oct_2_2026.xlsx`](DB1/fechas_cnio_oct_2_2026.xlsx) | 178 | Original DB1 dates (inicio/fin/evento …) |
| [`DB2/fechas_cnio_oct_2_2026.xlsx`](DB2/fechas_cnio_oct_2_2026.xlsx) | 99 | Original DB2 dates |
| [`DB3/fechas_cnio_oct_2_2026.xlsx`](DB3/fechas_cnio_oct_2_2026.xlsx) | 48 | Original DB3 dates |

These Excels are the **clinic-side** dates to complete / reconcile with our data.

**Alarm clock (DB1):** [`DB1/clock_bbdd.xlsx`](DB1/clock_bbdd.xlsx) — canonical
`id` / `fecha_inicio` / `fecha_fin` / `evento` / `t_evento` used by
`results/alarm/runs/Evento_DB1_clock/`. Rebuild from audit with
`python scripts/03_analysis/alarm/clock_schema.py --from-audit-db1`.

## Legacy (root)

`Subjects_data.xlsx`, `master_table_monthly_topics.xlsx`, Sept 2025 topics Excel, backups, date-comparison CSVs.
