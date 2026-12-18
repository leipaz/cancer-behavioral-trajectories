# Clinical dates

```
data/processed/clinical/
├── DB1/   # fechas_cnio_oct_2_2026.xlsx + clock_bbdd.xlsx (alarm)
├── DB2/
├── DB3/
└── …      # legacy root tables (Subjects_data, master topics, …)
```

| Path | Role |
|------|------|
| `DB*/fechas_cnio_oct_2_2026.xlsx` | Clinic-side dates per window |
| `DB1/clock_bbdd.xlsx` | Canonical alarm clock (`id`, inicio/fin/evento, `t_evento`) |

Alarm outputs: [`results/alarm/main_alarm/`](../../../results/alarm/).  
Legacy root Excels / CSVs are kept for older notebook paths only.
