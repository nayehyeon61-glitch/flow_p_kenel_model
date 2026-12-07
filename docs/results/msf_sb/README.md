# msf_sb results (1.5 deg daily, 32-year training, test year 2017)

Copied from `physical_guide_flowmatching/runs/gnn_1p5_daily_32y/` (that repo ignores `runs/`).
Produced 2026-12-06 (score runs finished 13:22, report 17:20, bias maps 18:36).

| File | Content |
|---|---|
| `msf_sb_report.pdf` | msf_sb report |
| `report_score_msf_gnph.txt` | 65-channel nRMSE, z500 RMSE, mean ACC at leads 1/3/5/7/10 d for gnp/gnph msf variants (uni, band, scale, sb, sbf) and baselines |
| `report_score_best.txt` | best + 32-year run scores |
| `breakdown_score_msf_gnph/` | per-band breakdown of gnph_msf_sb vs gnif, gnn, gnp_msf_sb, gnph, kai, kai_ro |
| `score_msf_gnp.json`, `score_msf_gnph.json` | full scores |
| `score_msf_*_biasmap.json` | bias-map scores |

Left out (size): `score_*_raw.npz` (16-96 MB) and `bias_map/*.nc` (21 MB each); they remain on the server.

Headline (test 2017, 119 ICs, 65-channel nRMSE at 1/3/5/7/10 d):

- gnp_msf_sb  0.1044 / 0.1994 / 0.2939 / 0.3730 / 0.4420 (gnp: 0.1052 / 0.2013 / 0.3025 / 0.3982 / 0.4941)
- gnph_msf_sb 0.1088 / 0.2046 / 0.2993 / 0.3782 / 0.4472 (gnph: 0.1097 / 0.2057 / 0.3038 / 0.3929 / 0.4843)
