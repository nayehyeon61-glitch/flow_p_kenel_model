# The 711 stack: fitted on 2016, scored on 2017 (60 ICs)

5.625 deg (16-year cores, 2017, z500 day 10): two cores' bands 717.6 -> four cores 714.6 -> + 16-year climatology and the neighbouring levels 713.4 -> + the measure continuation 711.0. On this grid the climatology of stats.npz is already the training years' (+-15 days), so the climatology piece is in every row.

Cores: core_u64,core_u64_ng,core_u64_s1,core_u64_ng_s1


## z500 RMSE of the conditioned mean (m2/s2), day 1 / 3 / 5 / 7 / 10

| mean | day 1 | day 3 | day 5 | day 7 | day 10 |
| --- | --- | --- | --- | --- | --- |
| two cores: bands of the cores' average (the invariant-measure condition per band) | 113.5 | 309.7 | 488.3 | 611.8 | 704.6 |
| 4 cores: bands of the cores' average (the invariant-measure condition per band) | 108.5 | 301.7 | 480.0 | 605.6 | 699.5 |
| 4 cores: + the neighbouring levels | 108.2 | 300.6 | 479.0 | 605.0 | 698.8 |
| 4 cores: + the measure continuation mc0, mc3 (the 711 stack, mean cm) | 107.8 | 299.5 | 478.7 | 604.2 | 697.0 |

## t850 RMSE of the conditioned mean (K), day 1 / 3 / 5 / 7 / 10

| mean | day 1 | day 3 | day 5 | day 7 | day 10 |
| --- | --- | --- | --- | --- | --- |
| two cores: bands of the cores' average (the invariant-measure condition per band) | 1.160 | 1.861 | 2.342 | 2.720 | 2.983 |
| 4 cores: bands of the cores' average (the invariant-measure condition per band) | 1.145 | 1.835 | 2.318 | 2.701 | 2.974 |
| 4 cores: + the neighbouring levels | 1.121 | 1.786 | 2.280 | 2.675 | 2.958 |
| 4 cores: + the measure continuation mc0, mc3 (the 711 stack, mean cm) | 1.118 | 1.770 | 2.261 | 2.655 | 2.940 |

## t2m RMSE of the conditioned mean (K), day 1 / 3 / 5 / 7 / 10

| mean | day 1 | day 3 | day 5 | day 7 | day 10 |
| --- | --- | --- | --- | --- | --- |
| two cores: bands of the cores' average (the invariant-measure condition per band) | 0.913 | 1.478 | 1.786 | 2.011 | 2.172 |
| 4 cores: bands of the cores' average (the invariant-measure condition per band) | 0.901 | 1.458 | 1.770 | 1.997 | 2.165 |
| 4 cores: + the neighbouring levels | 0.901 | 1.458 | 1.770 | 1.997 | 2.165 |
| 4 cores: + the measure continuation mc0, mc3 (the 711 stack, mean cm) | 0.896 | 1.436 | 1.743 | 1.978 | 2.151 |

## Increments of z500 on the test year (paired bootstrap, 95 %)

- day 1: four cores' bands − two cores' bands -4.98 (unpaired); vert − bands [-0.3, -0.38, -0.21]; vert+math − bands [-0.74, -0.97, -0.51]
- day 3: four cores' bands − two cores' bands -7.99 (unpaired); vert − bands [-1.1, -1.52, -0.69]; vert+math − bands [-2.16, -3.31, -1.1]
- day 5: four cores' bands − two cores' bands -8.24 (unpaired); vert − bands [-1.03, -1.54, -0.59]; vert+math − bands [-1.32, -2.37, -0.29]
- day 7: four cores' bands − two cores' bands -6.26 (unpaired); vert − bands [-0.52, -1.07, -0.06]; vert+math − bands [-1.41, -2.3, -0.49]
- day 10: four cores' bands − two cores' bands -5.1 (unpaired); vert − bands [-0.64, -1.12, -0.15]; vert+math − bands [-2.5, -3.68, -1.36]

## CRPS: the kernels on the conditioned mean (scripts/mix_fixed.py; base = the + model's half and half)

```
== runs/fpk_plus/mixmat711_2017.npz  year 2017  ICs 60  leads [1, 3, 5, 7, 10]
   atoms: {'sdress45': 44.0}
   base crps [0.0884 0.1448 0.1832 0.2099 0.2299]  z500 [113.7 311.4 490.  612.6 704.8]  ss [1.097 1.032 0.989 0.969 0.984]  nrmse [0.1719 0.2866 0.3666 0.4211 0.4598]
   base by group, day 10: {'z': 0.1073, 'q': 0.2549, 't': 0.1086, 'u': 0.3105, 'v': 0.4224, 'surface': 0.1}
-- sph_p@cm=0.3,sph_ng_p@cm=0.3,sdress45:cm=0.4
   diff x1e4 -47.2 [-48.5,-45.4]  -68.2 [-71.7,-64.7]  -62.6 [-67.9,-57.6]  -51.3 [-57.4,-44.9]  -52.9 [-60.5,-45.3]
   rel % [-5.34 -4.71 -3.42 -2.44 -2.3 ]  t [-58.6 -36.7 -23.6 -16.4 -13.4]  dates improved % [100. 100. 100.  98.  95.]
   z500 [107.7 299.3 479.5 605.9 698.9]  ss [1.058 1.018 0.989 0.976 0.993]  nrmse [0.164  0.2743 0.3563 0.414  0.4546]  | z500 of the mean of 8 drawn members [110.2 306.5 490.5 619.8 715.3]
   energy score rel % -4.73 [-4.88,-4.54]  -3.96 [-4.21,-3.69]  -2.51 [-2.84,-2.20]  -1.39 [-1.73,-1.05]  -1.29 [-1.65,-0.94]
   by group % (day 5 | day 10): z -3.13|-2.50  q -3.54|-3.47  t -3.71|-2.45  u -3.65|-2.19  v -3.17|-1.53  surface -3.32|-2.87
-- sph_p@cm=0.3,sph_ng_p@cm=0.3,asdress45:cm=0.4
   diff x1e4 -47.1 [-48.4,-45.4]  -68.4 [-71.7,-64.9]  -62.7 [-67.8,-57.5]  -53.3 [-58.4,-47.9]  -48.2 [-54.4,-42.0]
   rel % [-5.33 -4.72 -3.42 -2.54 -2.1 ]  t [-59.5 -38.6 -23.4 -20.1 -14.9]  dates improved % [100. 100. 100.  98.  95.]
   z500 [107.7 299.3 479.5 605.9 698.9]  ss [1.058 1.017 0.989 0.977 0.994]  nrmse [0.164  0.2743 0.3563 0.414  0.4546]  | z500 of the mean of 8 drawn members [107.7 299.3 479.5 605.9 698.9]
   energy score rel % -4.78 [-4.92,-4.59]  -4.05 [-4.30,-3.80]  -2.59 [-2.90,-2.27]  -1.60 [-1.88,-1.30]  -1.25 [-1.55,-0.97]
   by group % (day 5 | day 10): z -3.20|-2.24  q -3.30|-3.03  t -3.74|-2.32  u -3.67|-2.08  v -3.29|-1.39  surface -3.33|-2.68
-- sph_p@cm=0.5,sph_ng_p@cm=0.5
   diff x1e4 -38.4 [-39.5,-37.1]  -59.7 [-62.9,-56.4]  -54.6 [-59.5,-49.8]  -44.9 [-50.1,-40.0]  -36.0 [-41.5,-30.3]
   rel % [-4.35 -4.12 -2.98 -2.14 -1.56]  t [-61.2 -35.5 -21.4 -17.4 -11.9]  dates improved % [100. 100. 100.  98.  93.]
   z500 [107.8 299.5 478.7 604.2 697. ]  ss [1.085 1.019 0.978 0.961 0.983]  nrmse [0.1645 0.2749 0.3565 0.4135 0.4539]  | z500 of the mean of 8 drawn members [107.8 299.5 478.7 604.2 697. ]
   energy score rel % -4.30 [-4.43,-4.15]  -3.87 [-4.11,-3.63]  -2.60 [-2.90,-2.28]  -1.70 [-1.97,-1.43]  -1.26 [-1.55,-0.97]
   by group % (day 5 | day 10): z -3.00|-1.76  q -2.13|-1.55  t -3.51|-1.94  u -3.48|-1.84  v -3.12|-1.25  surface -2.33|-1.26
```
