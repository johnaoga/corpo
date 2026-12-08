# Tables of the paper, regenerated from report/data

## figure09_regret_ml1m

| operator   | method         | study            | condition         |   coverage |   regret |       lo |       hi |   reference |   change |   regret_reference_users |   regret_own |
|:-----------|:---------------|:-----------------|:------------------|-----------:|---------:|---------:|---------:|------------:|---------:|-------------------------:|-------------:|
| cf         | reference      | B_domain_ml1m    | cp rv1 opt0       |     1      | 0.03759  | 0.03759  | 0.03759  |     0.03759 |   0      |                 0.03756  |     0.03757  |
| cf         | possible       | B_domain_ml1m    | cp rv1 opt1       |     0.5649 | 0.02948  | 0.02908  | 0.02988  |     0.03759 |  -0.2157 |                 0.02902  |     0.02706  |
| cf         | robust         | E_semantics_ml1m | cp rv1 rob        |     0.9991 | 0.02406  | 0.02365  | 0.02449  |     0.03759 |  -0.3598 |                 0.02331  |     0.02331  |
| cf         | plausible      | D_plaus_ml1m     | cp rv1 opt1 pl1   |     0.5649 | 0.01704  | 0.01638  | 0.01777  |     0.03759 |  -0.5467 |                 0.01591  |     0.006021 |
| cf         | robust delta=1 | E_semantics_ml1m | cp rv1 rob imd1   |     0.9967 | 0.006205 | 0.005563 | 0.006988 |     0.03759 |  -0.8349 |                 0.004064 |     0.004052 |
| cf         | point          | E_semantics_ml1m | cp rv1 rob imd0.5 |     0.9948 | 0.00532  | 0.004642 | 0.006108 |     0.03759 |  -0.8585 |                 0.002916 |     0.002868 |
| cf         | B5             | C_baselines      | b5_pipeline       |     0.9661 | 0.2098   | 0.2063   | 0.2131   |     0.03759 |   4.58   |                 0.203    |     0.1384   |
| mf         | reference      | B_domain_ml1m    | cp rv1 opt0       |     1      | 0.03599  | 0.03599  | 0.03599  |     0.03599 |   0      |                 0.03659  |     0.03657  |
| mf         | possible       | B_domain_ml1m    | cp rv1 opt1       |     0.6205 | 0.03023  | 0.02985  | 0.03061  |     0.03599 |  -0.1602 |                 0.03066  |     0.02944  |
| mf         | robust         | E_semantics_ml1m | cp rv1 rob        |     0.9975 | 0.01846  | 0.01788  | 0.01906  |     0.03599 |  -0.487  |                 0.01856  |     0.01856  |
| mf         | plausible      | D_plaus_ml1m     | cp rv1 opt1 pl1   |     0.6188 | 0.01543  | 0.01472  | 0.01617  |     0.03599 |  -0.5714 |                 0.01544  |     0.007175 |
| mf         | robust delta=1 | E_semantics_ml1m | cp rv1 rob imd1   |     0.9885 | 0.003743 | 0.002941 | 0.004562 |     0.03599 |  -0.896  |                 0.003364 |     0.003072 |
| mf         | point          | E_semantics_ml1m | cp rv1 rob imd0.5 |     0.9866 | 0.002828 | 0.001974 | 0.003646 |     0.03599 |  -0.9214 |                 0.002424 |     0.002093 |
| mf         | B5             | C_baselines      | b5_pipeline       |     0.9988 | 0.7828   | 0.7793   | 0.7864   |     0.03599 |  20.75   |                 0.7803   |     0.5917   |
| ease       | reference      | B_domain_ml1m    | cp rv1 opt0       |     1      | 0.01937  | 0.01937  | 0.01937  |     0.01937 |   0      |                 0.01955  |     0.01955  |
| ease       | possible       | B_domain_ml1m    | cp rv1 opt1       |     0.6595 | 0.01702  | 0.01685  | 0.01721  |     0.01937 |  -0.1209 |                 0.01711  |     0.01625  |
| ease       | robust         | E_semantics_ml1m | cp rv1 rob        |     0.9995 | 0.01129  | 0.01093  | 0.01165  |     0.01937 |  -0.4169 |                 0.01115  |     0.01115  |
| ease       | plausible      | D_plaus_ml1m     | cp rv1 opt1 pl1   |     0.6586 | 0.00848  | 0.008101 | 0.008894 |     0.01937 |  -0.5621 |                 0.00822  |     0.004095 |
| ease       | robust delta=1 | E_semantics_ml1m | cp rv1 rob imd1   |     0.9945 | 0.002521 | 0.002071 | 0.002986 |     0.01937 |  -0.8698 |                 0.001887 |     0.001816 |
| ease       | point          | E_semantics_ml1m | cp rv1 rob imd0.5 |     0.9935 | 0.002078 | 0.001631 | 0.002566 |     0.01937 |  -0.8927 |                 0.001425 |     0.001304 |
| ease       | B5             | C_baselines      | b5_pipeline       |     0.9998 | 0.7268   | 0.7231   | 0.7306   |     0.01937 |  36.53   |                 0.722    |     0.4564   |

## figure10_plausible_lambda

| operator   |   plaus_lambda |   coverage |   regret_fallback |   regret_own |   reference |    point |
|:-----------|---------------:|-----------:|------------------:|-------------:|------------:|---------:|
| cf         |          0.003 |     0.5649 |          0.02909  |     0.0264   |     0.03759 | 0.00532  |
| cf         |          0.01  |     0.5649 |          0.02824  |     0.02496  |     0.03759 | 0.00532  |
| cf         |          0.03  |     0.5649 |          0.02565  |     0.02058  |     0.03759 | 0.00532  |
| cf         |          0.1   |     0.5649 |          0.02082  |     0.01242  |     0.03759 | 0.00532  |
| cf         |          0.3   |     0.5649 |          0.01794  |     0.007549 |     0.03759 | 0.00532  |
| cf         |          1     |     0.5649 |          0.01704  |     0.006021 |     0.03759 | 0.00532  |
| cf         |         10     |     0.5649 |          0.01686  |     0.005712 |     0.03759 | 0.00532  |
| ease       |          0.003 |     0.659  |          0.01441  |     0.01253  |     0.01937 | 0.002078 |
| ease       |          0.01  |     0.6586 |          0.01241  |     0.009683 |     0.01937 | 0.002078 |
| ease       |          0.03  |     0.6586 |          0.01054  |     0.007017 |     0.01937 | 0.002078 |
| ease       |          0.1   |     0.6591 |          0.008941 |     0.004773 |     0.01937 | 0.002078 |
| ease       |          0.3   |     0.6588 |          0.008505 |     0.00413  |     0.01937 | 0.002078 |
| ease       |          1     |     0.6586 |          0.00848  |     0.004095 |     0.01937 | 0.002078 |
| ease       |         10     |     0.6586 |          0.008352 |     0.003915 |     0.01937 | 0.002078 |
| mf         |          0.003 |     0.6188 |          0.02842  |     0.02667  |     0.03599 | 0.002828 |
| mf         |          0.01  |     0.6182 |          0.02567  |     0.02251  |     0.03599 | 0.002828 |
| mf         |          0.03  |     0.6187 |          0.02238  |     0.01757  |     0.03599 | 0.002828 |
| mf         |          0.1   |     0.6183 |          0.01846  |     0.01167  |     0.03599 | 0.002828 |
| mf         |          0.3   |     0.6192 |          0.01618  |     0.008321 |     0.03599 | 0.002828 |
| mf         |          1     |     0.6188 |          0.01543  |     0.007175 |     0.03599 | 0.002828 |
| mf         |         10     |     0.6192 |          0.0151   |     0.006715 |     0.03599 | 0.002828 |

## figure11_anchor_shift_ml1m

| operator   | method             | shift   | study            | condition              |   regret |   regret_reference_users |   coverage |   reference |
|:-----------|:-------------------|:--------|:-----------------|:-----------------------|---------:|-------------------------:|-----------:|------------:|
| cf         | point              | 0       | E_semantics_ml1m | cp rv1 rob imd0.5      | 0.00532  |                 0.002916 |     0.9948 |     0.03759 |
| cf         | point              | 1       | R1_bias_ml1m     | cp rv1 rob imd0.5 sh+1 | 0.006119 |                 0.004176 |     0.9983 |     0.03759 |
| cf         | point              | -1      | R1_bias_ml1m     | cp rv1 rob imd0.5 sh-1 | 0.009193 |                 0.006595 |     0.9923 |     0.03759 |
| cf         | point              | noise   | R1_bias_ml1m     | cp rv1 rob imd0.5 nz1  | 0.007738 |                 0.005331 |     0.9927 |     0.03759 |
| cf         | robust delta=1     | 0       | E_semantics_ml1m | cp rv1 rob imd1        | 0.006205 |                 0.004064 |     0.9967 |     0.03759 |
| cf         | robust delta=1     | 1       | R1_bias_ml1m     | cp rv1 rob imd1 sh+1   | 0.004738 |                 0.002898 |     0.9993 |     0.03759 |
| cf         | robust delta=1     | -1      | R1_bias_ml1m     | cp rv1 rob imd1 sh-1   | 0.01253  |                 0.01031  |     0.993  |     0.03759 |
| cf         | robust delta=1     | noise   | R1_bias_ml1m     | cp rv1 rob imd1 nz1    | 0.008364 |                 0.006236 |     0.9932 |     0.03759 |
| cf         | robust delta=2     | 0       | E_semantics_ml1m | cp rv1 rob imd2        | 0.01146  |                 0.009966 |     0.9993 |     0.03759 |
| cf         | robust delta=2     | 1       | R1_bias_ml1m     | cp rv1 rob imd2 sh+1   | 0.00712  |                 0.005466 |     1      |     0.03759 |
| cf         | robust delta=2     | -1      | R1_bias_ml1m     | cp rv1 rob imd2 sh-1   | 0.02134  |                 0.01997  |     0.9967 |     0.03759 |
| cf         | robust delta=2     | noise   | R1_bias_ml1m     | cp rv1 rob imd2 nz1    | 0.01351  |                 0.0119   |     0.9972 |     0.03759 |
| cf         | plausible lambda=1 | 0       | D_plaus_ml1m     | cp rv1 opt1 pl1        | 0.01704  |                 0.01591  |     0.5649 |     0.03759 |
| cf         | plausible lambda=1 | 1       | R1_bias_ml1m     | cp rv1 opt1 pl1 sh+1   | 0.01722  |                 0.0161   |     0.5649 |     0.03759 |
| cf         | plausible lambda=1 | -1      | R1_bias_ml1m     | cp rv1 opt1 pl1 sh-1   | 0.01919  |                 0.01818  |     0.5649 |     0.03759 |
| cf         | plausible lambda=1 | noise   | R1_bias_ml1m     | cp rv1 opt1 pl1 nz1    | 0.01807  |                 0.017    |     0.5649 |     0.03759 |
| cf         | possible delta=1   | 0       | B_domain_ml1m    | cp rv1 opt1 imd1       | 0.0255   |                 0.02483  |     0.3286 |     0.03759 |
| cf         | possible delta=1   | 1       | R1_bias_ml1m     | cp rv1 opt1 imd1 sh+1  | 0.02492  |                 0.02422  |     0.333  |     0.03759 |
| cf         | possible delta=1   | -1      | R1_bias_ml1m     | cp rv1 opt1 imd1 sh-1  | 0.02801  |                 0.02747  |     0.3208 |     0.03759 |
| cf         | possible delta=1   | noise   | R1_bias_ml1m     | cp rv1 opt1 imd1 nz1   | 0.02622  |                 0.02559  |     0.3239 |     0.03759 |
| mf         | point              | 0       | E_semantics_ml1m | cp rv1 rob imd0.5      | 0.002828 |                 0.002424 |     0.9866 |     0.03599 |
| mf         | point              | 1       | R1_bias_ml1m     | cp rv1 rob imd0.5 sh+1 | 0.003666 |                 0.003272 |     0.9857 |     0.03599 |
| mf         | point              | -1      | R1_bias_ml1m     | cp rv1 rob imd0.5 sh-1 | 0.005641 |                 0.005209 |     0.9862 |     0.03599 |
| mf         | point              | noise   | R1_bias_ml1m     | cp rv1 rob imd0.5 nz1  | 0.004537 |                 0.004149 |     0.9862 |     0.03599 |
| mf         | robust delta=1     | 0       | E_semantics_ml1m | cp rv1 rob imd1        | 0.003743 |                 0.003364 |     0.9885 |     0.03599 |
| mf         | robust delta=1     | 1       | R1_bias_ml1m     | cp rv1 rob imd1 sh+1   | 0.003023 |                 0.002585 |     0.9883 |     0.03599 |
| mf         | robust delta=1     | -1      | R1_bias_ml1m     | cp rv1 rob imd1 sh-1   | 0.007973 |                 0.007619 |     0.9898 |     0.03599 |
| mf         | robust delta=1     | noise   | R1_bias_ml1m     | cp rv1 rob imd1 nz1    | 0.00521  |                 0.004873 |     0.99   |     0.03599 |
| mf         | robust delta=2     | 0       | E_semantics_ml1m | cp rv1 rob imd2        | 0.007938 |                 0.007683 |     0.9939 |     0.03599 |
| mf         | robust delta=2     | 1       | R1_bias_ml1m     | cp rv1 rob imd2 sh+1   | 0.004844 |                 0.004508 |     0.9919 |     0.03599 |
| mf         | robust delta=2     | -1      | R1_bias_ml1m     | cp rv1 rob imd2 sh-1   | 0.0151   |                 0.01488  |     0.9941 |     0.03599 |
| mf         | robust delta=2     | noise   | R1_bias_ml1m     | cp rv1 rob imd2 nz1    | 0.009112 |                 0.008889 |     0.9937 |     0.03599 |
| mf         | plausible lambda=1 | 0       | D_plaus_ml1m     | cp rv1 opt1 pl1        | 0.01543  |                 0.01544  |     0.6188 |     0.03599 |
| mf         | plausible lambda=1 | 1       | R1_bias_ml1m     | cp rv1 opt1 pl1 sh+1   | 0.01546  |                 0.01548  |     0.619  |     0.03599 |
| mf         | plausible lambda=1 | -1      | R1_bias_ml1m     | cp rv1 opt1 pl1 sh-1   | 0.01728  |                 0.01735  |     0.618  |     0.03599 |
| mf         | plausible lambda=1 | noise   | R1_bias_ml1m     | cp rv1 opt1 pl1 nz1    | 0.01622  |                 0.01626  |     0.619  |     0.03599 |
| mf         | possible delta=1   | 0       | B_domain_ml1m    | cp rv1 opt1 imd1       | 0.02248  |                 0.02269  |     0.3818 |     0.03599 |
| mf         | possible delta=1   | 1       | R1_bias_ml1m     | cp rv1 opt1 imd1 sh+1  | 0.02169  |                 0.02188  |     0.3786 |     0.03599 |
| mf         | possible delta=1   | -1      | R1_bias_ml1m     | cp rv1 opt1 imd1 sh-1  | 0.02536  |                 0.02566  |     0.3837 |     0.03599 |
| mf         | possible delta=1   | noise   | R1_bias_ml1m     | cp rv1 opt1 imd1 nz1   | 0.02299  |                 0.02322  |     0.3812 |     0.03599 |
| ease       | point              | 0       | E_semantics_ml1m | cp rv1 rob imd0.5      | 0.002078 |                 0.001425 |     0.9935 |     0.01937 |
| ease       | point              | 1       | R1_bias_ml1m     | cp rv1 rob imd0.5 sh+1 | 0.002814 |                 0.002184 |     0.9923 |     0.01937 |
| ease       | point              | -1      | R1_bias_ml1m     | cp rv1 rob imd0.5 sh-1 | 0.003618 |                 0.002795 |     0.9928 |     0.01937 |
| ease       | point              | noise   | R1_bias_ml1m     | cp rv1 rob imd0.5 nz1  | 0.003139 |                 0.002471 |     0.9928 |     0.01937 |
| ease       | robust delta=1     | 0       | E_semantics_ml1m | cp rv1 rob imd1        | 0.002521 |                 0.001887 |     0.9945 |     0.01937 |
| ease       | robust delta=1     | 1       | R1_bias_ml1m     | cp rv1 rob imd1 sh+1   | 0.002424 |                 0.001845 |     0.9943 |     0.01937 |
| ease       | robust delta=1     | -1      | R1_bias_ml1m     | cp rv1 rob imd1 sh-1   | 0.004923 |                 0.004177 |     0.9943 |     0.01937 |
| ease       | robust delta=1     | noise   | R1_bias_ml1m     | cp rv1 rob imd1 nz1    | 0.003636 |                 0.002893 |     0.9948 |     0.01937 |
| ease       | robust delta=2     | 0       | E_semantics_ml1m | cp rv1 rob imd2        | 0.005067 |                 0.004591 |     0.9978 |     0.01937 |
| ease       | robust delta=2     | 1       | R1_bias_ml1m     | cp rv1 rob imd2 sh+1   | 0.003352 |                 0.002811 |     0.9955 |     0.01937 |
| ease       | robust delta=2     | -1      | R1_bias_ml1m     | cp rv1 rob imd2 sh-1   | 0.009136 |                 0.008727 |     0.9976 |     0.01937 |
| ease       | robust delta=2     | noise   | R1_bias_ml1m     | cp rv1 rob imd2 nz1    | 0.005803 |                 0.005308 |     0.9964 |     0.01937 |
| ease       | plausible lambda=1 | 0       | D_plaus_ml1m     | cp rv1 opt1 pl1        | 0.00848  |                 0.00822  |     0.6586 |     0.01937 |
| ease       | plausible lambda=1 | 1       | R1_bias_ml1m     | cp rv1 opt1 pl1 sh+1   | 0.008772 |                 0.008524 |     0.6597 |     0.01937 |
| ease       | plausible lambda=1 | -1      | R1_bias_ml1m     | cp rv1 opt1 pl1 sh-1   | 0.009615 |                 0.009402 |     0.6583 |     0.01937 |
| ease       | plausible lambda=1 | noise   | R1_bias_ml1m     | cp rv1 opt1 pl1 nz1    | 0.009149 |                 0.008916 |     0.6586 |     0.01937 |
| ease       | possible delta=1   | 0       | B_domain_ml1m    | cp rv1 opt1 imd1       | 0.01217  |                 0.01206  |     0.4378 |     0.01937 |
| ease       | possible delta=1   | 1       | R1_bias_ml1m     | cp rv1 opt1 imd1 sh+1  | 0.01143  |                 0.01129  |     0.4331 |     0.01937 |
| ease       | possible delta=1   | -1      | R1_bias_ml1m     | cp rv1 opt1 imd1 sh-1  | 0.01397  |                 0.01394  |     0.4385 |     0.01937 |
| ease       | possible delta=1   | noise   | R1_bias_ml1m     | cp rv1 opt1 imd1 nz1   | 0.01255  |                 0.01246  |     0.4376 |     0.01937 |

## table04_model_size

| operator   |   |M_u| median |   |M_u| p90 |   |A_u| median |   |A_u| p90 |   variable candidates median |   variable candidates p90 |   linking size median |   linking size p90 |   largest support median |   largest support p90 |   |M_u| mean |   |M_u| max |
|:-----------|---------------:|------------:|---------------:|------------:|-----------------------------:|--------------------------:|----------------------:|-------------------:|-------------------------:|----------------------:|-------------:|------------:|
| item-kNN   |             15 |          64 |             11 |          34 |                           45 |                        50 |                    84 |                155 |                        4 |                     6 |        26.49 |         370 |
| PureSVD    |             15 |          64 |             15 |          64 |                           50 |                        50 |                   750 |               3200 |                       15 |                    64 |        26.49 |         370 |
| EASE       |             15 |          64 |             15 |          64 |                           50 |                        50 |                   750 |               3200 |                       15 |                    64 |        26.49 |         370 |

## table06_datasets

| dataset          |   users |   items |   ratings |   unrated |   density_pct |   genres |   providers | scale   | truth   |
|:-----------------|--------:|--------:|----------:|----------:|--------------:|---------:|------------:|:--------|:--------|
| ml-1m            |    6040 |    3706 |   1000209 |         0 |          4.47 |       18 |          18 | 1-5     | True    |
| kuairec          |    1411 |    3327 |    198378 |         0 |          4.23 |       31 |        2031 | 1-5     | True    |
| yahoo-r3         |    5400 |    1000 |    129179 |         0 |          2.39 |        0 |           0 | 1-5     | True    |
| coat             |     290 |     300 |      6960 |         0 |          8    |       16 |           0 | 1-5     | True    |
| ml-10m           |   69878 |   10677 |  10000054 |         0 |          1.34 |       19 |          19 | 1-5     | False   |
| goodreads-comics |   44956 |   10000 |   2834778 |     92184 |          0.65 |        9 |        1594 | 1-5     | False   |
| bookcrossing     |    2462 |    9487 |     82246 |    160469 |          1.04 |        0 |         527 | 1-10    | False   |
| amazon-vg        |    3052 |    2626 |     75637 |         0 |          0.94 |       29 |         214 | 1-5     | False   |

## table08_ndcg_ml1m

| method              |   cf NDCG |   cf delta |     cf lo |     cf hi |   mf NDCG |   mf delta |     mf lo |     mf hi |   ease NDCG |   ease delta |   ease lo |   ease hi |
|:--------------------|----------:|-----------:|----------:|----------:|----------:|-----------:|----------:|----------:|------------:|-------------:|----------:|----------:|
| reference           |    0.2718 |   0        |  0        |  0        |   0.3286  |   0        |  0        |  0        |      0.3995 |     0        |  0        |  0        |
| possible            |    0.2752 |   0.003443 |  0.002376 |  0.004523 |   0.3305  |   0.00192  |  0.001278 |  0.002565 |      0.4006 |     0.001097 |  0.000518 |  0.0017   |
| robust              |    0.2783 |   0.006491 |  0.005107 |  0.007853 |   0.3326  |   0.003947 |  0.002676 |  0.005115 |      0.4036 |     0.004077 |  0.002981 |  0.005254 |
| plausible           |    0.2796 |   0.007855 |  0.006286 |  0.009577 |   0.3353  |   0.006698 |  0.005351 |  0.008106 |      0.404  |     0.004531 |  0.003322 |  0.005797 |
| robust delta=1      |    0.2842 |   0.01238  |  0.01032  |  0.01448  |   0.3404  |   0.01174  |  0.01011  |  0.0134   |      0.4069 |     0.007456 |  0.005838 |  0.009132 |
| point               |    0.2846 |   0.0128   |  0.01073  |  0.015    |   0.3403  |   0.01166  |  0.009856 |  0.01343  |      0.4069 |     0.007454 |  0.005779 |  0.009145 |
| B1 (no constraints) |    0.2787 |   0.006926 |  0.004868 |  0.009199 |   0.3381  |   0.009487 |  0.007609 |  0.01129  |      0.4101 |     0.0106   |  0.008552 |  0.01243  |
| MMR                 |    0.2578 |  -0.01394  | -0.01632  | -0.01131  |   0.3122  |  -0.01644  | -0.01879  | -0.01416  |      0.4076 |     0.008159 |  0.00606  |  0.01008  |
| B5                  |    0.1915 |  -0.0803   | -0.08476  | -0.07595  |   0.06135 |  -0.2673   | -0.2729   | -0.2618   |      0.0593 |    -0.3402   | -0.346    | -0.3341   |

## table09_violations_ml1m

| method                                    |   cat cf |   cat mf |   cat ease |   div cf |   div mf |   div ease |   expl cf |   expl mf |   expl ease |
|:------------------------------------------|---------:|---------:|-----------:|---------:|---------:|-----------:|----------:|----------:|------------:|
| B1 (top-N)                                |    77.55 |    63.64 |      69.5  |   10.78  |   30.81  |          0 |    0.2649 |     3.344 |       2.815 |
| MMR                                       |    70.3  |    46.8  |      68.28 |    1.838 |    3.659 |          0 |    0.8113 |     9.305 |       3.444 |
| CPFair (greedy)                           |    75.75 |    62.67 |      69.24 |   10.6   |   30.15  |          0 |    0.4636 |     2.93  |       2.517 |
| constraint model (max over CP conditions) |     0    |     0    |       0    |    0     |    0     |          0 |    0      |     0     |       0     |

## table10_solving_cpsat

| warm_start   | operator   |   timeouts no rule |   p95 ms no rule |   infeasible no rule |   timeouts Sort counting rules |   p95 ms Sort counting rules |   infeasible Sort counting rules |   timeouts pairwise rule |   p95 ms pairwise rule |   infeasible pairwise rule |
|:-------------|:-----------|-------------------:|-----------------:|---------------------:|-------------------------------:|-----------------------------:|---------------------------------:|-------------------------:|-----------------------:|---------------------------:|
| False        | mf         |              5.116 |            3e+04 |                37.98 |                          4.752 |                        3e+04 |                            38.05 |                   3.411  |              2.987e+04 |                      38.59 |
| False        | ease       |              5.315 |            3e+04 |                35.02 |                          4.901 |                        3e+04 |                            35.03 |                   3.311  |              2.976e+04 |                      35.86 |
| True         | mf         |              1.391 |         5246     |                38.05 |                          1.457 |                     5059     |                            38.08 |                   0.3974 |           1504         |                      38.59 |
| True         | ease       |              1.556 |         1642     |                34.98 |                          1.523 |                     1422     |                            34.98 |                   0.3477 |           1435         |                      35.86 |

## table10_solving_minizinc

| operator   |   infeasible dec |   infeasible Sort |   unfinished dec |   unfinished Sort |   median nodes dec |   median nodes Sort |
|:-----------|-----------------:|------------------:|-----------------:|------------------:|-------------------:|--------------------:|
| item-kNN   |               49 |              49   |              2   |                 2 |              294.5 |                 246 |
| PureSVD    |               37 |              37   |             14.5 |                15 |             2115   |                2316 |
| EASE       |               34 |              35.5 |             17   |                16 |             4301   |                3236 |

## table11_infeasibility_causes_ml1m

| dataset   | operator   | class                                                    |   n_users |   pct_of_infeasible |   pct_of_users |
|:----------|:-----------|:---------------------------------------------------------|----------:|--------------------:|---------------:|
| ml-1m     | cf         | Opt x Cat: dropping the genre caps alone fixes it        |      2122 |                75.7 |          35.13 |
| ml-1m     | cf         | Opt x Div: dropping diversity alone fixes it             |        96 |                 3.4 |           1.59 |
| ml-1m     | cf         | either Cat or Div alone fixes it                         |        48 |                 1.7 |           0.79 |
| ml-1m     | cf         | needs two families relaxed (Cat+Div, Cat+Expl, Div+Expl) |       221 |                 7.9 |           3.66 |
| ml-1m     | cf         | Expl alone fixes it (possibly also Cat/Div)              |         6 |                 0.2 |           0.1  |
| ml-1m     | cf         | infeasible even without (Opt)                            |       310 |                11.1 |           5.13 |
| ml-1m     | mf         | Opt x Cat: dropping the genre caps alone fixes it        |      1166 |                50.7 |          19.3  |
| ml-1m     | mf         | Opt x Div: dropping diversity alone fixes it             |       388 |                16.9 |           6.42 |
| ml-1m     | mf         | either Cat or Div alone fixes it                         |        62 |                 2.7 |           1.03 |
| ml-1m     | mf         | needs two families relaxed (Cat+Div, Cat+Expl, Div+Expl) |       470 |                20.5 |           7.78 |
| ml-1m     | mf         | Expl alone fixes it (possibly also Cat/Div)              |        62 |                 2.7 |           1.03 |
| ml-1m     | mf         | infeasible even without (Opt)                            |       150 |                 6.5 |           2.48 |
| ml-1m     | ease       | Opt x Cat: dropping the genre caps alone fixes it        |      1813 |                85.7 |          30.02 |
| ml-1m     | ease       | needs two families relaxed (Cat+Div, Cat+Expl, Div+Expl) |        24 |                 1.1 |           0.4  |
| ml-1m     | ease       | Expl alone fixes it (possibly also Cat/Div)              |        47 |                 2.2 |           0.78 |
| ml-1m     | ease       | infeasible even without (Opt)                            |       231 |                10.9 |           3.82 |

## table12_regret_other_datasets

| dataset   | operator   |   reference |    point |   plausible |   robust |   possible |   possible coverage |    B5 |
|:----------|:-----------|------------:|---------:|------------:|---------:|-----------:|--------------------:|------:|
| kuairec   | item-kNN   |      6.912  |   1.111  |      1.093  |    5.071 |     5.109  |               99.79 | 25.53 |
| kuairec   | PureSVD    |      3.313  |   0.1637 |      0.2291 |    1.535 |     3.044  |               99.79 | 67.84 |
| kuairec   | EASE       |      4.181  |   0.2109 |      0.2608 |    2.439 |     3.918  |              100    | 22.88 |
| coat      | item-kNN   |      5.163  | nan      |    nan      |  nan     |     2.989  |              100    | 31.94 |
| coat      | PureSVD    |      8.454  | nan      |    nan      |  nan     |     5.228  |               99.66 | 79.32 |
| coat      | EASE       |      0.8497 | nan      |    nan      |  nan     |     0.8273 |               13.45 | 23.39 |
| yahoo-r3  | item-kNN   |      3.527  | nan      |    nan      |  nan     |     2.064  |               96    | 25.33 |
| yahoo-r3  | PureSVD    |      5.319  | nan      |    nan      |  nan     |     3.972  |               41.65 | 69.44 |
| yahoo-r3  | EASE       |      1.361  | nan      |    nan      |  nan     |     0.8155 |               83.22 | 18.52 |

## table14_anchor_calibration

| dataset   | pool           |            n |      bias |    MAE |   cov d=0.5 |   cov d=1 |   cov d=1.5 |   cov d=2 |
|:----------|:---------------|-------------:|----------:|-------:|------------:|----------:|------------:|----------:|
| yahoo-r3  | hidden         |    2.575e+04 |  0.01445  | 0.9721 |      0.3339 |    0.5975 |      0.7805 |    0.8888 |
| yahoo-r3  | random         |    5.4e+04   |  1.102    | 1.34   |      0.201  |    0.4199 |      0.6108 |    0.7714 |
| coat      | hidden         | 1450         | -0.03794  | 0.9739 |      0.2938 |    0.5738 |      0.791  |    0.9131 |
| coat      | random         | 4640         |  0.373    | 0.953  |      0.2754 |    0.5705 |      0.8065 |    0.9315 |
| kuairec   | hidden         |    3.176e+04 |  0.008074 | 0.8094 |      0.3336 |    0.7053 |      0.8973 |    0.9456 |
| kuairec   | never consumed |    2.822e+05 |  1.079    | 1.431  |      0.2176 |    0.4448 |      0.5943 |    0.6941 |
| ml-1m     | hidden         |    1.6e+05   |  0.02871  | 0.7799 |      0.3912 |    0.696  |      0.8788 |    0.9562 |
| amazon-vg | hidden         |    1.215e+04 |  0.01811  | 0.6746 |      0.5234 |    0.7662 |      0.8791 |    0.9386 |

## table15_provider_exposure

| dataset          | operator   | mode       |   infeasible |   feasible_alone_not_in_batch |   relaxed_lower |   relaxed_upper |   out_slots_pct |   providers_out |   n_providers |   d_ndcg |
|:-----------------|:-----------|:-----------|-------------:|------------------------------:|----------------:|----------------:|----------------:|----------------:|--------------:|---------:|
| ml-1m            | cf         | no (Exp)   |        5.132 |                        nan    |          nan    |          nan    |           3.373 |               7 |            18 | nan      |
| ml-1m            | cf         | batch      |        5.13  |                          0    |          nan    |          nan    |           0.29  |               3 |            18 |  -0.0002 |
| ml-1m            | cf         | sequential |        5.13  |                        nan    |            0.1  |            0.08 |           0     |               1 |            18 |  -0.0015 |
| ml-1m            | mf         | no (Exp)   |        2.483 |                        nan    |          nan    |          nan    |           7.633 |               9 |            18 | nan      |
| ml-1m            | mf         | batch      |        2.48  |                          0    |          nan    |          nan    |           1.63  |               6 |            18 |  -0.0013 |
| ml-1m            | mf         | sequential |        2.48  |                        nan    |            0.33 |            0.1  |           1.41  |               5 |            18 |  -0.0037 |
| ml-1m            | ease       | no (Exp)   |        3.825 |                        nan    |          nan    |          nan    |          10.66  |               8 |            18 | nan      |
| ml-1m            | ease       | batch      |        4.6   |                          0.78 |          nan    |          nan    |           1.74  |               7 |            18 |  -0.0017 |
| ml-1m            | ease       | sequential |        3.82  |                        nan    |            0.1  |            1.09 |           1.59  |               4 |            18 |  -0.0095 |
| goodreads-comics | cf         | no (Exp)   |       14.46  |                        nan    |          nan    |          nan    |          43.5   |            1120 |          1594 | nan      |
| goodreads-comics | cf         | batch      |       82.07  |                         67.61 |          nan    |          nan    |          19.22  |             507 |          1594 |  -0.006  |
| goodreads-comics | cf         | sequential |       14.46  |                        nan    |           19.54 |           40.76 |          22.35  |             713 |          1594 |  -0.025  |
| goodreads-comics | mf         | no (Exp)   |       33.22  |                        nan    |          nan    |          nan    |          83.33  |            1551 |          1594 | nan      |
| goodreads-comics | mf         | batch      |       99.99  |                         66.76 |          nan    |          nan    |         nan     |               0 |          1594 |   0      |
| goodreads-comics | mf         | sequential |       33.22  |                        nan    |            8.08 |           57.79 |          76.59  |            1537 |          1594 |  -0.0123 |
| goodreads-comics | ease       | no (Exp)   |       23.12  |                        nan    |          nan    |          nan    |          63.91  |            1464 |          1594 | nan      |
| goodreads-comics | ease       | batch      |       95.78  |                         72.66 |          nan    |          nan    |          15.62  |             272 |          1594 |  -0.0032 |
| goodreads-comics | ease       | sequential |       23.12  |                        nan    |           14.05 |           46.54 |          41.27  |            1325 |          1594 |  -0.0306 |

## table16_ndcg_no_truth

| dataset          | operator   |   ref infeasible |   NDCG ref |   possible coverage |   delta possible |      lo |     hi |   delta B1 |   delta B5 |   NDCG ref all users (B1 leg) | study            |
|:-----------------|:-----------|-----------------:|-----------:|--------------------:|-----------------:|--------:|-------:|-----------:|-----------:|------------------------------:|:-----------------|
| ml-10m           | item-kNN   |             0.48 |     0.2705 |               51.86 |           0.0043 |  0.0033 | 0.0052 |     0.0025 |    -0.1033 |                        0.2703 | A_ablation_ml10m |
| ml-10m           | PureSVD    |             0.5  |     0.3453 |               31.41 |           0.0008 |  0.0004 | 0.0013 |     0.013  |    -0.2651 |                        0.3444 | A_ablation_ml10m |
| ml-10m           | EASE       |             0.37 |     0.4448 |               72.62 |           0.0018 |  0.0013 | 0.0024 |     0.0033 |    -0.2305 |                        0.4445 | A_ablation_ml10m |
| goodreads-comics | item-kNN   |            14.46 |     0.3537 |               22.41 |           0.0015 |  0.0008 | 0.0022 |     0.0809 |    -0.0827 |                        0.3878 | A_newdata        |
| goodreads-comics | PureSVD    |            33.22 |     0.2738 |                1.66 |           0.0001 | -0.0001 | 0.0003 |     0.063  |    -0.1715 |                        0.3159 | A_newdata        |
| goodreads-comics | EASE       |            23.12 |     0.495  |               22.71 |           0.0006 |  0.0001 | 0.0011 |     0.0032 |    -0.0529 |                        0.5232 | A_newdata        |
| bookcrossing     | item-kNN   |             0    |     0.0487 |               83.06 |           0.0009 | -0.0001 | 0.0019 |    -0.0036 |    -0.0042 |                        0.0487 | A_newdata        |
| bookcrossing     | PureSVD    |             0.37 |     0.0513 |               63.12 |           0.0012 |  0.0004 | 0.0022 |    -0.0016 |    -0.0326 |                        0.0511 | A_newdata        |
| bookcrossing     | EASE       |             0    |     0.0663 |               80.3  |           0.0009 | -0.0001 | 0.0022 |     0.0025 |    -0.039  |                        0.0663 | A_newdata        |
| amazon-vg        | item-kNN   |             5.67 |     0.0736 |               48.17 |           0.0018 |  0.0006 | 0.003  |     0.0015 |    -0.0112 |                        0.076  | A_newdata        |
| amazon-vg        | PureSVD    |             8.65 |     0.0637 |               35.29 |           0.0002 | -0.0007 | 0.001  |     0.0005 |    -0.0384 |                        0.0661 | A_newdata        |
| amazon-vg        | EASE       |             6.88 |     0.08   |               55.21 |           0.0001 | -0.0006 | 0.0008 |     0.0005 |    -0.0328 |                        0.0816 | A_newdata        |

## text_9_3_anchor_shift_kuairec

| operator   | method             | shift   | study               | condition              |   regret |   regret_reference_users |   coverage |   reference |
|:-----------|:-------------------|:--------|:--------------------|:-----------------------|---------:|-------------------------:|-----------:|------------:|
| cf         | point              | 0       | E_semantics_kuairec | cp rv1 rob imd0.5      | 0.01111  |                 0.01111  |     1      |     0.06912 |
| cf         | point              | 1       | R1_bias_kuairec     | cp rv1 rob imd0.5 sh+1 | 0.02077  |                 0.02077  |     1      |     0.06912 |
| cf         | point              | -1      | R1_bias_kuairec     | cp rv1 rob imd0.5 sh-1 | 0.01682  |                 0.01682  |     1      |     0.06912 |
| cf         | point              | noise   | R1_bias_kuairec     | cp rv1 rob imd0.5 nz1  | 0.01756  |                 0.01756  |     1      |     0.06912 |
| cf         | robust delta=1     | 0       | E_semantics_kuairec | cp rv1 rob imd1        | 0.01207  |                 0.01207  |     1      |     0.06912 |
| cf         | robust delta=1     | 1       | R1_bias_kuairec     | cp rv1 rob imd1 sh+1   | 0.0111   |                 0.0111   |     1      |     0.06912 |
| cf         | robust delta=1     | -1      | R1_bias_kuairec     | cp rv1 rob imd1 sh-1   | 0.02262  |                 0.02262  |     1      |     0.06912 |
| cf         | robust delta=1     | noise   | R1_bias_kuairec     | cp rv1 rob imd1 nz1    | 0.0161   |                 0.0161   |     1      |     0.06912 |
| cf         | robust delta=2     | 0       | E_semantics_kuairec | cp rv1 rob imd2        | 0.02261  |                 0.02261  |     1      |     0.06912 |
| cf         | robust delta=2     | 1       | R1_bias_kuairec     | cp rv1 rob imd2 sh+1   | 0.01694  |                 0.01694  |     1      |     0.06912 |
| cf         | robust delta=2     | -1      | R1_bias_kuairec     | cp rv1 rob imd2 sh-1   | 0.03997  |                 0.03997  |     1      |     0.06912 |
| cf         | robust delta=2     | noise   | R1_bias_kuairec     | cp rv1 rob imd2 nz1    | 0.02733  |                 0.02733  |     1      |     0.06912 |
| cf         | plausible lambda=1 | 0       | D_plaus_kuairec     | cp rv1 opt1 pl1        | 0.01093  |                 0.01093  |     0.9979 |     0.06912 |
| cf         | plausible lambda=1 | 1       | R1_bias_kuairec     | cp rv1 opt1 pl1 sh+1   | 0.01836  |                 0.01836  |     0.9979 |     0.06912 |
| cf         | plausible lambda=1 | -1      | R1_bias_kuairec     | cp rv1 opt1 pl1 sh-1   | 0.01782  |                 0.01782  |     0.9979 |     0.06912 |
| cf         | plausible lambda=1 | noise   | R1_bias_kuairec     | cp rv1 opt1 pl1 nz1    | 0.01665  |                 0.01665  |     0.9979 |     0.06912 |
| cf         | possible delta=1   | 0       | B_domain_kuairec    | cp rv1 opt1 imd1       | 0.01424  |                 0.01424  |     0.9752 |     0.06912 |
| cf         | possible delta=1   | 1       | R1_bias_kuairec     | cp rv1 opt1 imd1 sh+1  | 0.01275  |                 0.01275  |     0.9802 |     0.06912 |
| cf         | possible delta=1   | -1      | R1_bias_kuairec     | cp rv1 opt1 imd1 sh-1  | 0.02465  |                 0.02465  |     0.9709 |     0.06912 |
| cf         | possible delta=1   | noise   | R1_bias_kuairec     | cp rv1 opt1 imd1 nz1   | 0.01709  |                 0.01709  |     0.9794 |     0.06912 |
| mf         | point              | 0       | E_semantics_kuairec | cp rv1 rob imd0.5      | 0.001637 |                 0.001637 |     1      |     0.03313 |
| mf         | point              | 1       | R1_bias_kuairec     | cp rv1 rob imd0.5 sh+1 | 0.001892 |                 0.001892 |     1      |     0.03313 |
| mf         | point              | -1      | R1_bias_kuairec     | cp rv1 rob imd0.5 sh-1 | 0.00432  |                 0.00432  |     1      |     0.03313 |
| mf         | point              | noise   | R1_bias_kuairec     | cp rv1 rob imd0.5 nz1  | 0.003005 |                 0.003005 |     1      |     0.03313 |
| mf         | robust delta=1     | 0       | E_semantics_kuairec | cp rv1 rob imd1        | 0.002391 |                 0.002391 |     1      |     0.03313 |
| mf         | robust delta=1     | 1       | R1_bias_kuairec     | cp rv1 rob imd1 sh+1   | 0.001711 |                 0.001711 |     1      |     0.03313 |
| mf         | robust delta=1     | -1      | R1_bias_kuairec     | cp rv1 rob imd1 sh-1   | 0.005864 |                 0.005864 |     1      |     0.03313 |
| mf         | robust delta=1     | noise   | R1_bias_kuairec     | cp rv1 rob imd1 nz1    | 0.003684 |                 0.003684 |     1      |     0.03313 |
| mf         | robust delta=2     | 0       | E_semantics_kuairec | cp rv1 rob imd2        | 0.005777 |                 0.005777 |     1      |     0.03313 |
| mf         | robust delta=2     | 1       | R1_bias_kuairec     | cp rv1 rob imd2 sh+1   | 0.003907 |                 0.003907 |     1      |     0.03313 |
| mf         | robust delta=2     | -1      | R1_bias_kuairec     | cp rv1 rob imd2 sh-1   | 0.01137  |                 0.01137  |     1      |     0.03313 |
| mf         | robust delta=2     | noise   | R1_bias_kuairec     | cp rv1 rob imd2 nz1    | 0.007018 |                 0.007018 |     1      |     0.03313 |
| mf         | plausible lambda=1 | 0       | D_plaus_kuairec     | cp rv1 opt1 pl1        | 0.002291 |                 0.002291 |     0.9979 |     0.03313 |
| mf         | plausible lambda=1 | 1       | R1_bias_kuairec     | cp rv1 opt1 pl1 sh+1   | 0.002241 |                 0.002241 |     0.9979 |     0.03313 |
| mf         | plausible lambda=1 | -1      | R1_bias_kuairec     | cp rv1 opt1 pl1 sh-1   | 0.00518  |                 0.00518  |     0.9972 |     0.03313 |
| mf         | plausible lambda=1 | noise   | R1_bias_kuairec     | cp rv1 opt1 pl1 nz1    | 0.003492 |                 0.003492 |     0.9972 |     0.03313 |
| mf         | possible delta=1   | 0       | B_domain_kuairec    | cp rv1 opt1 imd1       | 0.007093 |                 0.007093 |     0.9603 |     0.03313 |
| mf         | possible delta=1   | 1       | R1_bias_kuairec     | cp rv1 opt1 imd1 sh+1  | 0.005102 |                 0.005102 |     0.9617 |     0.03313 |
| mf         | possible delta=1   | -1      | R1_bias_kuairec     | cp rv1 opt1 imd1 sh-1  | 0.01277  |                 0.01277  |     0.9603 |     0.03313 |
| mf         | possible delta=1   | noise   | R1_bias_kuairec     | cp rv1 opt1 imd1 nz1   | 0.008023 |                 0.008023 |     0.9631 |     0.03313 |
| ease       | point              | 0       | E_semantics_kuairec | cp rv1 rob imd0.5      | 0.002109 |                 0.002109 |     1      |     0.04181 |
| ease       | point              | 1       | R1_bias_kuairec     | cp rv1 rob imd0.5 sh+1 | 0.003147 |                 0.003147 |     1      |     0.04181 |
| ease       | point              | -1      | R1_bias_kuairec     | cp rv1 rob imd0.5 sh-1 | 0.004924 |                 0.004924 |     1      |     0.04181 |
| ease       | point              | noise   | R1_bias_kuairec     | cp rv1 rob imd0.5 nz1  | 0.004128 |                 0.004128 |     1      |     0.04181 |
| ease       | robust delta=1     | 0       | E_semantics_kuairec | cp rv1 rob imd1        | 0.002991 |                 0.002991 |     1      |     0.04181 |
| ease       | robust delta=1     | 1       | R1_bias_kuairec     | cp rv1 rob imd1 sh+1   | 0.002245 |                 0.002245 |     1      |     0.04181 |
| ease       | robust delta=1     | -1      | R1_bias_kuairec     | cp rv1 rob imd1 sh-1   | 0.007807 |                 0.007807 |     1      |     0.04181 |
| ease       | robust delta=1     | noise   | R1_bias_kuairec     | cp rv1 rob imd1 nz1    | 0.004911 |                 0.004911 |     1      |     0.04181 |
| ease       | robust delta=2     | 0       | E_semantics_kuairec | cp rv1 rob imd2        | 0.007961 |                 0.007961 |     1      |     0.04181 |
| ease       | robust delta=2     | 1       | R1_bias_kuairec     | cp rv1 rob imd2 sh+1   | 0.005075 |                 0.005075 |     1      |     0.04181 |
| ease       | robust delta=2     | -1      | R1_bias_kuairec     | cp rv1 rob imd2 sh-1   | 0.01736  |                 0.01736  |     1      |     0.04181 |
| ease       | robust delta=2     | noise   | R1_bias_kuairec     | cp rv1 rob imd2 nz1    | 0.01056  |                 0.01056  |     1      |     0.04181 |
| ease       | plausible lambda=1 | 0       | D_plaus_kuairec     | cp rv1 opt1 pl1        | 0.002608 |                 0.002608 |     0.9993 |     0.04181 |
| ease       | plausible lambda=1 | 1       | R1_bias_kuairec     | cp rv1 opt1 pl1 sh+1   | 0.003591 |                 0.003591 |     1      |     0.04181 |
| ease       | plausible lambda=1 | -1      | R1_bias_kuairec     | cp rv1 opt1 pl1 sh-1   | 0.006061 |                 0.006061 |     1      |     0.04181 |
| ease       | plausible lambda=1 | noise   | R1_bias_kuairec     | cp rv1 opt1 pl1 nz1    | 0.004723 |                 0.004723 |     0.9993 |     0.04181 |
| ease       | possible delta=1   | 0       | B_domain_kuairec    | cp rv1 opt1 imd1       | 0.00772  |                 0.00772  |     0.9802 |     0.04181 |
| ease       | possible delta=1   | 1       | R1_bias_kuairec     | cp rv1 opt1 imd1 sh+1  | 0.005598 |                 0.005598 |     0.9823 |     0.04181 |
| ease       | possible delta=1   | -1      | R1_bias_kuairec     | cp rv1 opt1 imd1 sh-1  | 0.01571  |                 0.01571  |     0.9816 |     0.04181 |
| ease       | possible delta=1   | noise   | R1_bias_kuairec     | cp rv1 opt1 imd1 nz1   | 0.009737 |                 0.009737 |     0.9794 |     0.04181 |

## text_9_3_natural_bias_kuairec

| operator   | method               |   regret |   coverage |
|:-----------|:---------------------|---------:|-----------:|
| cf         | reference            | 0.08103  |     1      |
| cf         | point                | 0.03766  |     1      |
| cf         | robust delta=1       | 0.03214  |     1      |
| cf         | plausible lambda=0.1 | 0.03184  |     1      |
| mf         | reference            | 0.0491   |     1      |
| mf         | point                | 0.003934 |     1      |
| mf         | robust delta=1       | 0.004816 |     1      |
| mf         | plausible lambda=0.1 | 0.007103 |     0.9986 |
| ease       | reference            | 0.05134  |     1      |
| ease       | point                | 0.005353 |     1      |
| ease       | robust delta=1       | 0.005882 |     1      |
| ease       | plausible lambda=0.1 | 0.00736  |     1      |

## text_9_5_mip_vs_cpsat

| solver   | operator   |   infeasible |   timeouts |   median_ms |   p95_ms |
|:---------|:-----------|-------------:|-----------:|------------:|---------:|
| CP-SAT   | cf         |        49.69 |    0       |       6.485 |    19.87 |
| CP-SAT   | ease       |        35.38 |    1.556   |      30.8   |  1875    |
| CP-SAT   | mf         |        39.24 |    1.341   |      19.56  |  4543    |
| SCIP     | cf         |        49.69 |    0       |      34     |    84    |
| SCIP     | ease       |        36.31 |    0.04967 |     127     |  2363    |
| SCIP     | mf         |        39.9  |    0.01656 |     121.5   |  2390    |

## text_9_6_seeds

| dataset   | operator   | condition           | seeds   |   coverage_mean |   regret_fallback_mean |   regret_fallback_sd |   d_fallback_mean |   d_fallback_sd | d_fallback_ci_excludes0_all   |
|:----------|:-----------|:--------------------|:--------|----------------:|-----------------------:|---------------------:|------------------:|----------------:|:------------------------------|
| ml-1m     | cf         | cp rv1 opt0 imd0    | 7,13,42 |          0.9958 |               0.04023  |            0.0001825 |         0.002919  |       5.164e-05 | True                          |
| ml-1m     | cf         | cp rv1 opt0 imd0.5  | 7,13,42 |          0.9958 |               0.04023  |            0.0001825 |         0.002919  |       5.164e-05 | True                          |
| ml-1m     | cf         | cp rv1 opt0 imd1    | 7,13,42 |          0.9975 |               0.03932  |            9.644e-05 |         0.002006  |       0.000137  | True                          |
| ml-1m     | cf         | cp rv1 opt0 imd2    | 7,13,42 |          0.9997 |               0.03752  |            0.0002494 |         0.000208  |       1.634e-05 | True                          |
| ml-1m     | cf         | cp rv1 opt0 usd0    | 7,13,42 |          0.9957 |               0.04036  |            0.0002162 |         0.003053  |       7.318e-05 | True                          |
| ml-1m     | cf         | cp rv1 opt0 usd0.5  | 7,13,42 |          0.9957 |               0.04036  |            0.0002183 |         0.003051  |       7.295e-05 | True                          |
| ml-1m     | cf         | cp rv1 opt0 usd1    | 7,13,42 |          0.9974 |               0.0395   |            9.8e-05   |         0.002192  |       0.0001466 | True                          |
| ml-1m     | cf         | cp rv1 opt0 usd2    | 7,13,42 |          0.9998 |               0.03753  |            0.0002293 |         0.0002195 |       2.519e-05 | True                          |
| ml-1m     | cf         | cp rv1 opt1 imd0    | 7,13,42 |          0.2111 |               0.02937  |            0.0002371 |        -0.007945  |       0.0004561 | True                          |
| ml-1m     | cf         | cp rv1 opt1 imd0.5  | 7,13,42 |          0.2111 |               0.02937  |            0.0002371 |        -0.007945  |       0.0004561 | True                          |
| ml-1m     | cf         | cp rv1 opt1 imd1    | 7,13,42 |          0.3261 |               0.02504  |            0.000502  |        -0.01227   |       0.0006787 | True                          |
| ml-1m     | cf         | cp rv1 opt1 imd2    | 7,13,42 |          0.4804 |               0.0239   |            0.000267  |        -0.01341   |       0.0002097 | True                          |
| ml-1m     | cf         | cp rv1 opt1 pl0.003 | 7,13,42 |          0.5682 |               0.02827  |            0.0003196 |        -0.009045  |       8.655e-05 | True                          |
| ml-1m     | cf         | cp rv1 opt1 pl0.01  | 7,13,42 |          0.5682 |               0.02736  |            0.0003223 |        -0.009952  |       9.035e-05 | True                          |
| ml-1m     | cf         | cp rv1 opt1 pl0.03  | 7,13,42 |          0.5682 |               0.02468  |            0.0002657 |        -0.01263   |       0.0001058 | True                          |
| ml-1m     | cf         | cp rv1 opt1 pl0.1   | 7,13,42 |          0.5682 |               0.01972  |            0.000156  |        -0.01759   |       0.0001009 | True                          |
| ml-1m     | cf         | cp rv1 opt1 pl0.3   | 7,13,42 |          0.5682 |               0.0166   |            0.0002298 |        -0.02071   |       9.714e-05 | True                          |
| ml-1m     | cf         | cp rv1 opt1 pl1     | 7,13,42 |          0.5682 |               0.01565  |            0.0002288 |        -0.02166   |       9.715e-05 | True                          |
| ml-1m     | cf         | cp rv1 opt1 pl10    | 7,13,42 |          0.5682 |               0.01546  |            0.0002295 |        -0.02185   |       8.661e-05 | True                          |
| ml-1m     | cf         | cp rv1 opt1 usd0    | 7,13,42 |          0.2097 |               0.02949  |            0.0003819 |        -0.007825  |       0.0006096 | True                          |
| ml-1m     | cf         | cp rv1 opt1 usd0.5  | 7,13,42 |          0.2108 |               0.02946  |            0.0003934 |        -0.00785   |       0.0006228 | True                          |
| ml-1m     | cf         | cp rv1 opt1 usd1    | 7,13,42 |          0.3308 |               0.0252   |            0.0005069 |        -0.01211   |       0.0007216 | True                          |
| ml-1m     | cf         | cp rv1 opt1 usd2    | 7,13,42 |          0.4886 |               0.0245   |            0.0001673 |        -0.01281   |       0.0001728 | True                          |
| ml-1m     | cf         | cp rv1 rob          | 7,13,42 |          0.9995 |               0.02323  |            0.0001724 |        -0.01408   |       0.0001664 | True                          |
| ml-1m     | cf         | cp rv1 rob imd1     | 7,13,42 |          0.9975 |               0.004016 |            4.216e-05 |        -0.03329   |       0.0001912 | True                          |
| ml-1m     | cf         | cp rv1 rob imd2     | 7,13,42 |          0.9997 |               0.009866 |            0.0001036 |        -0.02744   |       0.0001893 | True                          |
| ml-1m     | ease       | cp rv1 opt0 imd0    | 7,13,42 |          0.9941 |               0.0195   |            7.298e-05 |         4.489e-05 |       5.491e-05 | False                         |
| ml-1m     | ease       | cp rv1 opt0 imd0.5  | 7,13,42 |          0.9941 |               0.0195   |            7.298e-05 |         4.489e-05 |       5.491e-05 | False                         |
| ml-1m     | ease       | cp rv1 opt0 imd1    | 7,13,42 |          0.9953 |               0.01945  |            6.388e-05 |        -3.598e-06 |       6.742e-05 | False                         |
| ml-1m     | ease       | cp rv1 opt0 imd2    | 7,13,42 |          0.9979 |               0.01941  |            0.0001117 |        -4.092e-05 |       1.705e-05 | False                         |
| ml-1m     | ease       | cp rv1 opt0 usd0    | 7,13,42 |          0.9936 |               0.01949  |            9.822e-05 |         3.817e-05 |       4.818e-05 | False                         |
| ml-1m     | ease       | cp rv1 opt0 usd0.5  | 7,13,42 |          0.9937 |               0.01949  |            9.7e-05   |         3.948e-05 |       4.226e-05 | False                         |
| ml-1m     | ease       | cp rv1 opt0 usd1    | 7,13,42 |          0.995  |               0.01946  |            4.773e-05 |         1.008e-05 |       8.015e-05 | False                         |
| ml-1m     | ease       | cp rv1 opt0 usd2    | 7,13,42 |          0.9979 |               0.01943  |            0.0001131 |        -2.417e-05 |       1.497e-05 | False                         |
| ml-1m     | ease       | cp rv1 opt1 imd0    | 7,13,42 |          0.2962 |               0.01389  |            0.0001875 |        -0.005564  |       0.0001069 | True                          |
| ml-1m     | ease       | cp rv1 opt1 imd0.5  | 7,13,42 |          0.2962 |               0.01389  |            0.0001875 |        -0.005564  |       0.0001069 | True                          |
| ml-1m     | ease       | cp rv1 opt1 imd1    | 7,13,42 |          0.4303 |               0.01216  |            0.0001346 |        -0.007297  |       0.0001656 | True                          |
| ml-1m     | ease       | cp rv1 opt1 imd2    | 7,13,42 |          0.5791 |               0.01424  |            0.0002235 |        -0.005214  |       9.636e-05 | True                          |
| ml-1m     | ease       | cp rv1 opt1 pl0.003 | 7,13,42 |          0.6594 |               0.01438  |            1.596e-05 |        -0.00507   |       0.0001372 | True                          |
| ml-1m     | ease       | cp rv1 opt1 pl0.01  | 7,13,42 |          0.6593 |               0.01216  |            0.0001728 |        -0.007291  |       0.0002193 | True                          |
| ml-1m     | ease       | cp rv1 opt1 pl0.03  | 7,13,42 |          0.659  |               0.01019  |            0.0001573 |        -0.009263  |       8.164e-05 | True                          |
| ml-1m     | ease       | cp rv1 opt1 pl0.1   | 7,13,42 |          0.6594 |               0.008756 |            0.0001575 |        -0.0107    |       0.0002805 | True                          |
| ml-1m     | ease       | cp rv1 opt1 pl0.3   | 7,13,42 |          0.6592 |               0.008326 |            0.0001234 |        -0.01113   |       0.000251  | True                          |
| ml-1m     | ease       | cp rv1 opt1 pl1     | 7,13,42 |          0.6593 |               0.008222 |            9.394e-05 |        -0.01123   |       0.0002098 | True                          |
| ml-1m     | ease       | cp rv1 opt1 pl10    | 7,13,42 |          0.6594 |               0.008016 |            9.613e-05 |        -0.01144   |       0.0001743 | True                          |
| ml-1m     | ease       | cp rv1 opt1 usd0    | 7,13,42 |          0.2959 |               0.01397  |            0.0001963 |        -0.005482  |       0.0001487 | True                          |
| ml-1m     | ease       | cp rv1 opt1 usd0.5  | 7,13,42 |          0.2968 |               0.01396  |            0.0001902 |        -0.005498  |       0.0001446 | True                          |
| ml-1m     | ease       | cp rv1 opt1 usd1    | 7,13,42 |          0.4331 |               0.01227  |            0.0001128 |        -0.007186  |       8.307e-05 | True                          |
| ml-1m     | ease       | cp rv1 opt1 usd2    | 7,13,42 |          0.5827 |               0.01446  |            0.0001956 |        -0.004998  |       6.871e-05 | True                          |
| ml-1m     | ease       | cp rv1 rob          | 7,13,42 |          0.9994 |               0.01098  |            0.000211  |        -0.008477  |       0.000258  | True                          |
| ml-1m     | ease       | cp rv1 rob imd1     | 7,13,42 |          0.9952 |               0.001876 |            3.133e-05 |        -0.01758   |       9.954e-05 | True                          |
| ml-1m     | ease       | cp rv1 rob imd2     | 7,13,42 |          0.9977 |               0.004463 |            0.0001328 |        -0.01499   |       3.908e-05 | True                          |
| ml-1m     | mf         | cp rv1 opt0 imd0    | 7,13,42 |          0.9873 |               0.03402  |            0.0001851 |        -0.00256   |       0.0001754 | True                          |
| ml-1m     | mf         | cp rv1 opt0 imd0.5  | 7,13,42 |          0.9873 |               0.03402  |            0.0001851 |        -0.00256   |       0.0001754 | True                          |
| ml-1m     | mf         | cp rv1 opt0 imd1    | 7,13,42 |          0.9899 |               0.03458  |            0.0002015 |        -0.001998  |       0.0001918 | True                          |
| ml-1m     | mf         | cp rv1 opt0 imd2    | 7,13,42 |          0.9954 |               0.03557  |            0.0001471 |        -0.001013  |       0.0001378 | True                          |
| ml-1m     | mf         | cp rv1 opt0 usd0    | 7,13,42 |          0.9872 |               0.03415  |            0.0002078 |        -0.002429  |       0.0001991 | True                          |
| ml-1m     | mf         | cp rv1 opt0 usd0.5  | 7,13,42 |          0.9873 |               0.03415  |            0.0002045 |        -0.002427  |       0.000196  | True                          |
| ml-1m     | mf         | cp rv1 opt0 usd1    | 7,13,42 |          0.9901 |               0.03474  |            0.0001751 |        -0.001844  |       0.000165  | True                          |
| ml-1m     | mf         | cp rv1 opt0 usd2    | 7,13,42 |          0.9955 |               0.03567  |            0.0001312 |        -0.0009126 |       0.0001211 | True                          |
| ml-1m     | mf         | cp rv1 opt1 imd0    | 7,13,42 |          0.2437 |               0.02688  |            0.0002237 |        -0.009697  |       0.0002253 | True                          |
| ml-1m     | mf         | cp rv1 opt1 imd0.5  | 7,13,42 |          0.2437 |               0.02688  |            0.0002237 |        -0.009697  |       0.0002253 | True                          |
| ml-1m     | mf         | cp rv1 opt1 imd1    | 7,13,42 |          0.3799 |               0.02271  |            2.578e-05 |        -0.01387   |       3.457e-05 | True                          |
| ml-1m     | mf         | cp rv1 opt1 imd2    | 7,13,42 |          0.5299 |               0.02497  |            0.0001428 |        -0.01161   |       0.0001408 | True                          |
| ml-1m     | mf         | cp rv1 opt1 pl0.003 | 7,13,42 |          0.6185 |               0.02849  |            0.0003635 |        -0.008095  |       0.0003593 | True                          |
| ml-1m     | mf         | cp rv1 opt1 pl0.01  | 7,13,42 |          0.6181 |               0.02563  |            0.0004416 |        -0.01095   |       0.0004386 | True                          |
| ml-1m     | mf         | cp rv1 opt1 pl0.03  | 7,13,42 |          0.6188 |               0.02222  |            0.0004586 |        -0.01436   |       0.0004552 | True                          |
| ml-1m     | mf         | cp rv1 opt1 pl0.1   | 7,13,42 |          0.6182 |               0.01838  |            0.0002953 |        -0.0182    |       0.0002941 | True                          |
| ml-1m     | mf         | cp rv1 opt1 pl0.3   | 7,13,42 |          0.6185 |               0.01613  |            0.0002765 |        -0.02045   |       0.0002781 | True                          |
| ml-1m     | mf         | cp rv1 opt1 pl1     | 7,13,42 |          0.6185 |               0.01532  |            0.0001085 |        -0.02126   |       9.869e-05 | True                          |
| ml-1m     | mf         | cp rv1 opt1 pl10    | 7,13,42 |          0.619  |               0.01498  |            0.000111  |        -0.0216    |       0.0001013 | True                          |
| ml-1m     | mf         | cp rv1 opt1 usd0    | 7,13,42 |          0.2428 |               0.02703  |            0.0001906 |        -0.009548  |       0.0001938 | True                          |
| ml-1m     | mf         | cp rv1 opt1 usd0.5  | 7,13,42 |          0.2439 |               0.02699  |            0.0002216 |        -0.009586  |       0.0002264 | True                          |
| ml-1m     | mf         | cp rv1 opt1 usd1    | 7,13,42 |          0.3831 |               0.02299  |            9.877e-05 |        -0.01359   |       0.0001068 | True                          |
| ml-1m     | mf         | cp rv1 opt1 usd2    | 7,13,42 |          0.5343 |               0.02544  |            0.0001174 |        -0.01114   |       0.0001184 | True                          |
| ml-1m     | mf         | cp rv1 rob          | 7,13,42 |          0.9986 |               0.01822  |            0.0003714 |        -0.01837   |       0.0003664 | True                          |
| ml-1m     | mf         | cp rv1 rob imd1     | 7,13,42 |          0.9896 |               0.003264 |            0.0001422 |        -0.03332   |       0.0001402 | True                          |
| ml-1m     | mf         | cp rv1 rob imd2     | 7,13,42 |          0.9947 |               0.007489 |            0.0001871 |        -0.02909   |       0.0001808 | True                          |
