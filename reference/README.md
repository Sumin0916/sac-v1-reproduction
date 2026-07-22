# Reference data provenance

## `paper_figure1_vector`

Source: `https://arxiv.org/src/1801.01290v2`

The arXiv TeX archive contains each Figure 1 benchmark panel as a standalone
vector PDF. `extract_paper_figure1.py` reads the yellow SAC stroke and fill
paths, converts PDF coordinates using the plotted axes, and writes 1,001-point
CSVs containing the mean and five-seed min-max envelope. This is vector-path
recovery, not pixel sampling or hand-picked digitization. SHA-256 hashes and
validation counts are recorded in `paper_figure1_vector/manifest.json`.

## `official_gym_v2`

Source README: `https://github.com/haarnoja/sac#benchmark-results`

The linked archive is preserved as `20180823-gym-v2-results.zip`. Its Gaussian
policy runs contain five seeds per environment. The variants explicitly set
`target_entropy` to `auto` and `reward_scale` to `1.0`, so these logs are a
separate Gym-v2 automatic-temperature benchmark, not the fixed-temperature
Gym-v1 experiment shown in Figure 1. `extract_official_gym_v2.py` aggregates
the original `progress.csv` files and records the archive hash and full variant
metadata in `official_gym_v2/manifest.json`.
