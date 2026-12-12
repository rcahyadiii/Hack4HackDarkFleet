# Hack4Hack ML Challenge · Round 2: Dark Fleet

Classify the behaviour of ships from their AIS tracks into one of 18 classes (transit, anchoring, fishing gears,
ship-to-ship transfers, GPS spoofing, identity swaps, going dark, ...).

- **Metric:** macro-F1 over 18 classes
- **Train:** 25,000 labelled ships in the Arabian Sea (about 10% of labels are wrong)
- **Test:** 15,000 ships in the Bay of Bengal, plus 25,000 unlabelled Bay of Bengal ships
- **Best public leaderboard score:** **0.4078** (`submission_v31.csv`)

See [REPORT.md](REPORT.md) for the full write-up.

## Repository layout

```
.
├── README.md                 you are here
├── REPORT.md                 technical write-up
├── notebooks/
│   └── dark_fleet_round2.ipynb   executed walkthrough: EDA, shift analysis, results
├── src/                      the pipeline (run from the repo root)
│   ├── darkfleet_features.py     core per-ship features
│   ├── build_features.py         train / Bay of Bengal feature tables
│   ├── build_features_scaled.py  same, Bay of Bengal speeds rescaled (BB_SCALE=0.82)
│   ├── extra_feats.py            land / out-of-grid / reception
│   ├── extra_feats2.py           speed bands, circling, regime switches, day vs night
│   ├── extra_feats3.py           survey lines, zone distance, licence detail
│   ├── pairs.py, pairs_wide.py   ships close together at the same time
│   ├── pipeline.py               shift handling, LightGBM CV, stacking, pseudo-labels, bias tuning
│   └── blend.py                  average runs, re-tune per-class bias, write a submission
├── analysis/                 one-off experiments (adversarial validation, bias checks, notebook builder)
├── submissions/              the 7 submissions scored on the leaderboard
└── results/cv_logs/          cross-validation log of every run
```

Competition data files (`*_pings.parquet`, `train_labels.csv`, side tables) are not included. Put them in the repo root;
generated files (feature caches, `oof_v*.npy`, new `submission_v*.csv`) are also written to the root and git-ignored.

## Reproducing the best submission (v31, public 0.4078)

From the repo root, with the data files in place:

```bash
pip install lightgbm pandas pyarrow scikit-learn matplotlib
python src/build_features.py          # ~5 min
python src/extra_feats.py && python src/extra_feats2.py && python src/extra_feats3.py
python src/pairs.py
for s in 0 10 20; do NT=4 PSEUDO_T=0.65 PSEUDO_W=0.8 SEED_OFFSET=$s python src/pipeline.py $((28 + s / 10)); done
python src/blend.py 31 28 29 30       # -> submission_v31.csv
```

`src/extra_feats2.py` puts Bay of Bengal speeds on the Arabian Sea scale (`sog / 0.82`) before computing speed bands;
that is what separates v31 from v18.

## Leaderboard history (public, ~30% of test)

| Version | What changed | Public score |
|---|---|---|
| v5 | Base features, shift rank-normalisation, partner stacking, pseudo-labels | 0.3849 |
| v9 | + gear-vs-licence mismatch, survey-line, zone-distance, licence-detail features (3 seeds) | 0.3919 |
| v14 | v9 with 6 seeds | 0.3858 |
| v18 | Stronger Bay of Bengal pseudo-labelling (threshold 0.65, weight 0.8) | 0.4003 |
| **v31** | **+ speed bands rescaled to the training sea** | **0.4078** |
| v36 | All speed features rescaled | 0.4055 |
| v43 | v31 + v36, 12 seeds | 0.3901 |
