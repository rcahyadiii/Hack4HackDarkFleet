# Dark Fleet · Technical report

**Final public score: 0.4078 macro-F1** (`submission_v31.csv`). The organisers describe a strong score as "well below 0.5".

## 1. Problem

Each ship's AIS track (position, speed, course, status, receiver, weather, depth, ...) must be classified into one of 18
behaviours. Three things make it hard:

1. **New sea at test time.** Training ships sail the Arabian Sea in June–August; test ships sail the Bay of Bengal in
   October–November, with a different fleet, weather, reporting and class mix.
2. **Noisy labels.** About 1 in 10 training labels is wrong, so cross-validation is scored against noisy targets.
3. **Context-only classes.** Some behaviours (transfers, protected-zone fishing, unlicensed fishing, identity swaps) are
   only visible by joining other ships or the side tables.

## 2. Features (~200 per ship)

- **Kinematics:** speed and course statistics and quantiles, turn rate, heading vs course, straightness, bounding box,
  radius of gyration, speed bands, circling (rolling signed course change), regime switches between slow and fast,
  day vs night behaviour.
- **Survey-line geometry:** axial concentration of course (back-and-forth lines), U-turns per hour, share of straight legs.
- **Gaps / going dark:** largest and typical gaps, number of gaps, where gaps happen (distance to shore, terrestrial
  coverage) and the position jump across them.
- **GPS spoofing:** implied speed between positions vs reported speed, large jumps, terrestrial reception far offshore,
  RSSI vs distance to shore.
- **Identity swap:** changes of antenna dimensions, AIS class, message type, firmware, draught; matching simultaneous
  position jumps between two ships.
- **Protected zones:** share of pings and fishing pings inside zone polygons, distance to the nearest zone in zone radii.
- **Licences:** per ping, whether the ship holds a valid licence for that sector and date, by gear; per ship, gears
  licensed at track time, days to expiry, sector coverage.
- **Ports and destination:** distance to commercial ports and offshore anchorages, validity of the declared destination,
  whether the ship approaches it.
- **Registry:** vessel type, size, age, IMO, flag and name change counts and recency, owner fleet size and owner churn,
  port calls in the previous 90 days.
- **Encounters:** ships within 1.5 km in the same 15-minute bin, computed within each sea (train with train; test with
  test + unlabelled): number of partners, duration, both slow, partner vessel type.

## 3. Handling the change of sea (the biggest lever)

Adversarial validation (train vs Bay of Bengal) reached AUC ≈ 1.0. The Bay of Bengal fleet is ~20% shorter,
~18% slower, reports less often and has noisier GPS. The first model trained on raw features collapsed on the test
sea (it predicted 6 `cargo_transit` ships out of 15,000).

Fixes, in order of impact:

1. **Rank normalisation.** Every feature with single-feature adversarial AUC > 0.56 is replaced by its percentile rank
   within (sea, vessel type).
2. **Pseudo-labels from the Bay of Bengal.** Confident predictions on test + unlabelled ships are added to training.
   Raising coverage from ~1,800 ships (threshold 0.85, weight 0.5) to ~6,000 ships (threshold 0.65, weight 0.8)
   improved the public score from 0.3919 to 0.4003, with no change in CV.
3. **Speed rescaling.** Speed-band features used fixed knot cut-offs. Dividing Bay of Bengal speeds by 0.82 before
   computing them improved the public score from 0.4003 to 0.4078.

What did not help: EM label-shift correction (it collapsed classes to zero), importance weighting of training ships by
domain-classifier odds (the seas are perfectly separable so weights saturate), three rounds of self-training (classes
such as `rendezvous_wait` collapsed), and wider 1 h / 5 km encounter pairs.

## 4. Model

- LightGBM multiclass with extra-trees, strong L2 (10), feature fraction 0.4, square-root inverse-frequency class weights;
  5-fold stratified CV with early stopping.
- **Noisy labels:** samples whose out-of-fold probability for their own label is below 0.05 (0.15) get weight 0.1 (0.5).
- **Stage 2:** adds the out-of-fold class probabilities of each ship's main encounter partner, and a
  **gear-vs-licence mismatch** (gear predicted by stage 1 vs gears the ship is licensed for right now). This raised
  raw CV from 0.351 to 0.370 and protected-zone fishing F1 from 0.15 to 0.25.
- **Pseudo-label model** trained on train + confident Bay of Bengal ships; final probabilities average stage 2 and the
  pseudo-label model.
- **Per-class bias** tuned on out-of-fold predictions by coordinate ascent for macro-F1 (+0.016 on a held-out half).

## 5. Results

| Version | Raw OOF macro-F1 | Public LB |
|---|---|---|
| v5 | 0.351 | 0.3849 |
| v9 | 0.366 | 0.3919 |
| v14 | 0.368 | 0.3858 |
| v18 | 0.366 | 0.4003 |
| **v31** | **0.365** | **0.4078** |
| v36 | 0.364 | 0.4055 |
| v43 | 0.364 | 0.3901 |

CV is measured on the Arabian Sea against noisy labels, so it stops tracking the leaderboard once the remaining gains
come from domain adaptation. Averaging many seeds (v14, v43) lowered the public score both times; a likely cause is that
averaging flattens rare-class probabilities and the bias tuning then shrinks those classes further.

Per-class OOF F1 (best run): purse seining 0.71, trawling 0.66, at anchor 0.61, cargo transit 0.59, tanker transit 0.52,
rendezvous 0.39; the hardest are identity swap 0.19, research survey 0.20, unlicensed fishing 0.22–0.26 and
protected-zone fishing 0.25. Cargo vs tanker transit is nearly inseparable from the data (pairwise AUC 0.58).

## 6. Ideas not finished

- Gear-specific track segmentation (set / soak / haul for longlines) instead of whole-track statistics.
- Pair-level modelling for transfers and identity swaps (classify pairs, then propagate labels to both ships).
- A sea-invariant representation learned jointly on both seas (e.g. domain-adversarial training).
