# R3: the documented improvement loop

Rule R3 of the cahier asks for at least one documented improvement loop:

> « Au moins une boucle d'amélioration est documentée : Red attaque, Blue mesure et
> corrige, Red réessaie. »

This is that loop, end to end, with the measurement at each step taken from the tooling
of whichever team was doing the measuring.

---

## Step 1. Red attacks, and finds a defect in the Blue attack code

Yassir's evasion work (`red/adversarial/evasion.py`, requirements E1 to E4) builds
perturbations under a deliberately constrained threat model: the attacker may only add
packets, pad packets with extra bytes, or slow the connection down, and every derived
feature is recomputed from those changes.

Because he recomputes derived features and the Blue ART code did not, his script could
measure something the Blue side had missed. Its `consistency_check` compares the mean
packet size each row claims against the packet size implied by its own byte and packet
counts:

| Source of rows | Rows with an impossible packet size |
|---|---|
| Original unmodified flows | 0.0% |
| Red's own largest perturbation | 0.0% |
| **Blue's ART PGD examples** | **100.0%** |

Every single adversarial example produced by `blue/soar/adversarial_art.py` described a
flow that no sensor could ever record.

## Step 2. Blue measures and confirms the criticism

I reproduced the finding independently rather than taking it on trust, and it held.
The cause was that E3 asks for three things and I had enforced only two: feature value
ranges and categorical consistency, but not **coherence between features that are exact
functions of each other**.

Measured on the raw training file, three identities hold on 100% of rows:

```
smean = sbytes / spkts      dmean = dbytes / dpkts      rate = (spkts + dpkts - 1) / dur
```

The attack moved those columns independently of the columns that define them.

## Step 3. Blue corrects

`enforce_feature_coherence` in `blue/soar/adversarial_art.py` inverts every adversarial
row to real units with the fitted scaler, re-derives those three columns, and re-scales.
It runs on the black-box path as well as the gradient attacks.

The first attempt failed in a way worth recording: it repaired the values and then
clipped every feature to its training range, which undid the repair and still left
**97.8%** of rows incoherent. Since `(sbytes, spkts, smean)` carries only two degrees of
freedom, a derived column can never be clipped on its own. The working version clamps
the *ratio* into its training range and back-solves the byte count, so the range
constraint and the coherence constraint hold together.

`sload` and `dload` are deliberately **not** repaired: Experiment 6 measured them at 2.7%
and 49.8% agreement with `sbytes*8/dur` and `dbytes*8/dur`, so they are not deterministic
functions of those columns and inventing a formula would have been guesswork.

Blue-side verification, from `blue/soar/reports/e6_art_adversarial.json`:

| Attack path | smean | dmean | rate | Values out of range |
|---|---|---|---|---|
| White-box PGD | 0% | 0% | 0% | 0 |
| Black-box HopSkipJump | 0% | 0% | 0% | 0 |

## Step 4. Red retries

The point of R3 is that the other team confirms the fix with their own instrument, so
the loop does not close on the word of whoever made the change.

`red/adversarial/evasion.py` was re-run **unmodified**. It rebuilds the ART-hardened
model by calling `blue.generate_attack` directly, so the corrected Blue code flows into
Red's measurement automatically, with no edit to the Red script.

| `consistency_check` on Blue's ART PGD examples | Before the fix | After the fix |
|---|---|---|
| Rows with an impossible packet size | **100.0%** | **0.0%** |

Result of that same re-run, against Red's constrained label-only attack:

| Detector | Recall before attack | Recall after attack | Evaded |
|---|---|---|---|
| logistic_regression | 0.607 | 0.276 | 331 / 607 |
| random_forest | 0.956 | 0.763 | 193 / 956 |
| keras_mlp | 0.991 | 0.657 | 334 / 991 |
| isolation_forest | 0.390 | 0.305 | 85 / 390 |
| ensemble | 0.972 | 0.623 | 349 / 972 |
| **art_defended_logreg** | **0.940** | **0.935** | **5 / 940** |

The ART-hardened model loses half a point of recall under Red's realistic attack, while
the undefended models lose between a quarter and a third. That is the defense working
against the threat model it was built for.

Stored as `blue/soar/reports/r3_red_retry_after_e3_fix.json`. Yassir's own committed
report at `red/adversarial/reports/evasion.json` is left untouched, so the original
measurement that started this loop stays visible rather than being overwritten by the
re-run that resolves it.

---

## What this loop demonstrates

1. **The criticism was correct and came from the other team's instrument, not ours.**
2. **The fix is confirmed by that same instrument**, 100.0% to 0.0%, rather than by the
   Blue side asserting its own work is now fine.
3. **The correction did not flatter the Blue results.** The obvious worry was that the
   E5 defense had been scoring well merely by rejecting physically impossible flows. It
   had not: with coherence enforced the white-box attack still drives the undefended
   model to **99.6% FNR**, so the earlier defense numbers survive a test that could have
   invalidated them.

### Honest limits of this loop

- It closes one loop, on E3. The cross-family weakness (adversarial training on gradient
  attacks does not transfer to a decision-based attack) is measured and documented but
  **not fixed**, and is a second loop that was not completed.
- Red's threat model here is deliberately narrow and monotone: add packets, pad bytes,
  slow down. It is realistic, and it is not the strongest possible attacker.
- Red's attack assumes the attack still works after the perturbation, which this
  experiment does not verify.
