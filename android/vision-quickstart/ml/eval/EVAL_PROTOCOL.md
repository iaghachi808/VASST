# VASST evaluation protocol (Days 5–6)

This document is the operating manual for the empirical chapter of the thesis. Follow it top-to-bottom and you'll come out with a comparison table, a chart, and seven decision-log files paste-ready into Chapter 5.

---

## 1. The matrix

Seven build configurations, each requiring a clean rebuild + reinstall. They differ only in the `RelevanceFilter.Flags.*` constants and `ENABLE_CUSTOM_CLASSIFIER`.

| ID | Confidence | Spatial | Semantic | Redundancy | Custom classifier | Purpose |
|----|---|---|---|---|---|---|
| **C0** | ✓ | – | – | – | – | Naive baseline. Filter does almost nothing. |
| **C1** | ✓ | ✓ | ✓ | ✓ | ✓ | **Full VASST.** The system under test. |
| **C2** | – | ✓ | ✓ | ✓ | ✓ | Full minus confidence — how much noise does conf-thresholding kill? |
| **C3** | ✓ | – | ✓ | ✓ | ✓ | Full minus spatial weighting — does proximity ranking matter? |
| **C4** | ✓ | ✓ | – | ✓ | ✓ | Full minus semantic priority — without the HIGH/LOW table, what surfaces? |
| **C5** | ✓ | ✓ | ✓ | – | ✓ | Full minus redundancy suppression — does cooldown + stabiliser earn its keep? |
| **C6** | ✓ | ✓ | ✓ | ✓ | – | Full **without** the custom MobileNetV3. Pure 631-class baseline. The model-comparison row. |

## 2. The scenario

**Identical for every condition** — that's the only way the comparison is honest.

> A 2½-minute slow handheld walkthrough of a fixed indoor route, ending stationary at a desk for the last 30 seconds.

**Route**: define it once (e.g. "from bedroom door → past the bed → through the doorway → past the bookshelf → to the desk → hold steady aimed at the desk for 30 s"). Same start point, same end point, same pace.

**Lighting**: ambient daylight, indoor lights on. Don't run trials in dramatically different lighting (early morning vs. late evening) — record them all in one session if possible.

**Pace**: ~1 step per 1.5 seconds. Walking, not standing. Hold phone at chest height, camera pointing forward, slight downward tilt (~15°) so floor and waist-level objects both register.

**Duration**: aim for ~150 seconds of recording per condition. The walkthrough takes 2 min, the stationary tail takes 30 s. 7 conditions × 150 s = ~18 minutes of recording total, plus build/install/pull overhead.

## 3. Per-condition workflow

Run this loop seven times, once for each condition.

```bash
# From the project root:
#   C:\dev\mlkit\android\vision-quickstart\

# 1. Flip the flags. <CONDITION> is one of C0..C6.
python ml/eval/flip_flags.py <CONDITION>

# 2. Clean rebuild — clean is mandatory because Kotlin inlines `const val`.
./gradlew clean :app:installDebug

# 3. Launch the app on the phone. Wait until TTS says "VASST ready."
#    (You can do this by hand or via: adb shell am start -n ai.vasst.android/com.google.mlkit.vision.demo.kotlin.VasstSplashActivity)

# 4. Walk the route. ~150 seconds.

# 5. Background the app (Home button or recent-apps swipe).
#    This triggers onPause → imageProcessor.stop() → logger.close(), which flushes
#    the JSONL to disk. Don't skip this — the last frames will be missing otherwise.

# 6. Pull the log:
adb pull /sdcard/Android/data/ai.vasst.android/files/vasst_decisions.jsonl ./ml/eval/data/<CONDITION>.jsonl

# 7. Clear the on-device log so the next condition doesn't append to it.
adb shell run-as ai.vasst.android rm files/vasst_decisions.jsonl
```

> **If `adb shell run-as` is denied**, instead pull, then on the device clear via the app: `adb shell pm clear ai.vasst.android` will delete *all* app data (including the log) — but you'll lose the camera/mic permission grants and have to re-grant them.

## 4. Notes on rigour

- **Run conditions in randomised order**, not C0–C6 sequentially. Lighting and pace drift over a session; randomising prevents systematic bias against late conditions.
- **Repeat C1 (full VASST) at the start and end.** Compare the two — if announcement rate drifts by >20%, your route has changed and the whole session is suspect.
- **Don't tap during the walk.** All scenarios are passive: DESCRIBE mode auto-announces. Manual taps would confound the suppression-rate metric.
- **Keep the phone unlocked.** A screen-off state pauses CameraX and the data is junk.

## 5. Analysis

Once all seven logs are in `ml/eval/data/`:

```bash
# Pretty Markdown report with per-condition detail + a comparison table.
python ml/eval/analyze_log.py ml/eval/data/*.jsonl

# CSV — for pasting into Excel or as a Word table.
python ml/eval/analyze_log.py ml/eval/data/*.jsonl --csv > ml/eval/comparison.csv

# Bar chart of announcement rates.
python ml/eval/analyze_log.py ml/eval/data/*.jsonl --chart ml/eval/anns_per_min.png
```

The Markdown comparison block at the bottom of the analyser output is the table you paste into Chapter 5. The per-condition detail blocks above it feed your discussion of *why* each ablation moves the needle.

## 6. What the numbers mean

| Metric | Reads as |
|---|---|
| **Announcements / min** | Speech load on the user. C0 should be high (noisy), C1 should be moderate (informative), C5 should approach C0 (no cooldown = constant chatter). |
| **Suppression rate** | Fraction of frames the filter held back. C1 ≈ high (filter doing work). C0 ≈ low. |
| **Suppression reasons** | Where each frame got dropped. `stabilizer_pending` = "I'm not sure yet"; `in_cooldown` = "too soon to repeat"; `duplicate_of_last` = "you already heard this"; `no_ranked_detections` = "nothing met priority filter". |
| **Custom % vs ML Kit %** | C1 vs C6 — does the 19-class fine-tune actually override the broad labeller? Expect 30–60% custom-source labels in C1, 0% in C6. |
| **Avg raw detections / frame** | Upstream input volume. Should be the same across all conditions (ML Kit detector doesn't change). If C0 has a different number, your route changed. |

## 7. Sanity-check before reporting

After running, eyeball the analyser output for these red flags:

- ✗ C1 announce-rate above C0's — your filter is making MORE noise, not less. Re-check that flags actually flipped (`flip_flags.py --status`).
- ✗ C6 has custom-source labels — `ENABLE_CUSTOM_CLASSIFIER` didn't actually flip. Force a fresh `./gradlew clean`.
- ✗ Duration <90 s for any condition — the walk got cut short. Re-run that condition.
- ✗ Same flag tuple in two sessions — you forgot to flip between rebuilds. The analyser will collapse them to one row.

## 8. What to put in Chapter 5

The chapter writes itself once you have the comparison table:

1. **Section: Methodology.** Lifted from this document — controlled scenario, 7 conditions, decision-log instrumentation.
2. **Section: Results.** Paste the comparison table. One paragraph per condition explaining its row.
3. **Section: Discussion.** For each ablation drilldown, name the trade-off you've measured. (e.g. "Removing redundancy suppression raised announcement rate from 4.2 to 11.8 per minute — verifying that the cooldown is doing 65% of the speech-pacing work.")
4. **Section: Limitations.** Note the same-route bias (only one scenario), single-tester bias, no blind user-study component this round.
