# VASST Custom Classifier — Class Taxonomy v2 (30-class)

**Goal:** ~30 classes the user actually distinguishes in daily Nigerian life, where the 631-class Google labeler returns coarse output ("Electronic device" for phone/laptop/router/remote).

The custom classifier sits on top of (not in place of) the 631-class labeler — when its confidence is high it overrides; otherwise the broader labeler provides fallback coverage. See `objectdetector2/RelevanceFilter.kt` and Ch 4 architecture diagram.

## Proposed 30 classes

| # | Class | Notes / examples |
|---|-------|------------------|
| **Personal electronics (8)** | | |
| 1 | phone | smartphone, any brand/colour |
| 2 | laptop | open or closed |
| 3 | router | wifi router, modem |
| 4 | charger | cable + brick, in or out of socket |
| 5 | headphones | earbuds + over-ear (include both) |
| 6 | remote | TV / AC / decoder remote |
| 7 | keyboard | external or laptop-attached |
| 8 | mouse | computer mouse |
| **Furniture / structure (7)** | | |
| 9 | chair | office, dining, plastic |
| 10 | table | desk, dining, side |
| 11 | bed | made or unmade |
| 12 | sofa | couch / armchair |
| 13 | door | open, closed, any colour |
| 14 | window | open or closed, with curtains or not |
| 15 | stairs | step / staircase |
| **Kitchen / dining (6)** | | |
| 16 | cup | mug, drinking glass, plastic cup |
| 17 | bottle | water, soft drink, sanitizer |
| 18 | plate | dinner / side plate |
| 19 | bowl | soup / cereal |
| 20 | kettle | electric or stovetop |
| 21 | fridge | refrigerator (front + open) |
| **Personal items (4)** | | |
| 22 | bag | backpack, handbag, plastic bag |
| 23 | shoe | sneakers, sandals, slippers, dress shoes |
| 24 | keys | car keys, house keys |
| 25 | book | textbook, novel, notebook |
| **Living / decor (3)** | | |
| 26 | tv | television (on or off) |
| 27 | clock | wall clock or table clock |
| 28 | plant | houseplant, flower pot |
| **Navigation (2)** | | |
| 29 | person | face / torso / full body |
| 30 | generator | small home generator (Nigerian context) |

**Open to swap:** if any of these aren't around you, propose replacements. Good candidates for swap-in:
- fan (standing or ceiling) — very common Nigerian context
- towel
- toilet
- sink
- car
- gas cooker

## Photo budget

- **Base: 60 photos per class** = 1,800 photos total
- **Add ~20 extra (= 80 total) for visual cousins** that the model will confuse:
  - phone / remote / router / charger (all rectangular electronics)
  - cup / bowl / plate (all kitchen, similar shape from above)
  - chair / sofa (both seating)
  - keyboard / laptop / book (all rectangular flat)
  - bag / shoe (both carry / wear)
- Realistic effective budget: ~2,000 photos

## Why 30 classes specifically (Ch 4 framing)

The 631-class Google labeler returns generic categories ("Electronic device") that fail the assistive use case — a visually impaired user wants to know whether the object in front of them is their phone or a router, not that it's "electronic." We curate a 30-class taxonomy specifically for daily-life navigation and identification needs of a Nigerian household user, captured in the actual deployment environment under stratified lighting conditions. The classifier acts as a **high-precision override** layered on top of the broad labeler, falling back when its confidence falls below a calibrated threshold.

This is genuinely novel methodology that examiners can't dismiss — you're not training a model to beat ImageNet, you're solving a coarseness gap that the off-the-shelf model has for your specific assistive context.

## Evaluation strategy

Given 60 base photos per class:
- ~9 photos per class in a single 70/15/15 test set → statistically noisy
- **Use stratified 5-fold cross-validation** instead: report mean ± std accuracy per class across 5 folds. This is what the "Common Problems → Improper Evaluation" slide effectively requires.
- Also hold out ~5 photos per class as a **never-seen-in-training test set** for the final numbers in Ch 5 Table 5.x

## File structure for Saturday's shoot

```
ml/dataset/
├── phone/
│   ├── bright/   (20 photos, daylight near window or outdoor)
│   ├── indoor/   (20 photos, room lights on, no daylight)
│   └── dim/      (20 photos, low ambient light)
├── laptop/
│   ├── bright/
│   ├── indoor/
│   └── dim/
├── router/
│   ├── bright/
│   ├── indoor/
│   └── dim/
... etc for all 30 classes
```

For visual-cousin classes shooting 80, distribute as 27 / 27 / 26 (or 30 / 30 / 20 — doesn't have to be exact).

Upload the `ml/dataset/` folder to your Google Drive when complete — the notebook will mount Drive and read from there.
