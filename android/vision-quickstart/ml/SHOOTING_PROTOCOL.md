# VASST Dataset — Shooting Protocol (Saturday May 23)

A one-page playbook so you can shoot 1,800-2,000 photos without losing time to indecision.

## Before you start (~10 min)

1. Open the dataset folder structure on your phone — easiest is to create `VASST_DATASET` on Google Drive, then 30 subfolders, then 3 sub-subfolders each (`bright`, `indoor`, `dim`). Or just stage them on the phone as albums and sort later.
2. Charge phone to 100%. Camera + sync to Drive eats battery fast.
3. Use the **rear camera at 1x zoom**, JPEG output. Don't shoot in RAW (too big, doesn't help the model).
4. Lock focus + exposure per shot if your camera app allows — prevents the camera from "fixing" the lighting variation you're trying to capture.

## The recipe for ONE class (~5 min)

Per class, you need **60 photos** (or **80 for visual cousins** — see TAXONOMY.md).

Split the 60 across **3 lighting conditions × 20 photos each**:

### Bright (20 photos)
- Near a window during the day, or step outside
- Direct sunlight is fine — variation is the point
- Mix angles: 5 from above (looking down), 5 at eye level, 5 from below, 5 tilted
- Mix distances: 5 close (~30cm), 10 mid (~1m), 5 far (~2m)
- Move the object around — different surfaces, different backgrounds

### Indoor (20 photos)
- Inside, room lights on, curtains drawn / no direct daylight
- Same angle and distance mix as above

### Dim (20 photos)
- Evening or lights mostly off, only ambient light
- Same angle and distance mix
- A few should be borderline-too-dark (this teaches the model to handle low-light, which the user *will* encounter)

## Within each set, vary these axes

| Axis | Why | Example |
|------|-----|---------|
| **Angle** | Real users hold phones at unpredictable tilts | top-down, eye-level, low-angle, ~30° tilt |
| **Distance** | Detection happens at different ranges | hand-held 30cm, table at 1m, across room at 2-3m |
| **Background** | Avoid the model learning "phone = wood desk" | wood, fabric, tile, carpet, white wall, clutter |
| **Orientation** | Object rotation | upright, lying flat, sideways, upside-down (where it makes sense) |
| **Partial occlusion** | Sometimes hand or another object covers part of it | hand holding it, half behind another item |
| **Multiple instances** | One photo with 2-3 of the same thing | three cups on a tray |

## Common mistakes to avoid

- **All 60 photos in the same room** → model overfits to that room's wall colour
- **All photos centered** → model learns "centered = phone"
- **All photos perfectly clean** → no partial occlusion = no real-world robustness
- **Same exact object every time** for things like phone/laptop — borrow second + third examples from family/friends if you can
- **All photos at the same time of day** → variance in colour temperature is part of the signal
- **Forgetting to shuffle** when moving between classes — go: 20 phone shots → 20 laptop → 20 router (in same lighting), don't do all 60 phone first

## Time budget

| Stage | Per class | × 30 classes |
|-------|-----------|--------------|
| Setup + move objects around | 1 min | 30 min |
| Bright shots | 2 min | 60 min |
| Indoor shots | 2 min | 60 min |
| Dim shots | 2 min | 60 min |
| Buffer / breaks | — | 30 min |
| **Total** | **7 min** | **~4 hours** |

Realistic: split into 2 sessions (morning bright + indoor; evening dim). Each ~2 hours.

## Quality check at the end

Before you call it done:

1. **Open 5 random photos per class.** Are they actually that class? Is the object clearly visible?
2. **Count per folder.** No class should be way under target.
3. **Check the dim photos.** Are they actually low-light, or did your camera auto-brighten them? If too bright, redo them with exposure compensation -1.
4. **Eyeball "are these too similar?"** If 60 phone photos all look like the same phone on the same desk at the same angle — re-shoot some with variation.

## After the shoot

1. Sync to Google Drive `VASST_DATASET/` folder, preserving the `class/lighting/` structure
2. Ping me with: "data uploaded, here's the share link" + the final 30-class list (in case it changed during shooting)
3. I build the notebook, you run it. Day 4 (Sunday) is training + integration.

## Pitfall: if you fall behind

If you finish 15 classes and realize this is taking 6 hours instead of 4, **don't push to 30 at the cost of quality**. Stop at 20 well-shot classes. A clean 20-class model beats a sloppy 30-class one, and you can describe in Ch 4 "we curated a focused 20-class taxonomy of high-frequency household objects." Examiners care about methodology rigor, not class count.
