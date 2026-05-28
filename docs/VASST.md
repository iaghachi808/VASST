# VASST — Technical Documentation

**Vision Assistance for the Visually Impaired**
B.Sc. Computer Science final-year project · Pan-Atlantic University, Lagos · 2026
Author: Aghachi Ikechukwu David · Supervisor: Dr. Charles Igah

This document is the reference manual for the VASST codebase. It complements the thesis (which describes *why* the system exists and *what was learned*) by describing *how the code is organised* and *how to operate it*. Read the thesis for the story; read this document when you want to find a specific class, understand a data format, change a configuration flag, or run an evaluation.

---

## Table of contents

1. [System overview](#1-system-overview)
2. [Build and run](#2-build-and-run)
3. [Repository layout](#3-repository-layout)
4. [Architecture](#4-architecture)
5. [Mode pipelines](#5-mode-pipelines)
   * 5.1 DESCRIBE
   * 5.2 READ
   * 5.3 CURRENCY
6. [The VASST relevance filter](#6-the-vasst-relevance-filter)
7. [Interaction layer](#7-interaction-layer)
8. [Module reference](#8-module-reference)
9. [Asset reference](#9-asset-reference)
10. [Data formats](#10-data-formats)
11. [Configuration and ablation flags](#11-configuration-and-ablation-flags)
12. [Evaluation tooling](#12-evaluation-tooling)
13. [Custom classifier training](#13-custom-classifier-training)
14. [Known limitations](#14-known-limitations)
15. [Future work](#15-future-work)
16. [Attribution and licence](#16-attribution-and-licence)

---

## 1. System overview

VASST is a single-activity Android application that uses on-device machine learning to provide real-time assistance to visually-impaired users. It has three modes:

| Mode | Purpose | Underlying model(s) |
|---|---|---|
| **DESCRIBE** | Spoken summary of what the camera sees | ML Kit object detection + 631-class ML Kit labeller + custom 19-class MobileNetV3-Small fine-tune |
| **READ** | Spoken read-back of printed text (live camera or from gallery image) | ML Kit text recognition (Latin script) |
| **CURRENCY** | Identification of Nigerian Naira notes, including multi-note totals | ML Kit text recognition + VASST denomination-voting algorithm |

All inference is on-device. The application requires no internet at runtime. The minimum supported Android version is API 21 (Android 5.0 Lollipop); the target is API 34 (Android 14). The reference deployment target is the Samsung Galaxy A22 — a deliberately mid-range device representative of the price point a Nigerian user is most likely carrying.

The application's distinguishing feature is the **relevance filter**: a four-stage pipeline sitting between raw ML Kit output and the user's ear, designed to suppress the firehose of low-value detections that would otherwise overwhelm a blind user. The filter's design, ablation flags, and empirical contribution are documented throughout this manual and in the evaluation report (`ml/eval/EVAL_PROTOCOL.md`).

---

## 2. Build and run

### 2.1 Prerequisites

- **JDK 17** (Gradle 7.5 cannot use Java 21). On Windows the project is verified against Eclipse Temurin 17.0.19 at `$env:USERPROFILE\.jdks\temurin-17.0.19`.
- **Android SDK** with platforms 21–34 installed. Bundled with Android Studio Hedgehog or later.
- **Android device or emulator** running Android 5.0+ with hardware camera, microphone, and vibrator. Inference requires a physical device for camera input.
- **adb** on the system PATH (typically `$env:LOCALAPPDATA\Android\Sdk\platform-tools`).
- **Python 3.10+** if running the evaluation tooling in `ml/eval/`.

### 2.2 First build

```powershell
# Set Java 17 for this shell (or set it permanently via [Environment]::SetEnvironmentVariable)
$env:JAVA_HOME = "$env:USERPROFILE\.jdks\temurin-17.0.19"

cd C:\dev\mlkit\android\vision-quickstart

# Clean build + install on connected device
./gradlew clean :app:installDebug
```

A `BUILD SUCCESSFUL` message and the appearance of the VASST owl-mark icon on the device home screen confirm a working installation.

### 2.3 Build outputs

| Variant | Output |
|---|---|
| `:app:assembleDebug` | `app/build/outputs/apk/debug/vasst-debug.apk` (~120 MB; size dominated by PyTorch Mobile native libraries) |
| `:app:assembleRelease` | `app/build/outputs/apk/release/vasst-release-unsigned.apk` (minified, requires signing) |

### 2.4 Running on the device

1. Launch VASST from the home screen.
2. Grant camera and microphone permissions when prompted.
3. The splash screen displays the owl mark for ~2 seconds, then the main activity opens in DESCRIBE mode and announces "VASST ready."

For voice commands, hold volume-up for one second; for hardware torch, hold volume-down. See §7 for the complete interaction reference.

---

## 3. Repository layout

```
mlkit/
├── README.md                       Public-facing project overview
├── NOTICE                          Attribution preserving upstream Apache 2.0 credits
├── LICENSE                         Apache 2.0
├── .gitignore                      Excludes build artefacts, runtime logs, eval data
├── docs/
│   └── VASST.md                    This document
└── android/
    └── vision-quickstart/          Gradle project root
        ├── build.gradle            Top-level: AGP 7.4.2, Kotlin 1.8.22
        ├── settings.gradle
        ├── gradle.properties       Includes the D8 workaround flag
        ├── gradlew / gradlew.bat
        ├── app/
        │   ├── build.gradle        applicationId ai.vasst.android, dependency manifest
        │   ├── proguard-rules.pro
        │   └── src/main/
        │       ├── AndroidManifest.xml
        │       ├── java/com/google/mlkit/vision/demo/
        │       │   ├── BitmapUtils.java
        │       │   ├── CameraImageGraphic.java
        │       │   ├── CameraXViewModel.java
        │       │   ├── FrameMetadata.java
        │       │   ├── GraphicOverlay.java
        │       │   ├── InferenceInfoGraphic.java
        │       │   ├── ScopedExecutor.java
        │       │   ├── VisionImageProcessor.java
        │       │   ├── kotlin/
        │       │   │   ├── VasstSplashActivity.kt
        │       │   │   ├── VasstMainActivity.kt
        │       │   │   ├── VisionProcessorBase.kt
        │       │   │   ├── VoiceCommandManager.kt
        │       │   │   ├── TaskExt.kt
        │       │   │   ├── currencydetector/
        │       │   │   │   └── CurrencyDetectorProcessor.kt
        │       │   │   ├── objectdetector2/
        │       │   │   │   ├── ObjectDetectorProcessor.kt
        │       │   │   │   ├── RelevanceFilter.kt
        │       │   │   │   └── CustomClassifier.kt
        │       │   │   └── textdetector/
        │       │   │       └── TextRecognitionProcessor.kt
        │       │   └── preference/
        │       │       └── PreferenceUtils.java
        │       ├── assets/
        │       │   ├── object_labeler.tflite        Google 631-class
        │       │   ├── vasst_classifier.ptl         VASST 19-class fine-tune
        │       │   └── vasst_labels.txt
        │       └── res/
        │           ├── drawable/ic_vasst_logo.xml
        │           ├── layout/
        │           │   ├── activity_vasst_splash.xml
        │           │   └── activity_vasst_main.xml
        │           └── values/{colors,strings,styles}.xml
        └── ml/
            ├── SHOOTING_PROTOCOL.md
            ├── TAXONOMY.md
            ├── build_notebook.py
            ├── vasst_classifier.ipynb               Training notebook
            └── eval/
                ├── EVAL_PROTOCOL.md
                ├── analyze_log.py
                └── flip_flags.py
```

---

## 4. Architecture

### 4.1 Logical components

VASST is structured as a single-Activity application with a swappable analysis pipeline. The Activity (`VasstMainActivity`) owns the CameraX preview and analysis use-cases, dispatches each frame to the currently-bound mode processor, and surfaces the processor's results to the user through text-to-speech, haptics, and the scene-activity text strip at the bottom of the screen.

```
                         ┌───────────────────────────┐
                         │   VasstSplashActivity     │
                         └─────────────┬─────────────┘
                                       │  (auto-advance after 2 s)
                         ┌─────────────▼─────────────┐
                         │   VasstMainActivity       │
                         │                           │
                         │   ┌─────────────────────┐ │
                         │   │ CameraX             │ │
                         │   │  – Preview          │ │
                         │   │  – ImageAnalysis    │ │
                         │   └────────┬────────────┘ │
                         │            │ ImageProxy   │
                         │   ┌────────▼────────────┐ │
                         │   │ VisionProcessorBase │ │  (one of three subclasses,
                         │   │  (one of:)          │ │  bound to the current Mode)
                         │   │   • ObjectDetector  │ │
                         │   │   • TextRecognition │ │
                         │   │   • CurrencyDetector│ │
                         │   └────────┬────────────┘ │
                         │            │              │
                         │   ┌────────▼────────────┐ │
                         │   │ TextToSpeech        │ │
                         │   │ Vibrator            │ │
                         │   │ SceneActivity strip │ │
                         │   └─────────────────────┘ │
                         │                           │
                         │   VoiceCommandManager     │  (Volume-up long-press)
                         └───────────────────────────┘
```

### 4.2 Frame lifecycle

For every frame CameraX delivers to the analysis use-case:

1. `VasstMainActivity.bindAnalysisUseCase()` set up an `ImageAnalysis.Analyzer` lambda that receives each `ImageProxy`.
2. The lambda hands the proxy to the currently-bound `imageProcessor: VisionImageProcessor`.
3. The processor's `processImageProxy(ImageProxy, GraphicOverlay)` runs. For most modes this drains the proxy through `VisionProcessorBase`, which wraps the inference call in a `Task<T>` and dispatches `onSuccess`/`onFailure` callbacks on the main executor. The `ObjectDetectorProcessor` overrides `processImageProxy` to also snapshot the frame as a `Bitmap` (so the custom classifier can crop bounding boxes from it).
4. The processor's `onSuccess` callback executes the mode-specific logic — filter, score, suppress, or announce.
5. The processor may call back into the Activity via `speakDirect()`, `triggerScanHaptic()` / `triggerSuccessHaptic()` / etc., and `showSceneActivity()`.
6. The decision logger (DESCRIBE mode only) writes a single JSON line to `vasst_decisions.jsonl` summarising the frame's outcome.

### 4.3 Mode switching

The user changes mode through any of:

- A horizontal swipe (left = previous, right = next; computed in `setupGestures()`)
- A short-press of volume-up (previous) or volume-down (next)
- A voice command ("describe", "read", "money")

Each mode change calls `onModeChanged()`, which:

1. Updates the UI mode chip and action hint
2. Triggers the `modeChange` haptic
3. Speaks the new mode's announcement string ("Describe mode. Tap to look around.")
4. Calls `bindAnalysisUseCase()` to swap in the new processor

The previous processor's `stop()` is invoked before the new one is created, ensuring ML Kit clients and PyTorch modules are properly closed.

---

## 5. Mode pipelines

### 5.1 DESCRIBE

The most complex pipeline. The `ObjectDetectorProcessor` does the following per frame:

1. **Bitmap snapshot.** `processImageProxy` captures the frame as a Bitmap via `BitmapUtils.getBitmap`, stored in `currentBitmap`.
2. **ML Kit detection.** The `InputImage` is forwarded to ML Kit's `ObjectDetector`, constructed with `CustomObjectDetectorOptions` referencing the bundled `object_labeler.tflite` for the 631-class labeller. STREAM_MODE is enabled for streaming inference; `setMaxPerObjectLabelCount(1)` keeps only the top label.
3. **Frame throttling.** `frameCount` increments per call; the body runs only every `frameInterval = 3` frames. Reduces CPU load by ~67 % with negligible UX impact.
4. **Per-detection hybrid labelling.** For each `DetectedObject`:
   - The ML Kit top-1 label is taken as the baseline candidate.
   - If `ENABLE_CUSTOM_CLASSIFIER` is true and the snapshot bitmap is non-null, the bounding box is cropped with `cropBitmapSafe()` and fed to `CustomClassifier.classify()`. If the returned probability exceeds `CustomClassifier.CONFIDENCE_THRESHOLD` (0.70), the custom label overrides the ML Kit label and `source = "custom"`; otherwise `source = "mlkit"`.
5. **Spatial annotation.** The bounding box's area ratio relative to the frame is bucketed into `proximity ∈ {"right in front of you", "a few steps in front of you", "further away"}`. The bbox centre-X is bucketed into `horizontal ∈ {"on the left", "on the right", ""}`.
6. **Scoring.** Each detection receives `score = proximityWeight × 10 + priorityWeight`, where `proximityWeight ∈ {1, 2, 3}` and `priority` is looked up in `RelevanceFilter.priorityFor(label)` returning HIGH=3, MEDIUM=2, LOW=1, IGNORE=0.
7. **Ranking.** Detections with priority IGNORE are dropped. The rest are sorted by descending score and truncated to top 3.
8. **Description composition.** `buildDescription()` produces a natural-language sentence from the ranked detections. The strategy depends on count:
   - 1 detection: *"There's a chair right in front of you, on the left"*
   - 2 detections, same proximity: *"I see a chair and a table right in front of you"*
   - 2 detections, different proximity: *"I see a chair right in front of you, and a door a few steps in front of you"*
   - 3 detections: grouping logic that collapses shared proximity into one clause
9. **Stabilizer.** The description string is appended to `detectionHistory`. If the last `STABILIZER_MIN_REPEATS = 2` entries are not all identical, the frame is logged with `suppressed: "stabilizer_pending"` and returns.
10. **Duplicate check.** If the description equals `lastSpokenDescription`, the frame is logged with `suppressed: "duplicate_of_last"` and returns.
11. **Cooldown check.** If less than `COOLDOWN_MS = 2800` milliseconds have elapsed since `lastSpokenTime`, the frame is logged with `suppressed: "in_cooldown"` and returns.
12. **Announcement.** The description is spoken via `activity.speakDirect()`, the `success` haptic is triggered, the description is mirrored to the UI scene-activity strip, and `lastSpokenDescription` / `lastSpokenTime` are updated.

A **force-announce** path is also available: when the user single-taps in DESCRIBE mode, `VasstMainActivity.triggerCurrentMode()` sets `forceAnnounceRequested = true` on the processor; the next non-empty frame announces immediately, bypassing the stabilizer, duplicate, and cooldown gates.

### 5.2 READ

The `TextRecognitionProcessor` extends `VisionProcessorBase<Text>` and uses ML Kit's `TextRecognition.getClient()` with the default Latin-script options. The processor always runs inference for every frame the analyser receives (no throttling) but **only acts on results when `scanRequested` is true**, set by a user tap.

On a triggered scan:

1. `onSuccess(Text)` flattens `result.textBlocks` into a single space-joined string and normalises whitespace.
2. If the string is shorter than 3 characters, an error haptic plus an actionable spoken hint fires: *"I couldn't find any text. Hold the camera steady about a hand's length from the page…"*
3. Otherwise the success haptic fires and `speakDirect("I can read: <text>")` plays the recognised content.

The **file-OCR** path is implemented in `VasstMainActivity` rather than the processor, since it operates on a user-picked URI rather than the camera feed. The relevant methods are:

- `pickImageForOcr` — an `ActivityResultLauncher<String>` registered for `ActivityResultContracts.GetContent()`.
- `launchFilePickerForOcr()` — invoked by double-tap in READ mode or the voice command "read from file".
- `runOcrOnUri(Uri)` — decodes the picked image (`ImageDecoder` on API 28+, `MediaStore.Images.Media.getBitmap` fallback), constructs an `InputImage`, runs a one-shot `TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS).process()` call, and speaks the result.

### 5.3 CURRENCY

The `CurrencyDetectorProcessor` also extends `VisionProcessorBase<Text>` and uses ML Kit text recognition. The user-facing language is deliberately phrased in vision terms ("I can't make out the note", "I'm not sure which note that is") rather than OCR terms — the user never perceives that text recognition is the underlying mechanism.

On a triggered scan (`scanRequested = true`):

1. All `textBlocks` are flattened, normalised, and uppercased.
2. `analyseDenomination(text)` is invoked, returning a sealed-class `Decision`:
   - `Decision.None` — no candidate denominations found.
   - `Decision.Uncertain(denom, score)` — one denomination wins with a weak signal (score < 2 and other denominations also vote).
   - `Decision.Confident(denom, score)` — one denomination wins clearly.
   - `Decision.MultipleNotes(denoms, total)` — two or more denominations each score ≥ 2; the user is holding multiple notes.

3. **Voting algorithm.** Inside `analyseDenomination`:
   - For each denomination `d ∈ {1000, 500, 200, 100, 50, 20, 10, 5}`, count word-boundary matches `\b<d>\b` in the text. Each match contributes +1 vote.
   - For each spelled form (`ONE THOUSAND NAIRA`, `FIVE HUNDRED NAIRA`, etc.), count regex matches. Each match contributes `WORD_VOTE_WEIGHT = 3` votes.
   - If no votes: return `None`.
   - If two or more denominations score ≥ `CONFIRMED_MIN_SCORE = 2`: return `MultipleNotes(confirmed_list, sum(confirmed_list))`.
   - Otherwise, find the highest-scoring denomination. If it is the only voter (`votes.size == 1`) or its score ≥ 2, return `Confident`; otherwise return `Uncertain`.

4. **Announcement.** Speech and haptic are dispatched based on the decision tier:
   | Decision | Haptic | Speech (template) |
   |---|---|---|
   | None | error | *"I'm not sure which note that is. Move closer, hold it steady, and tap again."* |
   | Uncertain | uncertain | *"This might be a 500 naira note. Hold it steadier with the full note in view, then tap to confirm."* |
   | Confident | success | *"This is a 500 naira note."* |
   | MultipleNotes | moneyTotal | *"That's 600 naira in total. A 500 and a 100."* |

The empty-text fallback (rawText.length < 2) is handled separately at the start of `onSuccess` with its own error path.

**Known limit (documented in code):** two notes of the same denomination produce identical OCR output and are undercounted as one. Resolving this would require cross-referencing the object detector's bounding-box count; left as future work.

---

## 6. The VASST relevance filter

The filter is implemented across two files:

- `RelevanceFilter.kt` — flags, the priority table, the decision logger, and the supporting data classes.
- `ObjectDetectorProcessor.kt` — applies the filter inline within `onSuccess`.

### 6.1 The five flags

```kotlin
object Flags {
    const val ENABLE_CONFIDENCE_THRESHOLD     = true
    const val ENABLE_SPATIAL_WEIGHTING        = true
    const val ENABLE_SEMANTIC_PRIORITY        = true
    const val ENABLE_REDUNDANCY_SUPPRESSION   = true
    const val ENABLE_CUSTOM_CLASSIFIER        = true

    const val CONFIDENCE_THRESHOLD            = 0.5f
    const val STABILIZER_HISTORY_SIZE         = 6
    const val STABILIZER_MIN_REPEATS          = 2
    const val COOLDOWN_MS                     = 2800L
}
```

The five booleans are toggled programmatically by `ml/eval/flip_flags.py` to construct each ablation condition during evaluation. Because they are `const val`, a clean rebuild (`./gradlew clean`) is required for any change to take effect.

### 6.2 The semantic priority table

`RelevanceFilter.priorityFor(label)` lower-cases its input and tests it against two sets:

- **HIGH** (priority weight 3) — `person, man, woman, child, human face, car, vehicle, truck, bus, motorcycle, bicycle, train, taxi, stairs, staircase, step, escalator, elevator, door, doorway, gate, traffic light, traffic sign, stop sign, dog, cat, knife, scissors, fire, candle`
- **LOW** (priority weight 1) — `flower, plant, houseplant, leaf, tree, vase, picture frame, painting, poster, wall clock, book, magazine, cup, mug, bottle, jar, can, ornament, toy, stuffed toy`

Anything not matching either set is classified MEDIUM (priority weight 2). The IGNORE level (weight 0) exists in the enum but is not currently assigned to any label.

### 6.3 The decision logger

`RelevanceFilter.DecisionLogger` opens a `FileWriter` against `<externalFilesDir>/vasst_decisions.jsonl` in append mode, writes a session-header line on construction, and writes one JSON line per `log()` call. The log file is human-readable JSONL: one self-contained JSON object per line, suitable for streaming processing.

The session header records the timestamp and all five filter flags:

```json
{"_session_start":"2026-05-27T22:49:16.726","confidence":true,"spatial":false,"semantic":false,"redundancy":false,"custom_classifier":false}
```

Per-frame records take two forms — *announced* (the description was spoken) and *suppressed* (the frame was held back):

```json
{"t":1234567890,"raw":3,"after_conf":3,"after_rank":2,"announced":"There's a chair right in front of you","top":[{"label":"chair","src":"custom","prox":"right in front of you","prio":2,"conf":0.85}]}
{"t":1234567950,"raw":2,"after_conf":2,"after_rank":2,"suppressed":"in_cooldown","top":[...]}
```

See §10 for the complete schema.

---

## 7. Interaction layer

### 7.1 Gesture reference

| Gesture | Action |
|---|---|
| Single tap | Trigger current mode (rescan in READ/CURRENCY, force-announce in DESCRIBE) |
| Double tap | Open file picker (READ mode only) |
| Long press | Toggle torch |
| Swipe left | Previous mode |
| Swipe right | Next mode |

All gestures are routed through a `GestureDetector` attached to the root `FrameLayout`, so they fire even when the touch lands over UI overlays. The touch listener calls `view.performClick()` on `ACTION_UP` to keep accessibility services informed of the click event.

### 7.2 Hardware-button reference

| Button | Action |
|---|---|
| Volume-up short | Previous mode |
| Volume-up long (> 600 ms) | Start voice listening |
| Volume-down short | Next mode |
| Volume-down long (> 600 ms) | Toggle torch |

Long-press detection works by recording the timestamp on `onKeyDown` and computing the duration on `onKeyUp`. The 600-millisecond threshold is the `longPressDuration` field on `VasstMainActivity`.

### 7.3 Voice command reference

Activated by long-pressing volume-up. After the *"Listening"* haptic and announcement, Android's `SpeechRecognizer` listens for a single utterance with `EXTRA_PREFER_OFFLINE = true`.

| Phrases | Command |
|---|---|
| "describe", "see", "what is", "look", "front of me", "around" | DESCRIBE |
| "read", "text", "document", "letter", "paper", "scan" | READ |
| "money", "naira", "note", "currency", "cash", "bill" | CURRENCY |
| "torch", "light", "flashlight", "lamp", "dark" | TORCH |
| "flip camera", "switch camera", "front camera", "back camera", "selfie", "turn around" | FLIP_CAMERA |
| "from file", "from gallery", "open file", "read from file", "pick file", "upload" | READ_FILE |
| "stop", "quiet", "silence", "cancel" | STOP |
| "help", "commands", "options" | HELP |

`VoiceCommandManager.parseCommand()` matches in **order of specificity**: composite phrases like "read from file" are tested before the broader keywords ("read", "file") to avoid mis-routing. Unrecognised utterances trigger the error haptic and the message *"I did not catch that. Say help for a list of commands."*

### 7.4 Haptic vocabulary

Seven distinguishable patterns tuned against the Samsung A22's vibration motor:

| Pattern | Rhythm | Constant | Used for |
|---|---|---|---|
| scan | single 40 ms blip | `PATTERN_SCAN` | User-initiated tap acknowledged |
| success | 40 / 80 / 40 double-blip | `PATTERN_SUCCESS` | Confident detection (currency, OCR, object) |
| uncertain | 30 / 60 trill | `PATTERN_UNCERTAIN` | "Might be" currency tier |
| moneyTotal | three-blip + accent | `PATTERN_MONEY_TOTAL` | Multi-note currency total |
| error | 200 ms single buzz | `PATTERN_ERROR` | Failure or no result |
| modeChange | 150 / 60 / 40 long-then-short | `PATTERN_MODE_CHANGE` | Mode cycle, camera flip |
| listening | 40 / 60 / 150 short-then-long | `PATTERN_LISTENING` | Voice listening starting |

Each is exposed through a `trigger*Haptic()` helper on `VasstMainActivity`.

---

## 8. Module reference

### 8.1 Activity layer

#### `VasstSplashActivity`

A two-second branded splash that auto-advances to `VasstMainActivity`. Displays the owl mark, the wordmark "VASST", and the tagline "Vision Assistance".

#### `VasstMainActivity`

The single screen on which the entire application runs. Owns:

- The CameraX preview and analysis use-cases
- The `imageProcessor: VisionImageProcessor` reference, swapped on mode change
- `TextToSpeech`, `Vibrator`, and `VoiceCommandManager` instances
- The UI state — mode chip, scene-activity strip, torch chip, action hint
- The `pickImageForOcr` activity-result launcher for the READ-mode file picker

Public methods called from processors:

```kotlin
fun speakDirect(text: String)              // Speak immediately, no cooldown
fun showSceneActivity(text: String)        // Update the bottom strip
fun triggerScanHaptic() / triggerSuccessHaptic() / triggerUncertainHaptic()
    / triggerMoneyTotalHaptic() / triggerErrorHaptic()
    / triggerModeChangeHaptic() / triggerListeningHaptic()
```

The `Mode` nested enum carries the per-mode display label, the spoken announcement on entry, the tint colour, and the action-hint text.

### 8.2 Vision-processing core

#### `VisionImageProcessor` (Java interface)

Two methods: `processImageProxy(ImageProxy, GraphicOverlay)` and `stop()`. Inherited from the upstream ML Kit Vision Quickstart scaffold; retained because it abstracts cleanly over the three mode processors.

#### `VisionProcessorBase<T>` (Kotlin abstract)

Implements `VisionImageProcessor`. Subclasses provide:

- `detectInImage(image: InputImage): Task<T>` — the actual ML Kit inference call
- `onSuccess(results: T, graphicOverlay: GraphicOverlay)` — what to do with the result
- `onFailure(e: Exception)` — error handling

The base handles ImageProxy → InputImage conversion, throttling, and Task dispatch.

#### Mode processors

| Class | Extends | Generic | Notes |
|---|---|---|---|
| `ObjectDetectorProcessor` | `VisionProcessorBase<List<DetectedObject>>` | DESCRIBE | Most complex; overrides `processImageProxy` to snapshot the bitmap |
| `TextRecognitionProcessor` | `VisionProcessorBase<Text>` | READ | Scan-on-demand via `scanRequested` flag |
| `CurrencyDetectorProcessor` | `VisionProcessorBase<Text>` | CURRENCY | Same scan-on-demand pattern, different `onSuccess` logic |

### 8.3 Supporting layer

#### `RelevanceFilter`

A Kotlin `object` exposing:
- `Flags` — the five ablation booleans + the numeric constants
- `priorityFor(label: String): Priority` — semantic priority lookup
- `RankedDet`, `RawDet` — data classes carrying detections through the pipeline
- `DecisionLogger(context)` — the JSONL writer

#### `CustomClassifier`

Loads `vasst_classifier.ptl` via `LiteModuleLoader`, runs `classify(bitmap)` against a normalised 224×224 input, returns `Prediction(label, confidence)` or null if confidence is below threshold or the input is too small (< 16 px on either side).

The pre-processing matches the training-time `eval_transform`: resize-short-side to `IMAGE_SIZE × 1.14`, then centre-crop to 224×224, then normalise with `TensorImageUtils.TORCHVISION_NORM_MEAN_RGB` / `TORCHVISION_NORM_STD_RGB`. The 0.70 threshold for label override is exposed as the public constant `CustomClassifier.CONFIDENCE_THRESHOLD`.

The model file is copied from `assets/` to `filesDir/` on every classifier instantiation — defending against an Android packaging quirk where compressed assets cannot be memory-mapped by the PyTorch loader.

#### `VoiceCommandManager`

A thin wrapper around `android.speech.SpeechRecognizer` that supplies a `RecognitionListener`, parses recognised utterances into the `Command` enum, and reports listening state via a callback. Exposes `startListening()` / `stopListening()` / `destroy()`.

#### `PreferenceUtils` (Java)

A minimal three-method stub retained from the upstream Vision Quickstart. The original was ~400 lines of SharedPreferences handling for the demo's settings screen; VASST has no settings screen, so the stub returns fixed defaults: `getCameraXTargetResolution` returns null (CameraX picks), `isCameraLiveViewportEnabled` returns true, `shouldHideDetectionInfo` returns true.

### 8.4 Retained utility layer (Java, from upstream)

- `BitmapUtils` — `ImageProxy` → `Bitmap` conversion with rotation handling
- `CameraXViewModel` — exposes `ProcessCameraProvider` as `LiveData`
- `GraphicOverlay` — Canvas-based drawing surface for bounding-box overlays (unused in VASST's UI but referenced by `VisionProcessorBase`)
- `CameraImageGraphic` / `FrameMetadata` / `InferenceInfoGraphic` / `ScopedExecutor` / `VisionImageProcessor` — all referenced from `VisionProcessorBase`; retained as-is.

---

## 9. Asset reference

### 9.1 Model assets

| File | Size | Purpose | Source |
|---|---|---|---|
| `app/src/main/assets/object_labeler.tflite` | 3.77 MB | ML Kit 631-class general image labeller | Google ML Kit sample |
| `app/src/main/assets/vasst_classifier.ptl` | 4.31 MB | VASST 19-class household MobileNetV3-Small fine-tune | Trained from `ml/vasst_classifier.ipynb` |
| `app/src/main/assets/vasst_labels.txt` | < 1 KB | Newline-separated class names matching `.ptl` output indices | Same notebook |

The `noCompress 'tflite'` directive in `app/build.gradle` is required to keep `.tflite` files memory-mappable.

### 9.2 Visual assets

| File | Purpose |
|---|---|
| `res/drawable/ic_vasst_logo.xml` | Vector owl mark; used as splash, top-bar icon, and launcher (via the manifest `android:icon`) |
| `res/layout/activity_vasst_splash.xml` | Splash composition |
| `res/layout/activity_vasst_main.xml` | Main activity: preview, top bar, bottom panel |
| `res/values/colors.xml` | VASST palette (`vasst_green`, `vasst_bg`, etc.) |
| `res/values/strings.xml` | User-facing strings, including the root contentDescription that doubles as the audio cheat-sheet |

---

## 10. Data formats

### 10.1 `vasst_decisions.jsonl`

JSON-lines, one record per line. The file lives at `getExternalFilesDir(null) + "/vasst_decisions.jsonl"`. Each app launch appends a new **session header**; each processed frame (in DESCRIBE mode) appends one **frame record**.

#### Session header

```json
{
  "_session_start": "<ISO 8601 timestamp>",
  "confidence":        <bool, ENABLE_CONFIDENCE_THRESHOLD>,
  "spatial":           <bool, ENABLE_SPATIAL_WEIGHTING>,
  "semantic":          <bool, ENABLE_SEMANTIC_PRIORITY>,
  "redundancy":        <bool, ENABLE_REDUNDANCY_SUPPRESSION>,
  "custom_classifier": <bool, ENABLE_CUSTOM_CLASSIFIER>
}
```

#### Frame record

```json
{
  "t":          <int, millis-since-epoch>,
  "raw":        <int, raw detections from ML Kit this frame>,
  "after_conf": <int, count after confidence filtering>,
  "after_rank": <int, count after spatial+semantic ranking>,
  "announced":  "<string, spoken sentence>",      // present only if announced
  "suppressed": "<reason>",                       // present only if suppressed
  "top": [
    {
      "label": "<string>",
      "src":   "custom" | "mlkit",
      "prox":  "<string, proximity bucket>",
      "prio":  <int, 1|2|3>,
      "conf":  <float, 0.00-1.00>
    },
    ...
  ]
}
```

The `suppressed` field is one of: `stabilizer_pending`, `duplicate_of_last`, `in_cooldown`, `no_ranked_detections`. Either `announced` or `suppressed` is present, never both.

### 10.2 `vasst_labels.txt`

Plain-text, one class name per line, in the same order the model outputs them. Loaded by `CustomClassifier` at init and used to look up labels by output index.

---

## 11. Configuration and ablation flags

All five filter-stage flags live in `RelevanceFilter.Flags`. They are `const val`, meaning the Kotlin compiler may inline them at use-sites; any change therefore requires a clean rebuild.

The supporting Python tool `ml/eval/flip_flags.py` automates the toggle. Each evaluation condition is a tuple of `(confidence, spatial, semantic, redundancy, custom_classifier)`:

| Condition | Tuple | Purpose |
|---|---|---|
| C0 | (T, F, F, F, F) | Naive baseline |
| C1 | (T, T, T, T, T) | Full VASST |
| C2 | (F, T, T, T, T) | Minus confidence |
| C3 | (T, F, T, T, T) | Minus spatial |
| C4 | (T, T, F, T, T) | Minus semantic |
| C5 | (T, T, T, F, T) | Minus redundancy |
| C6 | (T, T, T, T, F) | No custom classifier (model comparison) |

Other tunable constants:

| Constant | Default | Effect |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | 0.5f | Minimum ML Kit confidence for a detection to pass when the flag is on |
| `STABILIZER_MIN_REPEATS` | 2 | Consecutive identical-description frames required before announcement |
| `STABILIZER_HISTORY_SIZE` | 6 | Max length of the description history ring buffer |
| `COOLDOWN_MS` | 2800L | Minimum gap (ms) between two distinct announcements |
| `frameInterval` (in `ObjectDetectorProcessor`) | 3 | Process every Nth frame from the analyser |
| `CustomClassifier.CONFIDENCE_THRESHOLD` | 0.70f | Custom-classifier confidence required to override the ML Kit label |
| `longPressDuration` (in `VasstMainActivity`) | 600L | Volume-button ms required to count as a long-press |

---

## 12. Evaluation tooling

The `ml/eval/` directory contains the empirical-evaluation toolkit. See `ml/eval/EVAL_PROTOCOL.md` for the operating procedure; this section documents the scripts.

### 12.1 `flip_flags.py`

Rewrites the five `const val` declarations in `RelevanceFilter.kt` to match a named condition (C0–C6). Usage:

```bash
python ml/eval/flip_flags.py C1            # Set to full VASST
python ml/eval/flip_flags.py --status      # Print current values + matching condition
```

Operates by regex replacement on lines matching `^(\s*const\s+val\s+(ENABLE_\w+)\s*=\s*)(true|false)`. Idempotent — flips only the flags that need flipping.

### 12.2 `analyze_log.py`

Consumes one or more `vasst_decisions.jsonl` files and prints (a) a per-session detail block and (b) a Markdown comparison table. Sessions are identified by their flag tuple via the condition table in `CONDITIONS`. Sessions whose header lacks a `custom_classifier` field (pre-instrumentation) are labelled "Legacy session (pre-instrumentation, ignore)".

Useful flags:

```bash
python ml/eval/analyze_log.py path/to/log.jsonl                                  # Default: all sessions, detailed + table
python ml/eval/analyze_log.py path/to/log.jsonl --csv > out.csv                  # CSV instead of Markdown table
python ml/eval/analyze_log.py path/to/log.jsonl --best-per-condition             # Longest session per condition
python ml/eval/analyze_log.py path/to/log.jsonl --best-per-condition --min-duration 30
python ml/eval/analyze_log.py path/to/log.jsonl --chart out.png                  # Bar chart (requires matplotlib)
```

The `--best-per-condition --min-duration 30` combination is what produces the table that appears in Chapter 5 of the thesis.

### 12.3 Metrics

Computed per session:

| Metric | Definition |
|---|---|
| Duration | Last frame timestamp minus first frame timestamp, divided by 1000 |
| Announcements | Count of frame records with `"announced"` present |
| Anns/min | Announcements ÷ duration × 60 |
| Suppression rate | Suppressed frames ÷ total decided frames |
| Suppression breakdown | Counter over `suppressed` reason values |
| Custom % / ML Kit % | Source attribution counted across the `top` arrays of announced frames |
| Avg raw detections | Mean of the `raw` field across all frames |
| Pipeline funnel | Total of `raw`, `after_conf`, `after_rank`, and announces |

---

## 13. Custom classifier training

### 13.1 Data

The dataset comprises locally-photographed images of 19 household-relevant classes (see `ml/TAXONOMY.md`). Approximately 4 hours of photography in a single residential environment produced ~150-300 images per class. Shooting protocol — angle variation, lighting variation, partial-occlusion samples — is recorded in `ml/SHOOTING_PROTOCOL.md`.

### 13.2 Model and training

A MobileNetV3-Small backbone pre-trained on ImageNet is loaded via `torchvision.models.mobilenet_v3_small(weights=DEFAULT)`. The final classifier head is replaced with a `Linear(576, 19)` layer matching the VASST class count. Two-stage training:

1. **Stage 1 (frozen backbone)** — only the new head trains for 15 epochs with `lr = 1e-3`, AdamW optimizer, cosine schedule. Validates that the head is learning before unfreezing.
2. **Stage 2 (fine-tune)** — entire backbone unfrozen, train for further epochs with `lr = 1e-4` and the same scheduler. Augmentation includes `TrivialAugmentWide`, mixup (alpha 0.2), random-erasing (p 0.25).

### 13.3 Export

After training, the model is scripted with `torch.jit.script()`, optimized for mobile with `optimize_for_mobile()`, and saved as a lite-interpreter `.ptl` file. The resulting artefact is ~4.3 MB and loads in ~50 ms on the reference device.

Reproducing the training run requires Google Colab Pro (for a T4 GPU; CPU-only training takes ~12 hours per stage) and the dataset, which is not committed to the repository for size reasons.

---

## 14. Known limitations

1. **Same-denomination duplicates in CURRENCY mode.** OCR cannot distinguish two ₦500 notes from one ₦500 note seen twice. The user is reported a single ₦500.
2. **Single-environment custom classifier.** The 19-class fine-tune was trained on data from one home, in daytime lighting. Generalisation to other indoor environments is unmeasured.
3. **No outdoor evaluation.** All quantitative trials in `EVAL_PROTOCOL.md` were indoor handheld walks. Outdoor performance, low-light performance, and motion-blur tolerance are not characterised.
4. **No formal user study.** The blind-first design choices were not validated with visually-impaired participants within the project's timeline.
5. **No automated regression tests.** Manual testing covers the current build; no protection against regressions introduced by future changes.
6. **AGP / Kotlin pinning.** AGP 7.4.2 + Kotlin 1.8.22 is the verified combination. AGP 7.4.2 + Kotlin 1.9.0 triggers a D8 dexing crash (`ERROR:D8: com.android.tools.r8.kotlin.H`). The pinned Kotlin version cannot be raised without also moving to AGP 8.x.
7. **English-only TextToSpeech.** Android's default US English voice is used. Nigerian English / Yoruba / Igbo / Hausa would significantly improve perceived appropriateness.
8. **AndroidX CameraX snapshot dependency.** The project pins a specific CameraX snapshot build for compatibility with the upstream ML Kit Vision Quickstart. Upgrading to stable CameraX (1.3+) is possible but has not been done.

---

## 15. Future work

1. Cross-reference object-detection bounding-box count with currency OCR to count same-denomination duplicates.
2. Replace the fixed 2.8 s cooldown with an adaptive one keyed off device motion (Sensor APIs) so a stationary user gets more announcements per unit time than a walking one.
3. Add outdoor and low-light test conditions to the ablation matrix.
4. Recruit 4–6 visually-impaired participants for a controlled user study (find-the-door, count-the-money, free-roam) with Likert-scale and qualitative interviews.
5. Migrate to AGP 8.x and stable CameraX 1.3+, lifting the Kotlin 1.8.22 pin.
6. Localise the spoken voice to Nigerian English (and optionally Yoruba/Igbo/Hausa via a downloadable language pack).
7. Investigate ONNX Runtime Mobile or TFLite GPU delegate as a replacement for PyTorch Mobile to reduce the 80 MB of native-library APK overhead.
8. Add a "remember object" mode that lets the user nominate a custom object to track across frames.

---

## 16. Attribution and licence

VASST is built atop the [Google ML Kit Samples for Android](https://github.com/googlesamples/mlkit) (© 2020 Google LLC, Apache 2.0). The original scaffolding — CameraX integration, `VisionProcessorBase`, `GraphicOverlay`, `BitmapUtils`, the ML Kit client setup — retains its Google copyright headers per the Apache 2.0 attribution clause.

The following are original to this project and © 2026 Aghachi Ikechukwu David:

- The VASST blind-first interaction model (gestures, voice commands, hardware-button semantics, haptic vocabulary, TTS phrasing)
- The `RelevanceFilter` (semantic priority table, spatial weighting, redundancy stabiliser, decision logger)
- The 19-class custom classifier (`vasst_classifier.ptl`) and the Colab training notebooks in `ml/`
- The OCR-based currency recogniser (`CurrencyDetectorProcessor`) including the multi-note totalling algorithm
- The VASST visual identity (owl mark, palette, layout, splash, app name)
- The `VasstSplashActivity` → `VasstMainActivity` entry flow and the `VoiceCommandManager`
- The evaluation tooling under `ml/eval/`

The repository is licensed under **Apache License 2.0**. See `LICENSE` and `NOTICE` at the project root.

---

*Last updated: May 2026. For questions, raise an issue on the project's GitHub repository or contact the author directly.*
