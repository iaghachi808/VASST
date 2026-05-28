# VASST — Vision Assistance for the Visually Impaired

VASST is an Android application that uses on-device computer vision to give a visually-impaired user real-time understanding of what their phone is pointed at: the surroundings around them, printed text in front of them, and the denomination of a Naira banknote in their hand.

The app is designed for blind-first interaction. Every action has a non-visual trigger (hardware buttons, voice commands, broad screen gestures), every announcement is spoken with natural-language phrasing, and every error message tells the user what to do next instead of just what went wrong.

> **Status**: final-year undergraduate computer-science project, Pan-Atlantic University, Lagos. Submitted June 2026. Supervised by Dr. Charles Igah.

---

## Features

| Mode | What it does | How to use |
|---|---|---|
| **Describe** | Names the objects the camera sees and gives a rough distance ("a chair right in front of you, and a door a few steps in front of you"). Uses a hybrid pipeline: ML Kit object detection + a 631-class general labeller + a fine-tuned 19-class MobileNetV3 classifier trained on Nigerian household imagery. | Default mode on launch. Speaks scene changes automatically. Single tap forces a fresh announcement. |
| **Read** | Reads printed text aloud in any of five scripts (Latin / Chinese / Devanagari / Japanese / Korean). | Single tap to OCR what's in front of the camera. Double tap to pick an image from the gallery and read that instead. |
| **Currency** | Identifies the denomination of a Nigerian Naira banknote (₦5 → ₦1000). Voting algorithm over numeral + spelled-out matches; never reveals to the user that text recognition is what's happening underneath. | Single tap to scan the note in view. |

## Accessibility-first controls

| Gesture | Action |
|---|---|
| Single tap | Trigger current mode |
| Double tap (in Read) | Open file picker |
| Long-press screen | Toggle torch |
| Swipe left / right | Change mode |
| Volume up — short | Previous mode |
| Volume up — long | Voice listening |
| Volume down — short | Next mode |
| Volume down — long | Toggle torch |
| Voice: "describe" / "read" / "money" / "torch" / "flip camera" / "read from file" / "stop" / "help" | Same as the obvious button |

---

## Build

Requires **JDK 17** (Gradle 7.5 cannot use Java 21). On Windows:

```powershell
$env:JAVA_HOME = "$env:USERPROFILE\.jdks\temurin-17.0.19"
./gradlew :app:assembleDebug
```

The debug APK lands at `android/vision-quickstart/app/build/outputs/apk/debug/`.

Tested on Samsung A22 (Android 12, ARM v8a). Min SDK 21, target SDK 34.

---

## Architecture

```
VasstSplashActivity  →  VasstMainActivity
                                │
                                ├── CameraX preview + analysis
                                │
                                ├── VisionProcessorBase  ── Mode-specific:
                                │     ├── ObjectDetectorProcessor   (Describe)
                                │     ├── TextRecognitionProcessor  (Read)
                                │     └── CurrencyDetectorProcessor (Currency)
                                │
                                ├── TextToSpeech (Android native, US English)
                                ├── VoiceCommandManager (Android SpeechRecognizer)
                                └── Vibrator (haptic confirmation patterns)
```

### Describe pipeline

Per analysis frame:

1. ML Kit object detector produces bounding boxes
2. Each box is labelled by ML Kit's 631-class general labeller
3. Each box is **also** cropped and run through the VASST custom MobileNetV3 fine-tune (`vasst_classifier.ptl`, 19 classes of locally-photographed household items)
4. If the custom model's top-1 confidence > 0.70, its label overrides; otherwise the 631-class label stays
5. The **VASST relevance filter** applies confidence thresholding, spatial weighting (close / few-steps / far buckets), semantic priority (navigation-relevant > everyday > decorative), and a stabilizer + cooldown so the announcement isn't shouting every frame
6. The top three relevant detections are merged into one natural-language sentence and spoken

Each frame's decision trace is logged to `vasst_decisions.jsonl` on external storage for offline ablation analysis (see `ml/` for notebooks).

### Currency pipeline

ML Kit text recognition reads everything visible on the note. A small voting algorithm scores each candidate denomination by:

- +1 for each occurrence of a standalone numeral matching the Naira denomination set `{5, 10, 20, 50, 100, 200, 500, 1000}`
- +3 for each occurrence of the spelled-out form ("ONE HUNDRED NAIRA", etc.)

A clean win (only one denomination has any votes) **or** a corroborated win (winner has ≥ 2 votes) becomes a confident announcement. Otherwise the system says "this might be" and asks for a re-scan.

This replaced an earlier CNN-classifier approach that domain-shifted too aggressively when given real-world phone-captured notes versus internet-scraped training data.

---

## Repository layout

```
.
├── android/
│   └── vision-quickstart/      Android project root (Gradle)
│       ├── app/                main module
│       │   ├── src/main/java/  Kotlin + Java sources
│       │   ├── src/main/res/   layouts, drawables, palette
│       │   └── src/main/assets/object_labeler.tflite
│       │                      vasst_classifier.ptl
│       │                      vasst_labels.txt
│       └── ml/                 Training + conversion notebooks (Colab)
├── README.md                  (this file)
└── LICENSE                    Apache 2.0
```

---

## Acknowledgements

VASST is built on top of [Google ML Kit](https://developers.google.com/ml-kit) for on-device vision primitives (object detection, text recognition). The original ML Kit sample scaffolding is © Google LLC under Apache 2.0; VASST's modifications, custom relevance filter, currency recogniser, custom-trained classifier, and entire blind-first UX layer are © Aghachi Ikechukwu David, 2026.

The Naira-specific design decisions and the household-item classifier were developed for the author's B.Sc. thesis at Pan-Atlantic University, Lagos.
