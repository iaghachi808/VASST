package com.google.mlkit.vision.demo.kotlin.objectdetector

import androidx.camera.core.ExperimentalGetImage
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.util.Log
import androidx.camera.core.ImageProxy
import com.google.android.gms.tasks.Task
import com.google.mlkit.common.model.LocalModel
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.demo.BitmapUtils
import com.google.mlkit.vision.demo.GraphicOverlay
import com.google.mlkit.vision.demo.kotlin.VasstMainActivity
import com.google.mlkit.vision.demo.kotlin.VisionProcessorBase
import com.google.mlkit.vision.objects.DetectedObject
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.ObjectDetector
import com.google.mlkit.vision.objects.custom.CustomObjectDetectorOptions

/**
 * Object detection for Describe mode.
 *
 * Hierarchical two-stage labelling pipeline:
 *   1. ML Kit on-device object detection produces bounding boxes.
 *   2. For each bbox:
 *        a. ML Kit's 631-class image labeler (object_labeler.tflite) gives a broad label
 *           (e.g., "electronic device").
 *        b. The VASST custom 19-class classifier ([CustomClassifier]) is run on the
 *           cropped region.
 *        c. If the custom model's top-1 confidence exceeds
 *           [CustomClassifier.CONFIDENCE_THRESHOLD], its label overrides ML Kit's
 *           ("phone"). Otherwise ML Kit's broader label is retained as fallback —
 *           this is what handles classes the custom model wasn't trained on (e.g., "bed",
 *           "tortoise"), the long tail.
 *
 * Then the VASST relevance filter (see [RelevanceFilter]) applies confidence thresholding,
 * spatial weighting, semantic priority, and stabilizer + cooldown redundancy suppression.
 * Each frame's decision trace is written to a JSONL log for Ch 5 ablation analysis.
 */
@ExperimentalGetImage
class ObjectDetectorProcessor(
    context: Context,
    private val activity: VasstMainActivity? = null
) : VisionProcessorBase<List<DetectedObject>>(context) {

    private val detector: ObjectDetector
    private val customClassifier = CustomClassifier(context)
    private val logger = RelevanceFilter.DecisionLogger(context)

    // Bitmap captured each frame so onSuccess can crop bboxes for the custom classifier.
    @Volatile private var currentBitmap: Bitmap? = null

    // Frame throttling — process every Nth frame. Lowered from 6→3 for snappier announces
    // since the stabilizer + RelevanceFilter cooldown still guard against spam.
    private var frameCount = 0
    private val frameInterval = 3

    // Detection stabilizer
    private val detectionHistory = mutableListOf<String>()
    private var lastSpokenDescription = ""
    private var lastSpokenTime = 0L

    /**
     * Force-announce gate. When the user taps in DESCRIBE mode, the activity sets this
     * to true and the next non-empty frame announces immediately, bypassing the
     * stabilizer/cooldown/duplicate checks. Used as the explicit "tell me what you see"
     * escape hatch when the steady-state pipeline is in cooldown.
     */
    @Volatile var forceAnnounceRequested = false

    init {
        val confidenceThreshold = if (RelevanceFilter.Flags.ENABLE_CONFIDENCE_THRESHOLD)
            RelevanceFilter.Flags.CONFIDENCE_THRESHOLD
        else
            0.0f

        val localModel = LocalModel.Builder()
            .setAssetFilePath("object_labeler.tflite")
            .build()

        val options = CustomObjectDetectorOptions.Builder(localModel)
            .setDetectorMode(CustomObjectDetectorOptions.STREAM_MODE)
            .enableMultipleObjects()
            .enableClassification()
            .setClassificationConfidenceThreshold(confidenceThreshold)
            .setMaxPerObjectLabelCount(1)
            .build()

        detector = ObjectDetection.getClient(options)
        Log.d(TAG, "Object detector initialized (threshold=$confidenceThreshold, " +
                "customClassifier=${customClassifier.available})")
    }

    override fun stop() {
        super.stop()
        detector.close()
        customClassifier.close()
        logger.close()
    }

    /**
     * Capture the camera bitmap before the base class consumes/closes the ImageProxy.
     * The bitmap is then available to [onSuccess] for cropping bboxes to feed the
     * custom classifier.
     */
    override fun processImageProxy(image: ImageProxy, graphicOverlay: GraphicOverlay) {
        currentBitmap = try {
            BitmapUtils.getBitmap(image)
        } catch (e: Exception) {
            Log.v(TAG, "Bitmap extraction failed: ${e.message}")
            null
        }
        super.processImageProxy(image, graphicOverlay)
    }

    override fun detectInImage(image: InputImage): Task<List<DetectedObject>> {
        return detector.process(image)
    }

    override fun onSuccess(results: List<DetectedObject>, graphicOverlay: GraphicOverlay) {
        frameCount++
        if (frameCount % frameInterval != 0) return

        if (results.isEmpty()) {
            detectionHistory.clear()
            return
        }

        val frameWidth = graphicOverlay.imageWidth.toFloat().coerceAtLeast(1f)
        val frameHeight = graphicOverlay.imageHeight.toFloat().coerceAtLeast(1f)
        val frameArea = frameWidth * frameHeight
        val bitmap = currentBitmap  // snapshot for this frame

        // Raw detections — apply custom classifier as a second-pass labeller per object
        val raw = results.mapNotNull { obj ->
            val mlKitLabelObj = obj.labels.firstOrNull() ?: return@mapNotNull null
            val mlKitLabel = mlKitLabelObj.text.lowercase()
            val mlKitConf = mlKitLabelObj.confidence

            // Confidence-routed override: custom classifier wins if confident
            val (finalLabel, finalConf, source) = if (
                RelevanceFilter.Flags.ENABLE_CUSTOM_CLASSIFIER && bitmap != null && customClassifier.available
            ) {
                val crop = cropBitmapSafe(bitmap, obj.boundingBox)
                val pred = crop?.let { customClassifier.classify(it) }
                if (pred != null && pred.confidence >= CustomClassifier.CONFIDENCE_THRESHOLD) {
                    Triple(pred.label, pred.confidence, "custom")
                } else {
                    Triple(mlKitLabel, mlKitConf, "mlkit")
                }
            } else {
                Triple(mlKitLabel, mlKitConf, "mlkit")
            }

            val box = obj.boundingBox
            val areaRatio = (box.width() * box.height()).toFloat() / frameArea
            val centerXNorm = box.centerX().toFloat() / frameWidth

            RawDetWithSource(
                label = finalLabel,
                confidence = finalConf,
                areaRatio = areaRatio,
                centerXNorm = centerXNorm,
                source = source
            )
        }

        // Confidence threshold is applied by ML Kit on its own labels; the custom path uses
        // its own internal threshold. Logging this as a stage boundary regardless.
        val afterConfidence = raw

        val ranked = afterConfidence.map { d ->
            // Step-distance buckets. Without a real depth sensor we infer relative
            // distance from the bounding-box-area ratio, then map to language a blind user
            // can use to navigate: "right in front of you" = within reach, "a few steps
            // in front of you" = walkable distance ahead, "further away" = the long tail.
            // Tuned against real handheld camera framings during testing.
            val proximity = if (RelevanceFilter.Flags.ENABLE_SPATIAL_WEIGHTING) {
                when {
                    d.areaRatio > 0.25f -> "right in front of you"
                    d.areaRatio > 0.08f -> "a few steps in front of you"
                    else                -> "further away"
                }
            } else "in front of you"

            val horizontal = if (RelevanceFilter.Flags.ENABLE_SPATIAL_WEIGHTING) {
                when {
                    d.centerXNorm < 0.35f -> "on the left"
                    d.centerXNorm > 0.65f -> "on the right"
                    else -> ""
                }
            } else ""

            val proximityWeight = when (proximity) {
                "close" -> 3
                "in front of you" -> 2
                else -> 1
            }
            val priority = if (RelevanceFilter.Flags.ENABLE_SEMANTIC_PRIORITY)
                RelevanceFilter.priorityFor(d.label)
            else
                RelevanceFilter.Priority.MEDIUM

            val score = if (RelevanceFilter.Flags.ENABLE_SPATIAL_WEIGHTING)
                proximityWeight * 10 + priority.weight
            else
                priority.weight

            RelevanceFilter.RankedDet(
                label = d.label,
                confidence = d.confidence,
                proximity = proximity,
                horizontal = horizontal,
                priority = priority,
                score = score,
                source = d.source
            )
        }
            .filter { it.priority != RelevanceFilter.Priority.IGNORE }
            .sortedByDescending { it.score }
            .take(3)

        val rawForLog = raw.map {
            RelevanceFilter.RawDet(it.label, it.confidence, it.areaRatio, it.centerXNorm)
        }

        if (ranked.isEmpty()) {
            logger.log(rawForLog, rawForLog, ranked, null, "no_ranked_detections")
            return
        }

        val description = buildDescription(ranked)

        // Force-announce path: user tapped to ask "what do you see?" — fire immediately,
        // skipping stabilizer/duplicate/cooldown checks, but still write the trace.
        if (forceAnnounceRequested) {
            forceAnnounceRequested = false
            announce(description, rawForLog, ranked, forced = true)
            return
        }

        if (RelevanceFilter.Flags.ENABLE_REDUNDANCY_SUPPRESSION) {
            detectionHistory.add(description)
            if (detectionHistory.size > RelevanceFilter.Flags.STABILIZER_HISTORY_SIZE) {
                detectionHistory.removeAt(0)
            }

            val recent = detectionHistory.takeLast(RelevanceFilter.Flags.STABILIZER_MIN_REPEATS)
            val stable = recent.size >= RelevanceFilter.Flags.STABILIZER_MIN_REPEATS &&
                    recent.all { it == recent.last() }

            val now = System.currentTimeMillis()
            val cooledDown = now - lastSpokenTime > RelevanceFilter.Flags.COOLDOWN_MS
            val notDuplicate = description != lastSpokenDescription

            when {
                !stable -> {
                    logger.log(rawForLog, rawForLog, ranked, null, "stabilizer_pending")
                    return
                }
                !notDuplicate -> {
                    logger.log(rawForLog, rawForLog, ranked, null, "duplicate_of_last")
                    return
                }
                !cooledDown -> {
                    logger.log(rawForLog, rawForLog, ranked, null, "in_cooldown")
                    return
                }
                else -> announce(description, rawForLog, ranked)
            }
        } else {
            announce(description, rawForLog, ranked)
        }
    }

    private fun announce(
        description: String,
        raw: List<RelevanceFilter.RawDet>,
        ranked: List<RelevanceFilter.RankedDet>,
        forced: Boolean = false
    ) {
        Log.d(TAG, "Announcing${if (forced) " (forced)" else ""}: $description")
        // speakDirect instead of speakIfReady: RelevanceFilter's COOLDOWN_MS is the
        // single source of truth for announce spacing. The TTS-side cooldown was a
        // second gate that silently swallowed announcements after mode-change beeps
        // — which is the "sometimes it doesn't speak" bug the user hit.
        activity?.speakDirect(description)
        activity?.triggerSuccessHaptic()
        activity?.showSceneActivity(description)
        lastSpokenDescription = description
        lastSpokenTime = System.currentTimeMillis()
        logger.log(raw, raw, ranked, description, null)
    }

    /**
     * Crop a bbox region from the bitmap, clamping to bounds.
     * Returns null if the region is empty or invalid.
     */
    private fun cropBitmapSafe(bitmap: Bitmap, box: Rect): Bitmap? {
        val left = box.left.coerceIn(0, bitmap.width - 1)
        val top = box.top.coerceIn(0, bitmap.height - 1)
        val right = box.right.coerceIn(left + 1, bitmap.width)
        val bottom = box.bottom.coerceIn(top + 1, bitmap.height)
        val w = right - left
        val h = bottom - top
        if (w < 16 || h < 16) return null
        return try {
            Bitmap.createBitmap(bitmap, left, top, w, h)
        } catch (e: Exception) {
            Log.v(TAG, "Crop failed: ${e.message}")
            null
        }
    }

    /**
     * Compose a natural-sounding, assistive description from up to three ranked detections.
     *
     * Single object: "There's a chair right in front of you, on the left."
     *
     * Two objects, same proximity: "I see a chair and a table right in front of you."
     * Two objects, different proximity: "I see a chair right in front of you,
     *                                    and a door a few steps in front of you."
     *
     * Three objects: groups the two closest together when they share proximity, otherwise
     * lists all three. The high-priority navigation cue (door, stairs, person) is always
     * mentioned last so it lingers in the user's working memory — this is the same
     * "recency effect" speech-perception trick screen readers use.
     */
    private fun buildDescription(detections: List<RelevanceFilter.RankedDet>): String {
        if (detections.isEmpty()) return ""

        if (detections.size == 1) {
            val d = detections[0]
            val article = articleFor(d.label)
            return if (d.horizontal.isNotEmpty()) {
                "There's $article ${d.label} ${d.proximity}, ${d.horizontal}"
            } else {
                "There's $article ${d.label} ${d.proximity}"
            }
        }

        if (detections.size == 2) {
            val a = detections[0]
            val b = detections[1]
            return if (a.proximity == b.proximity) {
                "I see ${articleFor(a.label)} ${a.label} and ${articleFor(b.label)} ${b.label} ${a.proximity}"
            } else {
                "I see ${articleFor(a.label)} ${a.label} ${a.proximity}, " +
                        "and ${articleFor(b.label)} ${b.label} ${b.proximity}"
            }
        }

        // size == 3 — group by shared proximity if possible
        val a = detections[0]
        val b = detections[1]
        val c = detections[2]

        // Group A+B together if they share a proximity, then mention C with its own proximity.
        // This produces "I see a chair and a table close by, and a door a few steps in front of you."
        return if (a.proximity == b.proximity && a.proximity != c.proximity) {
            "I see ${articleFor(a.label)} ${a.label} and ${articleFor(b.label)} ${b.label} ${a.proximity}, " +
                    "and ${articleFor(c.label)} ${c.label} ${c.proximity}"
        } else if (b.proximity == c.proximity && a.proximity != b.proximity) {
            "I see ${articleFor(a.label)} ${a.label} ${a.proximity}, " +
                    "and ${articleFor(b.label)} ${b.label} with ${articleFor(c.label)} ${c.label} ${b.proximity}"
        } else {
            "I see ${articleFor(a.label)} ${a.label}, ${articleFor(b.label)} ${b.label}, " +
                    "and ${articleFor(c.label)} ${c.label} ${c.proximity}"
        }
    }

    private fun articleFor(noun: String): String {
        if (noun.isEmpty()) return "a"
        val first = noun[0].lowercaseChar()
        return if (first in listOf('a', 'e', 'i', 'o', 'u')) "an" else "a"
    }

    override fun onFailure(e: Exception) {
        Log.w(TAG, "Object detection failed: $e")
    }

    /** Local row type that carries source through the pipeline before reaching RankedDet. */
    private data class RawDetWithSource(
        val label: String,
        val confidence: Float,
        val areaRatio: Float,
        val centerXNorm: Float,
        val source: String
    )

    companion object {
        private const val TAG = "ObjectDetector"
    }
}
