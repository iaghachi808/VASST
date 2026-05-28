package com.google.mlkit.vision.demo.kotlin.objectdetector

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Relevance filter pieces for the VASST object-detection pipeline.
 *
 * Holds:
 *   - the semantic priority table (the layer Ch 1-3 lists but the codebase was missing)
 *   - compile-time ablation flags so eval runs can disable individual filter stages
 *   - a JSONL decision logger that writes one record per processed frame for Ch 5 analysis
 */
object RelevanceFilter {

    enum class Priority(val weight: Int) { HIGH(3), MEDIUM(2), LOW(1), IGNORE(0) }

    /** High-priority labels: navigationally important or potentially hazardous. */
    private val HIGH_LABELS: Set<String> = setOf(
        "person", "man", "woman", "child", "human face",
        "car", "vehicle", "truck", "bus", "motorcycle", "bicycle", "train", "taxi",
        "stairs", "staircase", "step", "escalator", "elevator",
        "door", "doorway", "gate",
        "traffic light", "traffic sign", "stop sign",
        "dog", "cat",
        "knife", "scissors", "fire", "candle"
    )

    /** Low-priority labels: decorative or non-actionable. */
    private val LOW_LABELS: Set<String> = setOf(
        "flower", "plant", "houseplant", "leaf", "tree",
        "vase", "picture frame", "painting", "poster", "wall clock",
        "book", "magazine",
        "cup", "mug", "bottle", "jar", "can",
        "ornament", "toy", "stuffed toy"
    )

    fun priorityFor(label: String): Priority {
        val l = label.lowercase().trim()
        return when {
            HIGH_LABELS.any { l.contains(it) } -> Priority.HIGH
            LOW_LABELS.any { l.contains(it) } -> Priority.LOW
            else -> Priority.MEDIUM
        }
    }

    /**
     * Ablation flags. Flip these in the eval branch / commit to run the ablation matrix
     * (Days 5-6). Defaults reflect the full filter as described in Ch 4.
     */
    object Flags {
        const val ENABLE_CONFIDENCE_THRESHOLD = true
        const val ENABLE_SPATIAL_WEIGHTING = true
        const val ENABLE_SEMANTIC_PRIORITY = true
        const val ENABLE_REDUNDANCY_SUPPRESSION = true

        /**
         * Use the custom-trained 19-class classifier as a second-pass labeller
         * with confidence-routed override. Off = use ML Kit's 631-class labels only.
         * Used in the Ch 5 ablation matrix (filter × model).
         */
        const val ENABLE_CUSTOM_CLASSIFIER = false

        const val CONFIDENCE_THRESHOLD = 0.5f
        const val STABILIZER_HISTORY_SIZE = 6
        const val STABILIZER_MIN_REPEATS = 2

        /** Min gap between two spoken descriptions. Tuned so a ~3s utterance can finish
         *  before the next one starts but the system still feels reactive. */
        const val COOLDOWN_MS = 2800L
    }

    /**
     * One-line-per-frame JSONL logger. Writes to the app's external files dir
     * (no runtime permission needed on API 21+). Pull with:
     *   adb pull /sdcard/Android/data/com.google.mlkit.vision.demo/files/vasst_decisions.jsonl
     */
    class DecisionLogger(context: Context) {
        private val writer: FileWriter?
        private val iso = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS", Locale.US)

        init {
            val dir = context.getExternalFilesDir(null)
            writer = try {
                val file = File(dir, "vasst_decisions.jsonl")
                FileWriter(file, true).also {
                    // Session header: identifies which ablation condition this stretch
                    // of log lines came from. The eval analyser keys off these flags
                    // when comparing conditions side-by-side.
                    it.write(
                        """{"_session_start":"${iso.format(Date())}",""" +
                                """"confidence":${Flags.ENABLE_CONFIDENCE_THRESHOLD},""" +
                                """"spatial":${Flags.ENABLE_SPATIAL_WEIGHTING},""" +
                                """"semantic":${Flags.ENABLE_SEMANTIC_PRIORITY},""" +
                                """"redundancy":${Flags.ENABLE_REDUNDANCY_SUPPRESSION},""" +
                                """"custom_classifier":${Flags.ENABLE_CUSTOM_CLASSIFIER}}""" + "\n"
                    )
                    it.flush()
                }
            } catch (e: Exception) {
                Log.w(TAG, "Could not open decision log: ${e.message}")
                null
            }
        }

        /**
         * Record a frame's decision trace. All numeric values are written verbatim;
         * label strings are JSON-escaped at the call site by being constrained to ASCII.
         */
        fun log(
            rawDetections: List<RawDet>,
            afterConfidence: List<RawDet>,
            afterSpatialAndSemantic: List<RankedDet>,
            announced: String?,
            suppressedReason: String?
        ) {
            val w = writer ?: return
            try {
                val sb = StringBuilder(256)
                sb.append("""{"t":""").append(System.currentTimeMillis())
                sb.append(""","raw":""").append(rawDetections.size)
                sb.append(""","after_conf":""").append(afterConfidence.size)
                sb.append(""","after_rank":""").append(afterSpatialAndSemantic.size)
                if (announced != null) {
                    sb.append(""","announced":"""").append(escape(announced)).append('"')
                }
                if (suppressedReason != null) {
                    sb.append(""","suppressed":"""").append(suppressedReason).append('"')
                }
                if (afterSpatialAndSemantic.isNotEmpty()) {
                    sb.append(""","top":[""")
                    afterSpatialAndSemantic.take(3).forEachIndexed { i, d ->
                        if (i > 0) sb.append(',')
                        sb.append("""{"label":"""").append(escape(d.label)).append('"')
                        sb.append(""","src":"""").append(d.source).append('"')
                        sb.append(""","prox":"""").append(d.proximity).append('"')
                        sb.append(""","prio":""").append(d.priority.weight)
                        sb.append(""","conf":""").append("%.2f".format(d.confidence))
                        sb.append('}')
                    }
                    sb.append(']')
                }
                sb.append("}\n")
                w.write(sb.toString())
                w.flush()
            } catch (e: Exception) {
                Log.w(TAG, "Decision log write failed: ${e.message}")
            }
        }

        fun close() {
            try { writer?.close() } catch (_: Exception) {}
        }

        private fun escape(s: String) = s.replace("\\", "\\\\").replace("\"", "\\\"")
    }

    data class RawDet(
        val label: String,
        val confidence: Float,
        val areaRatio: Float,
        val centerXNorm: Float
    )

    data class RankedDet(
        val label: String,
        val confidence: Float,
        val proximity: String,
        val horizontal: String,
        val priority: Priority,
        val score: Int,
        /** "custom" if the label came from the VASST fine-tune, "mlkit" if from the 631-class fallback. */
        val source: String = "mlkit"
    )

    private const val TAG = "RelevanceFilter"
}
