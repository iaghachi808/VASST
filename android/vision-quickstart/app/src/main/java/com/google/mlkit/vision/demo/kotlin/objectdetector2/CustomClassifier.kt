package com.google.mlkit.vision.demo.kotlin.objectdetector

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.pytorch.IValue
import org.pytorch.LiteModuleLoader
import org.pytorch.Module
import org.pytorch.torchvision.TensorImageUtils
import java.io.File
import java.io.FileOutputStream
import kotlin.math.exp

/**
 * VASST custom classifier — fine-tuned MobileNetV3-Small on locally-captured Nigerian household imagery.
 *
 * Wraps the 19-class PyTorch Mobile model (vasst_classifier.ptl, ~4.3 MB).
 * Used as the second-pass labeller in [ObjectDetectorProcessor]:
 *   - ML Kit detector produces bounding boxes
 *   - Each bbox is cropped from the camera bitmap and passed to [classify]
 *   - If returned confidence > [CONFIDENCE_THRESHOLD], the custom label overrides
 *     ML Kit's coarse 631-class label ("Electronic device" → "phone")
 *   - Otherwise the broad 631-class label is kept as fallback
 *
 * Input: any RGB [Bitmap] (will be resized to 224x224).
 * Output: top-1 label + softmax probability, or null if the model isn't loaded or
 *         the input is unusable.
 */
class CustomClassifier(context: Context) {

    data class Prediction(val label: String, val confidence: Float)

    private val module: Module?
    private val labels: List<String>

    val available: Boolean get() = module != null && labels.isNotEmpty()

    init {
        var loadedModule: Module? = null
        var loadedLabels: List<String> = emptyList()
        try {
            val modelPath = assetFilePath(context, MODEL_FILE)
            loadedModule = LiteModuleLoader.load(modelPath)
            loadedLabels = context.assets.open(LABELS_FILE)
                .bufferedReader()
                .readLines()
                .map { it.trim().lowercase() }
                .filter { it.isNotEmpty() }
            Log.d(TAG, "Loaded ${loadedLabels.size} classes: $loadedLabels")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load custom classifier (model + labels)", e)
        }
        module = loadedModule
        labels = loadedLabels
    }

    /** Classify a bitmap. Returns null if model unavailable or input is too small. */
    fun classify(bitmap: Bitmap): Prediction? {
        val m = module ?: return null
        if (labels.isEmpty()) return null
        if (bitmap.width < MIN_INPUT_DIM || bitmap.height < MIN_INPUT_DIM) return null

        return try {
            // Aspect-preserving resize + center crop — matches the Colab notebook's
            // eval_transform (Resize(int(IMAGE_SIZE * 1.14)) + CenterCrop(IMAGE_SIZE)).
            // A direct stretch to INPUT_SIZE × INPUT_SIZE distorts geometry the model
            // wasn't trained for.
            val resized = resizeAndCenterCrop(bitmap, INPUT_SIZE)
            val tensor = TensorImageUtils.bitmapToFloat32Tensor(
                resized,
                TensorImageUtils.TORCHVISION_NORM_MEAN_RGB,
                TensorImageUtils.TORCHVISION_NORM_STD_RGB
            )
            val output = m.forward(IValue.from(tensor)).toTensor()
            val scores = output.dataAsFloatArray
            if (scores.isEmpty() || scores.size != labels.size) {
                Log.w(TAG, "Output size ${scores.size} != labels ${labels.size}")
                return null
            }

            // Softmax — subtract max for numerical stability
            val maxScore = scores.max()
            var sum = 0.0
            val expScores = DoubleArray(scores.size)
            for (i in scores.indices) {
                expScores[i] = exp((scores[i] - maxScore).toDouble())
                sum += expScores[i]
            }

            // Top-1
            var bestIdx = 0
            var bestProb = (expScores[0] / sum).toFloat()
            for (i in 1 until scores.size) {
                val p = (expScores[i] / sum).toFloat()
                if (p > bestProb) {
                    bestProb = p
                    bestIdx = i
                }
            }

            Prediction(labels[bestIdx], bestProb)
        } catch (e: Exception) {
            Log.w(TAG, "Classification failed: ${e.message}")
            null
        }
    }

    fun close() {
        try { module?.destroy() } catch (_: Exception) {}
    }

    /** Aspect-preserving resize + center crop. See [CurrencyDetectorProcessor] for the same logic. */
    private fun resizeAndCenterCrop(src: Bitmap, target: Int): Bitmap {
        val resizeShort = (target * 1.14f).toInt()
        val short = minOf(src.width, src.height).toFloat()
        val scale = resizeShort / short
        val newW = Math.round(src.width * scale)
        val newH = Math.round(src.height * scale)
        val scaled = if (newW == src.width && newH == src.height) src
                     else Bitmap.createScaledBitmap(src, newW, newH, true)
        val left = ((newW - target) / 2).coerceAtLeast(0)
        val top = ((newH - target) / 2).coerceAtLeast(0)
        return Bitmap.createBitmap(scaled, left, top, target, target)
    }

    /**
     * Copies a packaged asset to internal storage so PyTorch can load it.
     * Always re-copies — see CurrencyDetectorProcessor.assetFilePath for why
     * (stale-cache bug across APK updates).
     */
    private fun assetFilePath(context: Context, name: String): String {
        val file = File(context.filesDir, name)
        context.assets.open(name).use { input ->
            FileOutputStream(file).use { output ->
                val buf = ByteArray(8192)
                var n: Int
                while (input.read(buf).also { n = it } != -1) {
                    output.write(buf, 0, n)
                }
            }
        }
        return file.absolutePath
    }

    companion object {
        private const val TAG = "CustomClassifier"
        private const val MODEL_FILE = "vasst_classifier.ptl"
        private const val LABELS_FILE = "vasst_labels.txt"
        private const val INPUT_SIZE = 224
        private const val MIN_INPUT_DIM = 16

        /**
         * Custom-vs-fallback override threshold. If the custom model's top-1 confidence
         * exceeds this, its label replaces the 631-class ML Kit label.
         *
         * Tuned conservatively — the model was trained on a single-environment dataset so
         * in-the-wild confidence will be lower than the 99% test-set figure. 0.70 means
         * the model has to be reasonably sure before it overrides Google's broader labeler.
         */
        const val CONFIDENCE_THRESHOLD = 0.70f
    }
}
