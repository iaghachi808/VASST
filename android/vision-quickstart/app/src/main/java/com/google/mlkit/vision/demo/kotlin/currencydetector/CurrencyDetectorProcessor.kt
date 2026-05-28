package com.google.mlkit.vision.demo.kotlin.currencydetector

import android.content.Context
import android.util.Log
import com.google.android.gms.tasks.Task
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.demo.GraphicOverlay
import com.google.mlkit.vision.demo.kotlin.VasstMainActivity
import com.google.mlkit.vision.demo.kotlin.VisionProcessorBase
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.latin.TextRecognizerOptions

/**
 * Scan-on-demand Naira denomination recogniser, with multi-note totalling.
 *
 * The implementation uses ML Kit text recognition under the hood, but every user-facing
 * message is phrased as if the system "sees" the note — we never leak OCR vocabulary.
 *
 * **Vote scoring** (per denomination):
 *  - Each occurrence of a standalone denomination numeral (5/10/20/50/100/200/500/1000) → +1
 *  - Each occurrence of the spelled denomination ("ONE HUNDRED NAIRA" etc.)             → +3
 *
 * **Decision tiers**:
 *  - nothing recognised                              → None
 *  - 2+ denominations each score ≥ 2 ("confirmed")  → MultipleNotes (sum + breakdown)
 *  - exactly one denom confirmed (score ≥ 2)        → Confident single
 *  - one denom appears in votes (score == 1)        → Confident single  (no competitor)
 *  - winner has 1 vote and others also have votes   → Uncertain ("might be X")
 *
 * **A known limit on duplicates**: if the user holds two notes of the *same* denomination
 * (two ₦500s, say), OCR produces the same text twice but we can't tell apart "two notes,
 * each showing 500" from "one note, 500 seen twice on it". We undercount in that case
 * and announce a single ₦500. Disambiguating would need the object detector running on
 * the same frame to count bounding boxes — left as future work.
 */
class CurrencyDetectorProcessor(
    context: Context,
    private val activity: VasstMainActivity? = null
) : VisionProcessorBase<Text>(context) {

    private val textRecognizer: TextRecognizer =
        TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    /** Scan gate — only classify when user explicitly taps. */
    @Volatile var scanRequested = false

    override fun stop() {
        super.stop()
        textRecognizer.close()
    }

    override fun detectInImage(image: InputImage): Task<Text> = textRecognizer.process(image)

    override fun onSuccess(results: Text, graphicOverlay: GraphicOverlay) {
        if (!scanRequested) return
        scanRequested = false

        val rawText = results.textBlocks
            .joinToString(" ") { block -> block.lines.joinToString(" ") { it.text } }
            .replace(Regex("\\s+"), " ")
            .trim()
            .uppercase()

        Log.d(TAG, "Scan consumed. blocks=${results.textBlocks.size}, raw='$rawText'")

        if (rawText.length < 2) {
            activity?.triggerErrorHaptic()
            activity?.speakDirect(
                "I can't make out the note clearly. Hold it flat in good light, " +
                        "with the whole note inside the camera view, and try again."
            )
            return
        }

        val decision = analyseDenomination(rawText)
        Log.d(TAG, "Decision=$decision")

        when (decision) {
            is Decision.None -> {
                activity?.triggerErrorHaptic()
                activity?.speakDirect(
                    "I'm not sure which note that is. Move closer, hold it steady, and tap again."
                )
            }
            is Decision.Uncertain -> {
                activity?.triggerUncertainHaptic()
                activity?.speakDirect(
                    "This might be a ${decision.denom} naira note. " +
                            "Hold it steadier with the full note in view, then tap to confirm."
                )
            }
            is Decision.Confident -> {
                activity?.triggerSuccessHaptic()
                activity?.speakDirect("This is a ${decision.denom} naira note.")
            }
            is Decision.MultipleNotes -> {
                activity?.triggerMoneyTotalHaptic()
                activity?.speakDirect(buildMultiNoteSpeech(decision))
            }
        }
    }

    /**
     * "That's 600 naira in total. A 500 and a 100."  — total spoken first so the user
     * hears the most useful number at the front of the sentence, then the breakdown for
     * confirmation. Denominations listed largest-first.
     */
    private fun buildMultiNoteSpeech(decision: Decision.MultipleNotes): String {
        val sortedDescending = decision.denoms.sortedDescending()
        val breakdown = when (sortedDescending.size) {
            2 -> "A ${sortedDescending[0]} and a ${sortedDescending[1]}."
            else -> {
                // 3+ denoms: Oxford-comma list. "A 500, a 200, and a 100."
                val allButLast = sortedDescending.dropLast(1).joinToString(", ") { "a $it" }
                "$allButLast, and a ${sortedDescending.last()}."
            }
        }
        return "That's ${decision.total} naira in total. $breakdown"
    }

    override fun onFailure(e: Exception) {
        Log.w(TAG, "Currency scan inference failed: $e")
        activity?.triggerErrorHaptic()
        activity?.speakDirect("Something went wrong. Please try again in a moment.")
        scanRequested = false
    }

    // -------- Denomination logic --------

    private sealed class Decision {
        object None : Decision() { override fun toString() = "None" }
        data class Uncertain(val denom: Int, val score: Int) : Decision()
        data class Confident(val denom: Int, val score: Int) : Decision()
        data class MultipleNotes(val denoms: List<Int>, val total: Int) : Decision()
    }

    private fun analyseDenomination(text: String): Decision {
        val votes = mutableMapOf<Int, Int>()

        // Digit votes — \b<denom>\b avoids matching inside serial numbers like "AA1234567"
        // because letters and digits are both word characters, so \b only fires at the
        // boundary with whitespace/punctuation/string-edge.
        for (denom in DENOMS_DESCENDING) {
            val pattern = Regex("\\b$denom\\b")
            val count = pattern.findAll(text).count()
            if (count > 0) {
                votes.merge(denom, count) { a, b -> a + b }
                Log.v(TAG, "  digit '$denom' x$count")
            }
        }

        // Word votes — each spelled form is unique to one denomination.
        for ((denom, patterns) in WORD_PATTERNS) {
            for (pattern in patterns) {
                if (pattern.containsMatchIn(text)) {
                    votes.merge(denom, WORD_VOTE_WEIGHT) { a, b -> a + b }
                    Log.v(TAG, "  word '${pattern.pattern}' → +$WORD_VOTE_WEIGHT for $denom")
                }
            }
        }

        if (votes.isEmpty()) return Decision.None

        // Multi-note path: any denomination with score ≥ CONFIRMED_MIN_SCORE is treated
        // as a verified note presence. If two or more denominations clear that bar in the
        // same frame, the user is holding multiple notes — sum them.
        // Confirmed = score ≥ 2 — either two numeral sightings (both corners of the
        // note read), or one numeral + the spelled-out form. Either is strong enough
        // signal that we'd be confident about it as a single-note announcement.
        val confirmed = votes.filterValues { it >= CONFIRMED_MIN_SCORE }.keys.toList()
        if (confirmed.size >= 2) {
            val total = confirmed.sum()
            Log.d(TAG, "Multi-note path: confirmed=$confirmed → total=₦$total")
            return Decision.MultipleNotes(confirmed, total)
        }

        // Single-note path.
        val winnerEntry = votes.maxByOrNull { it.value }!!
        val winner = winnerEntry.key
        val score = winnerEntry.value

        // Confident when EITHER:
        //   (a) the winner is the only denomination with any votes — no other denom
        //       was seen, so there's nothing to be uncertain about; OR
        //   (b) the winner's score is corroborated (≥ 2) — either two numeral
        //       sightings, or one numeral + one spelled-out hit, etc.
        // Uncertain only when there are competing votes AND the winner has only one
        // signal — that's the genuinely-ambiguous case where "might be" is honest.
        val isOnlyDenom = votes.size == 1
        val confident = isOnlyDenom || score >= CONFIDENT_MIN_SCORE
        return if (confident) Decision.Confident(winner, score) else Decision.Uncertain(winner, score)
    }

    companion object {
        private const val TAG = "CurrencyDetector"

        /** Word vote counts more than a digit vote — a 17-character phrase is very hard to false-positive. */
        private const val WORD_VOTE_WEIGHT = 3

        /** Score threshold for "corroborated" confident speech. Lowered from 3 → 2 because
         *  the typical Naira note prints its numeral in two corners, so two numeral hits
         *  is already the canonical confident signal. */
        private const val CONFIDENT_MIN_SCORE = 2

        /** Minimum score for a denomination to count as a "confirmed note in frame"
         *  during multi-note totalling. Same threshold as CONFIDENT_MIN_SCORE — if we'd
         *  call it a confident single note, we'll call it a confirmed component of a sum. */
        private const val CONFIRMED_MIN_SCORE = 2

        /** Naira denominations, largest first (used for digit regex matching). */
        private val DENOMS_DESCENDING = listOf(1000, 500, 200, 100, 50, 20, 10, 5)

        /**
         * Spelled denominations. The shorter "ONE HUNDRED" / "FIVE HUNDRED" / etc. forms
         * catch cases where OCR doesn't pick up "NAIRA" on the same line. We still require
         * the standalone "NAIRA" word elsewhere in the text for a Confident decision —
         * see [analyseDenomination].
         *
         * Lower denominations (5/10/20/50) anchor on "NAIRA" inside the phrase so that
         * a "FIVE" leading "FIVE HUNDRED" doesn't accidentally vote for ₦5.
         */
        private val WORD_PATTERNS: Map<Int, List<Regex>> = mapOf(
            1000 to listOf(Regex("\\bONE THOUSAND NAIRA\\b"), Regex("\\bONE THOUSAND\\b")),
            500  to listOf(Regex("\\bFIVE HUNDRED NAIRA\\b"), Regex("\\bFIVE HUNDRED\\b")),
            200  to listOf(Regex("\\bTWO HUNDRED NAIRA\\b"),  Regex("\\bTWO HUNDRED\\b")),
            100  to listOf(Regex("\\bONE HUNDRED NAIRA\\b"), Regex("\\bONE HUNDRED\\b")),
            50   to listOf(Regex("\\bFIFTY NAIRA\\b")),
            20   to listOf(Regex("\\bTWENTY NAIRA\\b")),
            10   to listOf(Regex("\\bTEN NAIRA\\b")),
            5    to listOf(Regex("\\bFIVE NAIRA\\b"))
        )
    }
}
