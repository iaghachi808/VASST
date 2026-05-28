/*
 * Copyright 2020 Google LLC. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.mlkit.vision.demo.kotlin.textdetector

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
import com.google.mlkit.vision.text.TextRecognizerOptionsInterface

/**
 * Scan-on-demand OCR processor.
 * Always runs inference but only acts on results when scan is requested.
 * Speaks full combined text once per tap — no shaking, no repeating.
 */
class TextRecognitionProcessor(
  context: Context,
  textRecognizerOptions: TextRecognizerOptionsInterface,
  private val activity: VasstMainActivity? = null
) : VisionProcessorBase<Text>(context) {

  private val textRecognizer: TextRecognizer = TextRecognition.getClient(textRecognizerOptions)

  // Scan gate — set to true when user taps
  @Volatile var scanRequested = false

  override fun stop() {
    super.stop()
    textRecognizer.close()
  }

  override fun detectInImage(image: InputImage): Task<Text> {
    return textRecognizer.process(image)
  }

  override fun onSuccess(results: Text, graphicOverlay: GraphicOverlay) {
    // Only speak when user has explicitly requested a scan
    if (!scanRequested) {
      // Log occasionally so we know inference is running even when no scan is pending
      if (System.currentTimeMillis() / 1000 % 5 == 0L) {
        Log.v(TAG, "Idle — ${results.textBlocks.size} blocks visible, awaiting scan")
      }
      return
    }
    scanRequested = false

    val combinedText = results.textBlocks
      .joinToString(" ") { block ->
        block.lines.joinToString(" ") { it.text }
      }
      .replace(Regex("\\s+"), " ")
      .trim()

    Log.d(TAG, "Scan consumed. blocks=${results.textBlocks.size}, chars=${combinedText.length}, text='$combinedText'")

    if (combinedText.length < 3) {
      activity?.triggerErrorHaptic()
      activity?.speakDirect(
        "I couldn't find any text. Hold the camera steady about a hand's length from " +
                "the page, with good light, and try again. Or double-tap to pick an image from your gallery."
      )
      return
    }

    activity?.triggerSuccessHaptic()
    activity?.speakDirect("I can read: $combinedText")
  }

  override fun onFailure(e: Exception) {
    Log.w(TAG, "Text detection failed: $e")
    activity?.triggerErrorHaptic()
    activity?.speakDirect(
      "I couldn't read any text. Try again with the camera steadier and more light."
    )
    scanRequested = false
  }

  companion object {
    private const val TAG = "TextRecProcessor"
  }
}