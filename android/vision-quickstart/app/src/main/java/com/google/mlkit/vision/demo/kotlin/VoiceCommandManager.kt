package com.google.mlkit.vision.demo.kotlin

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.util.Log

/**
 * Manages voice command recognition for VASST.
 * Listens once per activation, parses the result, fires callback to the activity.
 */
class VoiceCommandManager(
    private val context: Context,
    private val onCommand: (Command) -> Unit,
    private val onListeningStateChanged: (Boolean) -> Unit
) {

    enum class Command {
        DESCRIBE, READ, CURRENCY, TORCH, FLIP_CAMERA, READ_FILE, STOP, HELP, UNKNOWN
    }

    private var recognizer: SpeechRecognizer? = null
    private var isListening = false

    init {
        if (SpeechRecognizer.isRecognitionAvailable(context)) {
            recognizer = SpeechRecognizer.createSpeechRecognizer(context)
            recognizer?.setRecognitionListener(buildListener())
        } else {
            Log.e(TAG, "Speech recognition not available on this device")
        }
    }

    fun startListening() {
        if (isListening) return
        val recognizer = recognizer ?: return

        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "en-US")
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 3)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false)
        }

        isListening = true
        onListeningStateChanged(true)
        recognizer.startListening(intent)
        Log.d(TAG, "Started listening")
    }

    fun stopListening() {
        if (!isListening) return
        recognizer?.stopListening()
        isListening = false
        onListeningStateChanged(false)
    }

    fun destroy() {
        recognizer?.destroy()
        recognizer = null
    }

    private fun buildListener() = object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {
            Log.d(TAG, "Ready for speech")
        }

        override fun onBeginningOfSpeech() {}
        override fun onRmsChanged(rmsdB: Float) {}
        override fun onBufferReceived(buffer: ByteArray?) {}

        override fun onEndOfSpeech() {
            Log.d(TAG, "End of speech")
            isListening = false
            onListeningStateChanged(false)
        }

        override fun onError(error: Int) {
            Log.w(TAG, "Speech error: $error")
            isListening = false
            onListeningStateChanged(false)
        }

        override fun onResults(results: Bundle?) {
            isListening = false
            onListeningStateChanged(false)
            val matches = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION) ?: return
            val command = parseCommand(matches)
            Log.d(TAG, "Heard: $matches → Command: $command")
            onCommand(command)
        }

        override fun onPartialResults(partialResults: Bundle?) {}
        override fun onEvent(eventType: Int, params: Bundle?) {}
    }

    private fun parseCommand(matches: List<String>): Command {
        // Combine all candidates into one lowercase string and look for keywords.
        // Order matters: more specific phrases must match before broader ones —
        // "read from file" must hit READ_FILE, not READ, etc.
        val text = matches.joinToString(" ").lowercase()

        return when {
            // Composite phrases first
            contains(text, "from file", "from gallery", "from photo", "open file",
                "from my photos", "from my gallery", "pick a file", "pick file",
                "open image", "upload") -> Command.READ_FILE
            contains(text, "flip camera", "switch camera", "front camera",
                "back camera", "selfie", "turn around") -> Command.FLIP_CAMERA

            // Mode commands
            contains(text, "money", "naira", "note", "currency", "cash", "bill") -> Command.CURRENCY
            contains(text, "read", "text", "document", "letter", "paper", "scan") -> Command.READ
            contains(text, "describe", "see", "what is", "look", "front of me", "around") -> Command.DESCRIBE
            contains(text, "torch", "light", "flashlight", "lamp", "dark") -> Command.TORCH
            contains(text, "stop", "quiet", "silence", "cancel") -> Command.STOP
            contains(text, "help", "commands", "options") -> Command.HELP
            else -> Command.UNKNOWN
        }
    }

    private fun contains(text: String, vararg keywords: String): Boolean {
        return keywords.any { text.contains(it) }
    }

    companion object {
        private const val TAG = "VoiceCommandManager"
    }
}