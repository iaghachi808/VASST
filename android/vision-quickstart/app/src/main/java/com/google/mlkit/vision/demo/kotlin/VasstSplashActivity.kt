package com.google.mlkit.vision.demo.kotlin

import androidx.camera.core.ExperimentalGetImage
import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.util.Log
import androidx.appcompat.app.AppCompatActivity
import com.google.mlkit.vision.demo.R
import java.util.Locale

/**
 * VASST splash screen.
 * Shows for 2 seconds with audio greeting, then launches main activity.
 */

@ExperimentalGetImage
class VasstSplashActivity : AppCompatActivity() {
    private lateinit var tts: TextToSpeech

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_vasst_splash)

        tts = TextToSpeech(this) { status ->
            if (status == TextToSpeech.SUCCESS) {
                tts.language = Locale.US
                tts.speak(
                    "Welcome to VASST. Initializing.",
                    TextToSpeech.QUEUE_FLUSH,
                    null,
                    "splash_greeting"
                )
            } else {
                Log.e(TAG, "TTS initialization failed")
            }
        }

        // Launch main activity after 2.5 seconds
        Handler(Looper.getMainLooper()).postDelayed({
            startActivity(Intent(this, VasstMainActivity::class.java))
            finish()
        }, 2500L)
    }

    override fun onDestroy() {
        super.onDestroy()
        tts.shutdown()
    }

    companion object {
        private const val TAG = "VasstSplash"
    }
}