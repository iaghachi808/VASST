@file:Suppress("SpellCheckingInspection") // "VASST" / "Vasst" / "HEIC" are proper nouns.

package com.google.mlkit.vision.demo.kotlin

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.ImageDecoder
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.MediaStore
import android.speech.tts.TextToSpeech
import android.util.Log
import android.view.GestureDetector
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.MotionEvent.ACTION_UP
import android.view.View
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.ViewModelProvider
import com.google.mlkit.common.MlKitException
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.demo.CameraXViewModel
import com.google.mlkit.vision.demo.GraphicOverlay
import com.google.mlkit.vision.demo.R
import com.google.mlkit.vision.demo.VisionImageProcessor
import com.google.mlkit.vision.demo.kotlin.currencydetector.CurrencyDetectorProcessor
import com.google.mlkit.vision.demo.kotlin.objectdetector.ObjectDetectorProcessor
import com.google.mlkit.vision.demo.kotlin.textdetector.TextRecognitionProcessor
import com.google.mlkit.vision.demo.preference.PreferenceUtils
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.util.Locale
import kotlin.math.abs

// minSdk = 21 (LOLLIPOP) so @RequiresApi(LOLLIPOP) is redundant — dropped.
@ExperimentalGetImage
class VasstMainActivity : AppCompatActivity() {

    // Camera + processing
    private var previewView: PreviewView? = null
    private var graphicOverlay: GraphicOverlay? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var camera: Camera? = null
    private var previewUseCase: Preview? = null
    private var analysisUseCase: ImageAnalysis? = null
    private var imageProcessor: VisionImageProcessor? = null
    private var needUpdateGraphicOverlayImageSourceInfo = false
    // Mutable to support voice-command camera flip ("flip camera" / "switch camera").
    // cameraSelector is rebuilt every time we re-bind so it always reflects current lensFacing.
    private var lensFacing = CameraSelector.LENS_FACING_BACK
    private val cameraSelector: CameraSelector
        get() = CameraSelector.Builder().requireLensFacing(lensFacing).build()

    // UI
    private var modeIndicator: TextView? = null
    private var statusDot: View? = null
    private var torchButton: TextView? = null
    private var actionHint: TextView? = null
    private var sceneActivity: TextView? = null
    private var announcementCount = 0
    private lateinit var gestureDetector: GestureDetector

    // TTS
    private lateinit var tts: TextToSpeech
    private var ttsReady = false
    private var lastSpoken = 0L
    private val cooldown = 3500L

    // Haptics
    private var vibrator: Vibrator? = null

    // Voice commands + hardware long-press tracking.
    // Short-press of volume cycles modes (existing UX); long-press hands the button
    // to a higher-impact action (vol up = voice listening; vol down = torch toggle).
    private var voiceManager: VoiceCommandManager? = null
    private var volumeUpDownStart = 0L
    private var volumeDownStart = 0L
    private val longPressDuration = 600L

    // Torch
    private var torchOn = false

    /**
     * File-picker launcher for READ-mode "open file" voice command / double-tap.
     * Returns a Uri to an image the user picked; we then run ML Kit OCR on it.
     * Registered at field init time per AndroidX Activity Result API requirements.
     */
    private val pickImageForOcr =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            if (uri == null) {
                Log.d(TAG, "File picker cancelled / no URI returned")
                triggerScanHaptic()
                speakDirect("No file selected.")
                return@registerForActivityResult
            }
            runOcrOnUri(uri)
        }

    enum class Mode(
        val label: String,
        val announcement: String,
        /** Tint hex (ARGB). Mirrors @color/vasst_describe / vasst_read / vasst_currency from colors.xml. */
        val tintColor: Int,
        val actionHint: String
    ) {
        DESCRIBE("DESCRIBE", "Describe mode. Tap to look around.",                              0xFF4FA8FF.toInt(), "TAP TO LOOK AROUND"),
        READ    ("READ",     "Read mode. Tap to read text, or double-tap to pick a file.",     0xFF2ECC71.toInt(), "TAP TO READ • DOUBLE-TAP FOR FILE"),
        CURRENCY("CURRENCY", "Currency mode. Tap to identify a Naira note.",                   0xFFF5B82E.toInt(), "TAP TO IDENTIFY NOTE")
    }

    private var currentMode = Mode.DESCRIBE

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_vasst_main)

        previewView = findViewById(R.id.preview_view)
        graphicOverlay = findViewById(R.id.graphic_overlay)
        modeIndicator = findViewById(R.id.mode_indicator)
        statusDot = findViewById(R.id.status_dot)
        torchButton = findViewById(R.id.torch_button)
        actionHint = findViewById(R.id.action_hint)
        sceneActivity = findViewById(R.id.scene_activity)

        torchButton?.setOnClickListener { toggleTorch() }

        // Initialize vibrator
        vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val vm = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
            vm.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
        }

        // Initialize TTS with natural pacing
        tts = TextToSpeech(this) { status ->
            if (status == TextToSpeech.SUCCESS) {
                tts.language = Locale.US
                // TextToSpeech has setters but no getters for these, so Kotlin can't
                // synthesise properties — explicit setter calls are correct here.
                tts.setSpeechRate(0.95f)   // slightly slower than default for clarity
                tts.setPitch(1.0f)
                ttsReady = true
                speakDirect(
                    "VASST ready. ${currentMode.announcement} " +
                            "Hold volume up to speak a command. Hold volume down for the torch."
                )
            }
        }

        setupGestures()
        updateModeIndicator()
        requestMicPermission()

        ViewModelProvider(this, ViewModelProvider.AndroidViewModelFactory.getInstance(application))[CameraXViewModel::class.java]
            .processCameraProvider
            .observe(this) { provider ->
                cameraProvider = provider
                bindAllCameraUseCases()
            }
    }

    private fun requestMicPermission() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.RECORD_AUDIO), 1001)
        } else {
            initVoiceManager()
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<out String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == 1001 && grantResults.isNotEmpty() &&
            grantResults[0] == PackageManager.PERMISSION_GRANTED
        ) {
            initVoiceManager()
        }
    }

    private fun initVoiceManager() {
        voiceManager = VoiceCommandManager(
            context = this,
            onCommand = { command -> handleVoiceCommand(command) },
            onListeningStateChanged = { listening ->
                if (listening) {
                    modeIndicator?.setText(R.string.vasst_status_listening)
                } else {
                    updateModeIndicator()
                }
            }
        )
    }

    private fun handleVoiceCommand(command: VoiceCommandManager.Command) {
        when (command) {
            VoiceCommandManager.Command.DESCRIBE -> {
                currentMode = Mode.DESCRIBE
                onModeChanged()
            }
            VoiceCommandManager.Command.READ -> {
                currentMode = Mode.READ
                onModeChanged()
                previewView?.postDelayed({
                    (imageProcessor as? TextRecognitionProcessor)?.let {
                        it.scanRequested = true
                        triggerScanHaptic()
                        speakDirect("Scanning")
                    }
                }, 800L)
            }
            VoiceCommandManager.Command.CURRENCY -> {
                currentMode = Mode.CURRENCY
                onModeChanged()
                previewView?.postDelayed({
                    (imageProcessor as? CurrencyDetectorProcessor)?.let {
                        it.scanRequested = true
                        triggerScanHaptic()
                        speakDirect("Identifying note")
                    }
                }, 800L)
            }
            VoiceCommandManager.Command.TORCH -> {
                toggleTorch()
            }
            VoiceCommandManager.Command.FLIP_CAMERA -> {
                flipCamera()
            }
            VoiceCommandManager.Command.READ_FILE -> {
                // Switch into READ mode first so the response feels coherent,
                // then open the picker.
                if (currentMode != Mode.READ) {
                    currentMode = Mode.READ
                    onModeChanged()
                    previewView?.postDelayed({ launchFilePickerForOcr() }, 800L)
                } else {
                    launchFilePickerForOcr()
                }
            }
            VoiceCommandManager.Command.STOP -> {
                tts.stop()
            }
            VoiceCommandManager.Command.HELP -> {
                speakDirect(
                    "VASST commands. Say describe to look around. " +
                            "Say read to read text in front of you. " +
                            "Say read from file to pick an image to read. " +
                            "Say money to identify a Naira note. " +
                            "Say torch to toggle the flashlight. " +
                            "Say flip camera to switch between front and back. " +
                            "Say stop to silence VASST."
                )
            }
            VoiceCommandManager.Command.UNKNOWN -> {
                triggerErrorHaptic()
                speakDirect("I did not catch that. Say help for a list of commands.")
            }
        }
    }

    private fun setupGestures() {
        gestureDetector = GestureDetector(this, object : GestureDetector.SimpleOnGestureListener() {
            override fun onDown(e: MotionEvent): Boolean = true

            override fun onSingleTapUp(e: MotionEvent): Boolean {
                Log.d(TAG, "Single tap → triggerCurrentMode (mode=${currentMode.name})")
                triggerCurrentMode()
                return true
            }

            override fun onDoubleTap(e: MotionEvent): Boolean {
                Log.d(TAG, "Double tap (mode=${currentMode.name})")
                // Mode-specific "advanced" action. In READ that's the file picker;
                // other modes don't need a second action yet (CURRENCY rescan would
                // be a wasted tap since single-tap already rescans).
                when (currentMode) {
                    Mode.READ -> launchFilePickerForOcr()
                    else -> {
                        // No-op for other modes; the single tap already triggered the mode.
                    }
                }
                return true
            }

            override fun onLongPress(e: MotionEvent) {
                Log.d(TAG, "Long press → toggleTorch")
                toggleTorch()
            }

            override fun onFling(
                e1: MotionEvent?, e2: MotionEvent, velocityX: Float, velocityY: Float
            ): Boolean {
                val deltaX = e2.x - (e1?.x ?: 0f)
                if (abs(deltaX) > 100 && abs(velocityX) > 200) {
                    if (deltaX > 0) cycleModeBackward() else cycleModeForward()
                    return true
                }
                return false
            }
        })
        gestureDetector.setIsLongpressEnabled(true)

        // Attach to the root view so gestures fire even over UI overlays
        // (overlay views with their own click listeners — like the torch button — consume
        // their own events first). Call performClick on ACTION_UP so TalkBack and other
        // accessibility services still receive a click event for the root container.
        val root = findViewById<View>(R.id.root)
        root?.setOnTouchListener { view, event ->
            gestureDetector.onTouchEvent(event)
            if (event.action == ACTION_UP) view.performClick()
            true
        }
    }

    /**
     * Launch the system image picker. Called from voice command "open file" / "read from file"
     * and from double-tap in READ mode. Catches launch failures cleanly so blind users always
     * hear an explanation rather than a silent no-op.
     */
    private fun launchFilePickerForOcr() {
        triggerScanHaptic()
        speakDirect("Choose an image to read.")
        try {
            pickImageForOcr.launch("image/*")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to launch file picker", e)
            triggerErrorHaptic()
            speakDirect("I couldn't open the file picker. Please try again.")
        }
    }

    /**
     * Load the user-picked image and run ML Kit text recognition on it, then speak the result.
     *
     * Loading path is API-aware: ImageDecoder on P+ (handles HEIC, modern image formats,
     * automatic orientation correction), MediaStore.getBitmap fallback for older devices.
     *
     * The OCR call is one-shot — we close the recognizer in both success and failure paths
     * since we won't reuse it.
     */
    private fun runOcrOnUri(uri: Uri) {
        triggerScanHaptic()
        speakDirect("Reading the image. One moment.")

        val bitmap = try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val src = ImageDecoder.createSource(contentResolver, uri)
                ImageDecoder.decodeBitmap(src) { decoder, _, _ ->
                    decoder.isMutableRequired = false
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                }
            } else {
                @Suppress("DEPRECATION")
                MediaStore.Images.Media.getBitmap(contentResolver, uri)
            }
        } catch (e: Exception) {
            Log.e(TAG, "Could not decode picked image at $uri", e)
            triggerErrorHaptic()
            speakDirect("I couldn't open that image. Please try a different file.")
            return
        }

        val image = InputImage.fromBitmap(bitmap, 0)
        val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
        recognizer.process(image)
            .addOnSuccessListener { result ->
                val text = result.textBlocks
                    .joinToString(" ") { block -> block.lines.joinToString(" ") { it.text } }
                    .replace(Regex("\\s+"), " ")
                    .trim()
                if (text.length < 3) {
                    triggerErrorHaptic()
                    speakDirect(
                        "I couldn't find any readable text in that image. " +
                                "Try a clearer photo with the text in focus."
                    )
                } else {
                    triggerSuccessHaptic()
                    speakDirect("I can read: $text")
                }
                recognizer.close()
            }
            .addOnFailureListener { e ->
                Log.w(TAG, "OCR on picked image failed", e)
                triggerErrorHaptic()
                speakDirect("Something went wrong reading the file. Please try again.")
                recognizer.close()
            }
    }

    private fun toggleTorch() {
        val cam = camera ?: run {
            speakDirect("Camera is still starting up. Please try again in a moment.")
            return
        }
        if (!cam.cameraInfo.hasFlashUnit()) {
            speakDirect("No flashlight is available on this device.")
            return
        }
        torchOn = !torchOn
        cam.cameraControl.enableTorch(torchOn)
        triggerScanHaptic()
        updateModeIndicator()
        speakDirect(if (torchOn) "Torch on." else "Torch off.")
    }

    /**
     * Toggle between back and front camera. Triggered by voice command
     * ("flip camera" / "switch camera" / etc.). The selfie camera has no flash,
     * so torch is force-cleared on flip to keep the indicator honest.
     */
    private fun flipCamera() {
        if (cameraProvider == null) {
            triggerErrorHaptic()
            speakDirect("Camera is not ready yet. Please try again in a moment.")
            return
        }
        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
            CameraSelector.LENS_FACING_FRONT
        } else {
            CameraSelector.LENS_FACING_BACK
        }
        // Front camera typically has no flash; reset torch indicator so the UI doesn't lie.
        if (torchOn) {
            torchOn = false
            updateModeIndicator()
        }
        triggerModeChangeHaptic()
        val name = if (lensFacing == CameraSelector.LENS_FACING_BACK) "back" else "front"
        speakDirect("Switched to the $name camera.")
        bindAllCameraUseCases()
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        when (keyCode) {
            KeyEvent.KEYCODE_VOLUME_UP -> {
                // Defer behavior to onKeyUp so we can measure press duration
                // and distinguish short (mode cycle backward) from long (voice listen).
                if (volumeUpDownStart == 0L) volumeUpDownStart = System.currentTimeMillis()
                return true
            }
            KeyEvent.KEYCODE_VOLUME_DOWN -> {
                // Defer behavior to onKeyUp for the same reason: short = mode forward,
                // long = torch toggle. This change supersedes the previous immediate
                // mode-cycle on KEYDOWN.
                if (volumeDownStart == 0L) volumeDownStart = System.currentTimeMillis()
                return true
            }
        }
        return super.onKeyDown(keyCode, event)
    }

    override fun onKeyUp(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_UP) {
            val duration = System.currentTimeMillis() - volumeUpDownStart
            volumeUpDownStart = 0L
            if (duration > longPressDuration) {
                triggerListeningHaptic()
                speakDirect("Listening")
                previewView?.postDelayed({ voiceManager?.startListening() }, 700L)
            } else {
                cycleModeBackward()
            }
            return true
        }
        if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            val duration = System.currentTimeMillis() - volumeDownStart
            volumeDownStart = 0L
            if (duration > longPressDuration) {
                // Long-press = hardware torch toggle (blind users can't see the screen button).
                toggleTorch()
            } else {
                cycleModeForward()
            }
            return true
        }
        return super.onKeyUp(keyCode, event)
    }

    private fun cycleModeForward() {
        val modes = Mode.values()
        currentMode = modes[(currentMode.ordinal + 1) % modes.size]
        onModeChanged()
    }

    private fun cycleModeBackward() {
        val modes = Mode.values()
        currentMode = modes[(currentMode.ordinal - 1 + modes.size) % modes.size]
        onModeChanged()
    }

    private fun onModeChanged() {
        updateModeIndicator()
        triggerModeChangeHaptic()
        speakDirect(currentMode.announcement)
        bindAnalysisUseCase()
    }

    private fun updateModeIndicator() {
        modeIndicator?.text = currentMode.label
        modeIndicator?.background = pillBackground(currentMode.tintColor)

        statusDot?.background = pillBackground(currentMode.tintColor, radius = 24f)

        actionHint?.text = currentMode.actionHint

        // Torch chip: amber-warm when on, dark-elevated when off. The off state stays
        // visible but recedes, the on state pops as a status cue for sighted observers.
        torchButton?.background = pillBackground(
            if (torchOn) 0xFFF5B82E.toInt() else 0xFF2A3340.toInt()
        )
        torchButton?.setText(if (torchOn) R.string.vasst_torch_on_label else R.string.vasst_torch_label)
    }

    /** Builds a rounded-rect background with the given fill color. */
    private fun pillBackground(color: Int, radius: Float = 24f): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radius
            setColor(color)
        }
    }

    /**
     * Surface the most recent filter decision to the bottom of the UI.
     * Called from ObjectDetectorProcessor when something is announced or notable.
     */
    fun showSceneActivity(text: String) {
        runOnUiThread {
            announcementCount++
            sceneActivity?.text = getString(R.string.vasst_scene_activity_format, announcementCount, text)
        }
    }

    private fun triggerCurrentMode() {
        when (currentMode) {
            Mode.DESCRIBE -> {
                // Tap-to-describe escape hatch: force the next-frame announce even if
                // the stabilizer/cooldown would normally suppress it. If the processor
                // isn't ready yet, fall through to the generic feedback.
                val p = imageProcessor as? ObjectDetectorProcessor
                if (p != null) {
                    p.forceAnnounceRequested = true
                    triggerScanHaptic()
                    speakDirect("Looking around.")
                } else {
                    triggerScanHaptic()
                    speakDirect("Describe mode is still loading. Please try again in a moment.")
                }
            }
            Mode.READ -> {
                val p = imageProcessor as? TextRecognitionProcessor
                Log.d(TAG, "Read trigger: imageProcessor=${imageProcessor?.javaClass?.simpleName}, cast=${p != null}")
                if (p != null) {
                    p.scanRequested = true
                    triggerScanHaptic()
                    speakDirect("Scanning")
                } else {
                    speakDirect("Read mode is still loading. Please try again.")
                }
            }
            Mode.CURRENCY -> {
                val p = imageProcessor as? CurrencyDetectorProcessor
                Log.d(TAG, "Currency trigger: imageProcessor=${imageProcessor?.javaClass?.simpleName}, cast=${p != null}")
                if (p != null) {
                    p.scanRequested = true
                    triggerScanHaptic()
                    speakDirect("Identifying note")
                } else {
                    speakDirect("Currency mode is still loading. Please try again.")
                }
            }
        }
    }

    // ----- TTS -----
    // We previously had a `speakIfReady` cooldown-gated variant, but RelevanceFilter's
    // own COOLDOWN_MS already provides utterance spacing for DESCRIBE mode and the
    // single-shot scans (READ / CURRENCY) never need rate-limiting. The double gate was
    // silently dropping announcements after mode-change beeps, so speakDirect is now
    // the only TTS entry point.

    fun speakDirect(text: String) {
        if (!ttsReady) return
        tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, null)
        lastSpoken = System.currentTimeMillis()
    }

    // ----- Haptic feedback patterns -----
    //
    // Seven distinguishable patterns, designed for the Samsung-A22-class mid-range vibrator
    // where pulses under 30 ms are barely perceived and bursts over ~500 ms blur into one
    // buzz. Each pattern has a distinct rhythm a blind user can learn:
    //
    //   scan         ▁        a single 40 ms blip                              "I heard your tap"
    //   success      ▁▁       two 40 ms blips with 80 ms gap                   "confident answer"
    //   uncertain    ▂▂▂      three 30 ms blips, 60 ms gaps — trill            "I have an answer but not sure"
    //   moneyTotal   ▁▁▁▂     three short + one slightly longer accent         "this is the multi-note total"
    //   error        █        single 200 ms long buzz                          "I couldn't do it"
    //   modeChange   █▁       150 ms long then 40 ms short                     "you navigated somewhere"
    //   listening    ▁█       40 ms short then 150 ms long (inverse)           "voice listening starts now"

    /** "I heard your tap" — used on every user-initiated action that doesn't have a more specific haptic. */
    fun triggerScanHaptic() = vibrate(PATTERN_SCAN)

    /** Confident single detection (currency confident, OCR text found, object announced). */
    fun triggerSuccessHaptic() = vibrate(PATTERN_SUCCESS)

    /** Low-confidence ("might be") currency result. Trill that says "I'm hedging". */
    fun triggerUncertainHaptic() = vibrate(PATTERN_UNCERTAIN)

    /** Multi-note currency total announced. Distinct so the user knows it's a SUM, not a single note. */
    fun triggerMoneyTotalHaptic() = vibrate(PATTERN_MONEY_TOTAL)

    /** Failure / empty result. Long buzz reads as "no, try again". */
    fun triggerErrorHaptic() = vibrate(PATTERN_ERROR)

    /** Mode switched (volume cycle, swipe), camera flipped — anything navigational. */
    fun triggerModeChangeHaptic() = vibrate(PATTERN_MODE_CHANGE)

    /** Voice listening starting. Inverse rhythm of mode-change so the two never confuse. */
    fun triggerListeningHaptic() = vibrate(PATTERN_LISTENING)

    /**
     * Play a one-shot vibration pattern. Repeat index is fixed at -1 (no looping) —
     * every caller wants a single pattern playback, so it isn't parameterised.
     */
    private fun vibrate(pattern: LongArray) {
        val v = vibrator ?: return
        if (!v.hasVibrator()) return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            v.vibrate(VibrationEffect.createWaveform(pattern, -1))
        } else {
            @Suppress("DEPRECATION")
            v.vibrate(pattern, -1)
        }
    }

    // ----- Lifecycle -----

    override fun onResume() {
        super.onResume()
        bindAllCameraUseCases()
    }

    override fun onPause() {
        super.onPause()
        imageProcessor?.run { this.stop() }
    }

    override fun onDestroy() {
        super.onDestroy()
        imageProcessor?.run { this.stop() }
        tts.shutdown()
        voiceManager?.destroy()
    }

    private fun bindAllCameraUseCases() {
        if (cameraProvider != null) {
            cameraProvider!!.unbindAll()
            bindPreviewUseCase()
            bindAnalysisUseCase()
        }
    }

    private fun bindPreviewUseCase() {
        if (cameraProvider == null) return
        if (previewUseCase != null) cameraProvider!!.unbind(previewUseCase)

        val builder = Preview.Builder()
        val targetResolution = PreferenceUtils.getCameraXTargetResolution(this, lensFacing)
        if (targetResolution != null) builder.setTargetResolution(targetResolution)
        previewUseCase = builder.build()
        previewUseCase!!.setSurfaceProvider(previewView!!.surfaceProvider)
        camera = cameraProvider!!.bindToLifecycle(this, cameraSelector, previewUseCase)
    }

    private fun bindAnalysisUseCase() {
        if (cameraProvider == null) return
        if (analysisUseCase != null) cameraProvider!!.unbind(analysisUseCase)
        if (imageProcessor != null) imageProcessor!!.stop()

        imageProcessor = try {
            when (currentMode) {
                Mode.DESCRIBE -> ObjectDetectorProcessor(this, this)
                Mode.READ -> TextRecognitionProcessor(this, TextRecognizerOptions.Builder().build(), this)
                Mode.CURRENCY -> CurrencyDetectorProcessor(this, this)
            }
        } catch (e: Exception) {
            Log.e(TAG, "Cannot create image processor", e)
            Toast.makeText(applicationContext, "Error: ${e.localizedMessage}", Toast.LENGTH_LONG).show()
            return
        }

        val builder = ImageAnalysis.Builder()
        val targetResolution = PreferenceUtils.getCameraXTargetResolution(this, lensFacing)
        if (targetResolution != null) builder.setTargetResolution(targetResolution)
        analysisUseCase = builder.build()
        needUpdateGraphicOverlayImageSourceInfo = true

        analysisUseCase?.setAnalyzer(ContextCompat.getMainExecutor(this)) { imageProxy: ImageProxy ->
            if (needUpdateGraphicOverlayImageSourceInfo) {
                val rotationDegrees = imageProxy.imageInfo.rotationDegrees
                if (rotationDegrees == 0 || rotationDegrees == 180) {
                    graphicOverlay!!.setImageSourceInfo(imageProxy.width, imageProxy.height, false)
                } else {
                    graphicOverlay!!.setImageSourceInfo(imageProxy.height, imageProxy.width, false)
                }
                needUpdateGraphicOverlayImageSourceInfo = false
            }
            try {
                imageProcessor!!.processImageProxy(imageProxy, graphicOverlay)
            } catch (e: MlKitException) {
                Log.e(TAG, "Failed to process image", e)
            }
        }
        cameraProvider!!.bindToLifecycle(this, cameraSelector, analysisUseCase)
    }

    companion object {
        private const val TAG = "VasstMain"

        // Haptic patterns. LongArray entries are [initial_delay, on_ms, off_ms, on_ms, ...].
        // First element is always 0 (no startup latency).
        private val PATTERN_SCAN         = longArrayOf(0, 40)
        private val PATTERN_SUCCESS      = longArrayOf(0, 40, 80, 40)
        private val PATTERN_UNCERTAIN    = longArrayOf(0, 30, 60, 30, 60, 30)
        private val PATTERN_MONEY_TOTAL  = longArrayOf(0, 30, 60, 30, 60, 30, 80, 90)
        private val PATTERN_ERROR        = longArrayOf(0, 200)
        private val PATTERN_MODE_CHANGE  = longArrayOf(0, 150, 60, 40)
        private val PATTERN_LISTENING    = longArrayOf(0, 40, 60, 150)
    }
}