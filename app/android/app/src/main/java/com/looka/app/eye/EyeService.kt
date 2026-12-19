package com.looka.app.eye

import android.app.AppOpsManager
import android.app.PendingIntent
import android.app.usage.UsageEvents
import android.app.usage.UsageStatsManager
import android.os.Process
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ApplicationInfo
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Matrix
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraInfo
import androidx.camera.core.CameraSelector
import androidx.camera.core.CameraState
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.NotificationChannelCompat
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleService
import com.google.mediapipe.framework.image.BitmapExtractor
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.looka.app.BuildConfig
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import com.looka.app.MainActivity
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/**
 * LookaEye camera foreground service (camera + landmarker parts from app/android-spike/EyeCameraService.kt,
 * which passed on the A36): front camera ~640x480 (CameraX), analysis capped at 15 fps, MediaPipe Face
 * Landmarker LIVE_STREAM on CPU with blendshapes (the spike showed no gain from GPU at 15 fps).
 *
 * Every second: EyeSignals.tick() -> EyeState -> DecisionEngine -> events.
 * - LOOKA in the foreground: state + events go to JS (EyeBus.listener -> notifyListeners); the web shows alerts.
 * - LOOKA in the background: NOTHING is sent to JS (states and events are dropped, not queued): the WebView is
 *   paused, a queue would replay stale alerts when the child comes back, and the next tick after resuming
 *   sends a fresh state anyway. Instead the service shows the alert as a native overlay (OverlayManager).
 * Every minute: the transition schedule (Transition.kt, same rules as the web) -> reminder / dim / lock.
 *
 * Privacy: frames stay in memory and are dropped right after inference. Never save, upload or log frames,
 * face crops, landmarks or blendshapes. The 1 s log line has numbers only (fps, inference ms, face frames,
 * reliable/reason, event names).
 */
class EyeService : LifecycleService() {

    companion object {
        const val TAG = "LOOKA_EYE"
        private const val CHANNEL_ID = "looka_eye"
        private const val REMINDER_CHANNEL_ID = "looka_transition"
        private const val NOTIFICATION_ID = 1
        private const val REMINDER_ID = 2
        private const val TARGET_FPS = 15
        // accept a frame a bit early so camera jitter does not halve the rate (15 fps from a 30 fps stream)
        private const val MIN_INTERVAL_MS = 1000L / TARGET_FPS - 10L
        private const val REBIND_DELAY_MS = 3000L
        private const val STALL_MS = 5000L
        private const val SCHEDULE_EVERY_MS = 5_000L // smooth dimming (Menna 2026-11-28: was 60 s, the dim jumped)
        /** Reflection shadow on every frame (false) or every other frame (true) if the crop is too slow. */
        private const val REFL_EVERY_OTHER_FRAME = false
        /** Events that open a rest alert over other apps (the same ones the web shows). */
        private val ALERT_EVENTS = setOf("too_close", "low_blink", "long_stare", "eyes_tired")

        fun start(context: Context) {
            ContextCompat.startForegroundService(context, Intent(context, EyeService::class.java))
        }

        fun stop(context: Context) {
            context.stopService(Intent(context, EyeService::class.java))
        }

        /** The parent granted "usage access" (needed to know the app in front for the exceptions). */
        fun hasUsageAccess(context: Context): Boolean {
            val ops = context.getSystemService(Context.APP_OPS_SERVICE) as? AppOpsManager ?: return false
            val mode = if (Build.VERSION.SDK_INT >= 29) {
                ops.unsafeCheckOpNoThrow(AppOpsManager.OPSTR_GET_USAGE_STATS, Process.myUid(), context.packageName)
            } else {
                @Suppress("DEPRECATION")
                ops.checkOpNoThrow(AppOpsManager.OPSTR_GET_USAGE_STATS, Process.myUid(), context.packageName)
            }
            return mode == AppOpsManager.MODE_ALLOWED
        }
    }

    // signals + decisions; onFrame runs on the MediaPipe thread, tick on the main thread
    private val lock = Any()
    private val signals = EyeSignals()
    /** T0 numeric signal log (numbers only); null while off (EyePrefs.signalLogOn). */
    @Volatile private var signalLog: SignalLog? = null

    /** Plugin setSignalLog(): turn the T0 log on / off now. */
    fun setSignalLog(on: Boolean) {
        val old = signalLog
        signalLog = if (on) (old ?: SignalLog(signalLogDir(this), dev = BuildConfig.DEBUG)) else null
        if (!on) old?.close()
    }
    private val engine = DecisionEngine()
    private var longBreakShownFg: Boolean? = null // where the running long break was last shown
    private var longBreak: LongBreak? = null // v2 5-minute long break; daily count kept in prefs
    private var battery: EyeBattery? = null // Looka's eye battery; loaded at start, saved every minute
    private var batterySavedAt = 0L
    private val policy = AlertPolicy() // T5: raw events -> hint / full / close / break (same rules as the web)
    private var startedAt = 0L // elapsedRealtime at start
    private var lastDecideAt = 0L
    @Volatile private var focalMm: Float? = null
    @Volatile private var sensorMm: android.util.SizeF? = null
    private var calibration: Calibration? = null // guarded by lock
    private var calibrationDone: ((Calibration.Outcome) -> Unit)? = null // main thread

    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    @Volatile private var landmarker: FaceLandmarker? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var started = false
    private var rebindPending = false

    private var lastAcceptedAt = 0L   // analysis thread only
    private var lastTimestampMs = 0L  // analysis thread only
    /** frame timestamp -> mean brightness 0-255, filled in analyze(), consumed in onResult(). */
    private val brightnessByTs = ConcurrentHashMap<Long, Double>()
    @Volatile private var imageW = 0
    @Volatile private var imageH = 0

    // blink detectors; the eye crop is made only while cnn, shadowCnn, or v2Blink is running
    @Volatile private var cnn: CnnBlinkDetector? = null       // the MAIN detector when it is a CNN
    @Volatile private var shadowCnn: CnnBlinkDetector? = null
    @Volatile private var v2Blink: V2BlinkDetector? = null    // set when v2 is main
    @Volatile private var cnnInUse = false                    // gates eye-patch creation

    /** What runs now (main / shadow / fallback reason): shown read-only in Lab through getSignalLogInfo. */
    @Volatile var detectorPlan: BlinkDetectors.Plan? = null
        private set
    private var pixelBuf = IntArray(0) // MediaPipe thread only; reused, never saved
    // v2 CSV buffer: at most [lookahead] rows waiting for their prob; guarded by lock
    private val pendingV2Rows = ArrayDeque<SignalLogFormat.FrameRow>()
    private var debugReceiverOn = false

    // written on camera / MediaPipe threads, read by the 1 s tick on the main thread
    private val results = AtomicInteger(0)
    private val faceResults = AtomicInteger(0)
    private val inferMsSum = AtomicLong(0)
    private val lastFrameAt = AtomicLong(0)
    @Volatile private var cameraState = "NONE"

    // camera off while the phone lies face down (FaceDown.kt); sensor callbacks on the main thread
    private val faceDown = FaceDownDetector()
    private var sensorManager: SensorManager? = null
    private val sensorListener = object : SensorEventListener {
        override fun onSensorChanged(e: SensorEvent) {
            val t = SystemClock.elapsedRealtime()
            val changed = when (e.sensor.type) {
                // NEAR = closer than the sensor's maximum range (many phones report only 0 or max)
                Sensor.TYPE_PROXIMITY -> faceDown.onProximity(t, e.values[0] < e.sensor.maximumRange)
                Sensor.TYPE_ACCELEROMETER -> faceDown.onAccelZ(t, e.values[2])
                else -> false
            }
            if (changed) onFaceDownChanged()
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }

    private fun startFaceDownSensors() {
        val sm = getSystemService(Context.SENSOR_SERVICE) as? SensorManager ?: return
        sensorManager = sm
        val prox = sm.getDefaultSensor(Sensor.TYPE_PROXIMITY)
        val acc = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        if (prox == null || acc == null) {
            Log.i(TAG, "face-down pause off: proximity=${prox != null} accelerometer=${acc != null}")
            return
        }
        sm.registerListener(sensorListener, prox, SensorManager.SENSOR_DELAY_NORMAL, mainHandler)
        sm.registerListener(sensorListener, acc, SensorManager.SENSOR_DELAY_NORMAL, mainHandler)
    }

    // parent exceptions (AppExceptions.kt, CONTRACT §5.14 draft); main thread
    private var exceptions: Set<String> = emptySet()
    private var fgPackage: String? = null
    private var usageQueriedAt = 0L
    private var exceptedInFront = false

    /** Plugin setExceptions(): apps where the eye alerts stay off. */
    fun setExceptions(packages: Set<String>) {
        exceptions = packages
        checkExceptedApp()
    }

    /** Once a second: which app is in front (usage events since the last check) and is it excepted? */
    private fun checkExceptedApp() {
        val excepted = if (exceptions.isEmpty() || !hasUsageAccess(this)) false else {
            val now = System.currentTimeMillis()
            val from = if (usageQueriedAt == 0L) now - 30 * 60_000L else usageQueriedAt
            usageQueriedAt = now
            val list = mutableListOf<Pair<Int, String>>()
            runCatching {
                val usm = getSystemService(Context.USAGE_STATS_SERVICE) as UsageStatsManager
                val ev = usm.queryEvents(from, now)
                val e = UsageEvents.Event()
                while (ev.hasNextEvent()) {
                    ev.getNextEvent(e)
                    list += e.eventType to e.packageName
                }
            }.onFailure { Log.w(TAG, "usage events failed: ${it.javaClass.simpleName}") }
            fgPackage = AppExceptions.foreground(fgPackage, list)
            AppExceptions.isExcepted(fgPackage, exceptions, packageName)
        }
        if (excepted != exceptedInFront) {
            exceptedInFront = excepted
            Log.i(TAG, "excepted app in front=$excepted") // no package name in the log
            if (excepted) OverlayManager.clearEyeAlerts()
        }
    }

    /** Main thread. Face down -> camera unbound (no frames, no alerts, no camera power); picked up -> bound again. */
    private fun onFaceDownChanged() {
        if (!started) return
        if (faceDown.paused) {
            Log.i(TAG, "face down: camera paused")
            cameraProvider?.unbindAll()
            cameraState = "PAUSED_FACE_DOWN" // checkStall only rebinds an OPEN camera
            synchronized(lock) { calibration }?.let { c -> finishCalibration(c, timedOut = true) }
        } else {
            Log.i(TAG, "picked up: camera resumed")
            bindCamera()
        }
    }

    // transition schedule (main thread)
    private var lastState: EyeState? = null
    private var dueAt: Long? = null // the transition that is due now (for onUnlocked)
    private var lockedAt: Long? = null // lock once per transition
    private var remindedStage: String? = null // "kind:at:stage" of the last reminder (each stage once)
    private var scheduleDimmed = false
    private var lastPhaseName = ""

    private var lastTick = 0L
    private val tick = object : Runnable {
        override fun run() {
            onSecond()
            checkStall()
            mainHandler.postDelayed(this, 1000)
        }
    }
    private val scheduleTick = object : Runnable {
        override fun run() {
            checkSchedule()
            mainHandler.postDelayed(this, SCHEDULE_EVERY_MS)
        }
    }

    override fun onCreate() {
        super.onCreate()
        OverlayManager.init(this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        super.onStartCommand(intent, flags, startId)
        if (started) return START_NOT_STICKY
        if (!startInForeground()) return START_NOT_STICKY
        started = true
        EyeBus.service = this
        Log.i(TAG, "service started sdk=${Build.VERSION.SDK_INT} device=${Build.MANUFACTURER} ${Build.MODEL}")
        signals.irisScalePxCm = EyePrefs(this).irisScalePxCm
        Log.i(TAG, "calibration loaded scale=${signals.irisScalePxCm ?: "none"}")
        exceptions = EyePrefs(this).exceptions
        analysisExecutor.execute {
            createLandmarker()
            applyDetectors(EyePrefs(this).blinkOverride())
            if (isDebugBuild) logReflectionCost()
        }
        if (debuggable) {
            ContextCompat.registerReceiver(
                this, debugReceiver, IntentFilter("com.looka.app.DEBUG_BLINK"), ContextCompat.RECEIVER_EXPORTED
            )
            debugReceiverOn = true
        }
        bindCamera()
        startFaceDownSensors()
        // too_close (decision 2026-11-28): the full screen comes 5 s after Looka's corner line ends
        OverlayManager.onHintLineStarted = { policy.hintLineStarted() }
        OverlayManager.onHintLineEnded = { policy.hintLineEnded(SystemClock.elapsedRealtime()) }
        val now = SystemClock.elapsedRealtime()
        startedAt = now
        lastDecideAt = now
        lastTick = now
        lastFrameAt.set(now)
        setSignalLog(EyePrefs(this).signalLogOn)
        mainHandler.postDelayed(tick, 1000)
        mainHandler.post(scheduleTick)
        // Not sticky: a restart from the background would not be allowed to use the camera anyway.
        return START_NOT_STICKY
    }

    private fun startInForeground(): Boolean {
        val nm = NotificationManagerCompat.from(this)
        nm.createNotificationChannel(
            NotificationChannelCompat.Builder(CHANNEL_ID, NotificationManagerCompat.IMPORTANCE_LOW)
                .setName("لوكا بتحمي عينيك").build()
        )
        nm.createNotificationChannel(
            NotificationChannelCompat.Builder(REMINDER_CHANNEL_ID, NotificationManagerCompat.IMPORTANCE_DEFAULT)
                .setName("مساعد الانتقال").build()
        )
        val notification = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentTitle("لوكا بتحمي عينيك")
            .setContentText("الكاميرا شغالة على الموبايل بس، ومفيش أي تسجيل.")
            .setOngoing(true)
            .setContentIntent(openAppIntent())
            .build()
        return try {
            if (Build.VERSION.SDK_INT >= 30) {
                startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            true
        } catch (e: Exception) {
            // e.g. started from the background (Android 12+) or camera permission missing (Android 14+)
            Log.e(TAG, "startForeground failed: ${e.javaClass.simpleName}: ${e.message}")
            stopSelf()
            false
        }
    }

    private fun openAppIntent() =
        PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)

    /** Analysis thread only. */
    private fun createLandmarker() {
        landmarker?.close()
        landmarker = null
        try {
            val options = FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(
                    BaseOptions.builder().setModelAssetPath("face_landmarker.task").setDelegate(Delegate.CPU).build()
                )
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setNumFaces(1)
                .setOutputFaceBlendshapes(true)
                .setOutputFacialTransformationMatrixes(true)
                .setResultListener(::onResult)
                .setErrorListener { e -> Log.w(TAG, "landmarker error: ${e.javaClass.simpleName}: ${e.message}") }
                .build()
            landmarker = FaceLandmarker.createFromOptions(this, options)
            Log.i(TAG, "face landmarker ready (cpu)")
        } catch (e: Exception) {
            Log.e(TAG, "face landmarker failed: ${e.javaClass.simpleName}: ${e.message}")
        }
    }

    private fun bindCamera() {
        rebindPending = false
        if (faceDown.paused) return // stays off until the phone is picked up (onFaceDownChanged binds again)
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            if (!started || faceDown.paused) return@addListener
            try {
                val provider = future.get()
                cameraProvider = provider
                val analysis = ImageAnalysis.Builder()
                    .setResolutionSelector(
                        ResolutionSelector.Builder()
                            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                            .setResolutionStrategy(
                                ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                            )
                            .build()
                    )
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                analysis.setAnalyzer(analysisExecutor, ::analyze)
                provider.unbindAll()
                val camera = provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, analysis)
                camera.cameraInfo.cameraState.observe(this, ::onCameraState)
                readLens(camera.cameraInfo)
                lastFrameAt.set(SystemClock.elapsedRealtime())
                Log.i(TAG, "camera bound (front)")
            } catch (e: Exception) {
                Log.e(TAG, "camera bind failed: ${e.javaClass.simpleName}: ${e.message}")
                scheduleRebind("bind failed")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /** Focal length and sensor size of the front camera, for the pinhole distance before calibrate(). */
    @androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
    private fun readLens(info: CameraInfo) {
        try {
            val c2 = Camera2CameraInfo.from(info)
            val focal = c2.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
            val size = c2.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            focalMm = focal
            sensorMm = size
            Log.i(TAG, "lens focal_mm=$focal sensor_mm=${size?.width}x${size?.height}")
        } catch (e: Exception) {
            Log.w(TAG, "lens info not available: ${e.javaClass.simpleName}")
        }
    }

    // ---- calibrate({ knownDistanceCm }) ----

    /** Main thread. Collects ~2 s of reliable iris px; `onDone` runs on the main thread. */
    fun calibrate(knownDistanceCm: Double, onDone: (Calibration.Outcome) -> Unit) {
        val cal = Calibration(knownDistanceCm)
        val oldDone = calibrationDone
        synchronized(lock) { calibration = cal }
        calibrationDone = onDone
        oldDone?.invoke(Calibration.Outcome.Failed("replaced"))
        // CONTRACT §5.3 not_reliable: no reliable frame at all in the first 5 s -> stop early
        mainHandler.postDelayed({
            val early = synchronized(lock) { if (calibration === cal) cal.checkNotReliable() else null }
            early?.let { finishCalibration(cal, timedOut = false, override = it) }
        }, Calibration.NOT_RELIABLE_MS)
        mainHandler.postDelayed({ finishCalibration(cal, timedOut = true) }, Calibration.TIMEOUT_MS)
    }

    /** Drops the running copy of the child's iris scale: distance goes back to focalPx x 11.7 mm / irisPx.
     *  The stored value (EyePrefs) is cleared by the plugin, which also works when the service is not running. */
    fun clearCalibration() {
        synchronized(lock) { signals.irisScalePxCm = null }
    }

    /** Main thread. Finishes `cal` if it is still the running calibration (`override` = an early failure). */
    private fun finishCalibration(cal: Calibration, timedOut: Boolean, override: Calibration.Outcome? = null) {
        synchronized(lock) {
            if (calibration !== cal) return
            calibration = null
        }
        val done = calibrationDone
        calibrationDone = null
        val outcome = override ?: cal.finish(timedOut)
        if (outcome is Calibration.Outcome.Ok) {
            synchronized(lock) { signals.irisScalePxCm = outcome.scalePxCm }
            EyePrefs(this).irisScalePxCm = outcome.scalePxCm
            Log.i(TAG, "calibrated samples=${outcome.samples}")
            Log.i(TAG, "calibration set scale=${outcome.scalePxCm}")
        }
        done?.invoke(outcome)
    }

    // ---- camera ----

    private fun scheduleRebind(reason: String) {
        if (!started || rebindPending) return
        rebindPending = true
        Log.w(TAG, "camera lost ($reason), rebinding in $REBIND_DELAY_MS ms")
        mainHandler.postDelayed({ if (started) bindCamera() }, REBIND_DELAY_MS)
    }

    /** Camera loss (another app opens the camera, screen off, policy, ...) is logged, never fatal. */
    private fun onCameraState(state: CameraState) {
        val desc = state.type.name + (state.error?.let { "/code${it.code}" } ?: "")
        if (desc == cameraState) return
        Log.i(TAG, "camera state $cameraState -> $desc")
        cameraState = desc
        // CLOSED with an error is not retried by CameraX, so rebind ourselves.
        if (state.type == CameraState.Type.CLOSED && state.error != null) scheduleRebind(desc)
    }

    /** Safety net: camera says OPEN but no frame for STALL_MS -> rebind. */
    private fun checkStall() {
        val silentMs = SystemClock.elapsedRealtime() - lastFrameAt.get()
        if (silentMs > STALL_MS && cameraState == "OPEN") scheduleRebind("no frames for $silentMs ms")
    }

    private fun analyze(image: ImageProxy) {
        try {
            val now = SystemClock.elapsedRealtime()
            lastFrameAt.set(now)
            if (now - lastAcceptedAt < MIN_INTERVAL_MS) return // 15 fps cap
            val lm = landmarker ?: return
            lastAcceptedAt = now
            // LIVE_STREAM needs strictly increasing timestamps
            var ts = now
            if (ts <= lastTimestampMs) ts = lastTimestampMs + 1
            lastTimestampMs = ts
            brightnessByTs[ts] = meanBrightness(image)
            // Rotate once to upright here, so MediaPipe and the eye crop (EyeCrop) use the SAME bitmap and the
            // landmarks are normalised to it (the camera image is not mirrored, like the training videos).
            val rotation = image.imageInfo.rotationDegrees
            val raw = image.toBitmap()
            val upright = if (rotation == 0) raw else
                Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(rotation.toFloat()) }, false)
            imageW = upright.width
            imageH = upright.height
            lm.detectAsync(BitmapImageBuilder(upright).build(), ts)
        } catch (e: Exception) {
            Log.w(TAG, "frame skipped: ${e.javaClass.simpleName}: ${e.message}")
        } finally {
            image.close()
        }
    }

    /** Mean luma 0-255 of the RGBA frame, every 8th pixel in both directions (in memory only). */
    private fun meanBrightness(image: ImageProxy): Double {
        val plane = image.planes[0]
        val buf = plane.buffer
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        var sum = 0L
        var n = 0
        var y = 0
        while (y < image.height) {
            var x = 0
            while (x < image.width) {
                val i = y * rowStride + x * pixelStride
                val r = buf.get(i).toInt() and 0xff
                val g = buf.get(i + 1).toInt() and 0xff
                val b = buf.get(i + 2).toInt() and 0xff
                sum += (299 * r + 587 * g + 114 * b) / 1000
                n++
                x += 8
            }
            y += 8
        }
        return if (n > 0) sum.toDouble() / n else 0.0
    }

    /**
     * MediaPipe thread. Only numbers leave this method (brightness, face yes/no, head angle, iris px,
     * two blink scores); landmarks, blendshapes and the image are dropped here and never logged.
     */
    private fun onResult(result: FaceLandmarkerResult, input: MPImage) {
        val ts = result.timestampMs()
        val now = SystemClock.elapsedRealtime()
        val brightness = brightnessByTs.remove(ts) ?: 0.0
        inferMsSum.addAndGet(now - ts)
        results.incrementAndGet()
        val faces = result.faceLandmarks()
        val face = faces.isNotEmpty()
        if (face) faceResults.incrementAndGet()

        var headAngle: Double? = null
        var pitchYaw: Pair<Double, Double>? = null
        var squintL = 0f
        var squintR = 0f
        var irisPx: Double? = null
        var blinkL = 0f
        var blinkR = 0f
        var patches: EyeCrop.Patches? = null
        var landmarksPx: Array<FloatArray>? = null
        var matrix: FloatArray? = null
        // DEV_read (debug builds only, signal log only): no effect on detection or alerts
        var lookDownL: Float? = null
        var lookDownR: Float? = null
        var irisVL: Double? = null
        var irisVR: Double? = null
        if (face) {
            val lms = faces[0]
            if (lms.size >= 478) {
                val iris = FloatArray(20)
                for (k in 0 until 10) {
                    iris[2 * k] = lms[468 + k].x()
                    iris[2 * k + 1] = lms[468 + k].y()
                }
                irisPx = Distance.irisPx(iris, imageW, imageH)
                // pixel coords for v2: only built when v2 is running (each lm: normalised → pixel Float)
                if (v2Blink != null) landmarksPx = Array(lms.size) { k -> floatArrayOf(lms[k].x() * imageW, lms[k].y() * imageH) }
            }
            if (BuildConfig.DEBUG && signalLog != null && lms.size >= IrisVertical.MESH_POINTS) {
                fun irisV(i: IntArray) = IrisVertical.irisVertical(
                    lms[i[0]].x() * imageW.toDouble(), lms[i[0]].y() * imageH.toDouble(),
                    lms[i[1]].x() * imageW.toDouble(), lms[i[1]].y() * imageH.toDouble(),
                    lms[i[2]].x() * imageW.toDouble(), lms[i[2]].y() * imageH.toDouble(),
                )
                irisVL = irisV(IrisVertical.LEFT)
                irisVR = irisV(IrisVertical.RIGHT)
            }
            result.facialTransformationMatrixes().orElse(null)?.firstOrNull()?.let {
                headAngle = QualityGuard.headAngleDeg(it)
                if (signalLog != null) pitchYaw = QualityGuard.pitchYawDeg(it) // yaw for T0 (pitch: landmarks below)
                if (v2Blink != null) matrix = it
            }
            if (cnnInUse && lms.size >= 478) patches = cropEyes(input, lms)
            // reflection shadow (refl-001): debug builds only, face + quality ok; reuses the CNN's patches;
            // release builds: no crop and no calculation here
            if (isDebugBuild && lms.size >= 478 && QualityGuard.check(brightness, true, headAngle).reliable &&
                (!REFL_EVERY_OTHER_FRAME || reflFrameToggle++ % 2 == 0)
            ) {
                val t0 = System.nanoTime()
                val p = patches ?: cropEyes(input, lms)
                if (p != null) {
                    val v = ReflectionShadow.frameValue(p)
                    val ms = (System.nanoTime() - t0) / 1e6
                    synchronized(lock) {
                        reflValues += v
                        reflMs += ms
                    }
                }
            }
            result.faceBlendshapes().orElse(null)?.firstOrNull()?.forEach { c ->
                when (c.categoryName()) {
                    "eyeBlinkLeft" -> blinkL = c.score()
                    "eyeBlinkRight" -> blinkR = c.score()
                    "eyeSquintLeft" -> squintL = c.score() // T0 log only
                    "eyeSquintRight" -> squintR = c.score()
                    "eyeLookDownLeft" -> lookDownL = c.score() // DEV_read, debug log only
                    "eyeLookDownRight" -> lookDownR = c.score()
                }
            }
        }
        input.close()

        val frame = EyeSignals.Frame(
            ts - startedAt, brightness, face, headAngle, irisPx, blinkL, blinkR, patches,
            squintL, squintR,
            // pitch from forehead (10) / chin (152) landmarks: tested, used by the per-blink log and T0
            if (face && faces[0].size > 152) QualityGuard.pitchDeg(faces[0][10].y(), faces[0][10].z(), faces[0][152].y(), faces[0][152].z(), imageW, imageH) else null,
            pitchYaw?.second,
            landmarksPx, matrix,
        )
        var calDone: Calibration? = null
        synchronized(lock) {
            val out = signals.onFrame(frame)
            signalLog?.let { log ->
                runCatching {
                    val row = SignalLogFormat.FrameRow(
                        frame.elapsedMs, face, out.reliable, out.reason, brightness, headAngle, frame.pitchDeg, frame.yawDeg,
                        irisPx, blinkL, blinkR, squintL, squintR, out.cnnScore, out.blink, out.shadowBlink, out.eyesClosed,
                        lookDownL, lookDownR, irisVL, irisVR, out.k9Score,
                        // v2Score + v2ForTMs filled from the 2-row ring buffer below
                    )
                    val v2det = signals.blink as? V2BlinkDetector ?: signals.shadow as? V2BlinkDetector
                    if (v2det != null) {
                        // prob arriving this frame scores the frame [lookahead] rows ago
                        val prob = v2det.lastScore
                        val probTMs = v2det.lastProbTMs
                        if (prob != null && probTMs != null && pendingV2Rows.isNotEmpty()) {
                            log.frame(pendingV2Rows.removeFirst().copy(v2Score = prob, v2ForTMs = probTMs))
                        }
                        pendingV2Rows.addLast(row)
                        // trailing probs from endRun() on face loss (reset() was called inside signals.onFrame())
                        for ((tProb, tMs) in v2det.takeTrailingResults()) {
                            if (pendingV2Rows.isNotEmpty()) {
                                log.frame(pendingV2Rows.removeFirst().copy(v2Score = tProb, v2ForTMs = tMs))
                            }
                        }
                        // flush all remaining rows on face loss (no more probs coming for this run)
                        if (!out.reliable) while (pendingV2Rows.isNotEmpty()) log.frame(pendingV2Rows.removeFirst())
                    } else {
                        // no v2: flush any stale pending rows then write current row immediately
                        while (pendingV2Rows.isNotEmpty()) log.frame(pendingV2Rows.removeFirst())
                        log.frame(row)
                    }
                }.onFailure { Log.w(TAG, "signal log frame failed: ${it.javaClass.simpleName}") }
            }
            val cal = calibration
            val reliableIris = signals.lastReliableIrisPx
            // only frames that passed the quality guard on this very frame
            if (cal != null && reliableIris != null && reliableIris == irisPx && cal.add(reliableIris)) calDone = cal
        }
        calDone?.let { c -> mainHandler.post { finishCalibration(c, timedOut = false) } }
    }

    /**
     * MediaPipe thread. Eye patches from the bitmap MediaPipe just analysed (upright, not mirrored);
     * landmark pixel coords = normalised × that bitmap's size. Pixels and patches stay in memory only.
     */
    private fun cropEyes(input: MPImage, lms: List<NormalizedLandmark>): EyeCrop.Patches? = try {
        val bmp = BitmapExtractor.extract(input)
        val w = bmp.width
        val h = bmp.height
        if (pixelBuf.size != w * h) pixelBuf = IntArray(w * h)
        bmp.getPixels(pixelBuf, 0, w, 0, 0, w, h)
        val corners = DoubleArray(8)
        for ((i, idx) in intArrayOf(33, 133, 362, 263).withIndex()) {
            corners[2 * i] = lms[idx].x() * w.toDouble()
            corners[2 * i + 1] = lms[idx].y() * h.toDouble()
        }
        EyeCrop.crop(pixelBuf, w, h, corners)
    } catch (e: Exception) {
        Log.w(TAG, "eye crop failed: ${e.javaClass.simpleName}")
        null
    }

    // ---- blink detectors (CNN + blendshape) ----

    private val debuggable get() = applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0

    // reflection shadow (debug builds only): FLAG_DEBUGGABLE of the installed app, true in debug builds,
    // false in release
    private val isDebugBuild by lazy { debuggable }
    private val reflValues = mutableListOf<Double>() // guarded by lock; numbers only, never pixels
    private val reflMs = mutableListOf<Double>() // crop + bright share time per frame (guarded by lock)
    private var reflFrameToggle = 0 // MediaPipe thread only

    /**
     * Debug builds: per-frame cost of the reflection shadow even without a face (the emulator's fake camera has
     * none): 10 runs of getPixels + EyeCrop + brightShare on a synthetic 480 × 640 frame (no camera data).
     */
    private fun logReflectionCost() {
        val w = 480
        val h = 640
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply { eraseColor(0xFF808080.toInt()) }
        val px = IntArray(w * h)
        val corners = doubleArrayOf(170.0, 300.0, 215.0, 302.0, 265.0, 302.0, 310.0, 300.0) // a frontal face's eye corners
        val ms = (1..10).map {
            val t0 = System.nanoTime()
            bmp.getPixels(px, 0, w, 0, 0, w, h)
            EyeCrop.crop(px, w, h, corners)?.let { ReflectionShadow.frameValue(it) }
            (System.nanoTime() - t0) / 1e6
        }.sorted()
        bmp.recycle()
        Log.i(TAG, String.format(Locale.US, "refl shadow cost (synthetic %dx%d frame): median %.2f ms, max %.2f ms (10 runs)", w, h, ms[5], ms.last()))
    }

    /**
     * Analysis thread. BlinkDetectors.plan decides (decision 2026-12-11): blendshape is the main detector unless
     * blink_v2 is in the assets and approved_for_main; debug builds also run k9 as a counted-only shadow on the same
     * frames, so the log shows both. A model that fails to load is named in the log (warning), never silent.
     */
    private fun applyDetectors(debugSwitch: BlinkDetectors.Override?) {
        // Load v2 (split model); handled outside BlinkDetectors.plan so plan never tries to load it as a CnnBlinkDetector
        val v2failures = mutableListOf<String>()
        var newV2: V2BlinkDetector? = null
        var eyeEnc: V2BlinkModel.EyeEncoder? = null
        var tempInf: V2BlinkModel.TemporalInfer? = null
        if (debugSwitch == null && v2Assets()) {
            try {
                val json = assets.open(BlinkModelChoice.V2.json).use { it.readBytes().toString(Charsets.UTF_8) }
                val meta = V2BlinkMeta.load(json)
                if (!meta.approvedForMain) {
                    v2failures += "v2 not approved_for_main"
                } else {
                    val enc  = V2TfliteModels.eyeEncoder(this, meta.embSize)
                    val inf  = V2TfliteModels.temporalInfer(this, meta.windowSize, meta.embSize, meta.featSize)
                    eyeEnc  = enc
                    tempInf = inf
                    val model = V2BlinkModel(enc, inf, meta.windowSize, meta.lookahead, meta.embSize, meta.featSize)
                    val feat  = V2Features(meta.mean, meta.std, meta.medianWindow)
                    val counter = PeakBlinkCounter(lookaheadFrames = meta.lookahead)
                    newV2 = V2BlinkDetector(feat, model, counter)
                }
            } catch (e: Throwable) {
                v2failures += "v2 load failed (${e.javaClass.simpleName}: ${e.message})"
            }
        }

        // plan handles: debug-switch override (CNN/blendshape), k9 shadow in debug; v2Present=false (v2 handled above)
        val plan = BlinkDetectors.plan(BuildConfig.DEBUG, debugSwitch, false) { cnnModel(it) }

        // decide main detector (debugSwitch beats v2; v2 beats blendshape)
        val mainDet: BlinkDetector
        val mainId: String
        when {
            debugSwitch != null -> { mainDet = plan.main; mainId = plan.mainId }
            newV2 != null       -> { mainDet = newV2;     mainId = "v2" }
            else                -> { mainDet = plan.main; mainId = plan.mainId }
        }

        // shadow: from plan unless shadowNone pref (debug only)
        val shadowNone = BuildConfig.DEBUG && EyePrefs(this).shadowNone
        val shadow = if (shadowNone) null else plan.shadow

        val key = when (mainDet) {
            is CnnBlinkDetector -> if (mainDet.modelId == BlinkModelChoice.K5.id) mainDet.name else "${mainDet.name}_${mainDet.modelId}"
            is V2BlinkDetector  -> "v2"
            else                -> mainDet.name
        }

        synchronized(lock) {
            signals.setDetectors(mainDet, shadow)
            pendingV2Rows.clear()
            detectorKey = key
            signals.childBaseline = ChildBaseline(
                ChildBaseline.parse(EyePrefs(this).childBaseline(key)),
                ChildBaseline.parseDays(EyePrefs(this).childBaselineDays(key)),
            )
            signals.novelty = MinuteNovelty(EyePrefs(this).novelty(key))
        }

        cnn = if (debugSwitch != null) plan.main as? CnnBlinkDetector else null
        shadowCnn = shadow as? CnnBlinkDetector
        v2Blink   = newV2
        cnnInUse  = cnn != null || shadowCnn != null || newV2 != null

        val allFailures = (plan.fallback?.let { listOf(it) } ?: emptyList()) + v2failures
        detectorPlan = plan

        val line = "blink: main=$mainId shadow=${shadow?.name ?: "-"} fallback=${allFailures.joinToString("; ").ifEmpty { "-" }}"
        if (allFailures.isNotEmpty()) Log.w(TAG, line) else Log.i(TAG, line)

        if (BuildConfig.DEBUG && newV2 != null && eyeEnc != null && tempInf != null) {
            V2ParityCheck.run(this, eyeEnc, tempInf)
        }
    }

    /** blink_v2_eye.tflite, blink_v2_temporal.tflite and blink_v2.json are all in the assets. */
    private fun v2Assets(): Boolean = try {
        val names = assets.list("")?.toSet() ?: emptySet()
        "blink_v2_eye.tflite" in names && "blink_v2_temporal.tflite" in names && BlinkModelChoice.V2.json in names
    } catch (e: java.io.IOException) {
        false
    }

    /** Prefs key of the main detector's baseline / history ("blendshape", "cnn" = k5, "cnn_k9"); guarded by lock. */
    private var detectorKey = "blendshape"

    private val loadedModels = mutableMapOf<BlinkModelChoice, LoadedBlinkModel>() // analysis thread only

    /** Loads a blink model once (only when the plan needs it) and logs a warm-up latency. */
    private fun cnnModel(choice: BlinkModelChoice): LoadedBlinkModel = loadedModels[choice] ?: TfliteBlinkModel.load(this, choice).also { m ->
        loadedModels[choice] = m
        // warm-up + a latency number even without a face: 10 runs on a constant gray input
        val x = FloatArray(m.meta.inputFloats) { 128f }
        val ms = (1..10).map { val t0 = System.nanoTime(); m.model.score(x); (System.nanoTime() - t0) / 1e6 }.sorted()
        Log.i(TAG, String.format(Locale.US, "blink model %s warm-up: median %.2f ms, max %.2f ms (10 runs)", m.meta.id, ms[5], ms.last()))
    }

    /**
     * Debug builds only, NOT needed on a fresh install (BlinkDetectors.plan runs k9 as the shadow by itself). Overrides
     * the plan and is saved in EyePrefs:
     *   adb shell am broadcast -a com.looka.app.DEBUG_BLINK --es detector cnn                 (CNN k9 main + blendshape shadow)
     *   adb shell am broadcast -a com.looka.app.DEBUG_BLINK --es detector cnn --es model k5   (old k5 model, comparison)
     *   adb shell am broadcast -a com.looka.app.DEBUG_BLINK --es detector blendshape          (blendshape main + k9 shadow)
     * Without `model` the CNN uses k9.
     */
    /**
     * Debug builds only. Saved in EyePrefs and takes effect immediately:
     *   adb shell am broadcast -a com.looka.app.DEBUG_BLINK --es detector cnn
     *   adb shell am broadcast -a com.looka.app.DEBUG_BLINK --es detector cnn --es model k5
     *   adb shell am broadcast -a com.looka.app.DEBUG_BLINK --es detector blendshape
     *   adb shell am broadcast -a com.looka.app.DEBUG_BLINK --es shadow none    (disable k9 shadow)
     *   adb shell am broadcast -a com.looka.app.DEBUG_BLINK --es shadow k9     (re-enable k9 shadow)
     */
    private val debugReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            val prefs = EyePrefs(this@EyeService)
            val shadowExtra = intent.getStringExtra("shadow")
            if (shadowExtra != null) prefs.shadowNone = (shadowExtra == "none")
            val detectorExtra = intent.getStringExtra("detector") ?: return
            val useCnn = detectorExtra == "cnn"
            val model = BlinkModelChoice.parse(intent.getStringExtra("model"))
            prefs.useCnnBlink = useCnn
            prefs.cnnBlinkModel = model.id
            analysisExecutor.execute { applyDetectors(BlinkDetectors.Override(useCnn, model)) }
        }
    }

    // ---- once per second ----

    /** Main thread: EyeState + decision engine -> JS (foreground) or native alert overlay (background). */
    private fun onSecond() {
        val now = SystemClock.elapsedRealtime()
        val dtSec = (now - lastTick).coerceAtLeast(1) / 1000.0
        lastTick = now
        val n = results.getAndSet(0)
        val f = faceResults.getAndSet(0)
        val ms = inferMsSum.getAndSet(0)

        val state: EyeState
        synchronized(lock) {
            val fMm = focalMm
            val s = sensorMm
            if (fMm != null && s != null && imageW > 0) {
                signals.focalPx = Distance.focalPx(fMm.toDouble(), s.width.toDouble(), s.height.toDouble(), imageW, imageH)
            }
            state = signals.tick(System.currentTimeMillis(), now - startedAt)
        }
        val fps10 = synchronized(lock) { signals.analysisFps } // < 10 -> blink rate null (thin-001)
        val focalPxLog = synchronized(lock) { signals.focalPx }
        // reflection shadow summary of this second (debug builds only; log only, no effect on anything)
        val refl = if (!isDebugBuild) "" else synchronized(lock) {
            val text = if (reflValues.isEmpty()) " refl=na" else {
                val v = reflValues.sorted()
                val t = reflMs.sorted()
                String.format(
                    Locale.US, " refl_med=%.4f refl_max=%.4f refl_n=%d refl_ms=%.2f%s",
                    v[v.size / 2], v.last(), v.size, t[t.size / 2], if (REFL_EVERY_OTHER_FRAME) " refl_every=2" else ""
                )
            }
            reflValues.clear()
            reflMs.clear()
            text
        }
        val (detector, blinks, cnnMs) = synchronized(lock) {
            val main = signals.blink.name
            val counts = "${signals.blinksTotal}" + (signals.shadow?.let { "/${it.name}:${signals.shadowBlinksTotal}" } ?: "")
            Triple(main, counts, cnn?.drainInferMs())
        }
        val shadowMs = synchronized(lock) { shadowCnn?.drainInferMs() }
        val v2Ms = synchronized(lock) { (signals.blink as? V2BlinkDetector)?.drainInferMs() }
        lastState = state
        val rate5 = synchronized(lock) { signals.blinkRateWindowPerMin } // 5-min rate for low_blink (§5.10)
        val baselineStateLog = synchronized(lock) { signals.childBaseline?.state }
        val events = engine.decide(state, (now - lastDecideAt) / 1000.0, (now - startedAt) / 1000.0, rate5,
            baselineStateLog ?: BaselineState.LEARNING).toMutableList()
        // eyes_tired shown -> the blink-rate window starts again from empty (Menna, 2026-11-23)
        if (events.any { it.type == "eyes_tired" }) synchronized(lock) { signals.resetBlinkWindow() }
        // stage A: minutes with an alert are not "normal"; save the baseline when it gained a minute
        synchronized(lock) {
            if (events.any { it.type in ALERT_EVENTS }) signals.childBaseline?.markAlert()
            if (signals.takeBaselineMinuteAdded()) signals.childBaseline?.let {
                EyePrefs(this).setChildBaseline(detectorKey, it.stored())
                EyePrefs(this).setChildBaselineDays(detectorKey, it.storedDays())
            }
        }
        // eyes_closed_ok (CONTRACT §2): both eyes closed >= 3 s (EyesClosedWatch), for in-story breaks
        if (synchronized(lock) { signals.takeEyesClosed() }) events += EyeEvent(state.t, "eyes_closed_ok")
        lastDecideAt = now

        val foreground = OverlayManager.appInForeground
        Log.i(
            TAG,
            String.format(
                Locale.US,
                "fps=%.1f fps10=%.1f inferMs=%.0f faceFrames=%d/%d reliable=%b reason=%s det=%s blinks=%s cnnMs=%s shadowMs=%s v2Ms=%s events=%s fg=%b cam=%s%s",
                n / dtSec, fps10, if (n > 0) ms.toDouble() / n else 0.0, f, n,
                state.reliable, state.reason ?: "-", detector, blinks, cnnMs?.let { String.format(Locale.US, "%.2f", it) } ?: "-",
                shadowMs?.let { String.format(Locale.US, "%.2f", it) } ?: "-",
                v2Ms?.let { String.format(Locale.US, "%.2f", it) } ?: "-",
                events.joinToString(",") { it.type }.ifEmpty { "-" }, foreground, cameraState, refl
            )
        )
        // one line per alert with the numbers that triggered it (A36 review; numbers only)
        events.filter { it.type in ALERT_EVENTS }.forEach { Log.i(TAG, engine.alertLog(it, state, rate5, foreground) + " faceFrames=$f/$n") }
        // one line per blink the CNN counted (A36 review: why it over-counts while reading; numbers only)
        val cnnModelId = cnn?.modelId ?: "-"
        synchronized(lock) { signals.takeBlinkLogs() }.forEach { b ->
            Log.i(TAG, String.format(
                Locale.US, "blink det=cnn model=%s tMs=%d peakScore=%.3f closedFrames=%d blendL=%.3f blendR=%.3f headAngle=%s pitch=%s",
                cnnModelId, b.elapsedMs, b.info.peakScore, b.info.closedFrames, b.info.blendLeft, b.info.blendRight,
                b.headAngleDeg?.let { String.format(Locale.US, "%.1f", it) } ?: "-",
                b.headPitchDeg?.let { String.format(Locale.US, "%.1f", it) } ?: "-",
            ))
        }
        // T5: one policy for both places, so the counts go on when the child switches between LOOKA and other apps
        // v2 long break (5 min): while it runs the policy shows nothing; it sees the breaks and long stares
        val wall = System.currentTimeMillis()
        val lb = longBreak ?: LongBreak().also { it.restore(EyePrefs(this).longBreakDay); longBreak = it }
        events.forEach { lb.onEvent(it.type, wall) }
        val policyNudges = events.flatMap { policy.onEvent(it.type, now) } + policy.tick(now, state.reliable)
        val nudges = (if (lb.active(wall)) emptyList() else policyNudges).toMutableList()
        nudges.forEach { lb.onNudge(it.action, wall, it.seconds.takeIf { s -> s > 0 } ?: AlertContent.BREAK_SECONDS) }
        signalLog?.let { log ->
            runCatching {
                log.second(
                    SignalLogFormat.second(
                        System.currentTimeMillis(), now - startedAt, state, rate5, fps10, foreground, detector,
                        events.map { it.type }, nudges.map { listOfNotNull(it.action, it.signal).joinToString(":") },
                        faceDown.paused, focalPxLog, baselineStateLog,
                    )
                )
            }.onFailure { Log.w(TAG, "signal log second failed: ${it.javaClass.simpleName}") }
        }
        // Looka's eye battery: rest / break screens and the lock charge it (same rules as eyeBattery.ts)
        val bat = battery ?: EyeBattery.parse(EyePrefs(this).eyeBattery).also { battery = it }
        nudges.forEach { n ->
            when (n.action) {
                "break" -> bat.startRest(n.seconds.takeIf { it > 0 } ?: AlertContent.BREAK_SECONDS, wall)
                "rest" -> bat.startRest(n.signal?.let { AlertContent.REST[it]?.seconds } ?: 20, wall)
            }
            if (n.action == "hint" || n.action == "full" || n.action == "rest") bat.onAlert()
        }
        if (OverlayManager.isLocked || lb.active(wall)) bat.startRest(2, wall)
        val level = bat.onSecond(state, wall)
        val shown = state.copy(eyeBattery = level, baselineState = baselineStateLog?.name)
        lb.onSecond(state, level, wall, dayKey(wall))?.let { reason ->
            nudges.removeAll { it.action == "break" } // the long break replaces the break that triggered it
            nudges += AlertPolicy.Nudge("longBreak", signal = reason, seconds = LongBreak.SECONDS)
            bat.startRest(LongBreak.SECONDS, wall)
            EyePrefs(this).longBreakDay = lb.stored()
            Log.i(TAG, "longBreak reason=$reason battery=$level")
        }
        // stage B shadow: one row per judged minute in minutes_*.csv (with the battery and the long break)
        synchronized(lock) { signals.takeNoveltyMinute()?.let { it to (detectorKey to signals.novelty?.stored()) } }?.let { (m, saved) ->
            saved.second?.let { EyePrefs(this).setNovelty(saved.first, it) }
            Log.i(TAG, "novelty ${m.csv()} battery=$level longBreak=${lb.active(wall)}")
            signalLog?.let { log ->
                runCatching { log.minute("$wall,${m.csv()},$level,${if (lb.active(wall)) 1 else 0}") }
                    .onFailure { Log.w(TAG, "signal log minute failed: ${it.javaClass.simpleName}") }
            }
        }
        // a running long break follows the child: shown again when LOOKA moves to the front or back
        // (the web view or the overlay that had it was dropped), with the seconds that are left
        if (lb.active(wall)) {
            if (nudges.none { it.action == "longBreak" } && longBreakShownFg != foreground) {
                nudges += AlertPolicy.Nudge("longBreak", signal = lb.reason, seconds = lb.secondsLeft(wall))
            }
            longBreakShownFg = foreground
        } else longBreakShownFg = null
        if (wall - batterySavedAt >= 60_000) {
            batterySavedAt = wall
            EyePrefs(this).eyeBattery = bat.stored()
        }
        nudges.forEach { Log.i(TAG, "nudge action=${it.action} signal=${it.signal ?: "-"} praise=${it.praise} activity=${it.activity} fg=$foreground") }
        if (foreground) {
            EyeBus.listener?.let { l ->
                l.onState(shown)
                events.forEach(l::onEvent)
                nudges.forEach(l::onNudge)
            }
        } else {
            // parent exception: no eye alert while an excepted app is in front (dim / lock are not nudges)
            checkExceptedApp()
            // moved back while Looka was in the corner (no full screen yet): she goes
            if (events.any { it.type == "back_ok" }) OverlayManager.hideCorner()
            if (!exceptedInFront) nudges.forEach { OverlayManager.apply(it) }
            // CONTRACT §5.15 (proposed): a receipt for each alert raised here, as the web does in the foreground
            // (makeReceipt); kept until the web saved it (getPendingReceipts / ackReceipts). Numbers only.
            if (!exceptedInFront) {
                val rs = events.mapNotNull { Receipt.make(it, state) }
                if (rs.isNotEmpty()) runCatching { EyePrefs(this).receipts().let { s -> rs.forEach(s::add) } }
                    .onFailure { Log.w(TAG, "receipt not kept: ${it.javaClass.simpleName}") }
            }
        }
    }

    // ---- transition schedule (every minute) ----

    /** Main thread: setSchedule changed the times or a switch — apply it now instead of at the next minute. */
    fun checkScheduleNow() = checkSchedule()

    private fun checkSchedule() {
        val prefs = EyePrefs(this)
        val studyAt = prefs.studyAt
        val sleepAt = prefs.sleepAt
        if (studyAt == null || sleepAt == null) return
        val nowMs = System.currentTimeMillis()
        // same rule as the web: high load = reliable visual load >= 70
        val st = lastState
        val highLoad = st != null && st.reliable && st.visualLoad >= 70
        val phase = Transition.phase(
            nowMs, studyAt, sleepAt, highLoad = highLoad, handled = prefs.handledTransitions(nowMs),
            studyOn = prefs.studyOn, sleepOn = prefs.sleepOn, // switched-off transitions never warn / dim / lock
        )
        val phaseName = phase.javaClass.simpleName
        if (phaseName != lastPhaseName) Log.i(TAG, "schedule phase=$phaseName") // every 5 s now: log changes only
        lastPhaseName = phaseName
        when (phase) {
            is Transition.Phase.Warn -> {
                undimIfOurs()
                remindAtStage(phase.kind, phase.at, phase.msLeft)
            }
            is Transition.Phase.Dim -> {
                scheduleDimmed = true
                OverlayManager.dim(phase.level)
                remindAtStage(phase.kind, phase.at, phase.msLeft) // the 5-minute line comes with the dimming
            }
            is Transition.Phase.Due -> {
                dueAt = phase.at
                if (lockedAt != phase.at) {
                    lockedAt = phase.at
                    OverlayManager.dim(Transition.Config().maxDim)
                    scheduleDimmed = true
                    OverlayManager.lock(phase.kind)
                }
            }
            Transition.Phase.Idle -> {
                dueAt = null
                undimIfOurs()
            }
        }
    }

    private fun undimIfOurs() {
        if (scheduleDimmed && !OverlayManager.isLocked) {
            scheduleDimmed = false
            OverlayManager.dim(0.0)
        }
    }

    /**
     * Reminders at 30 / 15 / 10 / 5 minutes before (Menna 2026-11-23, same as TransitionGate.tsx): each stage once
     * per transition. The schedule is checked every minute, so a stage is said at most ~1 min late.
     */
    private fun remindAtStage(kind: String, at: Long, msLeft: Long) {
        val stage = AlertLines.reminderStage(msLeft) ?: return // more than 30 min left (high load starts at 45)
        val key = "$kind:$at:$stage"
        if (remindedStage == key) return
        remindedStage = key
        remind(kind, msLeft, AlertLines.stageId(kind, stage))
    }

    /** Gentle reminder (the web shows a bar); a normal notification, not an overlay. */
    private fun remind(kind: String, msLeft: Long, clipId: String) {
        val girl = EyePrefs(this).childIsGirl
        val n = NotificationCompat.Builder(this, REMINDER_CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_lock_idle_alarm)
            .setContentTitle("لوكا بتفكّرك")
            .setContentText(AlertLines.lineFor(clipId, girl) ?: AlertContent.reminder(kind, Transition.minutesLeft(msLeft), girl))
            .setAutoCancel(true)
            .setContentIntent(openAppIntent())
            .build()
        try {
            NotificationManagerCompat.from(this).notify(REMINDER_ID, n)
        } catch (e: SecurityException) {
            Log.w(TAG, "reminder not shown: notification permission missing")
        }
        // spoken too (a 6-year-old may not read it); in the foreground the web page speaks for itself
        if (!OverlayManager.appInForeground) VoicePlayer.play(clipId)
    }

    private fun dayKey(ms: Long): String = java.text.SimpleDateFormat("yyyy-MM-dd", Locale.US).format(java.util.Date(ms))

    /** Right PIN (web or overlay): this transition is over; the schedule skips it from now on. */
    fun onUnlocked() {
        val at = dueAt ?: lockedAt ?: return
        EyePrefs(this).addHandledTransition(at, System.currentTimeMillis())
        scheduleDimmed = false
    }

    override fun onDestroy() {
        started = false
        sensorManager?.unregisterListener(sensorListener)
        OverlayManager.onHintLineStarted = null
        OverlayManager.onHintLineEnded = null
        battery?.let { EyePrefs(this).eyeBattery = it.stored() }
        if (EyeBus.service === this) EyeBus.service = null
        signalLog?.close()
        signalLog = null
        synchronized(lock) { calibration }?.let { c -> finishCalibration(c, timedOut = true) }
        if (debugReceiverOn) runCatching { unregisterReceiver(debugReceiver) }
        mainHandler.removeCallbacksAndMessages(null)
        cameraProvider?.unbindAll()
        super.onDestroy()
        analysisExecutor.execute {
            landmarker?.close()
            landmarker = null
            brightnessByTs.clear()
        }
        analysisExecutor.shutdown()
        Log.i(TAG, "service stopped")
    }
}

/** T0 log folder: <external app files>/signal_log (adb pull /sdcard/Android/data/com.looka.app/files/signal_log). */
fun signalLogDir(ctx: android.content.Context): java.io.File =
    java.io.File(ctx.getExternalFilesDir(null) ?: ctx.filesDir, "signal_log")


