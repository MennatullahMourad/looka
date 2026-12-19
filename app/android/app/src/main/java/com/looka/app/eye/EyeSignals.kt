package com.looka.app.eye

import kotlin.math.roundToInt

/**
 * Per-frame observations -> one EyeState per second (plain Kotlin, unit-tested). Not thread-safe:
 * the service calls it under one lock. Only numbers live here — never frames, landmarks or blendshapes
 * beyond the current frame.
 */
class EyeSignals(blink: BlinkDetector = BlendshapeBlinkDetector()) {

    /** One analysed frame. `elapsedMs` = ms since the service started (monotonic). */
    data class Frame(
        val elapsedMs: Long,
        val brightness: Double,
        val faceFound: Boolean,
        val headAngleDeg: Double?,
        val irisPx: Double?,
        val eyeBlinkLeft: Float,
        val eyeBlinkRight: Float,
        val patches: EyeCrop.Patches? = null,       // eye patches for the CNN (in memory only)
        // T0 log only (numbers, never saved with any image)
        val squintL: Float = 0f,
        val squintR: Float = 0f,
        val pitchDeg: Double? = null,
        val yawDeg: Double? = null,
        val landmarksPx: Array<FloatArray>? = null, // pixel coords for v2; null when v2 is not running
        val matrix: FloatArray? = null,             // 4×4 facial transformation for v2; null when absent
    )

    /** One counted CNN blink for the LOOKA_EYE log (numbers only); drained by the service each second. */
    data class BlinkLog(val elapsedMs: Long, val info: CnnBlinkDetector.BlinkInfo, val headAngleDeg: Double?, val headPitchDeg: Double?)

    private val blinkLogs = mutableListOf<BlinkLog>()

    /** Counted CNN blinks since the last call, then cleared. */
    fun takeBlinkLogs(): List<BlinkLog> = blinkLogs.toList().also { blinkLogs.clear() }

    /** What happened on one frame, for the T0 signal log. */
    data class FrameOutcome(
        val reliable: Boolean,
        val reason: String?,
        val blink: Boolean,
        val shadowBlink: Boolean,
        val eyesClosed: Boolean,
        /** the MAIN detector's model score (null when the main detector is blendshape) */
        val cnnScore: Float?,
        /** the score of the k9 / v2 model on this frame, whether it is main or shadow (null when it is not running) */
        val k9Score: Float? = null,
        val v2Score: Float? = null,
    )

    /** The detector whose blinks drive the EyeState (blink rate, baseline, staring). */
    var blink: BlinkDetector = blink
        private set

    /**
     * Optional second detector fed the same reliable frames, only counted (never used for the EyeState),
     * so the A36 test can compare the CNN and the blendshape detector on the same session.
     */
    var shadow: BlinkDetector? = null
        private set

    /** Blinks counted since the service started, by the main and the shadow detector (for the log line). */
    var blinksTotal = 0
        private set
    var shadowBlinksTotal = 0
        private set

    /** Swap detectors (model loaded / debug switch). Resets both so no window spans the switch. */
    fun setDetectors(main: BlinkDetector, shadow: BlinkDetector?) {
        blink = main
        this.shadow = shadow
        main.reset()
        shadow?.reset()
    }

    /** Pixel focal length of the analysis image (from CameraCharacteristics), null if unknown. */
    var focalPx: Double? = null
    /** Child's own iris scale from calibrate(), null = not calibrated. */
    var irisScalePxCm: Double? = null

    // frames of the current second
    private var frames = 0
    private var reliableFrames = 0
    private var darkFrames = 0
    private val reasons = mutableMapOf<String, Int>()
    private val irisThisSecond = mutableListOf<Double>()
    /** Latest reliable iris px, for calibrate(). */
    var lastReliableIrisPx: Double? = null
        private set

    // blinks and reliable time
    private val blinkTimesMs = ArrayDeque<Long>()
    private val reliableSeconds = ArrayDeque<Long>() // elapsedMs of each reliable tick
    private var reliableSecTotal = 0
    private var baselineBlinks = 0
    private var baselinePerMin: Double? = null // this session's first reliable minute (fallback)

    /** Stage A (eye load v2): the child's own baseline over days; set by the service for the current detector. */
    var childBaseline: ChildBaseline? = null
    private var blinksThisSecond = 0
    private var baselineMinuteAdded = false

    /** True once after the child baseline gained a minute (the service saves it). */
    fun takeBaselineMinuteAdded(): Boolean = baselineMinuteAdded.also { baselineMinuteAdded = false }

    /** stage B, shadow mode only (MinuteNovelty): the minute that just finished, for the signal log */
    var novelty: MinuteNovelty? = null
    private var noveltyMinute: MinuteNovelty.Minute? = null
    fun takeNoveltyMinute(): MinuteNovelty.Minute? = noveltyMinute.also { noveltyMinute = null }
    private var staringSinceMs: Long? = null // null while not reliable

    // analysis frame rate over the last 10 s: (elapsedMs, frames, duration ms) per tick
    private val fpsTicks = ArrayDeque<Triple<Long, Int, Long>>()
    private var lastTickMs = 0L

    /** Analysed frames per second over the last FPS_WINDOW_MS (all frames, reliable or not). */
    /**
     * After an eyes_tired alert (Menna, 2026-11-23): the blink-rate window starts again from empty, so the minutes
     * before the rest no longer count (60 s and 5 min rates). The session baseline and the blink totals stay.
     */
    fun resetBlinkWindow() {
        blinkTimesMs.clear()
        reliableSeconds.clear()
        blinkRateWindowPerMin = null
    }

    /** Blink rate over the last 5 min of reliable seconds, for the low_blink decision only (null = not sure). */
    var blinkRateWindowPerMin: Double? = null
        private set

    var analysisFps = 0.0
        private set

    companion object {
        /**
         * Decision 2026-11-21 "Blink counting in the app", from experiment thin-001: below 10 fps every counting
         * method gets worse and the chosen rules move, so the blink rate is 'not sure' (null) -> no low_blink /
         * eyes_tired from it. Distance / too_close are not affected.
         */
        const val MIN_BLINK_FPS = 10.0
        const val FPS_WINDOW_MS = 10_000L
    }

    // eyes_closed_ok for in-story "close your eyes" breaks (separate from the blink counter)
    private val eyesClosedWatch = EyesClosedWatch()
    private var eyesClosedPending = false

    /** True once after eyes_closed_ok fired (both eyes closed >= 3 s); the service sends the event. */
    fun takeEyesClosed(): Boolean = eyesClosedPending.also { eyesClosedPending = false }

    fun onFrame(f: Frame): FrameOutcome {
        frames++
        val q = QualityGuard.check(f.brightness, f.faceFound, f.headAngleDeg)
        if (eyesClosedWatch.onFrame(f.elapsedMs, q.reliable, f.eyeBlinkLeft, f.eyeBlinkRight)) eyesClosedPending = true
        if (f.brightness < QualityGuard.DARK_MEAN) darkFrames++
        if (!q.reliable) {
            reasons.merge(q.reason!!, 1, Int::plus)
            blink.reset()
            shadow?.reset()
            staringSinceMs = null
            lastReliableIrisPx = null
            return FrameOutcome(false, q.reason, blink = false, shadowBlink = false, eyesClosed = false, cnnScore = null)
        }
        reliableFrames++
        f.irisPx?.let { irisThisSecond += it; lastReliableIrisPx = it }
        if (staringSinceMs == null) staringSinceMs = f.elapsedMs
        val bf = BlinkFrame(f.elapsedMs, f.eyeBlinkLeft, f.eyeBlinkRight, f.patches, f.landmarksPx, f.matrix)
        val shadowBlink = shadow?.update(bf) == true
        if (shadowBlink) shadowBlinksTotal++
        val mainBlink = blink.update(bf)
        if (mainBlink) {
            blinksTotal++
            blinksThisSecond++
            (blink as? CnnBlinkDetector)?.lastBlink?.let {
                if (blinkLogs.size < 50) blinkLogs += BlinkLog(f.elapsedMs, it, f.headAngleDeg, f.pitchDeg)
            }
            blinkTimesMs.addLast(f.elapsedMs)
            staringSinceMs = f.elapsedMs
            if (baselinePerMin == null) baselineBlinks++
        }
        if (blink.eyesClosed) staringSinceMs = f.elapsedMs
        return FrameOutcome(
            true, null, mainBlink, shadowBlink, blink.eyesClosed,
            (blink as? CnnBlinkDetector)?.lastScore,
            k9Score = modelScore("k9"), v2Score = modelScore("v2"),
        )
    }

    /** The last score of the CNN with this model id, as main or shadow detector; null when it is not running. */
    private fun modelScore(id: String): Float? =
        listOf(blink, shadow).firstNotNullOfOrNull { d -> (d as? CnnBlinkDetector)?.takeIf { it.modelId == id }?.lastScore }

    /** Called once per second. `unixMs` = wall clock for EyeState.t. */
    fun tick(unixMs: Long, elapsedMs: Long): EyeState {
        // more than half of this second's frames must pass the quality guard
        val reliable = frames > 0 && reliableFrames * 2 > frames
        val reason = when {
            reliable -> null
            frames == 0 -> "no_face" // camera gave nothing this second
            else -> reasons.maxByOrNull { it.value }?.key ?: "no_face"
        }
        val lighting = if (frames > 0 && darkFrames * 2 > frames) "dark" else "ok"

        val distance = if (reliable && irisThisSecond.isNotEmpty()) {
            val iris = irisThisSecond.sorted()[irisThisSecond.size / 2]
            val scale = irisScalePxCm
            val focal = focalPx
            when {
                scale != null -> round1(Distance.fromScale(scale, iris))
                focal != null -> round1(Distance.fromFocal(focal, iris))
                else -> null
            }
        } else null

        // analysis fps over the last 10 s (thin-001: the blink rate is not trusted below 10 fps)
        fpsTicks.addLast(Triple(elapsedMs, frames, (elapsedMs - lastTickMs).coerceAtLeast(1)))
        lastTickMs = elapsedMs
        while (fpsTicks.isNotEmpty() && fpsTicks.first().first <= elapsedMs - FPS_WINDOW_MS) fpsTicks.removeFirst()
        analysisFps = fpsTicks.sumOf { it.second } * 1000.0 / fpsTicks.sumOf { it.third }
        val fpsOk = analysisFps >= MIN_BLINK_FPS

        if (reliable) {
            reliableSeconds.addLast(elapsedMs)
            reliableSecTotal++
            // baseline = blinks during the first 60 reliable seconds of the session; not set while the
            // frame rate is too low to trust a count (it is then set at the first second with fps >= 10)
            if (baselinePerMin == null && reliableSecTotal >= 60 && fpsOk) baselinePerMin = baselineBlinks.toDouble()
        }
        // stage A: one second into the child's own baseline (trusted = reliable and fps high enough to count)
        if (childBaseline?.onSecond(reliable && fpsOk, blinksThisSecond) == true) baselineMinuteAdded = true
        novelty?.onSecond(reliable && fpsOk, blinksThisSecond, distance)?.let { noveltyMinute = it }
        blinksThisSecond = 0
        // keep 5 min of blinks / reliable seconds (low_blink window, decision 2026-11-22)
        val keepMs = (DecisionEngine.LowBlinkRule.WINDOW_SEC * 1000).toLong()
        while (reliableSeconds.isNotEmpty() && reliableSeconds.first() <= elapsedMs - keepMs) reliableSeconds.removeFirst()
        while (blinkTimesMs.isNotEmpty() && blinkTimesMs.first() <= elapsedMs - keepMs) blinkTimesMs.removeFirst()
        // rolling 60 s rate (EyeState, CONTRACT §1) over the reliable seconds only; needs >= 10 of them and >= 10 fps
        val windowSec = reliableSeconds.count { it > elapsedMs - 60_000 }
        val blinks60 = blinkTimesMs.count { it > elapsedMs - 60_000 }
        val rate = if (reliable && windowSec >= 10 && fpsOk) round1(blinks60 * 60.0 / windowSec) else null
        // rolling 5 min rate for low_blink only (not in EyeState); needs >= 60 reliable seconds (our choice) and >= 10 fps
        val window5 = reliableSeconds.size
        blinkRateWindowPerMin = if (reliable && window5 >= 60 && fpsOk) round1(blinkTimesMs.size * 60.0 / window5) else null

        val staring = staringSinceMs
        val staringSec = if (reliable && staring != null) ((elapsedMs - staring) / 1000).toInt() else 0
        val elapsedSec = elapsedMs / 1000.0

        frames = 0
        reliableFrames = 0
        darkFrames = 0
        reasons.clear()
        irisThisSecond.clear()

        val calibrated = irisScalePxCm != null // the service keeps it equal to EyePrefs.irisScalePxCm
        return EyeState(
            t = unixMs,
            reliable = reliable,
            // a state only exists while the service runs, so "monitoring_blocked" never comes from here
            confidence = confidenceOf(running = true, reliable = reliable, distanceCalibrated = calibrated),
            distanceCalibrated = calibrated,
            reason = reason,
            distanceCm = distance,
            blinkRatePerMin = rate,
            blinkBaselinePerMin = childBaseline?.perMin ?: baselinePerMin, // the child's own once known (stage A)
            staringSec = staringSec,
            posture = "unknown",
            lighting = lighting,
            sessionMin = round1(elapsedSec / 60),
            // PLACEHOLDER: same simple formula as the mock (engine.ts); the real daily visual-load index is not designed yet
            visualLoad = minOf(100, (10 + elapsedSec / 30).roundToInt()),
        )
    }
}
