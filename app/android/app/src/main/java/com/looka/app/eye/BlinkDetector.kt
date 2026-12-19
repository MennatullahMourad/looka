package com.looka.app.eye

/**
 * Blink detector, per frame. Kept behind this small interface so our trained blink model (ml/blink/)
 * can replace the temporary blendshape detector without touching the rest of the service.
 */
interface BlinkDetector {
    /** Short name for the 1 s log line ("cnn" / "blendshape"). */
    val name: String

    /** One analysed frame with a reliable face. Returns true when a blink is complete on this frame. */
    fun update(frame: BlinkFrame): Boolean

    /** True while the eyes are closed (staring time does not grow then). */
    val eyesClosed: Boolean

    /** Called when the face is lost / not reliable, so a half-seen blink is not counted later. */
    fun reset()

    /** The model score of the last frame (CNN only), for the T0 log; null for the blendshape detector. */
    val lastScore: Float? get() = null
}

/** What a blink detector may use from one frame (numbers / patches in memory only, never saved or logged). */
class BlinkFrame(
    val tMs: Long,
    val eyeBlinkLeft: Float,
    val eyeBlinkRight: Float,
    val patches: EyeCrop.Patches? = null,       // null when the crop was not made (no CNN) or failed
    val landmarksPx: Array<FloatArray>? = null, // [478+][2] pixel coords; only when v2 is running
    val matrix: FloatArray? = null,             // 4×4 facial transformation, row-major; only when v2 is running
)

/**
 * The app's DEFAULT blink counter: mean(eyeBlinkLeft, eyeBlinkRight) MediaPipe blendshape score with a
 * hysteresis (close / open threshold), min closed run 1 frame, max closed time 1 s.
 *
 * Rule 0.30 / 0.18 / min 1 from experiment rate15-002 (PROJECT.md): counting rule chosen to minimise the
 * blinks-per-minute error on one half of the MPEblink val clips and reported on the other half (2-fold over
 * clips); the same rule won in both folds; held-out MAE 5.66 blinks/min (the old guessed 0.45 / 0.30: 8.46;
 * our CNN: 9.61). It replaces the guessed 0.45 / 0.30. Val only, adults in films at ~15 fps — NOT validated
 * on a phone front camera or on children yet (A36 check: count your own blinks for 60 s).
 *
 * A blink is counted when the eyes open again, and only if they were closed at most maxClosedMs
 * (a long closure = eyes shut on purpose, not a blink).
 */
class BlendshapeBlinkDetector(
    private val closeThreshold: Float = 0.30f, // score >= this -> eyes closed (rate15-002)
    private val openThreshold: Float = 0.18f,  // score < this -> eyes open again (hysteresis, rate15-002)
    private val maxClosedMs: Long = 1000L,
) : BlinkDetector {

    private var closed = false
    private var closedAt = 0L

    override val name = "blendshape"
    override val eyesClosed: Boolean get() = closed

    override fun update(frame: BlinkFrame): Boolean = update(frame.tMs, frame.eyeBlinkLeft, frame.eyeBlinkRight)

    fun update(tMs: Long, eyeBlinkLeft: Float, eyeBlinkRight: Float): Boolean {
        val score = (eyeBlinkLeft + eyeBlinkRight) / 2f
        if (!closed) {
            if (score >= closeThreshold) {
                closed = true
                closedAt = tMs
            }
            return false
        }
        if (score < openThreshold) {
            closed = false
            return tMs - closedAt <= maxClosedMs
        }
        return false
    }

    override fun reset() {
        closed = false
    }
}
