package com.looka.app.eye

/**
 * Blink v2 detector: wraps V2Features + V2BlinkModel + PeakBlinkCounter.
 * Implements BlinkDetector; must be called only from the MediaPipe result thread (not thread-safe).
 *
 * reset() = face lost: endRun() trailing probs → counter.onMissing(); features reset.
 * serviceRestart() = service restart only: reset() + counter.reset() (clears the median history too).
 *
 * Not thread-safe; call only from the MediaPipe result thread.
 */
class V2BlinkDetector(
    private val feat: V2Features,
    private val model: V2BlinkModel,
    private val counter: PeakBlinkCounter,
) : BlinkDetector {
    override val name = "v2"
    // v2 uses the peak rule — the detector itself does not track an open/closed state
    override val eyesClosed: Boolean get() = false

    // prob for the frame [lookahead] behind + its stamp; set by update(), null during warmup or after reset
    override var lastScore: Float? = null
        private set
    var lastProbTMs: Long? = null
        private set

    // trailing probs from endRun() on face loss; drained by EyeService for the CSV buffer
    private val _trailing = mutableListOf<Pair<Float, Long>>()
    fun takeTrailingResults(): List<Pair<Float, Long>> = _trailing.toList().also { _trailing.clear() }

    // ring of past tMs for frame-stamp tracking (holds at most lookahead + 1 entries while running)
    private val stampRing = ArrayDeque<Long>()

    // per-call inference latency (ms) for the per-second logcat; guarded by calling thread
    private val inferMsList = mutableListOf<Double>()
    fun drainInferMs(): Double? = if (inferMsList.isEmpty()) null else inferMsList.average().also { inferMsList.clear() }

    override fun update(frame: BlinkFrame): Boolean {
        val lm = frame.landmarksPx ?: return false
        val mat = frame.matrix ?: return false
        val crops = frame.patches?.normalized() ?: return false

        val t0 = System.nanoTime()
        val raw = V2Features.computeRaw(lm, frame.eyeBlinkLeft, frame.eyeBlinkRight, mat)
            ?: return false
        val feats = feat.addFrame(raw)
        stampRing.addLast(frame.tMs)
        val prob = model.addFrame(crops, feats)
        inferMsList += (System.nanoTime() - t0) / 1e6

        lastScore = prob
        if (prob != null) {
            // prob scores the frame that entered [lookahead] frames ago: oldest stamp in the ring
            val probTMs = if (stampRing.size > model.lookahead) stampRing.removeFirst()
                          else stampRing.firstOrNull() ?: frame.tMs
            lastProbTMs = probTMs
            return counter.onFrame(probTMs, prob) != null
        }
        lastProbTMs = null
        return false
    }

    /** Face lost: flush trailing probs via endRun(); reset features. Does NOT reset the counter's median history. */
    override fun reset() {
        _trailing.clear()
        val probs = model.endRun()
        for (prob in probs) {
            val tMs = if (stampRing.isNotEmpty()) stampRing.removeFirst() else (lastProbTMs ?: 0L)
            _trailing += prob to tMs
            counter.onFrame(tMs, prob)
        }
        counter.onMissing()
        feat.onMissing()
        stampRing.clear()
        lastScore = null
        lastProbTMs = null
        inferMsList.clear()
    }

    /** Service restart (not face loss): also clears the counter's median history and all state. */
    fun serviceRestart() {
        reset()
        counter.reset()
    }
}

private fun EyeCrop.Patches.normalized(): FloatArray {
    val n = EyeCrop.PATCH_W * EyeCrop.PATCH_H  // 60 * 36 = 2160
    return FloatArray(2 * n) { i -> if (i < n) left[i] / 255f else right[i - n] / 255f }
}
