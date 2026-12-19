package com.looka.app.eye

/**
 * The blink model behind a small interface (LiteRT on the phone, a fake in unit tests).
 * `input` = float32 [1, 2k, 36, 60] flattened: frames oldest..newest, each [left, right], raw gray 0..255.
 * Returns the calibrated blink score 0..1 (z-score + CNN + calibrated sigmoid are inside the .tflite,
 * ml/blink/export_tflite.py).
 */
fun interface BlinkModel {
    fun score(input: FloatArray): Float
}

/**
 * Our blink CNN as a BlinkDetector: k9 = t2-s9-a07-seed1 (default, export-k9-001) or k5 = mpb-cnn-k5-001
 * (export-001), both trained on MPEblink. k and the counting rule come from the model's .json (from()).
 * - Ring buffer of the last k frames' patches of the SAME face run. It is cleared when the face is lost /
 *   not reliable (EyeSignals calls reset()), when the crop failed or a box leaves the frame (`inside` = false),
 *   or when frames are more than maxGapMs apart — never a window across a gap (like neighbor_index in training).
 * - The window t-(k-1)..t is the centred window of frame t-k/2, so each score is k/2 frames late (k5: 2, k9: 4).
 * - Counting rule with hysteresis: closed when score >= closeThreshold, open again when score < openThreshold.
 *   A blink = a closed run of minRunFrames..maxRunFrames frames followed by an open frame, counted once at its
 *   end; a longer closure (eyes shut on purpose) is not a blink.
 * Main detector only when its .json says approved_for_main (BlinkDetectors.plan); k9 / k5 run as a debug shadow or
 * behind the debug switch (the app counts with BlendshapeBlinkDetector): rule 0.45 / 0.36 / min 2 is
 * one of the two fold rules of rate15-002 for k5 (the other fold chose 0.70 / 0.42 / 2 — not stable); held-out rate
 * MAE 9.61 blinks/min vs 5.66 for the blendshape rule. Used for k9 too until re-checked on the A36 recordings.
 * NOT validated on a phone camera or on children.
 */
class CnnBlinkDetector(
    private val model: BlinkModel,
    private val closeThreshold: Float = BlinkCountRule.K5_TUNED.closeThreshold,
    private val openThreshold: Float = BlinkCountRule.K5_TUNED.openThreshold,
    private val minRunFrames: Int = BlinkCountRule.K5_TUNED.minRunFrames,
    private val maxRunFrames: Int = BlinkCountRule.K5_TUNED.maxRunFrames,
    val k: Int = 5,
    private val maxGapMs: Long = 250L, // > 3 frames missing at 15 fps -> new run
    /** "k9" / "k5": which model, for the log lines and the per-model baseline key. */
    val modelId: String = "k5",
) : BlinkDetector {
    // same name for both models, so the T0 log columns and values stay the same; the model is in the startup log
    override val name = "cnn"

    private val ring = ArrayDeque<EyeCrop.Patches>()
    private val blendRing = ArrayDeque<Pair<Float, Float>>() // eyeBlinkLeft/Right of the same frames (for the log)
    private var lastT: Long? = null
    private var closedRun = 0

    /** One counted blink, numbers only (A36 review, Menna 2026-11-24). Scores belong to the window's centre frame. */
    data class BlinkInfo(val peakScore: Float, val closedFrames: Int, val blendLeft: Float, val blendRight: Float)

    /** Set when update() returns true: the deepest point of that blink; null otherwise. */
    var lastBlink: BlinkInfo? = null
        private set
    private var runPeak = 0f
    private var runPeakBlend = 0f to 0f

    /** Model time per inference (ms) since the last drain, for the 1 s log line. */
    private val inferMs = mutableListOf<Double>()

    override val eyesClosed: Boolean get() = closedRun > 0

    override var lastScore: Float? = null
        private set

    override fun update(frame: BlinkFrame): Boolean {
        val p = frame.patches
        if (p == null || !p.inside) {
            reset()
            return false
        }
        val last = lastT
        if (last != null && frame.tMs - last > maxGapMs) reset()
        lastT = frame.tMs
        ring.addLast(p)
        blendRing.addLast(frame.eyeBlinkLeft to frame.eyeBlinkRight)
        if (ring.size > k) ring.removeFirst()
        if (blendRing.size > k) blendRing.removeFirst()
        if (ring.size < k) return false
        val input = buildInput(ring)
        val t0 = System.nanoTime()
        val score = model.score(input)
        lastScore = score
        inferMs += (System.nanoTime() - t0) / 1e6
        return onScore(score, blendRing.elementAt(k / 2))
    }

    /** Closed-run logic with hysteresis on one score; returns true when a blink ends on this score. */
    fun onScore(score: Float, blend: Pair<Float, Float> = 0f to 0f): Boolean {
        lastBlink = null
        if (closedRun == 0) {
            if (score >= closeThreshold) {
                closedRun = 1
                runPeak = score
                runPeakBlend = blend
            }
            return false
        }
        if (score >= openThreshold) {
            closedRun++
            if (score > runPeak) {
                runPeak = score
                runPeakBlend = blend
            }
            return false
        }
        val run = closedRun
        closedRun = 0
        val counted = run in minRunFrames..maxRunFrames
        if (counted) lastBlink = BlinkInfo(runPeak, run, runPeakBlend.first, runPeakBlend.second)
        return counted
    }

    override fun reset() {
        lastScore = null
        ring.clear()
        blendRing.clear()
        lastBlink = null
        lastT = null
        closedRun = 0
    }

    /** Number of frames in the current run's window buffer (for tests). */
    val bufferedFrames: Int get() = ring.size

    /** Median model time (ms) of the calls since the last drain, or null if none; clears the list. */
    fun drainInferMs(): Double? {
        if (inferMs.isEmpty()) return null
        val s = inferMs.sorted()
        inferMs.clear()
        return s[s.size / 2]
    }

    companion object {
        private const val PATCH = EyeCrop.PATCH_W * EyeCrop.PATCH_H

        /** The detector for a loaded model: k and the count rule from its .json. */
        fun from(model: BlinkModel, meta: BlinkModelMeta) = CnnBlinkDetector(
            model,
            closeThreshold = meta.rule.closeThreshold,
            openThreshold = meta.rule.openThreshold,
            minRunFrames = meta.rule.minRunFrames,
            maxRunFrames = meta.rule.maxRunFrames,
            k = meta.k,
            modelId = meta.id,
        )

        /** [frame0.left, frame0.right, frame1.left, ...] = channels oldest..newest, each [left, right]. */
        fun buildInput(frames: Collection<EyeCrop.Patches>): FloatArray {
            val out = FloatArray(frames.size * 2 * PATCH)
            var c = 0
            for (f in frames) {
                System.arraycopy(f.left, 0, out, c * PATCH, PATCH); c++
                System.arraycopy(f.right, 0, out, c * PATCH, PATCH); c++
            }
            return out
        }
    }
}

/**
 * Picks the main and the shadow detector of the service (decision 2026-12-11, Menna):
 *  - main = blendshape (decision 2026-11-21) unless assets/blink_v2.tflite + blink_v2.json exist AND the .json says
 *    "approved_for_main": true; then v2 is the main detector in every build type. Never k9 / k5 as main by default.
 *  - shadow = k9 on the same frames, debug builds only, whenever the main detector is not k9 (no adb broadcast needed).
 *  - the debug receiver's stored choice (DEBUG_BLINK) still overrides, in debug builds only.
 *  - no silent fallback: every model that fails to load is named in `Plan.fallback` (logged by the service and shown
 *    read-only in Lab through getSignalLogInfo).
 */
object BlinkDetectors {
    /** What the DEBUG_BLINK receiver stored: cnn = true -> `model` is the MAIN detector, false -> blendshape main. */
    class Override(val cnn: Boolean, val model: BlinkModelChoice)

    class Plan(
        val main: BlinkDetector,
        val mainId: String,
        val shadow: BlinkDetector?,
        val shadowId: String?,
        /** Why a model that should run does not (load failure / file missing); null when nothing went wrong. */
        val fallback: String?,
        val note: String,
    ) {
        fun logLine() = "blink detector: main=$mainId shadow=${shadowId ?: "-"} fallback=${fallback ?: "-"} ($note)"
    }

    /**
     * `load` returns the model + its .json, or throws / returns null when it is missing. It is called only for the
     * models the plan needs (v2 only when its assets exist; k9 only in debug builds).
     */
    fun plan(
        debug: Boolean,
        debugSwitch: Override?,
        v2Present: Boolean,
        load: (BlinkModelChoice) -> LoadedBlinkModel?,
    ): Plan {
        val failures = mutableListOf<String>()
        fun tryLoad(choice: BlinkModelChoice): LoadedBlinkModel? = try {
            load(choice) ?: run { failures += "${choice.id} model missing"; null }
        } catch (e: Throwable) {
            failures += "${choice.id} not loaded (${e.javaClass.simpleName}: ${e.message})"
            null
        }

        var main: BlinkDetector = BlendshapeBlinkDetector()
        var mainId = "blendshape"
        val note: String
        when {
            debug && debugSwitch != null && debugSwitch.cnn -> {
                val m = tryLoad(debugSwitch.model)
                if (m != null) {
                    main = CnnBlinkDetector.from(m.model, m.meta)
                    mainId = m.meta.id
                }
                note = "debug switch: ${debugSwitch.model.id} main"
            }
            debug && debugSwitch != null -> note = "debug switch: blendshape main"
            v2Present -> {
                val m = tryLoad(BlinkModelChoice.V2)
                if (m != null && m.meta.approvedForMain) {
                    main = CnnBlinkDetector.from(m.model, m.meta)
                    mainId = m.meta.id
                    note = "v2 approved_for_main"
                } else {
                    note = if (m != null) "v2 present, not approved_for_main: blendshape main" else "v2 failed: blendshape main"
                }
            }
            else -> note = "v2 assets absent: blendshape main"
        }

        var shadow: BlinkDetector? = null
        var shadowId: String? = null
        if (debug) {
            if (mainId == BlinkModelChoice.K9.id) { // k9 is already the main detector: compare it with blendshape
                shadow = BlendshapeBlinkDetector()
                shadowId = "blendshape"
            } else {
                tryLoad(BlinkModelChoice.K9)?.let {
                    shadow = CnnBlinkDetector.from(it.model, it.meta)
                    shadowId = it.meta.id
                }
            }
        }
        return Plan(main, mainId, shadow, shadowId, failures.joinToString("; ").ifEmpty { null }, note)
    }
}
