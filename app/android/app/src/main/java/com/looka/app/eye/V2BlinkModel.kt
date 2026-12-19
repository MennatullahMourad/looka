package com.looka.app.eye

/**
 * Blink v2 split model: eye encoder (once per frame) + temporal head (once per output frame).
 *
 * Usage per frame with a face and both eye crops:
 *   addFrame(crops, feats) → prob? for the frame [lookahead] behind (stamp queue in the caller)
 * On run end (face lost / crop failed):
 *   endRun() → list of [lookahead] probs for the last frames; then call PeakBlinkCounter.onMissing()
 *
 * Warm-up: window slots before the run's first frame repeat that frame exactly (blink_v2.json warm_up).
 * This is validated in V2BlinkMeta.load() — a different string fails at load time, not silently.
 *
 * EyeEncoder / TemporalInfer are behind fun interfaces so JVM unit tests can inject fakes.
 * Real TFLite implementations live in V2TfliteModels.kt (loaded by EyeService in B3).
 *
 * Not thread-safe; call only from the MediaPipe result thread.
 * Device parity check: V2ParityCheck (debug builds, blink_v2_parity.json in debug assets).
 * Fixture: ml/common/fixtures/blink_v2_parity.json.
 */
class V2BlinkModel(
    private val eye:      EyeEncoder,
    private val temporal: TemporalInfer,
    val windowSize: Int = 32,
    val lookahead:  Int = 2,
    val embSize:    Int = 256,
    val featSize:   Int = 12,
) {
    fun interface EyeEncoder   { fun embed(crops: FloatArray): FloatArray }
    fun interface TemporalInfer { fun infer(emb: FloatArray, feats: FloatArray, avail: FloatArray): Float }

    private val embRing  = Array(windowSize) { FloatArray(embSize) }
    private val featRing = Array(windowSize) { FloatArray(featSize) }
    // avail is always [1f, 1f] for every frame in a run (run_breaks rule: a frame without crops / face ends the run)
    private var runLen   = 0
    private var lastEmb:  FloatArray? = null
    private var lastFeat: FloatArray? = null

    /**
     * Add one frame; returns a blink probability for the frame [lookahead] behind, or null while still
     * within the warm-up phase of the first [lookahead] frames of the run.
     */
    fun addFrame(crops: FloatArray, feats: FloatArray): Float? {
        val emb = eye.embed(crops)
        if (runLen == 0) {
            // warm-up: fill all window slots with the first frame (blink_v2.json warm_up)
            for (i in 0 until windowSize) { embRing[i] = emb.copyOf(); featRing[i] = feats.copyOf() }
        } else {
            val slot = runLen % windowSize
            embRing[slot] = emb
            featRing[slot] = feats.copyOf()
        }
        lastEmb = emb; lastFeat = feats.copyOf()
        runLen++
        return if (runLen > lookahead) infer(runLen - 1) else null
    }

    /**
     * End the current run: emit probs for the last [lookahead] frames by padding with the last frame,
     * then reset. Call PeakBlinkCounter.onMissing() after this.
     * Returns an empty list if the run had fewer than 1 frame.
     */
    fun endRun(): List<Float> {
        val le = lastEmb ?: return emptyList<Float>().also { reset() }
        val lf = lastFeat!!
        val out = mutableListOf<Float>()
        for (pad in 1..lookahead) {
            val slot = runLen % windowSize
            embRing[slot] = le
            featRing[slot] = lf
            runLen++
            out += infer(runLen - 1)
        }
        reset()
        return out
    }

    fun reset() { runLen = 0; lastEmb = null; lastFeat = null }

    private fun infer(i: Int): Float {
        // window: oldest first; for position w (0..windowSize-1), virtual frame index = max(0, i-windowSize+1+w)
        val embFlat  = FloatArray(windowSize * embSize)
        val featFlat = FloatArray(windowSize * featSize)
        val availFlat = FloatArray(windowSize * 2) { 1f }
        for (w in 0 until windowSize) {
            val virtual = (i - windowSize + 1 + w).coerceAtLeast(0)
            val slot    = virtual % windowSize
            embRing[slot].copyInto(embFlat,  w * embSize)
            featRing[slot].copyInto(featFlat, w * featSize)
        }
        return temporal.infer(embFlat, featFlat, availFlat)
    }
}

/**
 * Parsed and validated blink_v2.json header fields needed to construct V2BlinkModel and V2Features.
 * [load] throws [V2LoadException] (never catches silently) if any field is missing or unexpected,
 * including when [warm_up] does not equal [REQUIRED_WARM_UP].
 */
data class V2BlinkMeta(
    val warmUp:          String,
    val windowSize:      Int,
    val lookahead:       Int,
    val embSize:         Int,
    val featSize:        Int,
    val medianWindow:    Int,
    val mean:            FloatArray,
    val std:             FloatArray,
    val approvedForMain: Boolean = false,
) {
    companion object {
        /**
         * The only accepted value of blink_v2.json "warm_up". Any other value means a future change
         * to the training protocol that the app does not implement, and the model must refuse to load.
         */
        const val REQUIRED_WARM_UP =
            "the temporal model runs from the FIRST frame of a run, no zero filling: window slots older " +
            "than the run's first frame get that first frame again (its embedding, features and avail), " +
            "exactly as in training (student_v2.windows clips to the run). The probability for frame i " +
            "comes out when frame i + 2 arrives; the first output of a run is for its frame 0, when its " +
            "frame 2 arrives. When a run ends, training pads the newest side with the run's last frame, " +
            "so the last 2 frames can still be scored that way (recommended) or skipped"

        /**
         * Parse a blink_v2.json string and validate it.
         * Throws [V2LoadException] on any validation failure (unknown warm_up, missing key, bad shape).
         * Uses only Kotlin stdlib — no org.json (safe in both JVM unit tests and Android).
         */
        fun load(json: String): V2BlinkMeta {
            fun str(key: String): String =
                Regex(""""$key":\s*"((?:[^"\\]|\\.)*)"""").find(json)?.groupValues?.get(1)
                    ?: throw V2LoadException("blink_v2.json: missing \"$key\"")

            fun int(key: String): Int =
                Regex(""""$key":\s*(\d+)""").find(json)?.groupValues?.get(1)?.toInt()
                    ?: throw V2LoadException("blink_v2.json: missing \"$key\"")

            fun floatList(label: String, text: String): FloatArray {
                val nums = Regex("""[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?""").findAll(text)
                    .map { it.value.toFloat() }.toList()
                if (nums.isEmpty()) throw V2LoadException("blink_v2.json: empty $label")
                return nums.toFloatArray()
            }

            val warmUp = str("warm_up")
            if (warmUp != REQUIRED_WARM_UP)
                throw V2LoadException(
                    "blink_v2.json: unsupported warm_up mode — expected the \"repeat first frame\" " +
                    "protocol; got: \"${warmUp.take(60)}…\""
                )

            val windowSize = int("frames_per_window")
            val lookahead  = int("lookahead_frames")

            // embedding size from eye model output shape [1, E]
            val eyeOutputMatch = Regex(""""output":\s*"embedding \[1,\s*(\d+)\]""").find(json)
                ?: throw V2LoadException("blink_v2.json: missing eye model output embedding size")
            val embSize = eyeOutputMatch.groupValues[1].toInt()

            val featShape = Regex(""""feats"[\s\S]*?"shape":\s*\[\s*\d+\s*,\s*\d+\s*,\s*(\d+)\s*\]""")
                .find(json) ?: throw V2LoadException("blink_v2.json: missing temporal feats shape")
            val featSize = featShape.groupValues[1].toInt()

            // median window from counting rule baseline_window_frames (same value used for feats per the json)
            val medianWindow = Regex(""""baseline_window_frames":\s*(\d+)""").find(json)
                ?.groupValues?.get(1)?.toInt()
                ?: throw V2LoadException("blink_v2.json: missing baseline_window_frames")

            // mean / std from temporal_model.feats.standardise
            val stdBlock = Regex(""""standardise":\s*\{([\s\S]*?)\}""").find(json)
                ?: throw V2LoadException("blink_v2.json: missing standardise block")
            val stdText = stdBlock.groupValues[1]
            val meanText = Regex(""""mean":\s*\[([^\]]+)\]""").find(stdText)
                ?.groupValues?.get(1) ?: throw V2LoadException("blink_v2.json: missing mean")
            val stdvText = Regex(""""std":\s*\[([^\]]+)\]""").find(stdText)
                ?.groupValues?.get(1) ?: throw V2LoadException("blink_v2.json: missing std")

            val mean = floatList("mean", meanText)
            val std  = floatList("std",  stdvText)
            if (mean.size != featSize || std.size != featSize)
                throw V2LoadException("blink_v2.json: mean/std length ${mean.size}/${std.size} != featSize $featSize")

            val approvedForMain = Regex(""""approved_for_main":\s*(true|false)""").find(json)
                ?.groupValues?.get(1) == "true"

            return V2BlinkMeta(warmUp, windowSize, lookahead, embSize, featSize, medianWindow, mean, std, approvedForMain)
        }
    }
}

/** Thrown when blink_v2.json is missing, malformed, or has an unsupported protocol field. */
class V2LoadException(message: String) : Exception(message)
