package com.looka.app.eye

/**
 * Counting rule of CnnBlinkDetector (hysteresis): closed when score >= closeThreshold, open again when
 * score < openThreshold; a blink = a closed run of minRunFrames..maxRunFrames frames.
 */
data class BlinkCountRule(
    val closeThreshold: Float,
    val openThreshold: Float,
    val minRunFrames: Int,
    val maxRunFrames: Int = 15, // at 15 fps = 1 s
) {
    init {
        require(openThreshold > 0f && openThreshold <= closeThreshold && closeThreshold < 1f) {
            "count rule thresholds open $openThreshold / close $closeThreshold"
        }
        require(minRunFrames in 1..maxRunFrames) { "count rule runs $minRunFrames..$maxRunFrames" }
    }

    override fun toString() = "$closeThreshold/$openThreshold/min $minRunFrames"

    companion object {
        /**
         * Tuned for the k5 model (rate15-002 fold rule, checked on the A36 in a36-002). Used for every model whose
         * .json has no "count_rule" — including k9 for now: to re-check on the A36 recordings.
         */
        val K5_TUNED = BlinkCountRule(0.45f, 0.36f, 2, 15)
    }
}

/**
 * The blink models in assets. k9 = the debug shadow / debug-switch model, k5 = old comparison, v2 = our student of
 * Blink v2: its files exist only after it was exported, and it becomes the MAIN detector only when its .json says
 * "approved_for_main": true (BlinkDetectors.plan).
 */
enum class BlinkModelChoice(val id: String, val tflite: String, val json: String) {
    K9("k9", "blink_k9.tflite", "blink_k9.json"), // t2-s9-a07-seed1 (export-k9-001)
    K5("k5", "blink_k5.tflite", "blink_k5.json"), // mpb-cnn-k5-001 (export-001)
    V2("v2", "blink_v2.tflite", "blink_v2.json"); // Blink v2 student (assets are added when it is exported)

    companion object {
        val DEFAULT = K9

        /** "k5" / "k9" / "v2" (any case); missing or unknown -> the default (k9). */
        fun parse(s: String?): BlinkModelChoice {
            val key = s?.trim()?.lowercase() ?: return DEFAULT
            return values().firstOrNull { it.id == key } ?: DEFAULT
        }
    }
}

/**
 * What the app takes from a blink model's .json (ml/blink/export_tflite.py, ml/notebooks/export_tflite_colab.py):
 * k ("temporal_k"), the input shape ("input.shape" = [1, 2k, 36, 60]), the frame threshold ("threshold", best F1 on
 * MPEblink val), the decision delay ("decision_delay_frames" = k / 2) and an optional "count_rule"
 * {"close", "open", "min_run", "max_run"}. Missing count-rule fields come from BlinkCountRule.K5_TUNED.
 * "approved_for_main" (default false, must be the JSON value true) is set by the AI side after the model beat the
 * blendshape detector on val (rate MAE and event F1); only then may it drive the EyeState (BlinkDetectors.plan).
 * The frame threshold is kept for the log; counting uses the hysteresis rule.
 */
class BlinkModelMeta private constructor(
    val id: String,
    val k: Int,
    val inputShape: List<Int>,
    val threshold: Float,
    val decisionDelayFrames: Int,
    val rule: BlinkCountRule,
    /** true when at least one count-rule field came from the .json. */
    val ruleFromJson: Boolean,
    /** .json "approved_for_main": true. Without it the model is never the main detector. */
    val approvedForMain: Boolean,
) {
    val inputFloats: Int get() = inputShape.fold(1) { a, b -> a * b }

    override fun toString() =
        "$id (k $k, input ${inputShape.joinToString("x")}, threshold ${"%.4f".format(java.util.Locale.US, threshold)}, " +
            "delay $decisionDelayFrames, rule $rule ${if (ruleFromJson) "from json" else "k5-tuned"})"

    companion object {
        /** Checks the values read from the .json; throws IllegalArgumentException when they do not fit the app. */
        fun of(
            id: String,
            k: Int,
            inputShape: List<Int>,
            threshold: Double,
            decisionDelayFrames: Int? = null,
            close: Double? = null,
            open: Double? = null,
            minRun: Int? = null,
            maxRun: Int? = null,
            approvedForMain: Boolean = false,
        ): BlinkModelMeta {
            require(k >= 1 && k % 2 == 1) { "temporal_k $k: must be odd (centred window)" }
            val expected = listOf(1, 2 * k, EyeCrop.PATCH_H, EyeCrop.PATCH_W)
            require(inputShape == expected) { "input shape ${inputShape.joinToString("x")}, expected ${expected.joinToString("x")}" }
            require(threshold > 0.0 && threshold < 1.0) { "threshold $threshold" }
            val delay = decisionDelayFrames ?: (k / 2)
            require(delay == k / 2) { "decision_delay_frames $delay, expected ${k / 2} for k $k" }
            val d = BlinkCountRule.K5_TUNED
            val rule = BlinkCountRule(
                close?.toFloat() ?: d.closeThreshold,
                open?.toFloat() ?: d.openThreshold,
                minRun ?: d.minRunFrames,
                maxRun ?: d.maxRunFrames,
            )
            val fromJson = close != null || open != null || minRun != null || maxRun != null
            return BlinkModelMeta(id, k, inputShape, threshold.toFloat(), delay, rule, fromJson, approvedForMain)
        }
    }
}

/** A loaded model with the .json it came with. */
class LoadedBlinkModel(val model: BlinkModel, val meta: BlinkModelMeta)
