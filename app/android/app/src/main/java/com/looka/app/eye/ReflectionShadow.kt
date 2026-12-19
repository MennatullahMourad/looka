package com.looka.app.eye

/**
 * Reflection rule as a SHADOW measurement (log only, debug builds only) — experiment refl-001 (PROJECT.md):
 * on MRL a big reflection = a few saturated pixels, and the simple rule beat the CNN (val PR-AUC 1.000 vs 0.999),
 * so the CNN is not exported. Same definition as ml/quality/train_reflection.py `bright_share`:
 * share of the 60 × 36 gray patch's pixels with value >= 240.
 * MRL's threshold (0.0042) comes from near-infrared lab images and says nothing about the A36's RGB camera
 * (white sclera / over-exposure can pass 240 too), so this is ONLY logged until it is measured on the A36:
 * it never changes `reliable` / `reason`, the EyeState or any event. Only the number leaves; never pixels.
 */
object ReflectionShadow {
    const val LEVEL = 240f

    /** Share of pixels >= level (bright_share). */
    fun brightShare(patch: FloatArray, level: Float = LEVEL): Double {
        if (patch.isEmpty()) return 0.0
        var n = 0
        for (v in patch) if (v >= level) n++
        return n.toDouble() / patch.size
    }

    /** One value per frame: the brighter eye (every MRL image was one eye). */
    fun frameValue(p: EyeCrop.Patches, level: Float = LEVEL): Double =
        maxOf(brightShare(p.left, level), brightShare(p.right, level))
}
