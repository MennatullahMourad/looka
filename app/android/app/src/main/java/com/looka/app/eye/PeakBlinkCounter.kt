package com.looka.app.eye

/**
 * Blink v2 "peak" counting rule, causal (same as ml/blink/counting_eval.py, family "peak", w = 1).
 *
 * x = p - median of the last [window] scores of this child (past + current). A blink is a region with x >= [threshold]
 * lasting [minFrames]..[maxFrames]; a region starting <= [refractoryFrames] frames after the previous one is merged
 * into it before the length check. So a blink is returned [refractoryFrames] + 1 frames after it ends.
 *
 * A lost face ([onMissing]) ends the current region but keeps the median history. [reset] is for a service restart.
 * [lookaheadFrames] is the model's L: p describes the frame L behind the newest one, so the caller must pass that
 * frame's stamp. Not thread safe.
 */
class PeakBlinkCounter(
    private val threshold: Double = 0.70,
    private val window: Int = 900,
    private val minFrames: Int = 2,
    private val maxFrames: Int = 15,
    private val refractoryFrames: Int = 2,
    val lookaheadFrames: Int = 0,
) {
    /** startStamp = stamp of the first frame of the blink; frames = its length (merged gaps included). */
    data class Blink(val startStamp: Long, val frames: Int)

    private val ring = DoubleArray(window) // scores in arrival order
    private val sorted = DoubleArray(window) // the same scores, ascending
    private var size = 0
    private var oldest = 0

    private var index = 0L // scored frames seen
    private var open = false // a region is waiting to be confirmed
    private var start = 0L
    private var end = 0L // exclusive
    private var startStamp = 0L

    /** One scored frame. Returns the blink this frame confirms, or null. */
    fun onFrame(stamp: Long, p: Float): Blink? {
        if (!p.isFinite()) return onMissing()
        val score = p.toDouble()
        addToHistory(score)
        val i = index++
        if (score - median() >= threshold) {
            if (!open) {
                open = true
                start = i
                startStamp = stamp
            }
            end = i + 1
            return null
        }
        return if (open && i + 1 - end > refractoryFrames) close() else null
    }

    /** A frame without a score (face lost, bad quality): the region cannot continue across it. */
    fun onMissing(): Blink? = if (open) close() else null

    fun reset() {
        size = 0
        oldest = 0
        index = 0
        open = false
    }

    private fun close(): Blink? {
        open = false
        val frames = end - start
        return if (frames in minFrames..maxFrames) Blink(startStamp, frames.toInt()) else null
    }

    /** O(window) array shifts per frame: 900 doubles at 15 fps is negligible on a phone. */
    private fun addToHistory(v: Double) {
        if (size == window) {
            val at = sorted.binarySearch(ring[oldest], 0, size)
            sorted.copyInto(sorted, at, at + 1, size)
            size--
        }
        val found = sorted.binarySearch(v, 0, size)
        val at = if (found >= 0) found else -found - 1
        sorted.copyInto(sorted, at + 1, at, size)
        sorted[at] = v
        size++
        ring[oldest] = v
        oldest = (oldest + 1) % window
    }

    private fun median(): Double = (sorted[(size - 1) / 2] + sorted[size / 2]) / 2
}
