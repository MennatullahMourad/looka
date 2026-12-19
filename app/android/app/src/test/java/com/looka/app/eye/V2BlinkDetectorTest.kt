package com.looka.app.eye

import org.junit.Assert.*
import org.junit.Test

/**
 * JVM unit tests for V2BlinkDetector.
 * Uses fake EyeEncoder (identity: crops → FloatArray(256)) and TemporalInfer (always returns fixedProb).
 */
class V2BlinkDetectorTest {

    // Minimal landmark array: 478 points with plausible geometry for V2Features.computeRaw()
    private val LM = run {
        val lm = Array(478) { floatArrayOf(0f, 0f) }
        // EAR_LEFT: idx 362,385,387,263,373,380 — give non-degenerate width
        lm[362] = floatArrayOf(100f, 200f); lm[263] = floatArrayOf(140f, 200f) // p1,p4 width=40
        lm[385] = floatArrayOf(110f, 195f); lm[380] = floatArrayOf(110f, 205f) // p2,p6
        lm[387] = floatArrayOf(130f, 195f); lm[373] = floatArrayOf(130f, 205f) // p3,p5
        // EAR_RIGHT: idx 33,160,158,133,153,144
        lm[33]  = floatArrayOf(300f, 200f); lm[133] = floatArrayOf(340f, 200f)
        lm[160] = floatArrayOf(310f, 195f); lm[144] = floatArrayOf(310f, 205f)
        lm[158] = floatArrayOf(330f, 195f); lm[153] = floatArrayOf(330f, 205f)
        // IRIS_RIGHT: 469,471
        lm[469] = floatArrayOf(310f, 200f); lm[471] = floatArrayOf(330f, 200f)
        // IRIS_LEFT: 474,476
        lm[474] = floatArrayOf(110f, 200f); lm[476] = floatArrayOf(130f, 200f)
        lm
    }

    // Identity matrix (pitch=yaw=0)
    private val IDENTITY = FloatArray(16) { i -> if (i % 5 == 0) 1f else 0f }

    // Synthetic patches: 2×60×36 zeros
    private val PATCHES = EyeCrop.Patches(
        FloatArray(EyeCrop.PATCH_W * EyeCrop.PATCH_H),
        FloatArray(EyeCrop.PATCH_W * EyeCrop.PATCH_H),
        inside = true,
    )

    private fun makeDetector(fixedProb: Float, embSize: Int = 4, windowSize: Int = 4, lookahead: Int = 2): V2BlinkDetector {
        val enc = V2BlinkModel.EyeEncoder { FloatArray(embSize) }
        val inf = V2BlinkModel.TemporalInfer { _, _, _ -> fixedProb }
        val model = V2BlinkModel(enc, inf, windowSize, lookahead, embSize, 12)
        val mean = FloatArray(12); val std = FloatArray(12) { 1f }
        val feat = V2Features(mean, std, medianWindow = 10)
        val counter = PeakBlinkCounter(threshold = 0.5, window = 20, minFrames = 1, maxFrames = 10, refractoryFrames = 0, lookaheadFrames = lookahead)
        return V2BlinkDetector(feat, model, counter)
    }

    private fun makeFrame(tMs: Long) = BlinkFrame(tMs, 0f, 0f, PATCHES, LM, IDENTITY)

    // ---- warmup: first [lookahead] frames return no prob, so update() returns false ----
    @Test fun warmupNoBlink() {
        val det = makeDetector(0.9f, lookahead = 2)
        assertFalse("frame 0 no prob", det.update(makeFrame(0)))
        assertNull("lastScore null during warmup", det.lastScore)
        assertFalse("frame 1 no prob", det.update(makeFrame(100)))
        assertNull("lastProbTMs null during warmup", det.lastProbTMs)
    }

    // ---- after lookahead frames, probs arrive and blink may be detected ----
    @Test fun probArrivesAfterLookahead() {
        val det = makeDetector(0.9f, lookahead = 2)
        det.update(makeFrame(0L))
        det.update(makeFrame(100L))
        // frame 2: prob for frame 0 arrives
        det.update(makeFrame(200L))
        assertNotNull("score arrived", det.lastScore)
        assertEquals("score is fixedProb", 0.9f, det.lastScore!!, 1e-5f)
        assertEquals("probTMs is tMs of frame 0", 0L, det.lastProbTMs)
    }

    // ---- tMs ring: prob is attributed to the correct frame ----
    @Test fun stampRingCorrect() {
        val det = makeDetector(0.6f, lookahead = 2)
        // frames at ms 0, 100, 200, 300
        for (tMs in longArrayOf(0L, 100L, 200L, 300L)) det.update(makeFrame(tMs))
        // after frame 3: prob for frame 1 (tMs=100) should be lastProbTMs
        assertEquals("probTMs for frame 1", 100L, det.lastProbTMs)
    }

    // ---- reset(): endRun produces trailing for the last [lookahead] frames ----
    @Test fun resetProducesTrailing() {
        val det = makeDetector(0.7f, lookahead = 2)
        // feed 4 frames so run is established (probs for frames 0,1 were already emitted on frames 2,3)
        for (i in 0..3) det.update(makeFrame(i * 100L))
        det.reset()
        val trailing = det.takeTrailingResults()
        // endRun pads [lookahead]=2 times → 2 trailing probs
        assertEquals("trailing size = lookahead", 2, trailing.size)
        trailing.forEach { (prob, _) -> assertEquals("trailing prob", 0.7f, prob, 1e-5f) }
        // stamps should be tMs of frames 2 and 3 (the last 2 pending)
        assertEquals("trailing[0] tMs", 200L, trailing[0].second)
        assertEquals("trailing[1] tMs", 300L, trailing[1].second)
    }

    // ---- trailing taken only once ----
    @Test fun trailingDrainedOnce() {
        val det = makeDetector(0.7f, lookahead = 2)
        for (i in 0..3) det.update(makeFrame(i * 100L))
        det.reset()
        val t1 = det.takeTrailingResults()
        val t2 = det.takeTrailingResults()
        assertEquals(2, t1.size)
        assertEquals("second take is empty", 0, t2.size)
    }

    // ---- after reset(), state is clean for the next run ----
    @Test fun stateCleanAfterReset() {
        val det = makeDetector(0.8f, lookahead = 2)
        for (i in 0..3) det.update(makeFrame(i * 100L))
        det.reset()
        det.takeTrailingResults()
        // start a new run
        assertFalse("frame 0 of new run: no prob", det.update(makeFrame(1000L)))
        assertNull("lastScore null again", det.lastScore)
    }

    // ---- serviceRestart() resets counter median history (counter.reset()) ----
    @Test fun serviceRestartClearsCounter() {
        val det = makeDetector(0.9f, lookahead = 2)
        for (i in 0..5) det.update(makeFrame(i * 100L))
        det.serviceRestart()
        det.takeTrailingResults()
        // after restart, new run starts cleanly (no crash)
        assertFalse(det.update(makeFrame(0L)))
    }

    // ---- missing landmarksPx or matrix → update returns false ----
    @Test fun missingLandmarksReturnFalse() {
        val det = makeDetector(0.9f)
        val noLm = BlinkFrame(0L, 0f, 0f, PATCHES, null, IDENTITY)
        val noMat = BlinkFrame(0L, 0f, 0f, PATCHES, LM, null)
        assertFalse("no landmarksPx", det.update(noLm))
        assertFalse("no matrix", det.update(noMat))
    }

    // ---- missing patches → update returns false ----
    @Test fun missingPatchesReturnFalse() {
        val det = makeDetector(0.9f)
        val noPatch = BlinkFrame(0L, 0f, 0f, null, LM, IDENTITY)
        assertFalse(det.update(noPatch))
    }
}
