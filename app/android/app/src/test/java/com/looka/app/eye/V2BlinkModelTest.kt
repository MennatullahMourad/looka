package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

/**
 * V2BlinkModel input-assembly rules (window order, warm-up, avail, end-of-run padding) tested with
 * fake models — real TFLite cannot load in JVM unit tests (not mocked).
 *
 * V2BlinkMeta warm_up validation: accepts the exact required string, rejects any other value.
 */
class V2BlinkModelTest {

    // ── fake models ───────────────────────────────────────────────────────────

    /** Returns a unique embedding per crop slice so we can detect which frame is at which position. */
    private fun seqEye(embSize: Int = 4): V2BlinkModel.EyeEncoder {
        var call = 0
        return V2BlinkModel.EyeEncoder { FloatArray(embSize) { call++.toFloat() } }
    }

    /** Captures the last inputs; returns a fixed prob. */
    inner class CapturingTemporal(val prob: Float = 0.5f) : V2BlinkModel.TemporalInfer {
        var lastEmb:  FloatArray? = null
        var lastFeat: FloatArray? = null
        var lastAvail: FloatArray? = null
        var calls = 0
        override fun infer(emb: FloatArray, feats: FloatArray, avail: FloatArray): Float {
            lastEmb = emb.copyOf(); lastFeat = feats.copyOf(); lastAvail = avail.copyOf(); calls++
            return prob
        }
    }

    private fun model(eye: V2BlinkModel.EyeEncoder, t: V2BlinkModel.TemporalInfer, embSize: Int = 4) =
        V2BlinkModel(eye, t, windowSize = 32, lookahead = 2, embSize = embSize, featSize = 12)

    private fun feats(value: Float = 0f) = FloatArray(12) { value }
    private fun crops() = FloatArray(2 * 36 * 60) { 0f }

    // ── window ordering ───────────────────────────────────────────────────────

    @Test
    fun warmUpRepeatFirstFrameInAll30EarliestSlots() {
        // Eye model returns call number as embedding; first frame gets calls 0..3 for all 32 slots,
        // then frame 1 overwrites slot 1, frame 2 overwrites slot 2.
        val t = CapturingTemporal()
        val eye = seqEye(4)
        val m = model(eye, t, embSize = 4)

        // frame 0 → no output (lookahead 2)
        assertNull(m.addFrame(crops(), feats(0f)))
        // frame 1 → no output
        assertNull(m.addFrame(crops(), feats(1f)))
        // frame 2 → first output: position 29 should be first frame's emb
        assertNotNull(m.addFrame(crops(), feats(2f)))

        val emb = t.lastEmb!!  // [32 × 4]
        // positions 0..29 (w=0..29): all repeat frame 0's embedding
        val frame0Emb = emb.slice(0 * 4 until 1 * 4)  // position 0
        for (w in 1..29) {
            val slotEmb = emb.slice(w * 4 until (w + 1) * 4)
            assertEquals("warm-up position $w == position 0", frame0Emb, slotEmb)
        }
        // position 30 → frame 1 (different from frame 0)
        val pos30 = emb.slice(30 * 4 until 31 * 4).toList()
        assertTrue("position 30 is frame 1 (not frame 0)", pos30 != frame0Emb)
        // position 31 → frame 2
        val pos31 = emb.slice(31 * 4 until 32 * 4).toList()
        assertTrue("position 31 is frame 2 (not frame 1)", pos31 != pos30)
    }

    @Test
    fun windowIsOldestFirstAndWrapsCorrectly() {
        // Feed 35 frames; at frame 34 the window should contain frames 3..34
        val t = CapturingTemporal()
        var frameIdx = 0
        val eye = V2BlinkModel.EyeEncoder { FloatArray(4) { frameIdx.toFloat() } }
        val m = V2BlinkModel(eye, t, windowSize = 32, lookahead = 2, embSize = 4, featSize = 12)

        for (f in 0 until 35) {
            frameIdx = f
            m.addFrame(crops(), feats(f.toFloat()))
        }

        // Last infer was for frame 34 (runLen=35, infer(34))
        // Window oldest-first: virtual = max(0, 34-31+w) = 3+w for w=0..31
        val emb = t.lastEmb!!
        for (w in 0 until 32) {
            val expected = (3 + w).toFloat()
            val got      = emb[w * 4]  // first element of each embedding = frameIdx
            assertEquals("window position $w: frame ${3+w}", expected, got)
        }
    }

    @Test
    fun availIsAllOnesForEveryFaceFrame() {
        val t = CapturingTemporal()
        val m = model(seqEye(), t)
        for (i in 0..5) m.addFrame(crops(), feats())
        t.lastAvail!!.forEach { assertEquals("avail=1", 1f, it) }
        assertEquals("avail size", 32 * 2, t.lastAvail!!.size)
    }

    @Test
    fun noOutputBeforeLookaheadFramesArrive() {
        val t = CapturingTemporal()
        val m = model(seqEye(), t)
        assertNull("frame 0", m.addFrame(crops(), feats()))
        assertNull("frame 1", m.addFrame(crops(), feats()))
        assertNotNull("frame 2", m.addFrame(crops(), feats()))
        assertEquals("temporal called once", 1, t.calls)
    }

    @Test
    fun endRunPadsAndEmitsTwoMoreProbs() {
        val t = CapturingTemporal()
        val m = model(seqEye(), t)
        for (i in 0..4) m.addFrame(crops(), feats())
        val before = t.calls
        val extra = m.endRun()
        assertEquals("endRun emits lookahead probs", 2, extra.size)
        assertEquals("temporal called twice more", before + 2, t.calls)
    }

    @Test
    fun endRunResetsState() {
        val t = CapturingTemporal()
        val m = model(seqEye(), t)
        for (i in 0..3) m.addFrame(crops(), feats())
        m.endRun()
        // next addFrame starts a new run; first 2 frames return null again
        assertNull("new run frame 0", m.addFrame(crops(), feats()))
        assertNull("new run frame 1", m.addFrame(crops(), feats()))
        assertNotNull("new run frame 2", m.addFrame(crops(), feats()))
    }

    @Test
    fun endRunOnEmptyRunReturnsEmpty() {
        val t = CapturingTemporal()
        val m = model(seqEye(), t)
        assertTrue(m.endRun().isEmpty())
    }

    // ── V2BlinkMeta warm_up validation ────────────────────────────────────────

    private val bv2Json by lazy { File("src/main/assets/blink_v2.json").readText() }

    @Test
    fun metaLoadsSuccessfullyFromLiveBlink_v2Json() {
        val meta = V2BlinkMeta.load(bv2Json)
        assertEquals("warm_up", V2BlinkMeta.REQUIRED_WARM_UP, meta.warmUp)
        assertEquals("windowSize", 32, meta.windowSize)
        assertEquals("lookahead",  2,  meta.lookahead)
        assertEquals("embSize",    256, meta.embSize)
        assertEquals("featSize",   12,  meta.featSize)
        assertEquals("mean size",  12,  meta.mean.size)
        assertEquals("std size",   12,  meta.std.size)
    }

    @Test
    fun metaRejectsUnknownWarmUpMode() {
        val bad = bv2Json.replace(
            V2BlinkMeta.REQUIRED_WARM_UP,
            "zero-pad the window before the run's first frame",
        )
        try {
            V2BlinkMeta.load(bad)
            assertTrue("should have thrown V2LoadException", false)
        } catch (e: V2LoadException) {
            assertTrue("message mentions warm_up", e.message!!.contains("warm_up"))
        }
    }

    @Test
    fun metaRejectsJsonMissingWarmUpKey() {
        val noKey = bv2Json.replace("\"warm_up\"", "\"warm_up_REMOVED\"")
        try {
            V2BlinkMeta.load(noKey)
            assertTrue("should have thrown V2LoadException", false)
        } catch (e: V2LoadException) {
            assertTrue("message mentions warm_up", e.message!!.contains("warm_up"))
        }
    }

    // ── feature feats correctly forwarded to temporal ─────────────────────────

    @Test
    fun featsPassedToTemporalMatchAddFrameInput() {
        val t = CapturingTemporal()
        val m = model(seqEye(), t)
        for (i in 0..2) m.addFrame(crops(), feats(i.toFloat()))
        // position 29 in the window is frame 0 (warm-up), all feats = 0f
        val feat29 = t.lastFeat!!.slice(29 * 12 until 30 * 12)
        feat29.forEach { assertEquals("position 29 feats (frame 0)", 0f, it) }
        // position 30 → frame 1 feats = 1f
        val feat30 = t.lastFeat!!.slice(30 * 12 until 31 * 12)
        feat30.forEach { assertEquals("position 30 feats (frame 1)", 1f, it) }
        // position 31 → frame 2 feats = 2f
        val feat31 = t.lastFeat!!.slice(31 * 12 until 32 * 12)
        feat31.forEach { assertEquals("position 31 feats (frame 2)", 2f, it) }
    }
}
