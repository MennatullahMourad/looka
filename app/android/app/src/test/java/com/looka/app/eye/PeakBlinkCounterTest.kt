package com.looka.app.eye

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PeakBlinkCounterTest {
    private val c = PeakBlinkCounter()
    private val found = mutableListOf<PeakBlinkCounter.Blink>()
    private var t = 0L // stamp = frame number

    private fun feed(n: Int, p: Float) = repeat(n) { c.onFrame(t++, p)?.let { found += it } }

    private fun lose(n: Int) = repeat(n) {
        t++
        c.onMissing()?.let { found += it }
    }

    private fun open(n: Int = 30) = feed(n, 0.0f)

    private fun shut(n: Int) = feed(n, 0.9f)

    private fun starts() = found.map { it.startStamp }

    @Test
    fun oneFrameIsNotABlink() {
        open(); shut(1); open()
        assertTrue(found.isEmpty())
    }

    @Test
    fun twoAndFifteenFramesAreBlinksStampedAtTheStart() {
        open(); shut(2); open(); shut(15); open()
        assertEquals(listOf(30L, 62L), starts())
        assertEquals(listOf(2, 15), found.map { it.frames })
    }

    @Test
    fun sixteenFramesAreNotABlink() {
        open(100); shut(16); open()
        assertTrue(found.isEmpty())
    }

    @Test
    fun blinkIsReturnedOnTheThirdOpenFrame() {
        open(); shut(3); open(2)
        assertTrue(found.isEmpty())
        open(1)
        assertEquals(1, found.size)
    }

    @Test
    fun runsTwoFramesApartAreOneBlink() {
        open(); shut(3); open(2); shut(3); open()
        assertEquals(listOf(30L), starts())
        assertEquals(8, found[0].frames)
    }

    @Test
    fun runsThreeFramesApartAreTwoBlinks() {
        open(); shut(3); open(3); shut(3); open()
        assertEquals(listOf(30L, 36L), starts())
    }

    @Test
    fun risingBaselineHidesSmallPeaks() {
        feed(100, 0.1f); feed(3, 0.85f); feed(100, 0.1f) // x = 0.75
        assertEquals(1, found.size)
        feed(900, 0.3f); feed(3, 0.85f); feed(30, 0.3f) // median 0.3: x = 0.55
        assertEquals(1, found.size)
    }

    @Test
    fun faceLossKeepsTheHistoryAndEndsTheRegion() {
        feed(100, 0.1f)
        lose(50)
        // history kept: the first frame after the gap is already measured against the old median
        feed(3, 0.9f)
        lose(1) // region ends here
        feed(3, 0.9f); feed(10, 0.1f)
        assertEquals(listOf(150L, 154L), starts())
    }

    @Test
    fun nonFiniteScoreCountsAsMissing() {
        open(); shut(3); feed(1, Float.NaN)
        assertEquals(1, found.size)
    }

    @Test
    fun shortHistory() {
        shut(5); open(3) // starts closed: the baseline is the closed score itself
        assertTrue(found.isEmpty())
        c.reset()
        open(3); shut(2); open(3)
        assertEquals(1, found.size)
    }

    @Test
    fun resetClearsHistory() {
        feed(900, 0.9f)
        c.reset()
        open(5); shut(3); open(3)
        assertEquals(1, found.size)
    }

    /** Reference numbers from counting_eval.baseline_x + peak_events(thr 0.70, R 2, min_len 2) on the same stream. */
    @Test
    fun matchesThePythonRuleOnALongStream() {
        var s = 1L
        fun rnd(n: Int): Int {
            s = (s * 1103515245 + 12345) % (1L shl 31)
            return ((s shr 16) % n).toInt()
        }
        val p = mutableListOf<Int>()
        fun add(times: Int, v: Int) = repeat(times) { p += v }
        while (p.size < 3000) {
            val base = (if (p.size < 1500) 10 else 35) + rnd(10)
            add(1 + rnd(12), base)
            val high = 70 + rnd(31) // drawn before the length, as in the Python script
            add(1 + rnd(9), high)
            if (rnd(3) == 0) {
                add(1 + rnd(3), base)
                add(1 + rnd(9), 95)
            }
        }
        p.take(3000).forEach { feed(1, it / 100f) }
        c.onMissing()?.let { found += it }
        assertEquals(61, found.size)
        assertEquals(44151L, starts().sum())
        assertEquals(392, found.sumOf { it.frames })
        assertEquals(listOf(26L, 45L, 64L), starts().take(3))
    }

    /** Sequences and expected blinks from ml/blink/blink_v2_fixtures.py (the Python rule). null = no face. */
    @Test
    fun matchesThePythonFixtureOnEveryCase() {
        // unit tests run in app/android/app; small regex reader (org.json is not usable in JVM unit tests)
        val json = File("../../../ml/common/fixtures/blink_v2_counting_fixture.json").readText()
        fun field(name: String) = Regex(""""$name":\s*"?([\w.]+)""").find(json)!!.groupValues[1]
        assertEquals("peak", field("family"))
        assertEquals("1", field("smooth_frames")) // the class does no smoothing
        val case = Regex(""""name":\s*"(\w+)"[\s\S]*?"prob":\s*\[([^\]]*)]\s*,\s*"expected_blinks":\s*\[([^\]]*)]""")
        val blink = Regex(""""start":\s*(\d+)\s*,\s*"end":\s*(\d+)""")
        val names = mutableListOf<String>()
        val wrong = mutableListOf<String>()
        for (m in case.findAll(json)) {
            val (name, prob, blinks) = m.destructured
            val counter = PeakBlinkCounter(
                threshold = field("threshold").toDouble(),
                window = field("baseline_window_frames").toInt(),
                minFrames = field("min_run_frames").toInt(),
                maxFrames = field("max_run_frames").toInt(),
                refractoryFrames = field("refractory_frames").toInt(),
                lookaheadFrames = field("lookahead_frames").toInt(),
            )
            val got = mutableListOf<Pair<Long, Long>>() // start, end inclusive; stamp = frame number
            fun take(b: PeakBlinkCounter.Blink?) {
                if (b != null) got += b.startStamp to b.startStamp + b.frames - 1
            }
            prob.split(',').map { it.trim() }.forEachIndexed { i, v ->
                take(if (v == "null") counter.onMissing() else counter.onFrame(i.toLong(), v.toFloat()))
            }
            take(counter.onMissing()) // end of the sequence ends the region
            val expected = blink.findAll(blinks).map { it.groupValues[1].toLong() to it.groupValues[2].toLong() }.toList()
            names += name
            if (got != expected) wrong += "$name: expected $expected, got $got"
        }
        assertEquals(
            listOf("steady", "face_loss_gap", "baseline_shift", "refractory", "run_length", "session_start"),
            names,
        )
        assertTrue(wrong.joinToString("\n"), wrong.isEmpty())
    }
}
