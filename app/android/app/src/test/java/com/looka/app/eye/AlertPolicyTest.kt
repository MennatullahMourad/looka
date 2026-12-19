package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Same cases as app/src/eye/alertPolicy.test.ts. */
class AlertPolicyTest {
    private val S = 1000L
    private val MIN = 60 * S
    private fun hint(signal: String) = AlertPolicy.Nudge("hint", signal)
    private val full = AlertPolicy.Nudge("full", "too_close")
    private fun brk(activity: Int) = AlertPolicy.Nudge("break", activity = activity, seconds = 120)

    private fun ticks(p: AlertPolicy, from: Long, to: Long, reliable: Boolean = true): List<AlertPolicy.Nudge> {
        val out = mutableListOf<AlertPolicy.Nudge>()
        var t = from
        while (t <= to) { out += p.tick(t, reliable); t += S }
        return out
    }

    @Test
    fun firstTooCloseIsAHint() {
        val p = AlertPolicy()
        assertEquals(listOf(hint("too_close")), p.onEvent("too_close", 0))
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 0, 3 * S))
        assertEquals(emptyList<AlertPolicy.Nudge>(), p.onEvent("back_ok", 4 * S))
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 5 * S, 20 * S))
    }

    @Test
    fun stillCloseAfterTheHintGivesFullScreenThatClosesWithPraise() {
        val p = AlertPolicy()
        p.onEvent("too_close", 0)
        assertEquals(listOf(full), ticks(p, 0, 5 * S))
        assertEquals(listOf(AlertPolicy.Nudge("close", "too_close", praise = true)), p.onEvent("back_ok", 7 * S))
    }

    @Test
    fun fullScreenComesFiveSecondsAfterLookaFinishesHerLine() {
        val p = AlertPolicy()
        p.onEvent("too_close", 0)
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 0, 3 * S))
        p.hintLineEnded(4 * S) // her line took 4 s
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 4 * S, 8 * S)) // 5 s after 4 s is 9 s, not 5 s
        assertEquals(listOf(full), ticks(p, 9 * S, 9 * S))
        // no hint waiting (the child moved back): a late line end changes nothing
        p.onEvent("back_ok", 9 * S)
        p.hintLineEnded(20 * S)
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 10 * S, 20 * S))
        // moved back before the full screen: no full screen
        val q = AlertPolicy()
        q.onEvent("too_close", 0)
        q.hintLineEnded(3 * S)
        assertEquals(emptyList<AlertPolicy.Nudge>(), q.onEvent("back_ok", 6 * S))
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(q, 7 * S, 20 * S))
    }

    private fun hinted(): AlertPolicy {
        val p = AlertPolicy()
        p.onEvent("too_close", 0)
        p.hintLineStarted()
        return p
    }

    @Test
    fun aLineLongerThanFiveSecondsHoldsTheFullScreen() {
        val p = hinted()
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 0, 6 * S))
        p.hintLineEnded(6_500)
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 7 * S, 11 * S))
        assertEquals(listOf(full), ticks(p, 12 * S, 12 * S))
    }

    @Test
    fun aLineThatFailsAtOnceCountsFromTheHint() {
        val p = hinted()
        p.hintLineEnded(0)
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 0, 4 * S))
        assertEquals(listOf(full), ticks(p, 5 * S, 5 * S))
    }

    @Test
    fun aLineThatNeverEndsGivesTheFullScreenAtTheCap() {
        val p = hinted()
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 0, 14 * S))
        assertEquals(listOf(full), ticks(p, 15 * S, 15 * S))
        // a late end is not a second full screen, and the cap holds for a line that ends late
        p.hintLineEnded(16 * S)
        val q = hinted()
        ticks(q, 0, 12 * S)
        q.hintLineEnded(12 * S)
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(q, 13 * S, 14 * S))
        assertEquals(listOf(full), ticks(q, 15 * S, 15 * S))
    }

    @Test
    fun unreliableSecondsDoNotCountForTheCap() {
        val p = hinted()
        ticks(p, 0, 2 * S)
        ticks(p, 3 * S, 12 * S, reliable = false) // 10 s not seen
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 13 * S, 24 * S))
        assertEquals(listOf(full), ticks(p, 25 * S, 25 * S))
    }

    @Test
    fun movedBackBeforeTheLineEndsMeansNoFullScreen() {
        val p = hinted()
        ticks(p, 0, 3 * S)
        p.onEvent("back_ok", 4 * S)
        p.hintLineEnded(6 * S)
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 5 * S, 30 * S))
    }

    @Test
    fun secondTooCloseIsFullAndCalmResetsToHint() {
        val p = AlertPolicy()
        p.onEvent("too_close", 0)
        p.onEvent("back_ok", 2 * S)
        assertEquals(listOf(full), p.onEvent("too_close", 60 * S))
        p.onEvent("back_ok", 62 * S)
        assertEquals(listOf(hint("too_close")), p.onEvent("too_close", 60 * S + 10 * MIN))
    }

    @Test
    fun ignoringTheFullScreenGivesABreakThenAFreshStart() {
        val p = AlertPolicy()
        p.onEvent("too_close", 0)
        ticks(p, 0, 5 * S)
        assertEquals(listOf(brk(0)), ticks(p, 6 * S, 15 * S))
        assertTrue(p.inBreak(60 * S))
        assertEquals(emptyList<AlertPolicy.Nudge>(), p.onEvent("too_close", 60 * S))
        ticks(p, 16 * S, 136 * S)
        assertFalse(p.inBreak(136 * S))
        p.onEvent("back_ok", 137 * S)
        assertEquals(listOf(hint("too_close")), p.onEvent("too_close", 140 * S))
    }

    @Test
    fun fiveTooCloseInTenMinutesGiveABreak() {
        val p = AlertPolicy()
        val got = mutableListOf<AlertPolicy.Nudge>()
        for (i in 0 until 5) {
            got += p.onEvent("too_close", i * MIN)
            got += p.onEvent("back_ok", i * MIN + 2 * S)
        }
        assertEquals(brk(0), got.last())
    }

    @Test
    fun blinkSignalsKeepTheirAlertsAndDoNotEscalate() {
        val p = AlertPolicy()
        assertEquals(listOf(hint("low_blink")), p.onEvent("low_blink", 0))
        assertEquals(listOf(AlertPolicy.Nudge("rest", "long_stare")), p.onEvent("long_stare", 30 * S))
        assertEquals(listOf(AlertPolicy.Nudge("rest", "eyes_tired")), p.onEvent("eyes_tired", 2 * MIN))
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 3 * MIN, 30 * MIN))
    }

    @Test
    fun noEscalationWhileUnreliableAndLeavingClosesWithoutPraise() {
        val p = AlertPolicy()
        p.onEvent("too_close", 0)
        assertEquals(emptyList<AlertPolicy.Nudge>(), ticks(p, 0, 20 * S, reliable = false))
        assertEquals(listOf(full), ticks(p, 21 * S, 25 * S))
        assertEquals(listOf(AlertPolicy.Nudge("close", "too_close", praise = false)), ticks(p, 26 * S, 30 * S, reliable = false))
    }
}
