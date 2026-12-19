package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Before
import org.junit.Test

/** Alerts v2 (Menna 2026-11-23): variants, girl lines, screen text and reminder stages, as alertLines.ts. */
class AlertLinesTest {
    private val lines = mapOf(
        "too_close_1" to "إنت قريب أوي من الشاشة!",
        "too_close_1_girl" to "إنتي قريبة أوي من الشاشة!",
        "too_close_2" to "ارجع لورا شوية يا بطل، الشاشة قريبة مِنَّك أوي.",
        "too_close_3" to "ثالثة",
        "too_close_4" to "رابعة",
        "break_study" to "خدلك دقيقتين راحة",
        "rest_done_1" to "شاطر! خدت رَاحْتَك؟",
        "soon_study_30" to "باقي نص ساعة على وقت المذاكرة.",
    )

    @Before
    fun setUp() = AlertLines.setForTest(lines)

    @Test
    fun variantsOfAFamilyInOrder() {
        assertEquals(listOf("too_close_1", "too_close_2", "too_close_3", "too_close_4"), AlertLines.variantsOf("too_close"))
        assertEquals(listOf("break_study"), AlertLines.variantsOf("break_study")) // one line, no _1
        assertEquals(emptyList<String>(), AlertLines.variantsOf("long_stare"))
    }

    @Test
    fun neverTheSameVariantTwiceInARow() {
        var prev = AlertLines.pickVariant("too_close", { 0.0 })
        repeat(50) { i ->
            val next = AlertLines.pickVariant("too_close", { (i % 7) / 7.0 })
            assertNotEquals(prev, next)
            prev = next
        }
    }

    @Test
    fun singleLineAndMissingFamily() {
        assertEquals("break_study", AlertLines.pickVariant("break_study"))
        assertEquals("break_study", AlertLines.pickVariant("break_study")) // only one: may repeat
        assertEquals("long_stare", AlertLines.pickVariant("long_stare")) // no lines: the plain id
    }

    @Test
    fun girlLineWhenThereIsOne() {
        assertEquals("too_close_1_girl", AlertLines.clipFor("too_close_1", girl = true))
        assertEquals("too_close_1", AlertLines.clipFor("too_close_1", girl = false))
        assertEquals("too_close_2", AlertLines.clipFor("too_close_2", girl = true)) // same words for both
        assertEquals("إنتي قريبة أوي من الشاشة!", AlertLines.lineFor("too_close_1", girl = true))
        assertNull(AlertLines.lineFor("nothing_1", girl = false))
    }

    @Test
    fun screenTextDropsTheAudioVowelsButKeepsTheShadda() {
        assertEquals("ارجع لورا شوية يا بطل، الشاشة قريبة منّك أوي.", AlertLines.lineFor("too_close_2", girl = false))
        assertEquals("شاطر! خدت راحتك؟", AlertLines.lineFor("rest_done_1", girl = false))
    }

    @Test
    fun reminderStagesAt30_15_10_5() {
        val min = 60_000L
        assertNull(AlertLines.reminderStage(31 * min))
        assertEquals(30, AlertLines.reminderStage(30 * min))
        assertEquals(30, AlertLines.reminderStage(16 * min))
        assertEquals(15, AlertLines.reminderStage(12 * min))
        assertEquals(10, AlertLines.reminderStage(6 * min))
        assertEquals(5, AlertLines.reminderStage(5 * min))
        assertEquals(5, AlertLines.reminderStage(1))
        assertNull(AlertLines.reminderStage(0))
        assertEquals("soon_sleep_15", AlertLines.stageId("sleep", 15))
        assertEquals("soon_study_5", AlertLines.stageId("study", 5))
        assertEquals("باقي نص ساعة على وقت المذاكرة.", AlertLines.lineFor(AlertLines.stageId("study", 30), girl = true))
    }
}
