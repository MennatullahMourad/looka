package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Boy / girl texts of the native overlays (word for word from the web) and the clip choice. */
class ChildProfileTest {

    @Test
    fun nothingStoredOrAnythingElseIsBoy() {
        assertFalse(ChildProfile.isGirl(null))
        assertFalse(ChildProfile.isGirl("boy"))
        assertFalse(ChildProfile.isGirl("Girl"))
        assertTrue(ChildProfile.isGirl("girl"))
    }

    @Test
    fun restAlertTextsByGender() {
        val r = AlertContent.REST
        assertEquals("إنت قريب أوي من الشاشة!", r.getValue("too_close").title.pick(false))
        assertEquals("إنتي قريبة أوي من الشاشة!", r.getValue("too_close").title.pick(true))
        assertEquals("ابعد شوية لورا، كده عينك هترتاح.", r.getValue("too_close").body.pick(false))
        assertEquals("ابعدي شوية لورا، كده عينك هترتاح.", r.getValue("too_close").body.pick(true))
        assertEquals("متنساش ترمش", r.getValue("low_blink").title.pick(false)) // alertContent.ts since 2026-11-22
        assertEquals("متنسيش ترمشي", r.getValue("low_blink").title.pick(true))
        assertEquals("ارمشي براحة وبشويش لحد ما العدّاد يخلّص.", r.getValue("low_blink").body.pick(true))
        assertEquals("بص بعيد شوية", r.getValue("long_stare").title.pick(false))
        assertEquals("بصّي بعيد شوية", r.getValue("long_stare").title.pick(true))
        assertEquals("بصّي على حاجة بعيدة في الأوضة لحد ما العدّاد يخلّص.", r.getValue("long_stare").body.pick(true))
        assertEquals("عينيك محتاجة راحة", r.getValue("eyes_tired").title.pick(false))
        assertEquals("عينيكي محتاجة راحة", r.getValue("eyes_tired").title.pick(true))
        assertEquals("اقفل عينيك أو بص بعيد لحد ما العدّاد يخلّص، وبعدها كمّل.", r.getValue("eyes_tired").body.pick(false))
        assertEquals("اقفلي عينيكي أو بصّي بعيد لحد ما العدّاد يخلّص، وبعدها كمّلي.", r.getValue("eyes_tired").body.pick(true))
        assertEquals("استنى شوية", AlertContent.WAIT.pick(false))
        assertEquals("استني شوية", AlertContent.WAIT.pick(true))
    }

    @Test
    fun lockTextsByGender() {
        assertEquals(
            "عينك محتاجة ترتاح. بصّ من الشباك على أبعد حاجة دقيقتين،\nوبعدين تصبح على خير.",
            AlertContent.breakBody("sleep", girl = false),
        )
        assertEquals(
            "عينك محتاجة ترتاح. بصّي من الشباك على أبعد حاجة دقيقتين،\nوبعدين تصبحي على خير.",
            AlertContent.breakBody("sleep", girl = true),
        )
        assertEquals(
            "عينك محتاجة ترتاح. بصّي من الشباك على أبعد حاجة دقيقتين،\nوبعدين نفتح الكتاب سوا.",
            AlertContent.breakBody("study", girl = true),
        )
        assertEquals("اطلب من ماما أو بابا الرقم السري\nعشان تكمّل", AlertContent.lockBody(girl = false))
        assertEquals("اطلبي من ماما أو بابا الرقم السري\nعشان تكمّلي", AlertContent.lockBody(girl = true))
        // titles are the same for both
        assertEquals("وقت النوم!", AlertContent.lockTitle("sleep"))
        assertEquals("وقت راحة قبل المذاكرة!", AlertContent.breakTitle("study"))
    }

    @Test
    fun lowBlinkBannerTextByGenderAsEyeAlertGate() {
        assertEquals("متنساش ترمش 👀", AlertContent.BLINK_BANNER.pick(girl = false))
        assertEquals("متنسيش ترمشي 👀", AlertContent.BLINK_BANNER.pick(girl = true))
        assertEquals(5_000L, AlertContent.BANNER_MS)
    }

    @Test
    fun reminderByGender() {
        assertEquals("فاضل 30 دقيقة على المذاكرة، خلّص اللي في إيدك", AlertContent.reminder("study", 30, girl = false))
        assertEquals("فاضل 5 دقايق على النوم، خلّصي اللي في إيدك", AlertContent.reminder("sleep", 5, girl = true))
    }

    @Test
    fun clipChoiceWithFallback() {
        val inApk = setOf("too_close", "too_close_girl", "rest_done")
        val exists = { name: String -> name in inApk }
        assertEquals("too_close_girl", ChildProfile.clipFor("too_close", girl = true, exists = exists))
        assertEquals("too_close", ChildProfile.clipFor("too_close", girl = false, exists = exists))
        assertEquals("rest_done", ChildProfile.clipFor("rest_done", girl = true, exists = exists)) // no _girl file
        assertEquals("lock_sleep", ChildProfile.clipFor("lock_sleep", girl = true) { false }) // nothing at all: plain id
    }
}
