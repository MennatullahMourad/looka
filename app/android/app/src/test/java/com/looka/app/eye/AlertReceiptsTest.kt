package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AlertReceiptsTest {
    private val state = EyeState(
        t = 1_000L, reliable = true, reason = null, distanceCm = 25.0, blinkRatePerMin = 6.0, blinkBaselinePerMin = 15.0,
        staringSec = 12, posture = "sitting", lighting = "ok", sessionMin = 3.0, visualLoad = 40,
        confidence = "not_sure", distanceCalibrated = false,
    )

    /** A fake SharedPreferences string: the store only sees load / save. */
    private class Box(var json: String? = null) {
        fun store(cap: Int = ReceiptStore.CAP) = ReceiptStore({ json }, { json = it }, cap)
    }

    private fun r(t: Long, type: String = "too_close") = Receipt.make(EyeEvent(t, type, 22.4), state)!!

    @Test
    fun make_has_the_same_fields_as_the_web() {
        val r = Receipt.make(EyeEvent(5_000L, "too_close", 22.4), state)!!
        assertEquals(Receipt("too_close@5000", 5_000L, "too_close", "not_sure", 22.4, false, 6.0, 15.0, 12), r)
        assertNull(Receipt.make(EyeEvent(5_000L, "low_blink"), state)!!.distanceCm) // distance only for too_close
        assertEquals(25.0, Receipt.make(EyeEvent(5_000L, "too_close"), state)!!.distanceCm) // no value -> state's
        assertNull(Receipt.make(EyeEvent(5_000L, "back_ok"), state))
        assertNull(Receipt.make(EyeEvent(5_000L, "eyes_closed_ok"), state))
    }

    @Test
    fun json_round_trip_keeps_nulls() {
        val a = Receipt("long_stare@7", 7L, "long_stare", "confident", null, true, null, 1.0E-4, null)
        assertEquals(listOf(a, r(9)), Receipt.parseList(Receipt.listJson(listOf(a, r(9)))))
        assertEquals(emptyList<Receipt>(), Receipt.parseList(null))
    }

    @Test
    fun cap_drops_the_oldest_by_t() {
        val box = Box()
        val s = box.store(cap = 3)
        listOf(40L, 10L, 30L, 20L).forEach { s.add(r(it)) }
        assertEquals(listOf(20L, 30L, 40L), s.pending().map { it.t })
    }

    @Test
    fun same_id_is_kept_once() {
        val s = Box().store()
        s.add(r(10))
        s.add(r(10))
        s.add(r(10, "low_blink")) // same t, other type -> another alert
        assertEquals(listOf("too_close@10", "low_blink@10"), s.pending().map { it.id })
    }

    @Test
    fun get_does_not_delete_and_ack_deletes_only_those_ids() {
        val s = Box().store()
        listOf(1L, 2L, 3L).forEach { s.add(r(it)) }
        assertEquals(3, s.pending().size)
        assertEquals(3, s.pending().size) // reading twice changes nothing
        s.ack(listOf("too_close@1", "too_close@3", "unknown@9"))
        assertEquals(listOf("too_close@2"), s.pending().map { it.id })
    }

    @Test
    fun receipts_survive_without_ack_and_are_not_duplicated_on_the_next_get() {
        val box = Box()
        box.store().add(r(1))
        box.store().add(r(2))
        val first = box.store().pending() // the web got them, then the app was killed before saving / ack
        box.store().add(r(2)) // the same alert reported again: still one
        box.store().add(r(3))
        val next = ReceiptStore({ box.json }, { box.json = it }).pending() // new process, same prefs
        assertEquals(listOf("too_close@1", "too_close@2", "too_close@3"), next.map { it.id })
        assertTrue(next.containsAll(first))
    }
}
