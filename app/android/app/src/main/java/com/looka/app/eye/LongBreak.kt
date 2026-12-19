package com.looka.app.eye

/**
 * 5-minute long break (architecture v2, Menna 2026-11-28). Same rules as app/src/eye/longBreak.ts.
 * Triggers: eyes still tired (battery < 25) within 10 min after a break; a 2nd break within 30 min (replaces
 * it); too close 5 min in total within 15 min; 3 long stares within 10 min; 90 min of use without 5 min away.
 * ("3 ignored full screens" is covered: an ignored full screen becomes a break, and 2 breaks = long break.)
 * Max 2 a day, none in the 30 min after one. No PIN to end it early (Menna 2026-11-29: a child who learns
 * the PIN would skip every break).
 */
class LongBreak {
    companion object {
        const val SECONDS = 300
        const val MAX_PER_DAY = 2
        const val QUIET_AFTER_MS = 30 * 60_000L
        const val AFTER_BREAK_MS = 10 * 60_000L
        const val TIRED_LEVEL = 25
        const val TWO_BREAKS_MS = 30 * 60_000L
        const val CLOSE_CM = 30.0
        const val CLOSE_SEC = 300
        const val CLOSE_WINDOW_MS = 15 * 60_000L
        const val STARES_COUNT = 3
        const val STARES_WINDOW_MS = 10 * 60_000L
        const val CONTINUOUS_MS = 90 * 60_000L
        const val AWAY_RESET_MS = 5 * 60_000L
    }

    private val breaks = ArrayDeque<Long>()
    private val stares = ArrayDeque<Long>()
    private val closeSecs = ArrayDeque<Long>()
    private var lastBreakEnd: Long? = null
    private var breakEndsAt: Long? = null
    private var useStart: Long? = null
    private var awaySince: Long? = null
    private var lastLong: Long? = null
    private var day = ""
    private var today = 0
    private var until: Long? = null

    /** "day,count" so the daily limit survives a restart. */
    fun stored() = "$day,$today"

    fun restore(s: String?) {
        val parts = s?.split(",") ?: return
        val c = parts.getOrNull(1)?.toIntOrNull() ?: return
        val d = parts[0]
        if (d.isNotEmpty()) {
            day = d
            today = c
        }
    }

    fun active(now: Long) = until?.let { now < it } ?: false

    /** Why the running long break started (for showing it again after LOOKA moves front / back). */
    var reason: String? = null
        private set

    fun secondsLeft(now: Long): Int = until?.let { ((it - now + 999) / 1000).toInt().coerceAtLeast(0) } ?: 0

    fun onEvent(type: String, now: Long) {
        if (type == "long_stare") stares.addLast(now)
    }

    /** What the alert policy showed (only breaks are used here). */
    fun onNudge(action: String, now: Long, breakSeconds: Int = 120) {
        if (action == "break") {
            breaks.addLast(now)
            breakEndsAt = now + breakSeconds * 1000L
        }
    }

    /** Once a second; returns the reason when the long break starts now, else null. */
    fun onSecond(s: EyeState, battery: Int?, now: Long, dayKey: String): String? {
        if (dayKey != day) {
            day = dayKey
            today = 0
        }
        breakEndsAt?.let { if (now >= it) { lastBreakEnd = it; breakEndsAt = null } }
        if (s.reason == "no_face") {
            if (awaySince == null) awaySince = now
            if (now - awaySince!! >= AWAY_RESET_MS) useStart = null
        } else {
            awaySince = null
            if (useStart == null) useStart = now
        }
        val d = s.distanceCm
        if (s.reliable && d != null && d < CLOSE_CM) closeSecs.addLast(now)
        prune(now)

        if (active(now)) return null
        if (until != null) {
            until = null
            useStart = if (s.reason == "no_face") null else now
        }
        if (today >= MAX_PER_DAY) return null
        lastLong?.let { if (now - it < QUIET_AFTER_MS) return null }

        val why = check(battery, now) ?: return null
        if (breakEndsAt != null && why != "two_breaks") return null
        start(now)
        reason = why
        return why
    }

    private fun check(battery: Int?, now: Long): String? {
        val end = lastBreakEnd
        if (end != null && now - end <= AFTER_BREAK_MS && battery != null && battery < TIRED_LEVEL) return "after_break"
        if (breaks.size >= 2) return "two_breaks"
        if (closeSecs.size >= CLOSE_SEC) return "close_long"
        if (stares.size >= STARES_COUNT) return "stares"
        val u = useStart
        if (u != null && now - u >= CONTINUOUS_MS) return "continuous"
        return null
    }

    private fun start(now: Long) {
        until = now + SECONDS * 1000L
        lastLong = now
        today += 1
        breaks.clear()
        stares.clear()
        closeSecs.clear()
        lastBreakEnd = null
        breakEndsAt = null
    }

    private fun prune(now: Long) {
        while (breaks.isNotEmpty() && now - breaks.first() >= TWO_BREAKS_MS) breaks.removeFirst()
        while (stares.isNotEmpty() && now - stares.first() >= STARES_WINDOW_MS) stares.removeFirst()
        while (closeSecs.isNotEmpty() && now - closeSecs.first() >= CLOSE_WINDOW_MS) closeSecs.removeFirst()
    }
}
