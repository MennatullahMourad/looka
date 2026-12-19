package com.looka.app.eye

/**
 * Alert policy (T5, Menna 2026-11-28): raw engine events -> what the child sees (plain Kotlin, unit-tested).
 * A line-by-line port of app/src/eye/alertPolicy.ts — keep both in step (same numbers, same tests).
 *
 *  1. too_close escalates (hint -> full -> break). The blink signals keep their alerts as before (Menna 2026-11-28):
 *     low_blink = banner, long_stare / eyes_tired = full-screen rest; they join the per-child eye load in v2.
 *     Nothing escalates while the face is not reliably seen (the timers wait).
 *  3. Comply and release: the full-screen too_close alert closes when the child moves back, with praise. No stars.
 *  4. Interruption budget: 5 too_close in 10 min, a 5th full screen within an hour, or 10 s of ignoring a full
 *     screen -> one 2-minute break with an off-screen activity. Calm reset: 10 min without too_close -> hint again.
 * Times in ms.
 */
class AlertPolicy(private val cfg: Config = Config()) {

    data class Config(
        val hintToFullMs: Long = 5_000, // after the hint's line ends (hintLineEnded), else after the hint
        val hintMaxMs: Long = OverlayState.CORNER_MAX_MS, // hard cap from the hint, even if the line never ends
        val complyMs: Long = 10_000,
        val strikeWindowMs: Long = 10 * 60_000L,
        val strikesForBreak: Int = 5,
        val fullWindowMs: Long = 60 * 60_000L,
        val maxFullPerHour: Int = 4,
        val calmResetMs: Long = 10 * 60_000L,
        val breakSeconds: Int = 120,
        val leftCameraMs: Long = 3_000,
    )

    /** action: hint | full | close | break | rest. signal: too_close | low_blink | long_stare | eyes_tired (null for break). */
    data class Nudge(
        val action: String,
        val signal: String? = null,
        val praise: Boolean = false,
        val activity: Int = 0,
        val seconds: Int = 0,
    )

    companion object {
        const val BREAK_ACTIVITY_COUNT = 5
        private val SOFT = setOf("low_blink", "long_stare", "eyes_tired")
    }

    private var level = 0
    private val strikes = ArrayDeque<Long>()
    private val fulls = ArrayDeque<Long>()
    private var lastStrikeAt: Long? = null
    private var close = false
    private var hintAt: Long? = null
    private var linePlaying = false // the hint's line is being spoken: the 5 s wait for its end
    private var hintCapAt = 0L // full screen at the latest (only read while hintAt is set)
    private var fullSince: Long? = null
    private var breakUntil: Long? = null
    private var breaks = 0
    private var lastTick: Long? = null
    private var unreliableFor = 0L

    fun inBreak(now: Long): Boolean = breakUntil?.let { now < it } ?: false

    fun onEvent(type: String, now: Long): List<Nudge> {
        if (type == "back_ok") {
            close = false
            hintAt = null
            if (fullSince != null) {
                fullSince = null
                return if (inBreak(now)) emptyList() else listOf(Nudge("close", "too_close", praise = true))
            }
            return emptyList()
        }
        if (inBreak(now)) {
            if (type == "too_close") close = true
            return emptyList()
        }
        if (type == "too_close") {
            close = true
            calmReset(now)
            strikes.addLast(now)
            lastStrikeAt = now
            prune(now)
            if (fullSince != null) return emptyList()
            if (strikes.size >= cfg.strikesForBreak) return startBreak(now)
            if (level == 0) {
                level = 1
                hintAt = now
                linePlaying = false
                hintCapAt = now + cfg.hintMaxMs
                return listOf(Nudge("hint", "too_close"))
            }
            return openFull(now)
        }
        if (type in SOFT) {
            if (fullSince != null) return emptyList()
            if (type == "low_blink") return listOf(Nudge("hint", "low_blink")) // banner (decision 2026-11-22)
            return listOf(Nudge("rest", type))
        }
        return emptyList()
    }

    /**
     * Too close, decision 2026-11-28: Looka in the corner says her line, and the full screen comes 5 s AFTER the line
     * ends (if the child is still too close). The UI calls hintLineStarted when the line starts (the count waits) and
     * hintLineEnded when it ends, fails or is not played (voice off, no clip, stopped). If the end never comes, the
     * full screen comes hintMaxMs after the hint. Without any call the 5 s count from the hint. Only while a
     * too_close hint is waiting. Same in alertPolicy.ts.
     */
    fun hintLineStarted() {
        if (hintAt != null) linePlaying = true
    }

    fun hintLineEnded(now: Long) {
        val h = hintAt ?: return
        linePlaying = false
        if (now > h) hintAt = now
    }

    /** Once per second; `reliable` = EyeState.reliable. */
    fun tick(now: Long, reliable: Boolean): List<Nudge> {
        val dt = lastTick?.let { (now - it).coerceAtLeast(0) } ?: 0L
        lastTick = now
        val until = breakUntil
        if (until != null && now >= until) {
            breakUntil = null
            level = 0
            strikes.clear()
            fulls.clear()
            hintAt = null
            fullSince = null
        }
        if (inBreak(now)) return emptyList()
        if (!reliable) {
            unreliableFor += dt
            if (hintAt != null) {
                hintAt = hintAt?.plus(dt)
                hintCapAt += dt
            }
            val since = fullSince
            if (since != null) {
                fullSince = since + dt
                if (unreliableFor >= cfg.leftCameraMs) {
                    fullSince = null
                    close = false
                    return listOf(Nudge("close", "too_close", praise = false))
                }
            }
            return emptyList()
        }
        unreliableFor = 0
        val since = fullSince
        if (since != null && close && now - since >= cfg.complyMs) return startBreak(now)
        val h = hintAt
        if (h != null && close && ((!linePlaying && now - h >= cfg.hintToFullMs) || now >= hintCapAt)) {
            hintAt = null
            level = 2
            return openFull(now)
        }
        return emptyList()
    }

    private fun openFull(now: Long): List<Nudge> {
        prune(now)
        if (fulls.size >= cfg.maxFullPerHour) return startBreak(now)
        level = 2
        hintAt = null
        fulls.addLast(now)
        fullSince = now
        return listOf(Nudge("full", "too_close"))
    }

    private fun startBreak(now: Long): List<Nudge> {
        fullSince = null
        hintAt = null
        breakUntil = now + cfg.breakSeconds * 1000L
        val activity = breaks % BREAK_ACTIVITY_COUNT
        breaks += 1
        return listOf(Nudge("break", activity = activity, seconds = cfg.breakSeconds))
    }

    private fun calmReset(now: Long) {
        val last = lastStrikeAt
        if (last != null && now - last >= cfg.calmResetMs) {
            level = 0
            strikes.clear()
        }
    }

    private fun prune(now: Long) {
        while (strikes.isNotEmpty() && now - strikes.first() >= cfg.strikeWindowMs) strikes.removeFirst()
        while (fulls.isNotEmpty() && now - fulls.first() >= cfg.fullWindowMs) fulls.removeFirst()
    }
}
