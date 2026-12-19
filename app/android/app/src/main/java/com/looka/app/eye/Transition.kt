package com.looka.app.eye

import java.time.Instant
import java.time.LocalDateTime
import java.time.ZoneId
import kotlin.math.ceil
import kotlin.math.roundToLong

/**
 * Transition assistant rules — a port of app/src/lib/transition.ts (same phases and numbers), plain Kotlin.
 * Parents set a study time and a sleep time (HH:mm, local). Before each one:
 *   warn : from warnMin until dimMin minutes before -> gentle reminder
 *   dim  : the last dimMin minutes -> the screen darkens gradually (0 -> maxDim)
 *   due  : at the time -> lock (PIN + 2-minute eye break) until the parent unlocks
 * High visual load -> the reminder starts earlier (highLoadWarnMin).
 * All numbers are MOCK values for the demo, except 30 / 5 minutes (IDEA.md); none is in CONTRACT v0.1.
 */
object Transition {
    data class Config(
        val warnMin: Int = 30, // IDEA.md
        val highLoadWarnMin: Int = 45, // mock
        val dimMin: Int = 10, // architecture v2 (2026-11-28): the last 10 minutes (was 5, IDEA.md)
        val minDim: Double = 0.15, // first level, visible from the start (Menna: the dimming was not noticed)
        val maxDim: Double = 0.6, // mock
        val lockHoldMin: Int = 60, // mock
    )

    sealed class Phase {
        object Idle : Phase()
        data class Warn(val kind: String, val at: Long, val msLeft: Long) : Phase()
        data class Dim(val kind: String, val at: Long, val msLeft: Long, val level: Double) : Phase()
        data class Due(val kind: String, val at: Long) : Phase()
    }

    private const val MIN = 60_000L
    private val HHMM = Regex("""^([01]?\d|2[0-3]):([0-5]\d)$""")

    /** "19:30" -> minutes after midnight; null if the text is not a valid HH:mm. */
    fun parseHHmm(text: String): Int? {
        val m = HHMM.matchEntire(text.trim()) ?: return null
        return m.groupValues[1].toInt() * 60 + m.groupValues[2].toInt()
    }

    /** "19:30" -> "7:30 م" (12-hour time with the Arabic ص / م). */
    fun formatHHmm12(text: String): String {
        val minutes = parseHHmm(text) ?: return text
        val h = minutes / 60
        val m = minutes % 60
        val h12 = if (h % 12 == 0) 12 else h % 12
        return "$h12:${m.toString().padStart(2, '0')} ${if (h < 12) "ص" else "م"}"
    }

    /** The local times (ms) of `hhmm` yesterday, today and tomorrow around `nowMs` (wall clock, DST-safe). */
    private fun occurrences(nowMs: Long, hhmm: String, zone: ZoneId): List<Long> {
        val minutes = parseHHmm(hhmm) ?: return emptyList()
        val today = Instant.ofEpochMilli(nowMs).atZone(zone).toLocalDate()
        return listOf(-1L, 0L, 1L).map { offset ->
            LocalDateTime.of(today.plusDays(offset), java.time.LocalTime.MIDNIGHT)
                .plusMinutes(minutes.toLong()).atZone(zone).toInstant().toEpochMilli()
        }
    }

    private fun rank(p: Phase) = when (p) {
        is Phase.Due -> 0
        is Phase.Dim -> 1
        is Phase.Warn -> 2
        Phase.Idle -> 3
    }

    private fun at(p: Phase) = when (p) {
        is Phase.Due -> p.at
        is Phase.Dim -> p.at
        is Phase.Warn -> p.at
        Phase.Idle -> Long.MAX_VALUE
    }

    /**
     * Where we are in the transition at `nowMs`. `handled` = times (ms) the parent already unlocked; skipped.
     * If several transitions are close, the most urgent one wins (due > dim > warn, then earliest).
     */
    fun phase(
        nowMs: Long,
        studyAt: String,
        sleepAt: String,
        config: Config = Config(),
        highLoad: Boolean = false,
        handled: Set<Long> = emptySet(),
        zone: ZoneId = ZoneId.systemDefault(),
        studyOn: Boolean = true, // parent's switch (setSchedule, CONTRACT v0.2 §5.9); off = never warn / dim / lock
        sleepOn: Boolean = true,
    ): Phase {
        val warnMs = (if (highLoad) config.highLoadWarnMin else config.warnMin) * MIN
        val dimMs = config.dimMin * MIN
        var best: Phase = Phase.Idle
        val kinds = buildList {
            if (studyOn) add("study" to studyAt)
            if (sleepOn) add("sleep" to sleepAt)
        }
        for ((kind, hhmm) in kinds) {
            for (t in occurrences(nowMs, hhmm, zone)) {
                if (t in handled) continue
                val msLeft = t - nowMs
                val candidate: Phase? = when {
                    msLeft <= 0 && -msLeft < config.lockHoldMin * MIN -> Phase.Due(kind, t)
                    msLeft in 1..dimMs -> {
                        val level = config.minDim + (config.maxDim - config.minDim) * (1 - msLeft.toDouble() / dimMs)
                        Phase.Dim(kind, t, msLeft, (level * 100).roundToLong() / 100.0)
                    }
                    msLeft > dimMs && msLeft <= warnMs -> Phase.Warn(kind, t, msLeft)
                    else -> null
                }
                if (candidate != null &&
                    (rank(candidate) < rank(best) || (rank(candidate) == rank(best) && at(candidate) < at(best)))
                ) best = candidate
            }
        }
        return best
    }

    /** Whole minutes left, counted up (4 min 10 s -> 5), never below 0. */
    fun minutesLeft(msLeft: Long): Int = maxOf(0, ceil(msLeft / MIN.toDouble()).toInt())
}
