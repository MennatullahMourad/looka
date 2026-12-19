package com.looka.app.eye

import java.util.Locale
import kotlin.math.abs

/**
 * Eye load stage B, SHADOW MODE ONLY (Menna 2026-11-29): is this minute unusual for THIS child?
 * Per minute: blink rate and mean distance over the trusted seconds. Compared with the child's own last
 * normal minutes by a robust z-score (median, MAD x 1.4826). Nothing is shown to the child: the result goes
 * to the signal log (minutes_*.csv) so we can check on real recordings (A36) whether it finds the tired
 * minutes before it is allowed to drive any alert. Unusual minutes are not added to the history
 * (so "normal" stays normal). Same rules as Stage A for which minutes count (>= 45 trusted seconds).
 * The history is saved on the phone (EyePrefs, per detector) so a restart does not start the 30 minutes again.
 */
class MinuteNovelty(stored: String? = null) {
    companion object {
        const val MIN_MINUTES = 30
        const val MAX_MINUTES = 600
        const val MIN_TRUSTED_SEC = 45
        const val UNUSUAL_Z = -2.5 // fewer blinks / closer than usual (only that direction is "worse")
        const val MIN_SPREAD_BLINK = 1.0 // per minute: a very steady child must not make every small change "unusual"
        const val MIN_SPREAD_DIST = 2.0 // cm

        /** "blink:dist;blink:dist;..." (dist may be empty) -> the two histories */
        fun parse(text: String?): Pair<List<Double>, List<Double>> {
            val b = ArrayList<Double>()
            val d = ArrayList<Double>()
            text?.split(";")?.forEach { item ->
                val parts = item.split(":")
                parts.getOrNull(0)?.toDoubleOrNull()?.let { b.add(it) }
                parts.getOrNull(1)?.toDoubleOrNull()?.let { d.add(it) }
            }
            return b.takeLast(MAX_MINUTES) to d.takeLast(MAX_MINUTES)
        }

        fun median(v: List<Double>): Double {
            val s = v.sorted()
            val n = s.size
            return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2
        }

        /** robust z of x against the history; null until there is enough history */
        fun z(x: Double, history: List<Double>, minSpread: Double): Double? {
            if (history.size < MIN_MINUTES) return null
            val m = median(history)
            val mad = median(history.map { abs(it - m) }) * 1.4826
            return (x - m) / maxOf(mad, minSpread)
        }
    }

    data class Minute(val blinkPerMin: Double, val distanceCm: Double?, val blinkZ: Double?, val distZ: Double?, val unusual: Boolean, val history: Int) {
        fun csv(): String = listOf(
            String.format(Locale.US, "%.1f", blinkPerMin),
            distanceCm?.let { String.format(Locale.US, "%.1f", it) } ?: "",
            blinkZ?.let { String.format(Locale.US, "%.2f", it) } ?: "",
            distZ?.let { String.format(Locale.US, "%.2f", it) } ?: "",
            if (unusual) "1" else "0",
            history.toString(),
        ).joinToString(",")
    }

    private val blinkHist: ArrayDeque<Double>
    private val distHist: ArrayDeque<Double>

    init {
        val (b, d) = parse(stored)
        blinkHist = ArrayDeque(b)
        distHist = ArrayDeque(d)
    }

    /** For EyePrefs. The two lists are saved side by side; the shorter one leaves its places empty. */
    fun stored(): String {
        val n = maxOf(blinkHist.size, distHist.size)
        val b = blinkHist.toList()
        val d = distHist.toList()
        return (0 until n).joinToString(";") { i ->
            val bi = b.getOrNull(i - (n - b.size))?.let { String.format(Locale.US, "%.1f", it) } ?: ""
            val di = d.getOrNull(i - (n - d.size))?.let { String.format(Locale.US, "%.1f", it) } ?: ""
            "$bi:$di"
        }
    }
    private var seconds = 0
    private var trusted = 0
    private var blinks = 0
    private var distSum = 0.0
    private var distN = 0

    /** Once a second; returns the finished minute every 60 s when it had enough trusted seconds. */
    fun onSecond(trustedSecond: Boolean, blinksThisSecond: Int, distanceCm: Double?): Minute? {
        seconds++
        if (trustedSecond) {
            trusted++
            blinks += blinksThisSecond
            distanceCm?.let { distSum += it; distN++ }
        }
        if (seconds < 60) return null
        val out = if (trusted >= MIN_TRUSTED_SEC) finish() else null
        seconds = 0; trusted = 0; blinks = 0; distSum = 0.0; distN = 0
        return out
    }

    private fun finish(): Minute {
        val rate = blinks * 60.0 / trusted
        val dist = if (distN > 0) distSum / distN else null
        val bz = z(rate, blinkHist.toList(), MIN_SPREAD_BLINK)
        val dz = dist?.let { z(it, distHist.toList(), MIN_SPREAD_DIST) }
        val unusual = (bz != null && bz <= UNUSUAL_Z) || (dz != null && dz <= UNUSUAL_Z)
        if (!unusual) {
            blinkHist.addLast(rate)
            if (blinkHist.size > MAX_MINUTES) blinkHist.removeFirst()
            dist?.let {
                distHist.addLast(it)
                if (distHist.size > MAX_MINUTES) distHist.removeFirst()
            }
        }
        return Minute(rate, dist, bz, dz, unusual, blinkHist.size)
    }
}
