package com.looka.app.eye

/** Provisional numbers — tuning target after T0 logs collected (Menna 2026-12-14). */
enum class BaselineState { LEARNING, PROVISIONAL, STABLE }

/**
 * Eye load v2, stage A (PROJECT.md 2026-11-28): the child's OWN normal blink rate, learned over days and kept on
 * the phone (numbers only). Plain Kotlin, unit-tested.
 *
 *  - Measured during phone use (a child's blink rate drops as soon as the phone is used — Chidi-Egboka 2022 —
 *    so a rate taken while talking would make every minute look "low").
 *  - One value per minute: blinks × 60 / reliable seconds, only if the minute had >= MIN_RELIABLE_SEC reliable
 *    seconds at >= 10 fps. Minutes with an alert (too close, low blink, staring, tired) are left out, so LOOKA
 *    does not learn the bad habit as "normal".
 *  - Ready after MIN_MINUTES such minutes (over any number of days); before that the caller keeps the session
 *    baseline. Baseline = MEDIAN of the last MAX_MINUTES minutes (one odd minute cannot move it; new minutes
 *    change it slowly), kept between FLOOR and CEIL per minute.
 *  - One baseline per blink detector (the CNN and the blendshape count differently): the caller stores it under the
 *    detector's name.
 * The numbers are first choices, to be tuned on the T0 logs.
 */
class ChildBaseline(stored: List<Double> = emptyList(), storedDays: List<String> = emptyList()) {
    companion object {
        const val MIN_MINUTES = 30
        const val MAX_MINUTES = 600 // ~10 hours of phone use
        const val MIN_RELIABLE_SEC = 45
        const val FLOOR = 6.0
        const val CEIL = 30.0

        // BaselineState thresholds — provisional numbers, one config object (Menna 2026-12-14).
        const val STABLE_MIN_MINUTES = 120
        const val STABLE_MIN_DAYS = 2
        const val STABLE_TOLERANCE = 0.10 // median must not shift > 10 % when the last 30 min were added

        fun parse(text: String?): List<Double> =
            text?.split(",")?.mapNotNull { it.trim().toDoubleOrNull() }?.filter { it.isFinite() && it >= 0 } ?: emptyList()

        fun parseDays(text: String?): List<String> =
            text?.split(",")?.map { it.trim() }?.filter { it.isNotEmpty() } ?: emptyList()

        fun median(values: List<Double>): Double {
            val s = values.sorted()
            val n = s.size
            return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2
        }
    }

    private val minutes = ArrayDeque(stored.takeLast(MAX_MINUTES))
    // parallel day key (yyyy-MM-dd) for each stored minute; "" when day is unknown (pre-upgrade data)
    private val days = ArrayDeque(
        storedDays.takeLast(MAX_MINUTES).let { d ->
            if (d.size < minutes.size) List(minutes.size - d.size) { "" } + d else d
        }
    )

    // the minute being collected
    private var seconds = 0
    private var reliableSec = 0
    private var blinks = 0
    private var flagged = false

    val minutesCollected: Int get() = minutes.size
    val ready: Boolean get() = minutes.size >= MIN_MINUTES

    /** The child's normal blinks per minute, or null while fewer than MIN_MINUTES good minutes are known. */
    val perMin: Double? get() = if (!ready) null else (Math.round(median(minutes.toList()) * 10) / 10.0).coerceIn(FLOOR, CEIL)

    /**
     * LEARNING  < 30 qualifying minutes.
     * STABLE    >= 120 qualifying minutes, on >= 2 distinct days, and the median shifted < 10 % when the last
     *           30 minutes were added (the baseline has settled).
     * PROVISIONAL everywhere else (>= 30 min but not yet STABLE).
     */
    val state: BaselineState get() {
        val n = minutes.size
        if (n < MIN_MINUTES) return BaselineState.LEARNING
        if (n < STABLE_MIN_MINUTES) return BaselineState.PROVISIONAL
        val distinctDays = days.filter { it.isNotEmpty() }.toSet().size
        if (distinctDays < STABLE_MIN_DAYS) return BaselineState.PROVISIONAL
        val all = minutes.toList()
        val prev = all.dropLast(MIN_MINUTES) // median without the last 30 minutes
        if (prev.isEmpty()) return BaselineState.PROVISIONAL
        val mAll = median(all)
        val mPrev = median(prev)
        return if (mPrev > 0.0 && Math.abs(mAll - mPrev) / mPrev < STABLE_TOLERANCE)
            BaselineState.STABLE else BaselineState.PROVISIONAL
    }

    /** An alert is on in this minute: leave the whole minute out. */
    fun markAlert() {
        flagged = true
    }

    /**
     * Once per second. `trusted` = the face was reliable AND the frame rate was high enough to count blinks.
     * `day` = yyyy-MM-dd of today (pass EyeService.dayKey(wall)).
     * Returns true when a minute was added (the caller saves `stored()` and `storedDays()`).
     */
    fun onSecond(trusted: Boolean, blinksThisSecond: Int, day: String = ""): Boolean {
        seconds++
        if (trusted) {
            reliableSec++
            blinks += blinksThisSecond
        }
        if (seconds < 60) return false
        val added = !flagged && reliableSec >= MIN_RELIABLE_SEC
        if (added) {
            minutes.addLast(blinks * 60.0 / reliableSec)
            days.addLast(day)
            while (minutes.size > MAX_MINUTES) { minutes.removeFirst(); days.removeFirst() }
        }
        seconds = 0
        reliableSec = 0
        blinks = 0
        flagged = false
        return added
    }

    /** For EyePrefs: "12.0,9.5,...". */
    fun stored(): String = minutes.joinToString(",") { String.format(java.util.Locale.US, "%.1f", it) }

    /** For EyePrefs: "2026-12-14,2026-12-13,...". */
    fun storedDays(): String = days.joinToString(",")
}
