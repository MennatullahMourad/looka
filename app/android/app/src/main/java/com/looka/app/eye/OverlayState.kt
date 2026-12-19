package com.looka.app.eye

/**
 * Child-facing texts of the native overlays, copied WORD FOR WORD from the web app so both say the same thing,
 * with the boy and girl forms (decision 2026-11-21 "Child profile", CONTRACT v0.2 draft §5.7):
 * app/src/lib/alertContent.ts (REST_CONTENT, REST_WAIT_LABEL, TOO_CLOSE_REST_SECONDS),
 * app/src/screens/TooCloseAlert.tsx, app/src/screens/Lock.tsx and the reminder of
 * app/src/components/TransitionGate.tsx. Lengths are the web's MOCK values (not in CONTRACT v0.1).
 */
/** Egyptian Arabic counting, same as app/src/lib/arabicCount.ts: 1 «دقيقة واحدة», 2 «دقيقتين», 3–10 «3 دقايق», 11+ «11 دقيقة». */
data class CountWord(val one: String, val two: String, val few: String, val many: String)
val MINUTE = CountWord("دقيقة واحدة", "دقيقتين", "دقايق", "دقيقة")
val SECOND = CountWord("ثانية واحدة", "ثانيتين", "ثواني", "ثانية")
fun count(n: Int, w: CountWord): String = when {
    n == 1 -> w.one
    n == 2 -> w.two
    n in 3..10 -> "$n ${w.few}"
    else -> "$n ${w.many}"
}

object AlertContent {
    /** The same text for a boy and for a girl (web: lib/alertContent.ts `Gendered`). */
    data class Gendered(val boy: String, val girl: String) {
        fun pick(girl: Boolean) = if (girl) this.girl else boy
    }

    data class Rest(val title: Gendered, val body: Gendered, val seconds: Int, val pose: String)

    val REST = mapOf(
        // T5 (2026-11-28): no countdown; it closes when the child moves back (AlertPolicy "close")
        "too_close" to Rest(
            Gendered("إنت قريب أوي من الشاشة!", "إنتي قريبة أوي من الشاشة!"),
            Gendered("ابعد شوية لورا، كده عينك هترتاح.", "ابعدي شوية لورا، كده عينك هترتاح."),
            0, "surprised",
        ),
        // T5 break: 2 minutes, one off-screen activity (BREAK_ACTIVITIES, chosen by AlertPolicy)
        "break" to Rest(
            Gendered("يلا نرتاح دقيقتين!", "يلا نرتاح دقيقتين!"),
            Gendered("", ""),
            120, "clock",
        ),
        // v2 long break (5 min, LongBreak.kt): web text in app/src/lib/alertContent.ts LONG_BREAK_TEXT
        "long_break" to Rest(
            Gendered("بطاريتي خلصت خالص! يلا نريّح 5 دقايق", "بطاريتي خلصت خالص! يلا نريّح 5 دقايق"),
            Gendered("سيب الموبايل وريّح عينيك، ولما العدّاد يخلص نكمّل سوا.", "سيبي الموبايل وريّحي عينيكي، ولما العدّاد يخلص نكمّل سوا."),
            300, "sleep",
        ),
        "low_blink" to Rest( // title as alertContent.ts since 2026-11-22; low_blink events show the banner instead
            Gendered("متنساش ترمش", "متنسيش ترمشي"),
            Gendered("ارمش براحة وبشويش لحد ما العدّاد يخلّص.", "ارمشي براحة وبشويش لحد ما العدّاد يخلّص."),
            10, "think",
        ),
        "long_stare" to Rest(
            Gendered("بص بعيد شوية", "بصّي بعيد شوية"),
            Gendered("بص على حاجة بعيدة في الأوضة لحد ما العدّاد يخلّص.", "بصّي على حاجة بعيدة في الأوضة لحد ما العدّاد يخلّص."),
            20, "side",
        ),
        "eyes_tired" to Rest(
            Gendered("عينيك محتاجة راحة", "عينيكي محتاجة راحة"), // alertContent.ts since 2026-11-23
            Gendered(
                "اقفل عينيك أو بص بعيد لحد ما العدّاد يخلّص، وبعدها كمّل.",
                "اقفلي عينيكي أو بصّي بعيد لحد ما العدّاد يخلّص، وبعدها كمّلي.",
            ),
            60, "sleep",
        ),
    )
    val WAIT = Gendered("استنى شوية", "استني شوية")

    /** T5 hint banners, word for word from app/src/lib/alertContent.ts HINT_TEXT. */
    val HINT_TEXT = mapOf(
        "too_close" to Gendered("ابعد شوية عن الشاشة 👋", "ابعدي شوية عن الشاشة 👋"),
        "low_blink" to Gendered("متنساش ترمش 👀", "متنسيش ترمشي 👀"),
        "long_stare" to Gendered("بص على حاجة بعيدة شوية 👀", "بصّي على حاجة بعيدة شوية 👀"),
        "eyes_tired" to Gendered("ريّح عينيك شوية، غمّضهم ثواني 😌", "ريّحي عينيكي شوية، غمّضيهم ثواني 😌"),
    )
    val PRAISE = Gendered("برافو عليك! كده عينيك مرتاحة 👏", "برافو عليكي! كده عينيكي مرتاحة 👏")
    val BREAK_ACTIVITIES = listOf(
        Gendered("قوم اتمطّع وارفع إيديك لفوق، وخد نفس عميق.", "قومي اتمطّعي وارفعي إيديكي لفوق، وخدي نفس عميق."),
        Gendered("بص على أبعد حاجة في الأوضة، وقول لونها بصوت عالي.", "بصّي على أبعد حاجة في الأوضة، وقولي لونها بصوت عالي."),
        Gendered("غمّض عينيك واسمع الأصوات اللي حواليك. سمعت كام صوت؟", "غمّضي عينيكي واسمعي الأصوات اللي حواليكي. سمعتي كام صوت؟"),
        Gendered("قوم اشرب كوباية مياه وارجع.", "قومي اشربي كوباية مياه وارجعي."),
        Gendered("حط إيديك على عينيك من غير ما تضغط، واتنفس براحة 5 مرات.", "حطي إيديكي على عينيكي من غير ما تضغطي، واتنفسي براحة 5 مرات."),
    )

    /** low_blink banner (decision 2026-11-22, CONTRACT §5.10), word for word from EyeAlertGate.tsx. */
    val BLINK_BANNER = Gendered("متنساش ترمش 👀", "متنسيش ترمشي 👀")
    const val BANNER_MS = 5_000L // EyeAlertGate.tsx BANNER_MS
    const val CONTINUE = "تمام!"

    const val BREAK_SECONDS = 120 // Lock.tsx: IDEA.md Part 3, 2-minute eye break
    fun breakTitle(reason: String) = if (reason == "sleep") "وقت راحة قبل النوم!" else "وقت راحة قبل المذاكرة!"
    private val BREAK_LOOK = Gendered(
        "عينك محتاجة ترتاح. بصّ من الشباك على أبعد حاجة دقيقتين،",
        "عينك محتاجة ترتاح. بصّي من الشباك على أبعد حاجة دقيقتين،",
    )
    /** Lock.tsx break step, second line under the chosen break sentence (since 2026-11-23). */
    val LOOK_FAR = Gendered(
        "بصّ من الشباك على أبعد حاجة لحد ما العدّاد يخلّص.",
        "بصّي من الشباك على أبعد حاجة لحد ما العدّاد يخلّص.",
    )
    private val GOOD_NIGHT = Gendered("وبعدين تصبح على خير.", "وبعدين تصبحي على خير.")
    fun breakBody(reason: String, girl: Boolean) =
        BREAK_LOOK.pick(girl) + "\n" + if (reason == "sleep") GOOD_NIGHT.pick(girl) else "وبعدين نفتح الكتاب سوا."
    fun lockTitle(reason: String) = if (reason == "sleep") "وقت النوم!" else "وقت المذاكرة!"
    private val ASK_PARENT = Gendered("اطلب من ماما أو بابا الرقم السري", "اطلبي من ماما أو بابا الرقم السري")
    private val TO_GO_ON = Gendered("عشان تكمّل", "عشان تكمّلي")
    fun lockBody(girl: Boolean) = ASK_PARENT.pick(girl) + "\n" + TO_GO_ON.pick(girl)
    /** Kotlin-only (the web PinPad says «الرقم غلط، جرّب تاني» in one form, to the parent): left as it was. */
    const val WRONG_PIN = "الرقم مش صح، جرّب تاني"

    /** 30-min reminder, like TransitionGate.tsx: «فاضل N دقيقة على X، خلّص/خلّصي اللي في إيدك». */
    private val FINISH = Gendered("خلّص", "خلّصي")
    fun reminder(kind: String, minutes: Int, girl: Boolean) =
        "فاضل ${count(minutes, MINUTE)} على ${if (kind == "sleep") "النوم" else "المذاكرة"}، ${FINISH.pick(girl)} اللي في إيدك"
}

/** The child's gender for texts and clips (CONTRACT v0.2 draft §5.7). Nothing / anything else stored = boy. */
object ChildProfile {
    fun isGirl(stored: String?) = stored == "girl"

    /** Clip to play: `<id>_girl` for a girl when that file exists, else `<id>` (same names as assets/voice). */
    fun clipFor(id: String, girl: Boolean, exists: (String) -> Boolean): String =
        if (girl && exists("${id}_girl")) "${id}_girl" else id
}

/**
 * What the native overlays should show (plain Kotlin, unit-tested); OverlayManager draws it.
 * Rules:
 * - Overlays are drawn only while LOOKA is NOT in the foreground; in the foreground the web UI shows its own
 *   alert / dim / lock (no double layer).
 * - One rest alert at a time; eyes_tired replaces a milder one (same rule as the web). No alert while locked.
 * - An alert closes with «تمام!» only after its countdown; the lock goes break (2 min) -> PIN.
 * - A right PIN removes the lock and the dim layer.
 */
class OverlayState {
    data class Alert(val kind: String, val startMs: Long, val seconds: Int)
    data class Lock(val reason: String, val startMs: Long, val breakDone: Boolean = false)
    data class Layers(val dimLevel: Double, val alert: Alert?, val lock: Lock?)

    var alert: Alert? = null
        private set
    var dimLevel = 0.0
        private set
    var lock: Lock? = null
        private set

    /** Returns false when the alert is ignored (unknown kind, locked, or a milder alert is already open). */
    fun showAlert(kind: String, nowMs: Long): Boolean {
        val rest = AlertContent.REST[kind] ?: return false
        if (lock != null) return false
        val open = alert
        // the T5 break replaces any alert; otherwise one at a time (eyes_tired may replace a milder one)
        if (open != null && kind != "break" && kind != "long_break" && !(kind == "eyes_tired" && open.kind != "eyes_tired")) return false
        if (open?.kind == "long_break" && kind != "long_break") return false // nothing replaces the long break
        alert = Alert(kind, nowMs, rest.seconds)
        cornerUntilMs = null // the full screen replaces Looka in the corner
        return true
    }

    fun alertSecondsLeft(nowMs: Long): Int {
        val a = alert ?: return 0
        val left = a.seconds - ((nowMs - a.startMs) / 1000).toInt()
        return left.coerceAtLeast(0)
    }

    /** «تمام!»: closes the alert only when its countdown is over. */
    fun dismissAlert(nowMs: Long): Boolean {
        if (alert == null || alertSecondsLeft(nowMs) > 0) return false
        alert = null
        return true
    }

    fun hasTooCloseAlert(): Boolean = alert?.kind == "too_close"

    /** T5 "close": the child moved back (or left the camera); only the too_close alert closes this way. */
    fun closeTooClose(): Boolean {
        if (alert?.kind != "too_close") return false
        alert = null
        return true
    }

    /** LOOKA came to the foreground: the web takes over, the native alert is dropped. */
    fun clearAlert() {
        alert = null
        bannerUntilMs = null // the banner is dropped too (the web shows its own)
        cornerUntilMs = null
    }

    fun setDim(level: Double) {
        dimLevel = if (level.isNaN() || level < 0.01) 0.0 else level.coerceAtMost(1.0)
    }

    /** Keeps the running lock (and its break timer) if already locked. */
    fun lock(reason: String, nowMs: Long) {
        if (lock == null) lock = Lock(reason, nowMs)
        alert = null
        cornerUntilMs = null
    }

    fun breakSecondsLeft(nowMs: Long): Int {
        val l = lock ?: return 0
        return (AlertContent.BREAK_SECONDS - ((nowMs - l.startMs) / 1000).toInt()).coerceAtLeast(0)
    }

    /** «تمام!» after the 2-minute break -> PIN pad. */
    fun finishBreak(nowMs: Long): Boolean {
        val l = lock ?: return false
        if (breakSecondsLeft(nowMs) > 0) return false
        lock = l.copy(breakDone = true)
        return true
    }

    /** End time (ms) of the low_blink banner; null = no banner. */
    var bannerUntilMs: Long? = null
        private set

    /** low_blink: a small 5 s banner, never a full-screen alert (decision 2026-11-22). Not while locked. */
    fun showBanner(nowMs: Long): Boolean {
        if (lock != null) return false
        bannerUntilMs = nowMs + AlertContent.BANNER_MS
        return true
    }

    /**
     * too_close hint (decision 2026-11-28 "Too close stays immediate"): a small Looka in a corner that does not block
     * the screen, saying her line. It goes when the full screen opens, the child moves back, the lock comes, or after
     * CORNER_MAX_MS. End time in ms; null = no corner.
     */
    var cornerUntilMs: Long? = null
        private set

    fun showCorner(nowMs: Long): Boolean {
        if (lock != null || alert != null) return false
        cornerUntilMs = nowMs + CORNER_MAX_MS
        return true
    }

    fun hideCorner() {
        cornerUntilMs = null
    }

    /** Like the banner: only while LOOKA is not in front, not under the lock or a full-screen alert. */
    fun cornerVisible(nowMs: Long, appInForeground: Boolean): Boolean {
        val until = cornerUntilMs ?: return false
        return !appInForeground && lock == null && alert == null && nowMs < until
    }

    companion object {
        /** Longest line (~7 s) + the 5 s before the full screen + slack. */
        const val CORNER_MAX_MS = 15_000L
    }

    /** Drawn only while LOOKA is not in the foreground (the web shows its own banner), not under the lock. */
    fun bannerVisible(nowMs: Long, appInForeground: Boolean): Boolean {
        val until = bannerUntilMs ?: return false
        return !appInForeground && lock == null && nowMs < until
    }

    /** For getLockState(): true while the lock (break or PIN step) is on, whether drawn or not. */
    val isLocked: Boolean get() = lock != null

    /** Right PIN: everything goes away. */
    fun unlock() {
        lock = null
        dimLevel = 0.0
        alert = null
    }

    fun visible(appInForeground: Boolean): Layers =
        if (appInForeground) Layers(0.0, null, null)
        else Layers(dimLevel, if (lock != null) null else alert, lock)
}
