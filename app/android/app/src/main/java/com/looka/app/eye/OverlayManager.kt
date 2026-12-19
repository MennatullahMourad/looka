package com.looka.app.eye

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.GridLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView

/**
 * Native overlays over other apps (TYPE_APPLICATION_OVERLAY, needs SYSTEM_ALERT_WINDOW):
 * dim layer (not touchable), rest alert (card + countdown + «تمام!»), lock (2-minute break -> PIN pad).
 * What is shown is decided by OverlayState (unit-tested); this object only draws it. Main thread only.
 * Colours from docs/DESIGN.md; texts from AlertContent (same as the web).
 * Overlays are drawn only while LOOKA is not in the foreground (the web UI shows its own then).
 * Limits: the Home and Recents buttons cannot be blocked by an app overlay; Back is swallowed.
 */
@SuppressLint("StaticFieldLeak") // holds the application context only
object OverlayManager {
    private const val TAG = "LOOKA_EYE"
    private val PIN_LENGTH = PinHash.PIN_LENGTH // PinPad.tsx PIN_LENGTH

    private val state = OverlayState()
    private val main = Handler(Looper.getMainLooper())
    private var app: Context? = null
    private var wm: WindowManager? = null

    @Volatile var appInForeground = false
        private set

    private var dimView: View? = null
    private var alertView: View? = null
    private var lockView: View? = null
    private var shownAlert: OverlayState.Alert? = null
    private var shownLockStep: String? = null
    private var pinTyped = ""
    private var pinError = false
    private var pinLockedMs = 0L

    fun init(context: Context) {
        if (app != null) return
        app = context.applicationContext
        wm = context.applicationContext.getSystemService(Context.WINDOW_SERVICE) as WindowManager
        VoicePlayer.init(context)
        AlertLines.load(context)
    }

    /** "study" / "sleep" for the clip ids (lock reasons are the transition kinds). */
    private fun kindOf(reason: String) = if (reason == "sleep") "sleep" else "study"
    private var restDoneSpokenFor: OverlayState.Alert? = null

    // Alerts v2 (Menna 2026-11-23): one of 4 sentences per alert, shown AND spoken (same as the web screens).
    // Chosen once per alert / lock / banner; the clip ids are the lines.json ids (AlertLines).
    private var alertClip = ""
    private var alertDoneClip = ""
    private var lockClipsFor: Pair<String, Long>? = null // reason + start of the lock the clips below belong to
    private var breakClip = ""
    private var lockClip = ""
    private var bannerClip = "low_blink"
    private var bannerText: String? = null // T5: the banner's own text (hint / praise); null = the clip's line
    private var bannerPraise = false
    private var bannerDirty = false
    private var breakActivity = 0 // T5 break: which BREAK_ACTIVITIES line

    /** Girl texts when setChildProfile said "girl" (nothing stored = boy). */
    private fun girl(): Boolean = app?.let { EyePrefs(it).childIsGirl } ?: false

    fun canDraw(context: Context) = Settings.canDrawOverlays(context)

    // ---- commands (plugin + service) ----

    /** T5: show what the alert policy decided (LOOKA in the background; in front the web shows it). */
    fun apply(n: AlertPolicy.Nudge) {
        val now = System.currentTimeMillis()
        if (n.action != "close") { closeAfterVoice = false; closeWaitToken++ } // anything new drops a close that was waiting for the voice
        when (n.action) {
            "hint" -> {
                val signal = n.signal ?: return
                if (signal == "too_close") {
                    // decision 2026-11-28: Looka in the corner (screen not blocked) says her line; the full screen
                    // comes 5 s after the line ends (AlertPolicy.hintLineEnded via onHintLineEnded)
                    if (!state.showCorner(now)) return
                    cornerClip = hintClip(signal)
                    cornerSpoken = false
                    cornerDirty = true
                    main.postDelayed({ render() }, OverlayState.CORNER_MAX_MS + 50)
                    render()
                    return
                }
                if (!state.showBanner(now)) return
                bannerText = AlertContent.HINT_TEXT[signal]?.pick(girl())
                bannerPraise = false
                bannerClip = hintClip(signal)
                startBanner()
            }
            "full" -> state.showAlert("too_close", now)
            "close" -> {
                state.hideCorner()
                // the child moved back while Looka is still saying the sentence: let her finish, then close
                // (a lost camera, praise=false, closes at once). Dec 19: the voice was cut off by the close.
                if (n.praise && state.hasTooCloseAlert() && VoicePlayer.isPlaying(alertClip)) {
                    closeAfterVoice = true
                    // safety: if the clip never reports its end, close after its length + 1 s (8 s when unknown)
                    val ms = VoicePlayer.durationMs().let { if (it > 0) it + 1000L else 8000L }
                    val token = ++closeWaitToken
                    main.postDelayed({ if (token == closeWaitToken) onAlertVoiceEnded() }, ms)
                }
                else closeTooCloseNow(n.praise, now)
            }
            "rest" -> state.showAlert(n.signal ?: return, now) // long_stare / eyes_tired, as before T5
            "break" -> {
                breakActivity = n.activity.coerceIn(0, AlertContent.BREAK_ACTIVITIES.size - 1)
                state.showAlert("break", now)
            }
            // seconds = what is left (shown again after LOOKA left the front): start the countdown that much earlier
            "longBreak" -> state.showAlert("long_break", now - (LongBreak.SECONDS - n.seconds.coerceIn(0, LongBreak.SECONDS)) * 1000L)
        }
        render()
    }

    /** back_ok came while the too_close sentence was being spoken: close when it ends (cleared by any other command). */
    private var closeAfterVoice = false
    private var closeWaitToken = 0 // a newer wait (or any new command) makes an older safety timer do nothing

    private fun closeTooCloseNow(praise: Boolean, now: Long) {
        if (state.closeTooClose() && praise && state.showBanner(now)) {
            bannerText = AlertContent.PRAISE.pick(girl())
            bannerPraise = true
            bannerClip = "" // praise voice not recorded yet: silent
            startBanner()
        }
    }

    /** The too_close sentence ended (or was stopped): do the close that was waiting for it. */
    private fun onAlertVoiceEnded() {
        main.post {
            if (!closeAfterVoice) return@post
            closeAfterVoice = false
            closeTooCloseNow(true, System.currentTimeMillis())
            render()
        }
    }

    /** A spoken variant without the ones that talk about a countdown (the banner has none). */
    private fun hintClip(signal: String): String {
        val ok = AlertLines.variantsOf(signal).filter { AlertLines.lineFor(it, girl())?.contains("العدّاد") != true }
        return if (ok.isEmpty()) AlertLines.pickVariant(signal) else ok[(Math.random() * ok.size).toInt().coerceAtMost(ok.size - 1)]
    }

    private fun startBanner() {
        bannerSpoken = false
        bannerDirty = true
        main.postDelayed({ render() }, AlertContent.BANNER_MS + 50)
    }

    fun showAlert(kind: String): Boolean {
        // low_blink (decision 2026-11-22, CONTRACT §5.10): the gentle 5 s banner, never the full-screen card
        if (kind == "low_blink") return showBanner()
        val ok = state.showAlert(kind, System.currentTimeMillis())
        render()
        return ok
    }

    private fun showBanner(): Boolean {
        val ok = state.showBanner(System.currentTimeMillis())
        bannerSpoken = false
        bannerClip = AlertLines.pickVariant("low_blink") // one of 4, shown and spoken (EyeAlertGate.tsx)
        bannerText = null
        bannerPraise = false
        bannerDirty = true
        render()
        main.postDelayed({ render() }, AlertContent.BANNER_MS + 50) // it goes away by itself
        return ok
    }

    fun dim(level: Double) {
        state.setDim(level)
        render()
    }

    fun lock(reason: String) {
        state.lock(reason, System.currentTimeMillis())
        render()
    }

    /** Right PIN (from the web lock screen or the overlay): lock and dim go away. */
    fun unlocked() {
        app?.let { EyePrefs(it).lastPinUnlockMs = System.currentTimeMillis() } // only called after a right PIN
        state.unlock()
        pinTyped = ""
        pinError = false
        render()
    }

    val isLocked get() = state.isLocked

    /** Set by EyeService: Looka starts / finishes her too_close corner line -> AlertPolicy.hintLineStarted / Ended (main thread). */
    var onHintLineStarted: (() -> Unit)? = null
    var onHintLineEnded: (() -> Unit)? = null

    /** back_ok while Looka is in the corner: she goes (no full screen came). */
    fun hideCorner() {
        if (state.cornerUntilMs == null) return
        state.hideCorner()
        render()
    }

    /** An excepted app came to the front (CONTRACT §5.14 draft): the open eye alert / banner goes; dim and lock stay. */
    fun clearEyeAlerts() {
        state.clearAlert()
        render()
    }

    fun setForeground(foreground: Boolean) {
        appInForeground = foreground
        if (foreground) state.clearAlert() // the web shows its own alerts in the foreground
        render()
    }

    // ---- drawing ----

    private val ticker = object : Runnable {
        override fun run() {
            render()
            if (alertView != null || (lockView != null && shownLockStep == "break")) main.postDelayed(this, 500)
        }
    }

    private fun render() {
        val ctx = app ?: return
        val w = wm ?: return
        val layers = state.visible(appInForeground)
        if (!Settings.canDrawOverlays(ctx)) {
            if (layers.dimLevel > 0 || layers.alert != null || layers.lock != null) {
                Log.w(TAG, "overlay not drawn: SYSTEM_ALERT_WINDOW not granted")
            }
            removeAll(w)
            return
        }
        val now = System.currentTimeMillis()

        // dim (bottom)
        if (layers.dimLevel > 0) {
            val v = dimView ?: View(ctx).apply { setBackgroundColor(Color.BLACK) }.also {
                dimView = it // set first: addTop re-adds the alert / lock above the dim layer
                addTop(w, it, dimParams(layers.dimLevel))
            }
            // Android 12+ blocks touches through overlays above 0.8 opacity; the web's darkest level is 0.6
            val p = v.layoutParams as WindowManager.LayoutParams
            val alpha = layers.dimLevel.coerceAtMost(0.8).toFloat()
            if (p.alpha != alpha) { p.alpha = alpha; w.updateViewLayout(v, p) }
        } else dimView = remove(w, dimView)

        // alert (above dim)
        val alert = layers.alert
        if (alert != null) {
            if (alertView == null || shownAlert != alert) {
                val fresh = shownAlert != alert
                if (fresh) {
                    // the break has no lines of its own yet: a rest sentence (eyes_tired family) is spoken
                    alertClip = AlertLines.pickVariant(if (alert.kind == "break" || alert.kind == "long_break") "eyes_tired" else alert.kind)
                    alertDoneClip = AlertLines.pickVariant("rest_done")
                }
                alertView = remove(w, alertView)
                alertView = buildAlert(ctx, alert).also { addTop(w, it, fullParams(focusable = true)) }
                shownAlert = alert
                startTicker()
                if (fresh) VoicePlayer.play(alertClip) { onAlertVoiceEnded() } // Looka says the sentence on the card (spoken alerts)
            }
            updateAlert(now)
            if (alert.seconds > 0 && state.alertSecondsLeft(now) == 0 && restDoneSpokenFor != alert) {
                restDoneSpokenFor = alert
                VoicePlayer.play(alertDoneClip)
            }
        } else {
            if (alertView != null) VoicePlayer.stopIf(alertClip, alertDoneClip)
            alertView = remove(w, alertView)
            shownAlert = null
        }

        // lock (top)
        val lock = layers.lock
        if (lock != null) {
            val step = if (lock.breakDone) "pin" else "break"
            val lockKey = lock.reason to lock.startMs
            if (lockClipsFor != lockKey) { // a new lock: pick its two sentences (Lock.tsx breakClip / lockClip)
                lockClipsFor = lockKey
                breakClip = AlertLines.pickVariant("break_${kindOf(lock.reason)}")
                lockClip = AlertLines.pickVariant("lock_${kindOf(lock.reason)}")
            }
            if (lockView == null || shownLockStep != step) {
                lockView = remove(w, lockView)
                lockView = (if (step == "break") buildBreak(ctx, lock) else buildPin(ctx, lock))
                    .also { addTop(w, it, fullParams(focusable = true)) }
                shownLockStep = step
                if (step == "break") startTicker()
                VoicePlayer.play(if (step == "break") breakClip else lockClip)
            }
            if (step == "break") updateBreak(now)
        } else {
            if (lockView != null) VoicePlayer.stopIf(breakClip, lockClip)
            lockView = remove(w, lockView)
            shownLockStep = null
        }

        // low_blink banner (5 s, does not block the app below)
        if (state.bannerVisible(now, appInForeground)) {
            if (bannerDirty) {
                bannerDirty = false
                bannerView = remove(w, bannerView)
            }
            if (bannerView == null) {
                bannerView = buildBanner(ctx).also { w.addView(it, bannerParams(ctx)) }
                Log.i(TAG, "low_blink banner shown ms=${AlertContent.BANNER_MS}")
            }
            if (!bannerSpoken) {
                bannerSpoken = true
                if (bannerClip.isNotEmpty()) VoicePlayer.play(bannerClip) // <id>_girl.mp3 for a girl when present
            }
        } else if (bannerView != null) {
            bannerView = remove(w, bannerView)
            Log.i(TAG, "low_blink banner hidden")
        }

        // too_close: Looka in the corner (does not block the app below)
        if (state.cornerVisible(now, appInForeground)) {
            if (cornerDirty) {
                cornerDirty = false
                cornerView = remove(w, cornerView)
            }
            if (cornerView == null) {
                cornerView = buildCorner(ctx).also { w.addView(it, cornerParams(ctx)) }
                Log.i(TAG, "too_close corner shown")
            }
            if (!cornerSpoken) {
                cornerSpoken = true
                // her line; the 5 s to the full screen start when it ends (no clip / voice off: at once)
                VoicePlayer.stop() // first: ends an older clip's callback before this line is marked as started
                onHintLineStarted?.invoke()
                VoicePlayer.play(cornerClip) { onHintLineEnded?.invoke() }
            }
        } else if (cornerView != null) {
            cornerView = remove(w, cornerView)
            Log.i(TAG, "too_close corner hidden")
        }
    }

    private var cornerView: View? = null
    private var cornerClip = "too_close"
    private var cornerSpoken = false
    private var cornerDirty = false

    /**
     * Corner window: bottom end, wrap size. Same flags as the banner: FLAG_NOT_TOUCHABLE + FLAG_NOT_FOCUSABLE, so every
     * touch and Back go to the app below, and window alpha 0.8 (Android 12+ untrusted-touch rule).
     */
    private fun cornerParams(ctx: Context) = WindowManager.LayoutParams(
        ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, overlayType(),
        WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
        PixelFormat.TRANSLUCENT,
    ).apply {
        gravity = Gravity.BOTTOM or Gravity.END
        x = dp(ctx, 12)
        y = dp(ctx, 96)
        alpha = 0.8f
    }

    /** Small Looka (pose stop) with her line in a white bubble above her. */
    private fun buildCorner(ctx: Context): View {
        val col = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            layoutDirection = View.LAYOUT_DIRECTION_RTL
        }
        val line = AlertLines.lineFor(cornerClip, girl()) ?: AlertContent.HINT_TEXT["too_close"]?.pick(girl())
        if (line != null) {
            val bubble = text(ctx, line, 15f, BLUE_TITLE, bold = true).apply {
                maxWidth = dp(ctx, 220)
                val pad = dp(ctx, 10)
                setPadding(pad, pad, pad, pad)
                background = GradientDrawable().apply {
                    setColor(Color.WHITE)
                    cornerRadius = dp(ctx, 16).toFloat()
                    setStroke(dp(ctx, 2), TEAL)
                }
            }
            col.addView(bubble, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT))
            col.addView(View(ctx), LinearLayout.LayoutParams(1, dp(ctx, 6)))
        }
        mascot(ctx, "stop", 96)?.let { col.addView(it) }
        return col
    }

    private var bannerView: View? = null
    private var bannerSpoken = false

    /**
     * Banner window: top of the screen, wrap height. FLAG_NOT_TOUCHABLE — touches go to the app below, so the game
     * goes on — plus FLAG_NOT_FOCUSABLE, so Back and the keyboard also stay with the app (both are needed:
     * NOT_FOCUSABLE alone would still catch taps on the banner itself). Window alpha 0.8: Android 12+ blocks touches
     * that pass through another app's overlay above 0.8 opacity, so taps on the banner's own area reach the app too.
     */
    private fun bannerParams(ctx: Context) = WindowManager.LayoutParams(
        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, overlayType(),
        WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
        PixelFormat.TRANSLUCENT,
    ).apply {
        gravity = Gravity.TOP
        y = dp(ctx, 28)
        alpha = 0.8f
    }

    /** White pill with Looka (pose think) and «متنساش ترمش 👀» / «متنسيش ترمشي 👀» (EyeAlertGate.tsx). */
    private fun buildBanner(ctx: Context): View {
        val root = FrameLayout(ctx).apply { layoutDirection = View.LAYOUT_DIRECTION_RTL }
        val row = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            val pad = dp(ctx, 10)
            setPadding(dp(ctx, 14), pad, dp(ctx, 14), pad)
            background = GradientDrawable().apply {
                setColor(Color.WHITE)
                cornerRadius = dp(ctx, 20).toFloat()
                setStroke(dp(ctx, 2), TEAL)
            }
        }
        mascot(ctx, if (bannerPraise) "happy" else "think", 44)?.let { row.addView(it) }
        row.addView(View(ctx), LinearLayout.LayoutParams(dp(ctx, 10), 1))
        val shown = bannerText ?: AlertLines.lineFor(bannerClip, girl())?.let { "$it 👀" } ?: AlertContent.BLINK_BANNER.pick(girl())
        row.addView(text(ctx, shown, 18f, BLUE_TITLE, bold = true))
        root.addView(row, FrameLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER_HORIZONTAL))
        return root
    }

    private fun startTicker() {
        main.removeCallbacks(ticker)
        main.postDelayed(ticker, 500)
    }

    /** Adds `v` on top and keeps the z-order dim < alert < lock by re-adding the layers above it. */
    private fun addTop(w: WindowManager, v: View, p: WindowManager.LayoutParams) {
        val above = when (v) {
            dimView -> listOfNotNull(alertView, lockView)
            else -> if (lockView != null && v !== lockView) listOf(lockView!!) else emptyList()
        }.filter { it !== v }
        above.forEach { runCatching { w.removeView(it) } }
        w.addView(v, p)
        above.forEach { w.addView(it, it.layoutParams) }
    }

    private fun remove(w: WindowManager, v: View?): View? {
        if (v != null) runCatching { w.removeView(v) }
        return null
    }

    private fun removeAll(w: WindowManager) {
        bannerView = remove(w, bannerView)
        cornerView = remove(w, cornerView)
        dimView = remove(w, dimView)
        alertView = remove(w, alertView)
        lockView = remove(w, lockView)
        shownAlert = null
        shownLockStep = null
    }

    private fun overlayType() =
        if (Build.VERSION.SDK_INT >= 26) WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        else @Suppress("DEPRECATION") WindowManager.LayoutParams.TYPE_PHONE

    private fun dimParams(level: Double) = WindowManager.LayoutParams(
        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT, overlayType(),
        WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
        PixelFormat.TRANSLUCENT,
    ).apply { alpha = level.coerceAtMost(0.8).toFloat() }

    /** Full screen, touchable (blocks the app below); focusable so Back reaches our root and is swallowed. */
    private fun fullParams(focusable: Boolean) = WindowManager.LayoutParams(
        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT, overlayType(),
        WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
            (if (focusable) 0 else WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE),
        PixelFormat.TRANSLUCENT,
    )

    // ---- views (built in code; RTL Arabic) ----

    private const val PURPLE = 0xFF8B6BE0.toInt()
    private const val BLUE_TITLE = 0xFF1F4FA0.toInt()
    private const val TEAL = 0xFF1FA39A.toInt() // DESIGN.md --teal (banner border, as EyeAlertGate.tsx)
    private const val MUTED = 0xFF5A6B85.toInt()
    private const val YELLOW = 0xFFFFC93C.toInt()
    private const val ALERT_BACKDROP = 0x73242C6E // rgba(36,44,110,0.45) (DESIGN.md: alert over another app)

    /** Root that swallows Back. */
    private class Root(ctx: Context) : FrameLayout(ctx) {
        init {
            layoutDirection = View.LAYOUT_DIRECTION_RTL
            isFocusable = true
            isFocusableInTouchMode = true
        }
        override fun dispatchKeyEvent(event: KeyEvent): Boolean =
            if (event.keyCode == KeyEvent.KEYCODE_BACK) true else super.dispatchKeyEvent(event)
    }

    private fun dp(ctx: Context, v: Int) =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), ctx.resources.displayMetrics).toInt()

    private fun text(ctx: Context, s: String, sp: Float, color: Int, bold: Boolean = false) = TextView(ctx).apply {
        text = s
        textSize = sp
        setTextColor(color)
        gravity = Gravity.CENTER
        textDirection = View.TEXT_DIRECTION_RTL
        if (bold) setTypeface(typeface, Typeface.BOLD)
        setLineSpacing(0f, 1.25f)
    }

    private fun mascot(ctx: Context, pose: String, sizeDp: Int): View? = try {
        ctx.assets.open("public/looka/$pose.png").use { input ->
            // full resolution (was inSampleSize = 2, which halved Looka and made her blurry on the alerts)
            val bmp = BitmapFactory.decodeStream(input)
            ImageView(ctx).apply {
                setImageBitmap(bmp)
                adjustViewBounds = true
                layoutParams = LinearLayout.LayoutParams(dp(ctx, sizeDp), dp(ctx, sizeDp))
            }
        }
    } catch (e: Exception) {
        null // image missing (web assets not synced): the texts still work
    }

    private fun button(ctx: Context, label: String, onClick: () -> Unit) = Button(ctx).apply {
        text = label
        isAllCaps = false
        textSize = 20f
        setTextColor(Color.WHITE)
        setTypeface(typeface, Typeface.BOLD)
        background = GradientDrawable().apply { setColor(PURPLE); cornerRadius = dp(ctx, 27).toFloat() }
        minHeight = dp(ctx, 54)
        setOnClickListener { onClick() }
    }

    private fun panel(ctx: Context) = LinearLayout(ctx).apply {
        orientation = LinearLayout.VERTICAL
        gravity = Gravity.CENTER_HORIZONTAL
        val pad = dp(ctx, 22)
        setPadding(pad, pad, pad, pad)
        background = GradientDrawable().apply { setColor(0xF5FFFFFF.toInt()); cornerRadius = dp(ctx, 28).toFloat() }
    }

    private fun gap(ctx: Context, h: Int) = View(ctx).apply { layoutParams = LinearLayout.LayoutParams(1, dp(ctx, h)) }

    private var alertCountdown: TextView? = null
    private var alertDone: TextView? = null
    private var alertButton: Button? = null

    private fun buildAlert(ctx: Context, alert: OverlayState.Alert): View {
        val rest = AlertContent.REST.getValue(alert.kind)
        val root = Root(ctx).apply { setBackgroundColor(ALERT_BACKDROP) }
        val p = panel(ctx)
        mascot(ctx, rest.pose, 130)?.let { p.addView(it) }
        val line = AlertLines.lineFor(alertClip, girl()) // the sentence Looka says; null = no lines file
        if (alert.kind == "break") {
            p.addView(text(ctx, rest.title.pick(girl()), 24f, BLUE_TITLE, bold = true))
            p.addView(gap(ctx, 8))
            p.addView(text(ctx, AlertContent.BREAK_ACTIVITIES[breakActivity].pick(girl()), 18f, BLUE_TITLE, bold = true))
        } else if (alert.kind == "long_break") {
            // its own title and body (the spoken sentence is a rest one from the eyes_tired family)
            p.addView(text(ctx, rest.title.pick(girl()), 24f, BLUE_TITLE, bold = true))
            p.addView(gap(ctx, 8))
            p.addView(text(ctx, rest.body.pick(girl()), 16f, MUTED))
        } else if (alert.kind == "too_close" && line != null) {
            // TooCloseAlert.tsx: the chosen sentence is the title, no second text
            p.addView(text(ctx, line, 22f, BLUE_TITLE, bold = true))
        } else {
            p.addView(text(ctx, rest.title.pick(girl()), 24f, BLUE_TITLE, bold = true))
            p.addView(gap(ctx, 8))
            p.addView(text(ctx, line ?: rest.body.pick(girl()), 16f, MUTED))
        }
        p.addView(gap(ctx, 14))
        alertCountdown = text(ctx, "", 34f, YELLOW, bold = true).also { p.addView(it) }
        alertDone = text(ctx, "", 16f, TEAL, bold = true).also { p.addView(it) } // RestAlert.tsx: rest_done line
        p.addView(gap(ctx, 14))
        alertButton = button(ctx, AlertContent.WAIT.pick(girl())) {
            if (state.dismissAlert(System.currentTimeMillis())) render()
        }.also { p.addView(it, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)) }
        root.addView(p, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER).apply {
            val m = dp(ctx, 20); setMargins(m, m, m, m)
        })
        return root
    }

    private fun updateAlert(now: Long) {
        val left = state.alertSecondsLeft(now)
        val timed = (shownAlert?.seconds ?: 0) > 0 // too_close (T5) has no countdown: it closes when the child moves back
        alertCountdown?.text = if (timed) clock(left) else ""
        alertDone?.text = if (timed && left == 0) AlertLines.lineFor(alertDoneClip, girl()) ?: "" else ""
        alertButton?.apply {
            isEnabled = left == 0
            alpha = if (left == 0) 1f else 0.6f
            text = if (left == 0) AlertContent.CONTINUE else AlertContent.WAIT.pick(girl())
        }
    }

    private var breakCountdown: TextView? = null
    private var breakButton: Button? = null

    private fun lockBackground(ctx: Context) = GradientDrawable(
        GradientDrawable.Orientation.TOP_BOTTOM, intArrayOf(0xFF8467E0.toInt(), 0xFF5E4BC2.toInt(), 0xFF3F3A9E.toInt())
    )

    private fun buildBreak(ctx: Context, lock: OverlayState.Lock): View {
        val root = Root(ctx).apply { background = lockBackground(ctx) }
        val p = panel(ctx)
        mascot(ctx, "clock", 150)?.let { p.addView(it) }
        p.addView(text(ctx, AlertContent.breakTitle(lock.reason), 24f, BLUE_TITLE, bold = true))
        p.addView(gap(ctx, 8))
        val breakLine = AlertLines.lineFor(breakClip, girl())
        p.addView(text(ctx, breakLine?.let { it + "\n" + AlertContent.LOOK_FAR.pick(girl()) } ?: AlertContent.breakBody(lock.reason, girl()), 16f, MUTED))
        p.addView(gap(ctx, 14))
        breakCountdown = text(ctx, "", 34f, YELLOW, bold = true).also { p.addView(it) }
        p.addView(gap(ctx, 14))
        breakButton = button(ctx, AlertContent.WAIT.pick(girl())) {
            if (state.finishBreak(System.currentTimeMillis())) render()
        }.also { p.addView(it, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)) }
        root.addView(p, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER).apply {
            val m = dp(ctx, 20); setMargins(m, m, m, m)
        })
        return root
    }

    private fun updateBreak(now: Long) {
        val left = state.breakSecondsLeft(now)
        breakCountdown?.text = clock(left)
        breakButton?.apply {
            isEnabled = left == 0
            alpha = if (left == 0) 1f else 0.6f
            text = if (left == 0) AlertContent.CONTINUE else AlertContent.WAIT.pick(girl())
        }
    }

    private var pinDots: TextView? = null
    private var pinMessage: TextView? = null

    private fun buildPin(ctx: Context, lock: OverlayState.Lock): View {
        pinTyped = ""
        pinError = false
        val root = Root(ctx).apply { background = lockBackground(ctx) }
        val col = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            val pad = dp(ctx, 24); setPadding(pad, dp(ctx, 60), pad, pad)
        }
        col.addView(text(ctx, AlertContent.lockTitle(lock.reason), 30f, Color.WHITE, bold = true))
        col.addView(gap(ctx, 10))
        // Lock.tsx since 2026-11-23: the chosen lock sentence, no PIN wording to the child
        col.addView(text(ctx, AlertLines.lineFor(lockClip, girl()) ?: AlertContent.lockBody(girl()), 16f, 0xFFD9D2FF.toInt()))
        col.addView(gap(ctx, 28))
        pinDots = text(ctx, "", 34f, Color.WHITE, bold = true).also { col.addView(it) }
        pinMessage = text(ctx, "", 15f, 0xFFFFD6D6.toInt()).also { col.addView(it) }
        col.addView(gap(ctx, 16))
        val grid = keypad(ctx)
        // wrap_content so the column's CENTER_HORIZONTAL centres the keypad
        col.addView(grid, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        root.addView(col, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        updatePin()
        return root
    }

    /** 6-digit keypad, digits always left-to-right like a phone keypad (onPinKey). */
    private fun keypad(ctx: Context): GridLayout {
        val grid = GridLayout(ctx).apply { columnCount = 3; layoutDirection = View.LAYOUT_DIRECTION_LTR }
        val keys = listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "", "0", "⌫")
        for (k in keys) {
            val b = Button(ctx).apply {
                text = k
                textSize = 26f
                setTextColor(Color.WHITE)
                isAllCaps = false
                visibility = if (k.isEmpty()) View.INVISIBLE else View.VISIBLE
                background = GradientDrawable().apply {
                    shape = GradientDrawable.OVAL; setColor(0x29FFFFFF)
                }
                setOnClickListener { onPinKey(k) }
            }
            val size = dp(ctx, 72)
            grid.addView(b, GridLayout.LayoutParams().apply {
                width = size; height = size
                val m = dp(ctx, 8); setMargins(m, m, m, m)
            })
        }
        return grid
    }

    private fun onPinKey(k: String) {
        if (k == "⌫") {
            pinTyped = pinTyped.dropLast(1)
        } else if (pinTyped.length < PIN_LENGTH) {
            pinTyped += k
            pinError = false
            pinLockedMs = 0L
        }
        updatePin()
        if (pinTyped.length == PIN_LENGTH) {
            val ctx = app ?: return
            val r = EyePrefs(ctx).tryPin(pinTyped, System.currentTimeMillis()) // the PIN is never logged
            pinTyped = ""
            pinLockedMs = if (r > 0) r else 0L
            if (r == 0L) {
                EyeBus.service?.onUnlocked()
                unlocked()
            } else {
                pinError = true
                updatePin()
            }
        }
    }

    private fun updatePin() {
        pinDots?.text = "●".repeat(pinTyped.length) + "○".repeat(PIN_LENGTH - pinTyped.length)
        pinMessage?.text = when {
            pinLockedMs > 0 -> "أرقام غلط كتير، استنى ${count(((pinLockedMs + 999) / 1000).toInt(), SECOND)} وجرّب تاني"
            pinError -> AlertContent.WRONG_PIN
            else -> ""
        }
    }

    private fun clock(sec: Int) = "%d:%02d".format(sec / 60, sec % 60)
}
