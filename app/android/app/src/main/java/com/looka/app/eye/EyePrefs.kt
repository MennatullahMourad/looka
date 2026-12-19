package com.looka.app.eye

import android.content.Context
import android.util.Base64

/** Small on-phone settings of the eye plugin (SharedPreferences). Never holds a PIN, frames or landmarks. */
class EyePrefs(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences("looka_eye", Context.MODE_PRIVATE)

    var studyAt: String?
        get() = prefs.getString("study_at", null)
        set(v) = prefs.edit().putString("study_at", v).apply()

    var sleepAt: String?
        get() = prefs.getString("sleep_at", null)
        set(v) = prefs.edit().putString("sleep_at", v).apply()

    /** Parent's on / off switch per transition (setSchedule studyOn / sleepOn, CONTRACT v0.2 §5.9). Missing = on. */
    var studyOn: Boolean
        get() = prefs.getBoolean("study_on", true)
        set(v) = prefs.edit().putBoolean("study_on", v).apply()

    var sleepOn: Boolean
        get() = prefs.getBoolean("sleep_on", true)
        set(v) = prefs.edit().putBoolean("sleep_on", v).apply()

    /** setExceptions (CONTRACT §5.14 draft): apps where the eye alerts stay off. Package names only. */
    var exceptions: Set<String>
        get() = prefs.getStringSet("exceptions", null)?.toSet() ?: emptySet()
        set(v) = prefs.edit().putStringSet("exceptions", v.toSet()).apply()

    /** CONTRACT §5.15 (proposed): pending alert receipts as a JSON array (numbers only, AlertReceipts.kt). */
    var receiptsJson: String?
        get() = prefs.getString("receipts", null)
        set(v) = prefs.edit().putString("receipts", v).apply()

    fun receipts() = ReceiptStore({ receiptsJson }, { receiptsJson = it })

    /** Child's own iris scale (iris px × cm) from calibrate(); null = not calibrated. */
    var irisScalePxCm: Double?
        get() = if (prefs.contains("iris_scale")) prefs.getFloat("iris_scale", 0f).toDouble() else null
        set(v) {
            if (v == null) prefs.edit().remove("iris_scale").apply()
            else prefs.edit().putFloat("iris_scale", v.toFloat()).apply()
        }

    /** "boy" / "girl" from setChildProfile (CONTRACT v0.2 draft §5.7); nothing stored = boy (ChildProfile). */
    var childGender: String?
        get() = prefs.getString("child_gender", null)
        set(v) = prefs.edit().putString("child_gender", v).apply()

    val childIsGirl: Boolean get() = ChildProfile.isGirl(childGender)

    /** Spoken alerts on the native overlays (CONTRACT v0.2 draft §5.6, parent's choice). Default on. */
    var voiceAlerts: Boolean
        get() = prefs.getBoolean("voice_alerts", true)
        set(v) = prefs.edit().putBoolean("voice_alerts", v).apply()

    /**
     * Debug switch for the A36 comparison (debug builds only, set from adb with DEBUG_BLINK): true = the CNN model
     * drives the EyeState, false = blendshape does. A phone where it was never set (a fresh install) has no
     * override: BlinkDetectors.plan decides (blendshape main + k9 shadow in debug, v2 main when approved).
     */
    var useCnnBlink: Boolean
        get() = prefs.getBoolean("use_cnn_blink", false)
        set(v) = prefs.edit().putBoolean("use_cnn_blink", v).apply()

    /** The DEBUG_BLINK choice, or null when it was never set on this phone. */
    fun blinkOverride(): BlinkDetectors.Override? =
        if (prefs.contains("use_cnn_blink")) BlinkDetectors.Override(useCnnBlink, BlinkModelChoice.parse(cnnBlinkModel)) else null

    /** Which CNN model the debug switch uses: "k9" (default) or "k5" (comparison); see BlinkModelChoice. */
    var cnnBlinkModel: String?
        get() = prefs.getString("cnn_blink_model", null)
        set(v) = prefs.edit().putString("cnn_blink_model", v).apply()

    /** Transition times (ms) the parent already unlocked; the native schedule skips them. Kept for 2 days. */
    fun handledTransitions(nowMs: Long): Set<Long> =
        (prefs.getStringSet("handled", emptySet()) ?: emptySet())
            .mapNotNull { it.toLongOrNull() }
            .filter { nowMs - it < 2 * 24 * 3_600_000L }
            .toSet()

    fun addHandledTransition(at: Long, nowMs: Long) {
        val set = handledTransitions(nowMs) + at
        prefs.edit().putStringSet("handled", set.map { it.toString() }.toSet()).apply()
    }

    fun setPin(pin: String) {
        val salt = PinHash.newSalt()
        prefs.edit()
            .putString("pin_salt", b64(salt))
            .putString("pin_hash", b64(PinHash.hash(pin, salt)))
            .apply()
    }

    /** Wall-clock ms of the last right PIN on the phone (overlay or web lock). The web uses it so a transition
     *  already unlocked on the overlay does not lock LOOKA again when the child opens it (Menna 2026-11-24). */
    var lastPinUnlockMs: Long
        get() = prefs.getLong("last_pin_unlock_ms", 0L)
        set(v) = prefs.edit().putLong("last_pin_unlock_ms", v).apply()

    /** Stage A: the child's own baseline minutes for one blink detector ("cnn" / "blendshape"); numbers only. */
    fun childBaseline(detector: String): String? = prefs.getString("child_baseline_$detector", null)
    fun setChildBaseline(detector: String, minutes: String) = prefs.edit().putString("child_baseline_$detector", minutes).apply()

    /** Day keys parallel to childBaseline: "yyyy-MM-dd,...". */
    fun childBaselineDays(detector: String): String? = prefs.getString("child_baseline_days_$detector", null)
    fun setChildBaselineDays(detector: String, days: String) = prefs.edit().putString("child_baseline_days_$detector", days).apply()

    /** Looka's eye battery, "level,lastMs" (EyeBattery.stored); kept so it survives a restart. */
    /** Stage B (shadow) history per detector: MinuteNovelty.stored(). */
    fun novelty(detector: String): String? = prefs.getString("novelty_$detector", null)
    fun setNovelty(detector: String, text: String) = prefs.edit().putString("novelty_$detector", text).apply()

    /** v2 long break: "day,count" (max 2 a day). */
    var longBreakDay: String?
        get() = prefs.getString("long_break_day", null)
        set(v) = prefs.edit().putString("long_break_day", v).apply()

    var eyeBattery: String?
        get() = prefs.getString("eye_battery", null)
        set(v) = prefs.edit().putString("eye_battery", v).apply()

    /** T0 numeric signal log on / off (off by default; a parent turns it on). */
    var signalLogOn: Boolean
        get() = prefs.getBoolean("signal_log_on", false)
        set(v) = prefs.edit().putBoolean("signal_log_on", v).apply()

    /** No PIN set yet → the demo default PIN (PinHash.DEFAULT_PIN) unlocks. */
    fun checkPin(pin: String): Boolean {
        val salt = prefs.getString("pin_salt", null)
        val hash = prefs.getString("pin_hash", null)
        if (salt == null || hash == null) return pin == PinHash.DEFAULT_PIN
        return PinHash.matches(pin, unb64(salt), unb64(hash))
    }

    /** checkPin with the wrong-try limit: after PinHash.MAX_TRIES wrong PINs every PIN is refused for
     *  PinHash.LOCKOUT_MS. Returns 0 = right, -1 = wrong, > 0 = ms still locked out. */
    fun tryPin(pin: String, nowMs: Long): Long {
        val until = prefs.getLong("pin_locked_until", 0L)
        if (nowMs < until) return until - nowMs
        if (checkPin(pin)) {
            prefs.edit().putInt("pin_wrong", 0).apply()
            return 0L
        }
        val wrong = prefs.getInt("pin_wrong", 0) + 1
        if (wrong >= PinHash.MAX_TRIES) {
            prefs.edit().putInt("pin_wrong", 0).putLong("pin_locked_until", nowMs + PinHash.LOCKOUT_MS).apply()
            return PinHash.LOCKOUT_MS
        }
        prefs.edit().putInt("pin_wrong", wrong).apply()
        return -1L
    }

    /** Debug: disable the k9 shadow (adb shell am broadcast -a com.looka.app.DEBUG_BLINK --es shadow none). */
    var shadowNone: Boolean
        get() = prefs.getBoolean("shadow_none", false)
        set(v) = prefs.edit().putBoolean("shadow_none", v).apply()

    private fun b64(b: ByteArray) = Base64.encodeToString(b, Base64.NO_WRAP)
    private fun unb64(s: String) = Base64.decode(s, Base64.NO_WRAP)
}

