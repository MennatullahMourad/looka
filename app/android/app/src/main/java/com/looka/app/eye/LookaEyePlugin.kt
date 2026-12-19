package com.looka.app.eye

import android.Manifest
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.Settings
import android.util.Log
import com.getcapacitor.JSObject
import com.getcapacitor.PermissionState
import com.getcapacitor.Plugin
import com.getcapacitor.PluginCall
import com.getcapacitor.PluginMethod
import com.getcapacitor.annotation.CapacitorPlugin
import com.getcapacitor.annotation.Permission
import com.getcapacitor.annotation.PermissionCallback
import org.json.JSONObject

private const val CAMERA = "camera"
private const val NOTIFICATIONS = "notifications"

/**
 * Capacitor plugin "LookaEye" — the native side of app/src/eye/types.ts (LookaEyePlugin),
 * docs/CONTRACT.md v0.1 §3. Method names and arguments follow types.ts exactly.
 *
 * Foreground detection: this plugin's handleOnResume / handleOnPause (the activity that hosts the web UI)
 * -> OverlayManager.setForeground. In the foreground the web UI shows alerts / dim / lock itself and the
 * service sends eyeState / eyeEvent to JS; in the background the native overlays take over.
 * Never log a PIN.
 */
@CapacitorPlugin(
    name = "LookaEye",
    permissions = [
        Permission(alias = CAMERA, strings = [Manifest.permission.CAMERA]),
        Permission(alias = NOTIFICATIONS, strings = [Manifest.permission.POST_NOTIFICATIONS]),
    ],
)
class LookaEyePlugin : Plugin() {

    private lateinit var prefs: EyePrefs

    override fun load() {
        prefs = EyePrefs(context)
        OverlayManager.init(context)
        EyeBus.listener = object : EyeBus.Listener {
            override fun onState(state: EyeState) = notifyListeners("eyeState", state.toJs())
            override fun onEvent(event: EyeEvent) = notifyListeners("eyeEvent", event.toJs())
            override fun onNudge(nudge: AlertPolicy.Nudge) = notifyListeners("eyeNudge", nudge.toJs())
        }
        OverlayManager.setForeground(true) // load() runs while the activity is being created
    }

    override fun handleOnResume() {
        super.handleOnResume()
        OverlayManager.setForeground(true)
    }

    override fun handleOnPause() {
        super.handleOnPause()
        OverlayManager.setForeground(false)
    }

    override fun handleOnDestroy() {
        EyeBus.listener = null
        OverlayManager.setForeground(false) // the service may keep running without the UI
        super.handleOnDestroy()
    }

    /**
     * Asks CAMERA (+ POST_NOTIFICATIONS on Android 13+) through Capacitor, starts EyeService, then checks the
     * "display over other apps" permission (SYSTEM_ALERT_WINDOW): if missing, opens its Settings page.
     * Resolves with { overlayGranted } (extra data; types.ts declares Promise<void>, so the UI may ignore it).
     */
    @PluginMethod
    fun start(call: PluginCall) {
        val notifOk = Build.VERSION.SDK_INT < 33 || getPermissionState(NOTIFICATIONS) == PermissionState.GRANTED
        if (getPermissionState(CAMERA) == PermissionState.GRANTED && notifOk) {
            startService(call)
            return
        }
        val aliases = if (Build.VERSION.SDK_INT >= 33) arrayOf(CAMERA, NOTIFICATIONS) else arrayOf(CAMERA)
        requestPermissionForAliases(aliases, call, "afterStartPermissions")
    }

    @PermissionCallback
    private fun afterStartPermissions(call: PluginCall) {
        // without the notification permission the service still runs; only its notification is hidden
        if (getPermissionState(CAMERA) == PermissionState.GRANTED) startService(call)
        else call.reject("camera permission denied")
    }

    private fun startService(call: PluginCall) {
        try {
            EyeService.start(context)
        } catch (e: Exception) {
            call.reject("eye service did not start: ${e.javaClass.simpleName}")
            return
        }
        val overlay = OverlayManager.canDraw(context)
        if (!overlay) openOverlaySettings()
        Log.i(EyeService.TAG, "start overlayGranted=$overlay")
        call.resolve(JSObject().put("overlayGranted", overlay))
    }

    private fun openOverlaySettings() {
        try {
            val intent = Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:${context.packageName}"))
            activity?.startActivity(intent) ?: context.startActivity(intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        } catch (e: Exception) {
            Log.w(EyeService.TAG, "overlay settings not opened: ${e.javaClass.simpleName}")
        }
    }

    @PluginMethod
    fun stop(call: PluginCall) {
        EyeService.stop(context)
        call.resolve()
    }

    /**
     * Child's own iris scale: ~2 s of reliable iris px from the running service × knownDistanceCm
     * (Distance.scaleFrom), stored in EyePrefs. CONTRACT §5.3 (agreed 2026-11-30): always RESOLVES, never rejects:
     * { ok: true, samples } or { ok: false, error } with error bad_distance / not_enough_samples / not_reliable
     * (no reliable frame in the first 5 s) / timeout, plus not_running and replaced (not in §5.3).
     */
    @PluginMethod
    fun calibrate(call: PluginCall) {
        val cm = call.getDouble("knownDistanceCm")
        if (!Calibration.validDistance(cm)) {
            call.resolve(calibrateResult(Calibration.Outcome.Failed("bad_distance")))
            return
        }
        val service = EyeBus.service
        if (service == null) {
            call.resolve(calibrateResult(Calibration.Outcome.Failed("not_running")))
            return
        }
        service.calibrate(cm!!) { outcome -> call.resolve(calibrateResult(outcome)) }
    }

    /**
     * Clears the child's iris scale (between children): the stored value always, the running copy when the
     * service is up. Distance then uses the automatic focal-length formula again (distanceCalibrated = false).
     * Touches nothing else (no signal log, PIN, settings or parent link).
     */
    @PluginMethod
    fun clearCalibration(call: PluginCall) {
        EyePrefs(context).irisScalePxCm = null
        EyeBus.service?.clearCalibration()
        Log.i(EyeService.TAG, "calibration cleared")
        call.resolve()
    }

    private fun calibrateResult(outcome: Calibration.Outcome): JSObject = when (outcome) {
        is Calibration.Outcome.Ok -> JSObject().put("ok", true).put("samples", outcome.samples)
        is Calibration.Outcome.Failed -> JSObject().put("ok", false).put("error", outcome.error)
    }

    @PluginMethod
    fun setSchedule(call: PluginCall) {
        val studyAt = call.getString("studyAt")
        val sleepAt = call.getString("sleepAt")
        if (studyAt == null || sleepAt == null || Transition.parseHHmm(studyAt) == null || Transition.parseHHmm(sleepAt) == null) {
            call.reject("studyAt and sleepAt must be HH:mm")
            return
        }
        prefs.studyAt = studyAt
        prefs.sleepAt = sleepAt
        // parent's on / off switch per transition (CONTRACT v0.2 §5.9); missing = true
        prefs.studyOn = call.getBoolean("studyOn", true) ?: true
        prefs.sleepOn = call.getBoolean("sleepOn", true) ?: true
        // apply now (not at the next minute): a transition switched off mid-dim goes back to no dim, no lock
        bridge.executeOnMainThread { EyeBus.service?.checkScheduleNow() }
        call.resolve()
    }

    /** kind = too_close | low_blink | long_stare | eyes_tired (not in CONTRACT v0.1: the values are our choice). */
    @PluginMethod
    fun showAlert(call: PluginCall) {
        val kind = call.getString("kind")
        if (kind == null || kind !in AlertContent.REST) {
            call.reject("kind must be one of ${AlertContent.REST.keys.joinToString()}")
            return
        }
        bridge.executeOnMainThread {
            OverlayManager.showAlert(kind)
            call.resolve()
        }
    }

    @PluginMethod
    fun dim(call: PluginCall) {
        val level = call.getDouble("level") ?: 0.0
        bridge.executeOnMainThread {
            OverlayManager.dim(level)
            call.resolve()
        }
    }

    @PluginMethod
    fun lock(call: PluginCall) {
        val reason = call.getString("reason") ?: "study"
        bridge.executeOnMainThread {
            OverlayManager.lock(reason)
            call.resolve()
        }
    }

    /** Right PIN: also removes the lock overlay and the dim layer, and the native schedule skips this transition. */
    @PluginMethod
    fun unlock(call: PluginCall) {
        val pin = call.getString("pin") ?: ""
        val r = prefs.tryPin(pin, System.currentTimeMillis())
        if (r != 0L) {
            call.resolve(JSObject().put("unlocked", false).put("lockedForMs", if (r > 0) r else 0L))
            return
        }
        bridge.executeOnMainThread {
            EyeBus.service?.onUnlocked()
            OverlayManager.unlocked()
            call.resolve(JSObject().put("unlocked", true))
        }
    }

    /**
     * CONTRACT v0.2 draft (added by Menna, Shaimaa to confirm): is the native lock on? The web lock page asks
     * when LOOKA comes back to the front, so a lock unlocked on the overlay (in the background) does not ask
     * for the PIN again. Runs on the main thread like lock() / unlock(), so it sees their result in call order.
     */
    @PluginMethod
    fun getLockState(call: PluginCall) {
        bridge.executeOnMainThread {
            call.resolve(JSObject().put("locked", OverlayManager.isLocked).put("lastUnlockMs", prefs.lastPinUnlockMs))
        }
    }

    /**
     * CONTRACT v0.2 draft §5.6 (Menna 2026-11-21, Shaimaa to confirm): spoken alerts on / off, the parent's choice.
     * Stored on the phone (default on). Off -> the native overlays stay silent (VoicePlayer).
     */
    @PluginMethod
    fun setVoiceAlerts(call: PluginCall) {
        val on = call.getBoolean("on")
        if (on == null) {
            call.reject("on must be true or false")
            return
        }
        prefs.voiceAlerts = on
        if (!on) bridge.executeOnMainThread { VoicePlayer.stop() }
        call.resolve()
    }

    /**
     * CONTRACT v0.2 draft §5.7 (Menna 2026-11-21, Shaimaa to confirm): the child's gender, so the native overlays
     * use the girl texts and `<id>_girl.mp3`. Only boy / girl is sent — never the name. Stored on the phone.
     */
    @PluginMethod
    fun setChildProfile(call: PluginCall) {
        val gender = call.getString("gender")
        if (gender != "boy" && gender != "girl") {
            call.reject("gender must be 'boy' or 'girl'")
            return
        }
        prefs.childGender = gender
        call.resolve()
    }

    /** Not in CONTRACT v0.1 (proposed for v0.2, optional in types.ts). */
    @PluginMethod
    fun setPin(call: PluginCall) {
        val pin = call.getString("pin")
        if (pin == null || !PinHash.isValid(pin) || PinHash.isWeak(pin)) {
            call.reject("PIN must be 6 digits and not an easy one") // never echo the PIN
            return
        }
        prefs.setPin(pin)
        call.resolve()
    }

    /** T0: turn the numeric signal log on / off (numbers only, never images). Not in CONTRACT. */
    @PluginMethod
    fun setSignalLog(call: PluginCall) {
        val on = call.getBoolean("on") ?: run { call.reject("on is required"); return }
        prefs.signalLogOn = on
        bridge.executeOnMainThread { EyeBus.service?.setSignalLog(on) }
        call.resolve()
    }

    /** T0: is the log on, where it is and how big (so the parent page can show it). */
    @PluginMethod
    fun getSignalLogInfo(call: PluginCall) {
        val dir = signalLogDir(context)
        val files = dir.listFiles { f -> f.name.endsWith(".csv") } ?: emptyArray()
        val info = JSObject().put("on", prefs.signalLogOn).put("dir", dir.absolutePath)
            .put("files", files.size).put("bytes", files.sumOf { it.length() })
        // read-only: which blink detector runs (main / shadow / why a model fell back); not in CONTRACT
        EyeBus.service?.detectorPlan?.let { p ->
            val d = JSObject().put("main", p.mainId).put("note", p.note)
            p.shadowId?.let { d.put("shadow", it) }
            p.fallback?.let { d.put("fallback", it) }
            info.put("detector", d)
        }
        call.resolve(info)
    }

    /** Skip one transition (ms): the one already running when the setup ends (Menna 2026-11-28). Not in CONTRACT. */
    @PluginMethod
    fun skipTransition(call: PluginCall) {
        val at = call.getLong("at")
        if (at == null) {
            call.reject("at (ms) is required")
            return
        }
        prefs.addHandledTransition(at, System.currentTimeMillis())
        bridge.executeOnMainThread { EyeBus.service?.checkScheduleNow() }
        call.resolve()
    }

    /**
     * CONTRACT §5.14 draft: apps where LOOKA's eye alerts stay off (parent settings, behind the PIN). Invalid names are
     * dropped. When the list is not empty and "usage access" is missing, the parent first reads why, then Settings opens.
     */
    @PluginMethod
    fun setExceptions(call: PluginCall) {
        val arr = call.getArray("packages") ?: run { call.reject("packages (string array) is required"); return }
        val packages = AppExceptions.clean((0 until arr.length()).map { arr.optString(it, null) })
        prefs.exceptions = packages
        bridge.executeOnMainThread {
            EyeBus.service?.setExceptions(packages)
            if (packages.isNotEmpty() && !EyeService.hasUsageAccess(context)) explainUsageAccess()
        }
        call.resolve()
    }

    private fun explainUsageAccess() {
        val act = activity ?: return
        android.app.AlertDialog.Builder(act)
            .setTitle("إذن «الوصول لبيانات الاستخدام»")
            .setMessage(
                "عشان لوكا تسكت وطفلكم في التطبيقات اللي اخترتوها، لازم تعرف أنهي تطبيق مفتوح قدامه دلوقتي.\n\n" +
                    "لوكا بتقرا اسم التطبيق اللي قدام بس، على الموبايل ده، ومفيش أي حاجة بتخرج منه.\n\n" +
                    "في الصفحة الجاية اختاروا «لوكا» وفعّلوا الإذن."
            )
            .setPositiveButton("افتح الإعدادات") { _, _ ->
                runCatching { act.startActivity(Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS)) }
                    .onFailure { Log.w(EyeService.TAG, "usage access settings not opened: ${it.javaClass.simpleName}") }
            }
            .setNegativeButton("مش دلوقتي", null)
            .show()
    }

    /** CONTRACT §5.14 draft: launcher apps on this phone as { apps: [{ label, package }] } (LOOKA itself left out). */
    @PluginMethod
    fun getInstalledApps(call: PluginCall) {
        val pm = context.packageManager
        val launcher = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        val infos = if (Build.VERSION.SDK_INT >= 33) {
            pm.queryIntentActivities(launcher, android.content.pm.PackageManager.ResolveInfoFlags.of(0))
        } else {
            @Suppress("DEPRECATION")
            pm.queryIntentActivities(launcher, 0)
        }
        val apps = com.getcapacitor.JSArray()
        infos.map { it.activityInfo.packageName to it.loadLabel(pm).toString() }
            .filter { it.first != context.packageName }
            .distinctBy { it.first }
            .sortedBy { it.second.lowercase() }
            .forEach { (pkg, label) -> apps.put(JSObject().put("label", label).put("package", pkg)) }
        call.resolve(JSObject().put("apps", apps))
    }

    /**
     * CONTRACT §5.15 (proposed, needs Shaimaa's OK): receipts of alerts raised in the background, NOT deleted here.
     * The web saves them, then calls ackReceipts({ ids }); an app killed in between gets them again (same ids).
     */
    @PluginMethod
    fun getPendingReceipts(call: PluginCall) {
        val json = Receipt.listJson(prefs.receipts().pending())
        call.resolve(JSObject().put("receipts", com.getcapacitor.JSArray(json)))
    }

    /** CONTRACT §5.15 (proposed): deletes only these receipt ids (the ones the web saved). */
    @PluginMethod
    fun ackReceipts(call: PluginCall) {
        val arr = call.getArray("ids") ?: run { call.reject("ids (string array) is required"); return }
        prefs.receipts().ack((0 until arr.length()).mapNotNull { arr.optString(it, null) })
        call.resolve()
    }

    /** Same field names as EyeState in types.ts; `reason` only when present (optional there). */
    private fun EyeState.toJs(): JSObject {
        val o = JSObject()
            .put("t", t)
            .put("reliable", reliable)
            .put("distanceCm", distanceCm ?: JSONObject.NULL)
            .put("blinkRatePerMin", blinkRatePerMin ?: JSONObject.NULL)
            .put("blinkBaselinePerMin", blinkBaselinePerMin ?: JSONObject.NULL)
            .put("staringSec", staringSec)
            .put("posture", posture)
            .put("lighting", lighting)
            .put("sessionMin", sessionMin)
            .put("visualLoad", visualLoad)
            .put("confidence", confidence) // CONTRACT §5.1
            .put("distanceCalibrated", distanceCalibrated)
        reason?.let { o.put("reason", it) }
        eyeBattery?.let { o.put("eyeBattery", it) }
        return o
    }

    /** Same shape as Nudge in app/src/eye/alertPolicy.ts. */
    private fun AlertPolicy.Nudge.toJs(): JSObject {
        val o = JSObject().put("action", action)
        when (action) {
            "break" -> o.put("activity", activity).put("seconds", seconds)
            "longBreak" -> o.put("reason", signal).put("seconds", seconds)
            "close" -> o.put("signal", signal).put("praise", praise)
            else -> o.put("signal", signal) // hint / full / rest
        }
        return o
    }

    private fun EyeEvent.toJs(): JSObject {
        val o = JSObject().put("t", t).put("type", type)
        value?.let { o.put("value", it) }
        return o
    }
}
