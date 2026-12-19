package com.looka.app.eye

import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * T0 (Menna 2026-11-25, confirmed plan): an on-device log of NUMBERS ONLY — never frames, crops, landmarks or
 * anything that shows a face. It feeds T1 (temporal blink model, reading hard negatives), the per-child stages A/B/C
 * of the eye load (PROJECT.md 2026-11-28) and the tuning of every threshold.
 *
 * Off by default; a parent turns it on (plugin setSignalLog). Files: <app external files>/signal_log/
 *   frames_YYYYMMDD.csv  one row per analysed frame (~15/s, about 4 MB per hour); debug builds add the DEV_read
 *                        columns (FRAME_DEV_COLUMNS); k9Score, v2Score are always the last two
 *   seconds_YYYYMMDD.csv one row per second: the EyeState, the events and the nudges
 * Pull them with Android Studio (Device Explorer) or: adb pull /sdcard/Android/data/com.looka.app/files/signal_log
 * Old files are deleted after KEEP_DAYS days, and the oldest first when the folder passes MAX_BYTES.
 */
object SignalLogFormat {
    const val FRAME_HEADER =
        "tMs,face,reliable,reason,brightness,headDeg,pitchDeg,yawDeg,irisPx,blinkL,blinkR,squintL,squintR,cnnScore,blink,shadowBlink,eyesClosed"
    /** DEV_read (Risk card v2), debug builds only, appended after the FRAME_HEADER columns; empty without a face. */
    const val FRAME_DEV_COLUMNS = "look_down_left,look_down_right,iris_v_left,iris_v_right"

    /** The model scores of the k9 / v2 CNNs on this frame; empty when that model is not running. Always last. */
    const val FRAME_SCORE_COLUMNS = "k9Score,v2Score,v2ForTMs"

    fun frameHeader(dev: Boolean) =
        listOfNotNull(FRAME_HEADER, FRAME_DEV_COLUMNS.takeIf { dev }, FRAME_SCORE_COLUMNS).joinToString(",")

    const val SECOND_HEADER =
        "wallMs,tMs,reliable,reason,distanceCm,rate60,rate5,baseline,staringSec,fps10,fg,detector,events,nudges,faceDown,focalPx,baselineState"

    /** Stage B shadow (MinuteNovelty) + battery + long break, one row per judged minute. */
    const val MINUTE_HEADER = "wallMs,blinkPerMin,distanceCm,blinkZ,distZ,unusual,history,battery,longBreak"

    data class FrameRow(
        val tMs: Long,
        val face: Boolean,
        val reliable: Boolean,
        val reason: String?,
        val brightness: Double,
        val headDeg: Double?,
        val pitchDeg: Double?,
        val yawDeg: Double?,
        val irisPx: Double?,
        val blinkL: Float,
        val blinkR: Float,
        val squintL: Float,
        val squintR: Float,
        val cnnScore: Float?,
        val blink: Boolean,
        val shadowBlink: Boolean,
        val eyesClosed: Boolean,
        // DEV_read: written only when frame(..., dev = true)
        val lookDownL: Float? = null,
        val lookDownR: Float? = null,
        val irisVL: Double? = null,
        val irisVR: Double? = null,
        val k9Score: Float? = null,
        val v2Score: Float? = null,
        val v2ForTMs: Long? = null, // tMs of the frame v2Score was scored on (lookahead frames earlier)
    )

    fun frame(r: FrameRow, dev: Boolean = false): String {
        val base = listOf(
            r.tMs.toString(), b(r.face), b(r.reliable), r.reason ?: "",
            f1(r.brightness), f1(r.headDeg), f1(r.pitchDeg), f1(r.yawDeg), f1(r.irisPx),
            f3(r.blinkL), f3(r.blinkR), f3(r.squintL), f3(r.squintR), r.cnnScore?.let { f3(it) } ?: "",
            b(r.blink), b(r.shadowBlink), b(r.eyesClosed),
        )
        val read = if (!dev) emptyList() else if (!r.face) listOf("", "", "", "") else listOf(
            r.lookDownL?.let { f3(it) } ?: "", r.lookDownR?.let { f3(it) } ?: "", f5(r.irisVL), f5(r.irisVR),
        )
        val scores = listOf(r.k9Score?.let { f3(it) } ?: "", r.v2Score?.let { f3(it) } ?: "", r.v2ForTMs?.toString() ?: "")
        return (base + read + scores).joinToString(",")
    }

    fun second(
        wallMs: Long, tMs: Long, s: EyeState, rate5: Double?, fps10: Double?, fg: Boolean, detector: String,
        events: List<String>, nudges: List<String>, faceDown: Boolean = false, focalPx: Double? = null,
        baselineState: BaselineState? = null,
    ): String = listOf(
        wallMs.toString(), tMs.toString(), b(s.reliable), s.reason ?: "", f1(s.distanceCm), f1(s.blinkRatePerMin), f1(rate5),
        f1(s.blinkBaselinePerMin), s.staringSec.toString(), f1(fps10), b(fg), detector,
        events.joinToString("|"), nudges.joinToString("|"), b(faceDown), f1(focalPx), baselineState?.name ?: "",
    ).joinToString(",")

    private fun b(v: Boolean) = if (v) "1" else "0"
    private fun f1(v: Double?) = v?.let { String.format(Locale.US, "%.1f", it) } ?: ""
    private fun f3(v: Float) = String.format(Locale.US, "%.3f", v)
    private fun f5(v: Double?) = v?.takeIf { !it.isNaN() }?.let { String.format(Locale.US, "%.5f", it) } ?: ""
}

class SignalLog(private val dir: File, private val dev: Boolean = false) {
    companion object {
        const val KEEP_DAYS = 7
        const val MAX_BYTES = 200L * 1024 * 1024
    }

    private val day = SimpleDateFormat("yyyyMMdd", Locale.US)
    private var openDay: String? = null
    private var frames: BufferedWriter? = null
    private var seconds: BufferedWriter? = null
    private var minutes: BufferedWriter? = null

    @Synchronized
    fun frame(row: SignalLogFormat.FrameRow) {
        ensureOpen()
        frames?.apply { write(SignalLogFormat.frame(row, dev)); newLine() }
    }

    /** Once per second; also flushes, so at most one second is lost if the app is killed. */
    @Synchronized
    fun second(line: String) {
        ensureOpen()
        seconds?.apply { write(line); newLine(); flush() }
        frames?.flush()
    }

    /** Once per judged minute (stage B shadow). */
    @Synchronized
    fun minute(line: String) {
        ensureOpen()
        minutes?.apply { write(line); newLine(); flush() }
    }

    @Synchronized
    fun close() {
        try { frames?.close() } catch (_: Exception) {}
        try { seconds?.close() } catch (_: Exception) {}
        try { minutes?.close() } catch (_: Exception) {}
        frames = null
        seconds = null
        minutes = null
        openDay = null
    }

    private fun ensureOpen() {
        val today = day.format(Date())
        if (today == openDay && frames != null) return
        close()
        dir.mkdirs()
        cleanUp()
        val header = SignalLogFormat.frameHeader(dev)
        frames = open(framesFile(dir, today, header), header)
        seconds = open(File(dir, "seconds_$today.csv"), SignalLogFormat.SECOND_HEADER)
        minutes = open(File(dir, "minutes_$today.csv"), SignalLogFormat.MINUTE_HEADER)
        openDay = today
    }

    /**
     * Today's frames file whose header matches: after an update the same day (other columns), a new file
     * frames_YYYYMMDD_2.csv, ... so no file ever mixes two column sets (the old file stays as it is).
     */
    internal fun framesFile(dir: File, today: String, header: String): File {
        var f = File(dir, "frames_$today.csv")
        var i = 2
        while (f.exists() && f.length() > 0L && f.bufferedReader().use { it.readLine() } != header) {
            f = File(dir, "frames_${today}_${i++}.csv")
        }
        return f
    }

    private fun open(f: File, header: String): BufferedWriter {
        val isNew = !f.exists() || f.length() == 0L
        return BufferedWriter(FileWriter(f, true)).also { if (isNew) { it.write(header); it.newLine() } }
    }

    private fun cleanUp() {
        val files = dir.listFiles { f -> f.name.endsWith(".csv") }?.sortedBy { it.lastModified() } ?: return
        val cutoff = System.currentTimeMillis() - KEEP_DAYS * 24L * 3_600_000L
        files.filter { it.lastModified() < cutoff }.forEach { it.delete() }
        var left = files.filter { it.exists() }
        var total = left.sumOf { it.length() }
        while (total > MAX_BYTES && left.isNotEmpty()) {
            total -= left.first().length()
            left.first().delete()
            left = left.drop(1)
        }
    }
}





