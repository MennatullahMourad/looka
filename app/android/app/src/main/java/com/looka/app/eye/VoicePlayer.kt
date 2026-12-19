package com.looka.app.eye

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.MediaPlayer
import android.os.Build
import android.util.Log

/**
 * Looka's spoken alerts on the native overlays (decision 2026-11-21 "Spoken alerts", CONTRACT v0.2 draft §5.6).
 * Clips = the web assets inside the APK: public/voice/<id>.mp3 (made from assets/voice/lines.json).
 * Media volume, CONTENT_TYPE_SPEECH, audio focus GAIN_TRANSIENT_MAY_DUCK: a game / video keeps playing a bit
 * quieter and gets its focus back when the clip ends or the overlay closes. One clip at a time (a new one stops
 * the old one). Missing file / any error -> silent + one log line, never a crash. Off when the parent switched
 * spoken alerts off (EyePrefs.voiceAlerts). Main thread only.
 */
@SuppressLint("StaticFieldLeak") // holds the application context only
object VoicePlayer {
    private const val TAG = "LOOKA_EYE"

    private var app: Context? = null
    private var player: MediaPlayer? = null
    private var playingId: String? = null
    private var focusRequest: AudioFocusRequest? = null
    private val focusListener = AudioManager.OnAudioFocusChangeListener { }

    private val attributes: AudioAttributes = AudioAttributes.Builder()
        .setUsage(AudioAttributes.USAGE_MEDIA)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
        .build()

    fun init(context: Context) {
        if (app == null) app = context.applicationContext
    }

    /** Called once when the playing clip ends, is stopped or replaced (main thread); see play(onEnd). */
    private var onEnd: (() -> Unit)? = null

    /**
     * Play clip `id` (stops the current one). Silent when spoken alerts are off or the clip is missing.
     * `onEnd` runs once when the clip ends, is stopped or replaced — or at once when nothing plays.
     */
    fun play(id: String, onEnd: (() -> Unit)? = null) {
        val ctx = app ?: run { onEnd?.invoke(); return }
        if (!EyePrefs(ctx).voiceAlerts) {
            Log.i(TAG, "voice off id=$id")
            onEnd?.invoke()
            return
        }
        stop()
        this.onEnd = onEnd // after stop(): stop() ends the previous clip's callback, not this one
        // girl -> <id>_girl.mp3 when it exists, else <id>.mp3 (CONTRACT v0.2 draft §5.7)
        val clip = ChildProfile.clipFor(id, EyePrefs(ctx).childIsGirl) { name -> "$name.mp3" in voiceFiles(ctx) }
        var created: MediaPlayer? = null
        try {
            val mp = MediaPlayer().also { created = it }
            ctx.assets.openFd("public/voice/$clip.mp3").use { fd ->
                mp.setDataSource(fd.fileDescriptor, fd.startOffset, fd.length)
            }
            mp.setAudioAttributes(attributes)
            mp.setOnCompletionListener {
                Log.i(TAG, "voice done id=$id")
                stop()
            }
            mp.setOnErrorListener { _, what, extra ->
                Log.w(TAG, "voice error id=$id what=$what extra=$extra")
                stop()
                true
            }
            mp.prepare()
            requestFocus(ctx)
            mp.start()
            player = mp
            playingId = id
            playingDurationMs = runCatching { mp.duration }.getOrDefault(0).coerceAtLeast(0)
            Log.i(TAG, "voice play id=$id clip=$clip ms=${mp.duration}")
        } catch (e: Exception) {
            // missing file (e.g. no clips in the APK yet) or a player error: silent, one line, no crash
            Log.w(TAG, "voice not played id=$id clip=$clip: ${e.javaClass.simpleName}")
            if (player !== created) created?.release()
            stop()
        }
    }

    private var voiceList: Set<String>? = null

    /** Names in public/voice of the APK (read once; empty when the folder is missing). */
    private fun voiceFiles(ctx: Context): Set<String> =
        voiceList ?: (runCatching { ctx.assets.list("public/voice")?.toSet() }.getOrNull() ?: emptySet()).also { voiceList = it }

    /** Stop and release the current clip (overlay closed / new clip) and give the audio focus back. */
    fun stop() {
        player?.let { runCatching { it.stop() }; it.release() }
        player = null
        playingId = null
        abandonFocus()
        val cb = onEnd
        onEnd = null
        cb?.invoke()
    }

    /** True while clip `id` is the one being spoken. */
    fun isPlaying(id: String): Boolean = playingId == id

    /** Length of the clip playing now in ms (0 when unknown / nothing plays). */
    fun durationMs(): Int = playingDurationMs
    private var playingDurationMs = 0

    /** Stop only if `id` is the clip playing (an overlay closing must not cut a newer clip). */
    fun stopIf(vararg ids: String) {
        if (playingId != null && playingId in ids) stop()
    }

    private fun requestFocus(ctx: Context) {
        val am = ctx.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        if (Build.VERSION.SDK_INT >= 26) {
            val req = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
                .setAudioAttributes(attributes)
                .setOnAudioFocusChangeListener(focusListener)
                .build()
            focusRequest = req
            am.requestAudioFocus(req)
        } else {
            @Suppress("DEPRECATION")
            am.requestAudioFocus(focusListener, AudioManager.STREAM_MUSIC, AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
        }
    }

    private fun abandonFocus() {
        val am = app?.getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return
        if (Build.VERSION.SDK_INT >= 26) {
            focusRequest?.let { am.abandonAudioFocusRequest(it) }
            focusRequest = null
        } else {
            @Suppress("DEPRECATION")
            am.abandonAudioFocus(focusListener)
        }
    }
}
