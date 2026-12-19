package com.looka.app.eye

import android.content.Context
import android.util.Log
import org.json.JSONObject

/**
 * Looka's spoken alerts with variants (approved by Menna 2026-11-23) — a port of app/src/lib/alertLines.ts.
 * The texts live in assets/voice/lines.json (inside the APK: public/voice/lines.json), the same file the audio
 * script reads, so the overlay always shows the sentence the child hears.
 *  - `<id>` = boy (or not answered), `<id>_girl` = girl; no `_girl` = the same words for both.
 *  - Families too_close / low_blink / long_stare / eyes_tired / rest_done / break_sleep / lock_study / lock_sleep
 *    have 4 variants (`_1`.. `_4`), picked at random but never the same one twice in a row; break_study has one.
 *  - soon_study / soon_sleep have one line per stage (`_30`, `_15`, `_10`, `_5` minutes before).
 * Pure functions take the lines map, so they are unit-tested without Android; [load] reads the file once.
 * File missing / unreadable -> empty map: callers keep the old fixed texts and the clip is silent (never a crash).
 */
object AlertLines {
    private const val TAG = "LOOKA_EYE"

    /** Clip id -> sentence (with the audio-only vowels). Empty until [load] ran or when the file is missing. */
    @Volatile var lines: Map<String, String> = emptyMap()
        private set

    /** Read public/voice/lines.json from the APK once (main thread is fine: a small file). */
    fun load(context: Context) {
        if (lines.isNotEmpty()) return
        lines = try {
            val text = context.assets.open("public/voice/lines.json").bufferedReader(Charsets.UTF_8).use { it.readText() }
            val obj = JSONObject(text).getJSONObject("lines")
            buildMap { obj.keys().forEach { k -> put(k, obj.getString(k)) } }
        } catch (e: Exception) {
            Log.w(TAG, "alert lines not loaded: ${e.javaClass.simpleName}")
            emptyMap()
        }
        Log.i(TAG, "alert lines loaded n=${lines.size}")
    }

    /** For tests only. */
    internal fun setForTest(map: Map<String, String>) {
        lines = map
        last.clear()
    }

    val STAGES = listOf(30, 15, 10, 5)

    // the web's /[ً-ِْ]/ : fathatan .. kasra (U+064B..U+0650) and sukun (U+0652); the shadda (U+0651) stays
    private val AUDIO_VOWELS = Regex("[ً-ِْ]")

    /** A few words carry a vowel so the boy and girl forms are SPOKEN right; the screen shows them without. */
    fun screenText(s: String): String = s.replace(AUDIO_VOWELS, "")

    /** Clip ids of a family (boy / shared ids, in order): the id itself when it exists, else `<family>_<digit>`. */
    fun variantsOf(family: String, map: Map<String, String> = lines): List<String> {
        if (map.containsKey(family)) return listOf(family)
        val re = Regex("^${Regex.escape(family)}_\\d$")
        return map.keys.filter { re.matches(it) }.sorted()
    }

    private val last = HashMap<String, String>()

    /** Random variant, never the same as the previous one of this family (while the process runs). */
    @Synchronized
    fun pickVariant(family: String, random: () -> Double = Math::random, map: Map<String, String> = lines): String {
        val all = variantsOf(family, map)
        if (all.isEmpty()) return family // no lines file: the plain id (old clip name, silent if missing)
        val pool = if (all.size > 1) all.filter { it != last[family] } else all
        val id = pool[minOf(pool.size - 1, (random() * pool.size).toInt())]
        last[family] = id
        return id
    }

    /** The clip to play / text to show: the girl version when there is one. */
    fun clipFor(id: String, girl: Boolean, map: Map<String, String> = lines): String =
        if (girl && map.containsKey("${id}_girl")) "${id}_girl" else id

    /** The sentence to show for a clip id (girl version when there is one), or null when it is not in the file. */
    fun lineFor(id: String, girl: Boolean, map: Map<String, String> = lines): String? =
        map[clipFor(id, girl, map)]?.let(::screenText)

    /**
     * Spoken reminders before a transition (Menna 2026-11-23): at 30, 15, 10 and 5 minutes before, each said once.
     * The stage that is due now = the smallest stage that `msLeft` is already inside (12 min left -> 15), or null
     * when more than 30 min (or nothing) is left. Same as reminderStage() in app/src/lib/transition.ts.
     */
    fun reminderStage(msLeft: Long): Int? {
        if (msLeft <= 0) return null
        return listOf(5, 10, 15, 30).firstOrNull { msLeft <= it * 60_000L }
    }

    fun stageId(kind: String, stage: Int) = "soon_${if (kind == "sleep") "sleep" else "study"}_$stage"
}
