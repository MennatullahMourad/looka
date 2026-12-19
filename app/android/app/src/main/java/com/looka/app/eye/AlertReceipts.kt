package com.looka.app.eye

import java.util.Locale

/**
 * CONTRACT §5.15 (proposed, needs Shaimaa's OK): alert receipts for alerts the service raised while LOOKA was in the
 * background (native overlays). Same fields and meaning as makeReceipt() in app/src/eye/confidence.ts, plus a stable
 * `id` = "<type>@<t>" so an alert stored by both sides is kept once. Numbers only: no frames, no images.
 * Plain Kotlin (no Android classes): the JSON is written and read here, so it can be unit-tested.
 */
data class Receipt(
    val id: String,
    val t: Long,
    val type: String,
    val confidence: String,
    val distanceCm: Double?,
    val calibrated: Boolean,
    val rate: Double?,
    val baseline: Double?,
    val staringSec: Int?,
) {
    fun toJson(): String = String.format(
        Locale.US,
        """{"id":"%s","t":%d,"type":"%s","confidence":"%s","distanceCm":%s,"calibrated":%b,"rate":%s,"baseline":%s,"staringSec":%s}""",
        id, t, type, confidence, num(distanceCm), calibrated, num(rate), num(baseline), staringSec?.toString() ?: "null",
    )

    companion object {
        /** The 4 alert types, as ALERT_TYPES in confidence.ts (long break, back_ok, eyes_closed_ok: no receipt). */
        val TYPES = setOf("too_close", "low_blink", "long_stare", "eyes_tired")

        fun id(type: String, t: Long) = "$type@$t"

        /** makeReceipt() in Kotlin. The native state always carries `confidence` / `distanceCalibrated` (§5.1). */
        fun make(e: EyeEvent, s: EyeState): Receipt? {
            if (e.type !in TYPES) return null
            return Receipt(
                id = id(e.type, e.t),
                t = e.t,
                type = e.type,
                confidence = s.confidence,
                distanceCm = if (e.type == "too_close") (e.value ?: s.distanceCm) else null,
                calibrated = s.distanceCalibrated,
                rate = s.blinkRatePerMin,
                baseline = s.blinkBaselinePerMin,
                staringSec = s.staringSec,
            )
        }

        private fun num(x: Double?) = if (x == null || x.isNaN() || x.isInfinite()) "null" else x.toString()

        private val OBJ = Regex("""\{[^{}]*\}""")
        private val FIELD = Regex(""""(\w+)":(null|true|false|"[^"]*"|-?[0-9][0-9.eE+-]*)""")

        /** One flat object written by toJson(); null if a required field is missing. */
        fun parse(obj: String): Receipt? {
            val f = FIELD.findAll(obj).associate { it.groupValues[1] to it.groupValues[2] }
            fun str(k: String) = f[k]?.takeIf { it.startsWith("\"") }?.trim('"')
            fun dbl(k: String) = f[k]?.toDoubleOrNull()
            val t = f["t"]?.toLongOrNull() ?: return null
            val type = str("type") ?: return null
            return Receipt(
                id = str("id") ?: id(type, t), t = t, type = type, confidence = str("confidence") ?: return null,
                distanceCm = dbl("distanceCm"), calibrated = f["calibrated"] == "true", rate = dbl("rate"),
                baseline = dbl("baseline"), staringSec = f["staringSec"]?.toDoubleOrNull()?.toInt(),
            )
        }

        fun parseList(json: String?): List<Receipt> =
            if (json.isNullOrBlank()) emptyList() else OBJ.findAll(json).mapNotNull { parse(it.value) }.toList()

        fun listJson(list: List<Receipt>) = list.joinToString(",", "[", "]") { it.toJson() }
    }
}

/**
 * Pending receipts, kept until the web confirms it saved them (ack). A get never deletes, so a receipt survives an app
 * killed between get and save; the same receipt is never stored twice (by id). Cap [cap], the oldest (by t) go first.
 * [load] / [save] are the JSON string in SharedPreferences (EyePrefs.receiptsJson); one shared lock for the service
 * thread and the plugin thread.
 */
class ReceiptStore(private val load: () -> String?, private val save: (String) -> Unit, private val cap: Int = CAP) {
    fun add(r: Receipt) = synchronized(LOCK) {
        val list = Receipt.parseList(load())
        if (list.any { it.id == r.id }) return@synchronized
        save(Receipt.listJson((list + r).sortedBy { it.t }.takeLast(cap)))
    }

    fun pending(): List<Receipt> = synchronized(LOCK) { Receipt.parseList(load()) }

    /** Deletes only these ids (the ones the web saved). */
    fun ack(ids: Collection<String>) = synchronized(LOCK) {
        val drop = ids.toSet()
        val list = Receipt.parseList(load())
        val keep = list.filter { it.id !in drop }
        if (keep.size != list.size) save(Receipt.listJson(keep))
    }

    companion object {
        const val CAP = 500
        private val LOCK = Any()
    }
}
