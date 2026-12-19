package com.looka.app.eye

import android.content.Context
import android.util.Base64
import android.util.Log
import org.json.JSONObject
import kotlin.math.abs

/**
 * On-device parity check for blink v2 (debug builds only).
 *
 * Reads blink_v2_parity.json from debug assets, runs the 3 synthetic windows through the real
 * TFLite models (using the same interfaces as V2BlinkModel), and logs one line under LOOKA_EYE:
 *   "v2 parity: maxAbsDiff=X tol=Y ok=true/false"
 * Check this line in the A36 morning test after wiring.
 *
 * Uses org.json and android.util.Base64 — available on Android but mocked in JVM unit tests,
 * so this class is intentionally not covered by JVM unit tests (device test only).
 */
object V2ParityCheck {
    private const val TAG  = "LOOKA_EYE"
    const val ASSET = "blink_v2_parity.json"

    fun run(context: Context, eye: V2BlinkModel.EyeEncoder, temporal: V2BlinkModel.TemporalInfer) {
        try {
            val json = context.assets.open(ASSET).use { it.readBytes().toString(Charsets.UTF_8) }
            val root = JSONObject(json)
            val tol  = root.getDouble("tolerance")
            val wins = root.getJSONArray("windows")
            var maxDiff = 0.0

            for (w in 0 until wins.length()) {
                val win = wins.getJSONObject(w)
                val expectedProb = win.getDouble("expected_prob").toFloat()
                val cropsBytes   = Base64.decode(win.getString("crops_uint8_b64"), Base64.DEFAULT)
                val featsArr     = win.getJSONArray("feats")  // [32][12]
                val availArr     = win.getJSONArray("avail")  // [32][2]

                // Run eye model on each of the 32 frames' crop pairs [2, 36, 60]
                val embSize  = 256
                val embFlat  = FloatArray(32 * embSize)
                val cropStep = 2 * 36 * 60
                for (f in 0 until 32) {
                    val crop = FloatArray(cropStep) { i ->
                        (cropsBytes[f * cropStep + i].toInt() and 0xFF) / 255f
                    }
                    eye.embed(crop).copyInto(embFlat, f * embSize)
                }

                val featFlat = FloatArray(32 * 12)
                for (f in 0 until 32) {
                    val row = featsArr.getJSONArray(f)
                    for (j in 0 until 12) featFlat[f * 12 + j] = row.getDouble(j).toFloat()
                }
                val availFlat = FloatArray(32 * 2)
                for (f in 0 until 32) {
                    val row = availArr.getJSONArray(f)
                    for (j in 0 until 2) availFlat[f * 2 + j] = row.getDouble(j).toFloat()
                }

                val prob = temporal.infer(embFlat, featFlat, availFlat)
                maxDiff  = maxOf(maxDiff, abs(prob - expectedProb).toDouble())
            }

            val ok = maxDiff <= tol
            Log.i(TAG, "v2 parity: maxAbsDiff=%.3e tol=%.3e ok=%b".format(maxDiff, tol, ok))
            if (!ok) Log.w(TAG, "v2 parity FAILED — model output does not match the parity fixture")
        } catch (e: Exception) {
            Log.w(TAG, "v2 parity: could not run: ${e.javaClass.simpleName}: ${e.message}")
        }
    }
}
