package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

/**
 * V2Features vs ml/common/fixtures/blink_v2_landmarks_fixture.json (3 raw-value cases) and
 * the 300-frame feature sequence from ml/common/fixtures/blink_v2_parity.json.
 * Uses regex parsing (org.json is not usable in JVM unit tests).
 * Tests run in app/android/app.
 */
class V2FeaturesTest {

    // ── helpers ───────────────────────────────────────────────────────────────

    private fun readFile(rel: String) = File(rel).readText()

    /** Parse a [478][2] landmark array from JSON text starting with "[". */
    private fun parseLandmarks(text: String): Array<FloatArray> {
        val start = text.indexOf('"', text.indexOf("\"landmarks_px\"")) + 1
        // extract the whole [...] block after "landmarks_px":
        val colon = text.indexOf(':', text.indexOf("\"landmarks_px\"")) + 1
        var depth = 0; var i = colon
        while (i < text.length) {
            when (text[i]) { '[' -> depth++; ']' -> { depth--; if (depth == 0) break } }
            i++
        }
        val block = text.substring(colon, i + 1).trim()
        return Regex("""\[\s*(-?[\d.eE+]+)\s*,\s*(-?[\d.eE+]+)\s*\]""")
            .findAll(block)
            .map { floatArrayOf(it.groupValues[1].toFloat(), it.groupValues[2].toFloat()) }
            .toList().toTypedArray()
    }

    /** Flatten a JSON 4×4 matrix `[[a,b,c,d],...]` to a row-major FloatArray[16]. */
    private fun parseMatrix(text: String): FloatArray {
        val after = text.substringAfter("\"transformation_matrix\"").substringAfter(":")
        var depth = 0; var i = 0
        while (i < after.length) {
            when (after[i]) { '[' -> depth++; ']' -> { depth--; if (depth == 0) break } }
            i++
        }
        val block = after.substring(0, i + 1)
        return Regex("""(-?[\d.eE+]+)""").findAll(block)
            .map { it.value.toFloat() }.toList().toFloatArray()
    }

    /** Parse a named float value from a JSON object fragment, e.g. `"ear_left": 0.257`. */
    private fun Float(text: String, key: String): Double =
        Regex(""""$key":\s*(-?[\d.eE+]+)""").find(text)!!.groupValues[1].toDouble()

    /** Parse a JSON number array `[a, b, ...]` to DoubleArray. */
    private fun parseDoubleArray(text: String, after: String): DoubleArray {
        val block = text.substringAfter(after).substringAfter("[").substringBefore("]")
        return block.split(",").map { it.trim().toDouble() }.toDoubleArray()
    }

    // ── mean / std from blink_v2.json ─────────────────────────────────────────

    private val bv2Json by lazy { readFile("src/main/assets/blink_v2.json") }

    private val mean: FloatArray by lazy {
        val block = bv2Json.substringAfter("\"standardise\"").substringAfter("\"mean\"").substringAfter("[").substringBefore("]")
        block.split(",").map { it.trim().toFloat() }.toFloatArray()
    }
    private val std: FloatArray by lazy {
        val block = bv2Json.substringAfter("\"standardise\"").substringAfter("\"std\"").substringAfter("[").substringBefore("]")
        block.split(",").map { it.trim().toFloat() }.toFloatArray()
    }

    // ── landmarks fixture ─────────────────────────────────────────────────────

    private val landmarksJson by lazy { readFile("../../../ml/common/fixtures/blink_v2_landmarks_fixture.json") }

    /** Split the JSON into the 3 per-case blocks (between consecutive "name": markers). */
    private fun parseCases(): List<String> {
        val positions = Regex(""""name":\s*"[^"]+"""").findAll(landmarksJson).map { it.range.first }.toList()
        return positions.indices.map { k ->
            val from = positions[k]
            val to   = if (k + 1 < positions.size) positions[k + 1] else landmarksJson.length
            landmarksJson.substring(from, to)
        }
    }

    @Test
    fun rawValuesMatchLandmarksFixtureAllThreeCases() {
        val cases = parseCases()
        assertEquals("three cases", 3, cases.size)
        for (block in cases) {
            val name   = Regex(""""name":\s*"([^"]+)"""").find(block)!!.groupValues[1]
            val lm     = parseLandmarks(landmarksJson.substring(landmarksJson.indexOf(block.take(50))))
            assertTrue("$name: 478 landmarks", lm.size >= 477)

            val bsLeft  = Float(block, "eyeBlinkLeft").toFloat()
            val bsRight = Float(block, "eyeBlinkRight").toFloat()
            val matrix  = parseMatrix(block)
            assertEquals("$name: matrix size 16", 16, matrix.size)

            val raw = V2Features.computeRaw(lm, bsLeft, bsRight, matrix)!!
            val er  = block.substringAfter("\"expected_raw\"").substringBefore("\"expected_raw_transformed\"")

            // landmark coords converted to Double before arithmetic — tol 1e-5
            assertEquals("$name ear_left",   Float(er, "ear_left"),   raw[0], 1e-5)
            assertEquals("$name ear_right",  Float(er, "ear_right"),  raw[1], 1e-5)
            assertEquals("$name bs_left",    Float(er, "bs_left"),    raw[2], 1e-5)
            assertEquals("$name bs_right",   Float(er, "bs_right"),   raw[3], 1e-5)
            assertEquals("$name pitch",      Float(er, "pitch"),      raw[4], 1e-5)
            assertEquals("$name yaw",        Float(er, "yaw"),        raw[5], 1e-5)
            assertEquals("$name iris_px",    Float(er, "iris_px"),    raw[6], 1e-5)
        }
    }

    @Test
    fun transformedAndStdFeaturesMatchFirstFrameOfEachCase() {
        // For the first frame of a fresh V2Features instance: rel = 0, so feat[j+7] = -mean[j+7]/std[j+7]
        val cases = parseCases()
        for (block in cases) {
            val name    = Regex(""""name":\s*"([^"]+)"""").find(block)!!.groupValues[1]
            val lm      = parseLandmarks(landmarksJson.substring(landmarksJson.indexOf(block.take(50))))
            val bsLeft  = Float(block, "eyeBlinkLeft").toFloat()
            val bsRight = Float(block, "eyeBlinkRight").toFloat()
            val matrix  = parseMatrix(block)
            val raw     = V2Features.computeRaw(lm, bsLeft, bsRight, matrix)!!

            val etBlock = block.substringAfter("\"expected_raw_transformed\"")
                .substringAfter("[").substringBefore("]")
            val et      = etBlock.split(",").map { it.trim().toDouble() }.toDoubleArray()

            val feat = V2Features(mean, std).addFrame(raw)

            // first 7: standardised transformed raw values
            for (j in 0..6) {
                val expected = ((et[j] - mean[j]) / std[j]).toFloat()
                assertEquals("$name feat[$j]", expected.toDouble(), feat[j].toDouble(), 1e-5)
            }
            // last 5: rel = 0 (first frame) → feat[j] = (0 - mean[j]) / std[j]
            for (j in 7..11) {
                val expected = (-mean[j] / std[j])
                assertEquals("$name feat[$j] rel=0", expected.toDouble(), feat[j].toDouble(), 1e-5)
            }
        }
    }

    // ── parity feature sequence ───────────────────────────────────────────────

    private val parityJson by lazy { readFile("../../../ml/common/fixtures/blink_v2_parity.json") }

    @Test
    fun featureSequenceMatchesParityFixture() {
        val tol = Regex(""""tolerance":\s*([\d.eE+]+)""").find(parityJson)!!.groupValues[1].toFloat()
        val fsBlock = parityJson.substringAfter("\"feature_sequence\"").substringAfter("{")
            .let { it.substring(0, it.lastIndexOf('}') + 1) }  // extract the object

        // frame ids: determine where the gap is
        val frameIdsText = fsBlock.substringAfter("\"frames\"").substringAfter("[").substringBefore("]")
        val frameIds = frameIdsText.split(",").map { it.trim().toInt() }

        // raw values per present frame (some entries have null for iris_px)
        val rawBlock = fsBlock.substringAfter("\"raw\"").substringAfter("[")
        val rawRows = Regex("""\[([^\]]+)\]""").findAll(rawBlock)
            .takeWhile { !it.value.startsWith("[[-") }  // stop before expected_feats
            .let {
                // actually just take the first frameIds.size rows
                val blocks = Regex("""\[[^\]]*\]""").findAll(rawBlock).toList()
                blocks.take(frameIds.size)
            }
        val rawValues = rawRows.map { m ->
            m.value.trim('[', ']').split(",").map { v ->
                val t = v.trim(); if (t == "null") Double.NaN else t.toDouble()
            }.toDoubleArray()
        }.toList()

        // expected features
        val expBlock = fsBlock.substringAfter("\"expected_feats\"").substringAfter("[")
        val expRows = Regex("""\[([^\]]+)\]""").findAll(expBlock).take(frameIds.size).toList()
        val expected = expRows.map { m ->
            m.value.trim('[', ']').split(",").map { it.trim().toFloat() }.toFloatArray()
        }

        assertEquals("frame count", frameIds.size, rawValues.size)
        assertEquals("expected count", frameIds.size, expected.size)

        val feat = V2Features(mean, std)
        var prev = -1
        for (i in frameIds.indices) {
            val fid = frameIds[i]
            // call onMissing for each gap frame
            repeat(fid - prev - 1) { feat.onMissing() }
            val got = feat.addFrame(rawValues[i])
            for (j in 0..11) {
                assertTrue(
                    "frame ${frameIds[i]} feat[$j]: got ${got[j]}, expected ${expected[i][j]}",
                    abs(got[j] - expected[i][j]) <= tol,
                )
            }
            prev = fid
        }
    }
}
