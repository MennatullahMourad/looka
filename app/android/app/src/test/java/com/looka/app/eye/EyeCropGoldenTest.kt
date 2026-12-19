package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/**
 * EyeCrop vs the Python crop (ml/scripts/eye_crop.py) on ml/manifests/eye_crop_golden.json
 * (made by ml/scripts/make_eye_crop_golden.py). Read from the repo by path so it cannot drift from a copy.
 * Limits from the task: per patch mean |diff| <= 1.5 gray levels and max <= 12.
 */
class EyeCropGoldenTest {

    private val json: String by lazy {
        // unit tests run in app/android/app
        val f = listOf("../../../ml/manifests/eye_crop_golden.json", "ml/manifests/eye_crop_golden.json")
            .map(::File).first { it.exists() }
        f.readText()
    }

    /** The image formula of the golden file (numpy rint = round half to even = Math.rint). */
    private fun image(w: Int, h: Int): IntArray {
        val px = IntArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            val r = Math.rint(128 + 100 * sin(x / 7.0) * cos(y / 9.0)).toInt().coerceIn(0, 255)
            val g = Math.rint(128 + 90 * cos(x / 11.0 + y / 13.0)).toInt().coerceIn(0, 255)
            val b = Math.rint(128 + 80 * sin((x + y) / 17.0)).toInt().coerceIn(0, 255)
            px[y * w + x] = (0xff shl 24) or (r shl 16) or (g shl 8) or b
        }
        return px
    }

    private data class Case(val name: String, val corners: DoubleArray, val inside: Boolean, val left: IntArray, val right: IntArray)

    /** Small regex reader for the known golden format (org.json is not usable in JVM unit tests). */
    private fun cases(): List<Case> {
        val body = json.substringAfter("\"cases\":")
        return Regex("""\{"name": "([^"]+)", "points": \{(.*?)\}, "inside": (true|false), "left_gray_60x36": \[([^\]]*)\], "right_gray_60x36": \[([^\]]*)\]\}""")
            .findAll(body).map { m ->
                val pts = Regex(""""(\d+)": \[([-\d.e]+), ([-\d.e]+)\]""").findAll(m.groupValues[2])
                    .associate { it.groupValues[1].toInt() to (it.groupValues[2].toDouble() to it.groupValues[3].toDouble()) }
                val corners = DoubleArray(8)
                listOf(33, 133, 362, 263).forEachIndexed { i, idx ->
                    corners[2 * i] = pts.getValue(idx).first
                    corners[2 * i + 1] = pts.getValue(idx).second
                }
                fun ints(s: String) = s.split(",").map { it.trim().toInt() }.toIntArray()
                Case(m.groupValues[1], corners, m.groupValues[3] == "true", ints(m.groupValues[4]), ints(m.groupValues[5]))
            }.toList()
    }

    @Test
    fun matchesThePythonCropOnEveryGoldenCase() {
        val w = Regex(""""width": (\d+)""").find(json)!!.groupValues[1].toInt()
        val h = Regex(""""height": (\d+)""").find(json)!!.groupValues[1].toInt()
        val img = image(w, h)
        val cs = cases()
        assertEquals("golden cases read", 4, cs.size)
        for (c in cs) {
            val p = EyeCrop.crop(img, w, h, c.corners)!!
            assertEquals("${c.name}: inside", c.inside, p.inside)
            for ((side, mine, ref) in listOf(Triple("left", p.left, c.left), Triple("right", p.right, c.right))) {
                assertEquals(60 * 36, ref.size)
                var sum = 0.0
                var max = 0.0
                for (i in ref.indices) {
                    val d = abs(mine[i] - ref[i])
                    sum += d
                    if (d > max) max = d.toDouble()
                }
                val mean = sum / ref.size
                println("golden ${c.name} $side: mean |diff| = %.3f, max = %.0f".format(mean, max))
                assertTrue("${c.name} $side mean |diff| $mean > 1.5", mean <= 1.5)
                assertTrue("${c.name} $side max |diff| $max > 12", max <= 12.0)
            }
        }
    }

    @Test
    fun tinyEyeBoxGivesNull() {
        val img = image(64, 48)
        val corners = doubleArrayOf(30.0, 20.0, 30.4, 20.0, 34.0, 20.0, 34.4, 20.0) // corner distance 0.4 px
        assertEquals(null, EyeCrop.crop(img, 64, 48, corners))
    }
}
