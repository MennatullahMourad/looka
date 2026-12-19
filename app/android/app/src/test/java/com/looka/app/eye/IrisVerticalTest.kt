package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

/**
 * IrisVertical vs the Python iris_vertical on ml/common/fixtures/iris_v_fixture.json. Read from the repo by path
 * so it cannot drift from a copy.
 */
class IrisVerticalTest {

    private val json: String by lazy {
        // unit tests run in app/android/app
        File("../../../ml/common/fixtures/iris_v_fixture.json").readText()
    }

    @Test
    fun matchesThePythonValueOnEveryFixtureFrame() {
        // small regex reader for the known format (org.json is not usable in JVM unit tests)
        val num = """([-\d.eE+]+)"""
        val pair = """\[\s*$num\s*,\s*$num\s*\]"""
        val frame = Regex(""""name":\s*"([^"]+)",\s*"A":\s*$pair,\s*"B":\s*$pair,\s*"C":\s*$pair,\s*"expected_iris_v_float32":\s*$num""")
        val frames = frame.findAll(json).toList()
        assertEquals("every fixture frame read", Regex(""""expected_iris_v_float32":""").findAll(json).count(), frames.size)
        assertTrue("fixture has >= 5 frames", frames.size >= 5)
        for (m in frames) {
            val v = m.groupValues.drop(2).map { it.toDouble() }
            val got = IrisVertical.irisVertical(v[0], v[1], v[2], v[3], v[4], v[5]).toFloat()
            assertTrue("${m.groupValues[1]}: got $got, expected ${v[6]}", abs(got - v[6]) <= 1e-5)
        }
    }

    @Test
    fun eyeWithoutWidthIsNaN() {
        assertTrue(IrisVertical.irisVertical(5.0, 5.0, 5.0, 5.0, 6.0, 6.0).isNaN())
    }
}
