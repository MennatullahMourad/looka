package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Test

class ReflectionShadowTest {
    private val n = EyeCrop.PATCH_W * EyeCrop.PATCH_H // 2160

    @Test
    fun allWhiteIsOneAllBlackIsZero() {
        assertEquals(1.0, ReflectionShadow.brightShare(FloatArray(n) { 255f }), 0.0)
        assertEquals(0.0, ReflectionShadow.brightShare(FloatArray(n) { 0f }), 0.0)
    }

    @Test
    fun thirtyBrightPixelsOutOf2160() {
        val p = FloatArray(n) { 100f }
        for (i in 0 until 30) p[i * 70] = 250f
        assertEquals(30.0 / 2160.0, ReflectionShadow.brightShare(p), 1e-12)
    }

    @Test
    fun levelIsInclusive() {
        val p = FloatArray(n) { 0f }
        p[0] = 239.9f
        assertEquals(0.0, ReflectionShadow.brightShare(p), 0.0) // 239.9 is not counted
        p[1] = 240f
        assertEquals(1.0 / n, ReflectionShadow.brightShare(p), 1e-12) // 240 is counted
    }

    @Test
    fun frameValueIsTheBrighterEye() {
        val left = FloatArray(n) { 0f }.also { for (i in 0 until 10) it[i] = 255f }
        val right = FloatArray(n) { 0f }.also { for (i in 0 until 40) it[i] = 255f }
        assertEquals(40.0 / n, ReflectionShadow.frameValue(EyeCrop.Patches(left, right, true)), 1e-12)
        assertEquals(40.0 / n, ReflectionShadow.frameValue(EyeCrop.Patches(right, left, true)), 1e-12)
    }
}
