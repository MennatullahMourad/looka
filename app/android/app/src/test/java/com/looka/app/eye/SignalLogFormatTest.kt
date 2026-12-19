package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Test

class SignalLogFormatTest {
    @Test
    fun frameRowHasOneValuePerHeaderColumnAndNoFaceData() {
        val row = SignalLogFormat.frame(
            SignalLogFormat.FrameRow(
                1234, face = true, reliable = true, reason = null, brightness = 92.34, headDeg = 7.0, pitchDeg = -12.5,
                yawDeg = 3.0, irisPx = 41.27, blinkL = 0.1234f, blinkR = 0.2f, squintL = 0.05f, squintR = 0.06f,
                cnnScore = null, blink = false, shadowBlink = true, eyesClosed = false,
            )
        )
        assertEquals(SignalLogFormat.frameHeader(dev = false).split(",").size, row.split(",").size)
        assertEquals("1234,1,1,,92.3,7.0,-12.5,3.0,41.3,0.123,0.200,0.050,0.060,,0,1,0,,,", row) // k9Score, v2Score, v2ForTMs empty
    }

    private val oldHeader =
        "tMs,face,reliable,reason,brightness,headDeg,pitchDeg,yawDeg,irisPx,blinkL,blinkR,squintL,squintR,cnnScore,blink,shadowBlink,eyesClosed"

    @Test
    fun headersKeepTheOldColumnsFirstAndAppendDevReadThenTheScores() {
        assertEquals("$oldHeader,k9Score,v2Score,v2ForTMs", SignalLogFormat.frameHeader(dev = false))
        assertEquals(
            "$oldHeader,look_down_left,look_down_right,iris_v_left,iris_v_right,k9Score,v2Score,v2ForTMs",
            SignalLogFormat.frameHeader(dev = true),
        )
    }

    @Test
    fun devReadAndScoreValuesAreAppendedAndEmptyWithoutAFace() {
        val r = SignalLogFormat.FrameRow(
            1, face = true, reliable = true, reason = null, brightness = 90.0, headDeg = null, pitchDeg = null,
            yawDeg = null, irisPx = null, blinkL = 0f, blinkR = 0f, squintL = 0f, squintR = 0f,
            cnnScore = null, blink = false, shadowBlink = false, eyesClosed = false,
            lookDownL = 0.5f, lookDownR = 0.25f, irisVL = -0.15, irisVR = Double.NaN, k9Score = 0.2f, v2Score = null,
        )
        val base = "1,1,1,,90.0,,,,,0.000,0.000,0.000,0.000,,0,0,0"
        assertEquals("$base,0.200,,", SignalLogFormat.frame(r)) // release: k9Score,v2Score,v2ForTMs (last two null)
        assertEquals("$base,0.500,0.250,-0.15000,,0.200,,", SignalLogFormat.frame(r, dev = true))
        val noFace = SignalLogFormat.frame(r.copy(face = false, k9Score = null), dev = true)
        assertEquals("$base,,,,,,,".replace("1,1,1,,", "1,0,1,,"), noFace)
        assertEquals(SignalLogFormat.frameHeader(true).split(",").size, noFace.split(",").size)
    }

    @Test
    fun aFileWithOtherColumnsIsNotAppendedTo() {
        val dir = java.nio.file.Files.createTempDirectory("siglog").toFile()
        try {
            val log = SignalLog(dir, dev = true)
            val header = SignalLogFormat.frameHeader(true)
            assertEquals("frames_20261206.csv", log.framesFile(dir, "20261206", header).name)
            java.io.File(dir, "frames_20261206.csv").writeText("$oldHeader\n")
            assertEquals("frames_20261206_2.csv", log.framesFile(dir, "20261206", header).name)
            java.io.File(dir, "frames_20261206_2.csv").writeText("$header\n")
            assertEquals("frames_20261206_2.csv", log.framesFile(dir, "20261206", header).name)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun secondRowMatchesTheHeader() {
        val s = EyeState(0, false, "no_face", null, null, null, 0, "unknown", "ok", 0.0, 0)
        val row = SignalLogFormat.second(1, 2, s, null, 14.9, true, "blendshape", listOf("too_close"), listOf("hint:too_close"))
        assertEquals(SignalLogFormat.SECOND_HEADER.split(",").size, row.split(",").size)
    }
}

