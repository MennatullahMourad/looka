package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CnnBlinkDetectorTest {
    private val n = EyeCrop.PATCH_W * EyeCrop.PATCH_H

    /** Patches with constant gray: left = v, right = v + 0.5 (so the two eyes can be told apart). */
    private fun patches(v: Float, inside: Boolean = true) =
        EyeCrop.Patches(FloatArray(n) { v }, FloatArray(n) { v + 0.5f }, inside)

    private fun frame(t: Long, p: EyeCrop.Patches?) = BlinkFrame(t, 0f, 0f, p)

    /** A model that records its inputs and returns scores from a list (open = 0 after the list). */
    private class FakeModel(private val scores: List<Float> = emptyList()) : BlinkModel {
        val inputs = mutableListOf<FloatArray>()
        override fun score(input: FloatArray): Float {
            inputs += input.copyOf()
            return scores.getOrElse(inputs.size - 1) { 0f }
        }
    }

    @Test
    fun channelOrderIsOldestFirstEachLeftThenRight() {
        val m = FakeModel()
        val d = CnnBlinkDetector(m)
        for (i in 1..5) d.update(frame(i * 66L, patches(i.toFloat())))
        assertEquals(1, m.inputs.size)
        val x = m.inputs[0]
        assertEquals(10 * n, x.size)
        for (c in 0 until 10) {
            val frameNo = c / 2 + 1
            val expected = if (c % 2 == 0) frameNo.toFloat() else frameNo + 0.5f
            assertEquals("channel $c", expected, x[c * n], 0f)
            assertEquals("channel $c last pixel", expected, x[c * n + n - 1], 0f)
        }
    }

    @Test
    fun noScoreUntilFiveFramesOfTheSameRun() {
        val m = FakeModel()
        val d = CnnBlinkDetector(m)
        for (i in 1..4) d.update(frame(i * 66L, patches(1f)))
        assertEquals(0, m.inputs.size)
        d.update(frame(5 * 66L, patches(1f)))
        assertEquals(1, m.inputs.size)
    }

    @Test
    fun ringResetsOnGapLostFaceAndOutsideBox() {
        val m = FakeModel()
        val d = CnnBlinkDetector(m)
        // time gap > 250 ms
        for (i in 1..4) d.update(frame(i * 66L, patches(1f)))
        d.update(frame(4 * 66L + 300, patches(1f)))
        assertEquals(1, d.bufferedFrames)
        // box outside the frame
        for (i in 1..3) d.update(frame(600L + i * 66, patches(1f)))
        assertEquals(4, d.bufferedFrames)
        d.update(frame(900L, patches(1f, inside = false)))
        assertEquals(0, d.bufferedFrames)
        // crop missing (no face / crop failed)
        for (i in 1..3) d.update(frame(1000L + i * 66, patches(1f)))
        d.update(frame(1300L, null))
        assertEquals(0, d.bufferedFrames)
        // lost face: EyeSignals calls reset()
        for (i in 1..3) d.update(frame(2000L + i * 66, patches(1f)))
        d.reset()
        assertEquals(0, d.bufferedFrames)
        assertEquals(0, m.inputs.size) // never a window across any of these gaps
    }

    @Test
    fun blinkRunLogicWithHysteresisAndMinTwoFrames() {
        val d = CnnBlinkDetector(FakeModel()) // rate15-002 study rule: close 0.45, open 0.36, min 2, max 15
        fun run(scores: List<Float>) = scores.map { d.onScore(it) }
        // single closed frame: below the 2-frame minimum -> not a blink
        assertEquals(listOf(false, false, false), run(listOf(0.1f, 0.9f, 0.1f)))
        // 0.44 does not close; 0.45 does (== close threshold)
        assertFalse(d.onScore(0.44f)); assertFalse(d.eyesClosed)
        assertFalse(d.onScore(0.45f)); assertTrue(d.eyesClosed)
        // hysteresis: 0.40 (between open 0.36 and close 0.45) keeps it closed; 0.36 too (== open threshold)
        assertFalse(d.onScore(0.40f)); assertFalse(d.onScore(0.36f))
        assertTrue(d.onScore(0.35f)); assertFalse(d.eyesClosed) // 3-frame blink ends here
        // 2-frame blink (the minimum)
        assertEquals(listOf(false, false, true), run(listOf(0.9f, 0.9f, 0.1f)))
        // 20-frame closure = not a blink; 15 frames is still a blink (<= 1 s at 15 fps)
        assertTrue(run(List(20) { 0.9f } + 0.1f).none { it })
        assertEquals(true, run(List(15) { 0.9f } + 0.1f).last())
        // two blinks back to back (one open frame between)
        assertEquals(listOf(false, false, true, false, false, true), run(listOf(0.9f, 0.9f, 0.1f, 0.9f, 0.9f, 0.1f)))
    }

    @Test
    fun countedBlinkKeepsItsDeepestPointForTheLog() {
        val d = CnnBlinkDetector(FakeModel())
        assertFalse(d.onScore(0.50f, 0.2f to 0.3f))
        assertFalse(d.onScore(0.95f, 0.7f to 0.6f)) // deepest point
        assertFalse(d.onScore(0.40f, 0.1f to 0.1f))
        assertTrue(d.onScore(0.10f, 0.0f to 0.0f))
        assertEquals(CnnBlinkDetector.BlinkInfo(0.95f, 3, 0.7f, 0.6f), d.lastBlink)
        assertFalse(d.onScore(0.10f))
        assertEquals(null, d.lastBlink) // only on the frame the blink is counted
        // a run that is too short is not a blink and leaves no record
        d.onScore(0.9f); d.onScore(0.1f)
        assertEquals(null, d.lastBlink)
    }

    @Test
    fun pitchFromForeheadAndChin() {
        // chin straight below the forehead, same depth -> 0; chin 100 px farther from the camera over 100 px -> 45
        assertEquals(0.0, QualityGuard.pitchDeg(0.2f, 0.0f, 0.6f, 0.0f, 480, 640)!!, 1e-9)
        assertEquals(45.0, QualityGuard.pitchDeg(0.2f, 0.0f, 0.2f + 100f / 640, 100f / 480, 480, 640)!!, 1e-4)
        assertEquals(-45.0, QualityGuard.pitchDeg(0.2f, 0.0f, 0.2f + 100f / 640, -100f / 480, 480, 640)!!, 1e-4)
    }

    @Test
    fun scoresFromTheModelDriveTheBlinkCount() {
        // windows 1..: open, closed, closed, open -> one 2-frame blink on the 4th score
        val m = FakeModel(listOf(0.1f, 0.8f, 0.8f, 0.1f))
        val d = CnnBlinkDetector(m)
        val blinks = (1..8).map { d.update(frame(it * 66L, patches(1f))) }
        assertEquals(listOf(false, false, false, false, false, false, false, true), blinks)
        assertTrue(d.drainInferMs() != null)
        assertEquals(null, d.drainInferMs()) // drained
    }

    private val k9Meta = BlinkModelMeta.of("k9", 9, listOf(1, 18, 36, 60), 0.31544560194015503, 4)
    private val k5Meta = BlinkModelMeta.of("k5", 5, listOf(1, 10, 36, 60), 0.2710271179676056, 2)

    /** Fake assets: records what was loaded; `broken` ids throw, `missing` ids return null. */
    private class Assets(
        val approvedV2: Boolean = false,
        val broken: Set<String> = emptySet(),
        val missing: Set<String> = emptySet(),
    ) {
        val loaded = mutableListOf<String>()

        fun load(c: BlinkModelChoice): LoadedBlinkModel? {
            loaded += c.id
            if (c.id in broken) throw java.io.FileNotFoundException(c.tflite)
            if (c.id in missing) return null
            val meta = BlinkModelMeta.of(c.id, 9, listOf(1, 18, 36, 60), 0.3, 4, approvedForMain = c.id == "v2" && approvedV2)
            return LoadedBlinkModel(FakeModel(), meta)
        }
    }

    private fun cnnId(d: BlinkDetector?) = (d as? CnnBlinkDetector)?.modelId

    @Test
    fun freshInstallWithoutV2RunsBlendshapeMainAndK9ShadowInDebug() {
        val a = Assets()
        val p = BlinkDetectors.plan(debug = true, debugSwitch = null, v2Present = false, load = a::load)
        assertTrue(p.main is BlendshapeBlinkDetector)
        assertEquals("blendshape", p.mainId)
        assertEquals("k9", cnnId(p.shadow))
        assertEquals("k9", p.shadowId)
        assertEquals(null, p.fallback)
        assertEquals(listOf("k9"), a.loaded) // v2 is not even looked for
        assertEquals("blink detector: main=blendshape shadow=k9 fallback=- (v2 assets absent: blendshape main)", p.logLine())
    }

    @Test
    fun v2WithoutTheApprovalFlagChangesNothing() {
        val a = Assets(approvedV2 = false)
        val p = BlinkDetectors.plan(debug = true, debugSwitch = null, v2Present = true, load = a::load)
        assertTrue(p.main is BlendshapeBlinkDetector)
        assertEquals("k9", p.shadowId)
        assertEquals(null, p.fallback)
        assertTrue(p.note.contains("not approved_for_main"))
        val release = BlinkDetectors.plan(debug = false, debugSwitch = null, v2Present = true, load = Assets()::load)
        assertTrue(release.main is BlendshapeBlinkDetector)
        assertEquals(null, release.shadow)
    }

    @Test
    fun approvedV2IsMainInDebugAndReleaseWithK9ShadowInDebugOnly() {
        val debug = BlinkDetectors.plan(debug = true, debugSwitch = null, v2Present = true, load = Assets(approvedV2 = true)::load)
        assertEquals("v2", debug.mainId)
        assertEquals("v2", cnnId(debug.main))
        assertEquals("k9", cnnId(debug.shadow))
        assertEquals(null, debug.fallback)
        val a = Assets(approvedV2 = true)
        val release = BlinkDetectors.plan(debug = false, debugSwitch = null, v2Present = true, load = a::load)
        assertEquals("v2", cnnId(release.main))
        assertEquals(null, release.shadow)
        assertEquals(listOf("v2"), a.loaded) // no k9 in a release build
    }

    @Test
    fun releaseWithoutV2LoadsNothingAndCountsWithBlendshape() {
        val a = Assets()
        val p = BlinkDetectors.plan(debug = false, debugSwitch = null, v2Present = false, load = a::load)
        assertTrue(p.main is BlendshapeBlinkDetector)
        assertEquals(null, p.shadow)
        assertEquals(emptyList<String>(), a.loaded)
    }

    @Test
    fun aModelThatFailsToLoadIsNamedNeverSilent() {
        val v2 = BlinkDetectors.plan(debug = false, debugSwitch = null, v2Present = true, load = Assets(approvedV2 = true, broken = setOf("v2"))::load)
        assertTrue(v2.main is BlendshapeBlinkDetector)
        assertEquals("v2 not loaded (FileNotFoundException: blink_v2.tflite)", v2.fallback)
        assertTrue(v2.logLine().contains("fallback=v2 not loaded (FileNotFoundException: blink_v2.tflite)"))
        val k9 = BlinkDetectors.plan(debug = true, debugSwitch = null, v2Present = false, load = Assets(broken = setOf("k9"))::load)
        assertEquals(null, k9.shadow)
        assertEquals("k9 not loaded (FileNotFoundException: blink_k9.tflite)", k9.fallback)
        val gone = BlinkDetectors.plan(debug = true, debugSwitch = null, v2Present = true, load = Assets(approvedV2 = true, missing = setOf("v2", "k9"))::load)
        assertTrue(gone.main is BlendshapeBlinkDetector)
        assertEquals("v2 model missing; k9 model missing", gone.fallback)
        // a model whose json does not fit the app is also named (shape check happens when the meta is built)
        val bad = BlinkDetectors.plan(debug = true, debugSwitch = null, v2Present = false) {
            BlinkModelMeta.of("k9", 9, listOf(1, 10, 36, 60), 0.3).let { LoadedBlinkModel(FakeModel(), it) }
        }
        assertTrue(bad.fallback.orEmpty().contains("k9 not loaded (IllegalArgumentException"))
    }

    @Test
    fun theDebugReceiverStillOverridesInDebugBuildsOnly() {
        val k9Main = BlinkDetectors.plan(debug = true, debugSwitch = BlinkDetectors.Override(true, BlinkModelChoice.K9), v2Present = false, load = Assets()::load)
        assertEquals("k9", cnnId(k9Main.main))
        assertEquals("blendshape", k9Main.shadowId)
        val k5Main = BlinkDetectors.plan(debug = true, debugSwitch = BlinkDetectors.Override(true, BlinkModelChoice.K5), v2Present = false, load = Assets()::load)
        assertEquals("k5", cnnId(k5Main.main))
        assertEquals("k9", k5Main.shadowId)
        val blend = BlinkDetectors.plan(debug = true, debugSwitch = BlinkDetectors.Override(false, BlinkModelChoice.K9), v2Present = false, load = Assets()::load)
        assertTrue(blend.main is BlendshapeBlinkDetector)
        assertEquals("k9", blend.shadowId)
        val release = BlinkDetectors.plan(debug = false, debugSwitch = BlinkDetectors.Override(true, BlinkModelChoice.K9), v2Present = false, load = Assets()::load)
        assertTrue("a release build ignores the debug switch", release.main is BlendshapeBlinkDetector)
        val noV2 = BlinkDetectors.plan(debug = true, debugSwitch = BlinkDetectors.Override(true, BlinkModelChoice.V2), v2Present = false, load = Assets(missing = setOf("v2"))::load)
        assertTrue(noV2.main is BlendshapeBlinkDetector)
        assertEquals("v2 model missing", noV2.fallback)
    }

    @Test
    fun theApprovalFlagIsOffUnlessTheJsonSaysTrue() {
        assertFalse(k9Meta.approvedForMain)
        assertTrue(BlinkModelMeta.of("v2", 9, listOf(1, 18, 36, 60), 0.3, 4, approvedForMain = true).approvedForMain)
    }

    @Test
    fun modelChoiceIsK9ByDefaultAndK5OnRequest() {
        assertEquals(BlinkModelChoice.K9, BlinkModelChoice.parse(null))
        assertEquals(BlinkModelChoice.K9, BlinkModelChoice.parse("k9"))
        assertEquals(BlinkModelChoice.K5, BlinkModelChoice.parse(" K5 "))
        assertEquals(BlinkModelChoice.K9, BlinkModelChoice.parse("k7")) // unknown -> default
        assertEquals(BlinkModelChoice.V2, BlinkModelChoice.parse("V2"))
        assertEquals("blink_v2.tflite", BlinkModelChoice.V2.tflite)
        assertEquals("blink_v2.json", BlinkModelChoice.V2.json)
        assertEquals("blink_k9.tflite", BlinkModelChoice.K9.tflite)
        assertEquals("blink_k5.json", BlinkModelChoice.K5.json)
    }

    @Test
    fun metaTakesKShapeAndThresholdFromTheJsonAndKeepsTheK5RuleWhenNoneIsGiven() {
        assertEquals(9, k9Meta.k)
        assertEquals(listOf(1, 18, 36, 60), k9Meta.inputShape)
        assertEquals(18 * n, k9Meta.inputFloats)
        assertEquals(0.3154456f, k9Meta.threshold, 1e-6f)
        assertEquals(4, k9Meta.decisionDelayFrames)
        assertEquals(BlinkCountRule.K5_TUNED, k9Meta.rule)
        assertFalse(k9Meta.ruleFromJson)
        assertEquals(2, BlinkModelMeta.of("k5", 5, listOf(1, 10, 36, 60), 0.27).decisionDelayFrames) // k / 2 when missing
        // a count rule in the .json wins; missing fields stay k5-tuned
        val m = BlinkModelMeta.of("k9", 9, listOf(1, 18, 36, 60), 0.3, 4, close = 0.6, minRun = 3)
        assertEquals(BlinkCountRule(0.6f, 0.36f, 3, 15), m.rule)
        assertTrue(m.ruleFromJson)
    }

    @Test
    fun metaRejectsAJsonThatDoesNotFitTheApp() {
        fun bad(block: () -> Unit) = try { block(); false } catch (e: IllegalArgumentException) { true }
        assertTrue("shape not [1, 2k, 36, 60]", bad { BlinkModelMeta.of("k9", 9, listOf(1, 10, 36, 60), 0.3) })
        assertTrue("patch size", bad { BlinkModelMeta.of("k9", 9, listOf(1, 18, 60, 36), 0.3) })
        assertTrue("even k", bad { BlinkModelMeta.of("x", 8, listOf(1, 16, 36, 60), 0.3) })
        assertTrue("delay != k / 2", bad { BlinkModelMeta.of("k9", 9, listOf(1, 18, 36, 60), 0.3, 2) })
        assertTrue("threshold", bad { BlinkModelMeta.of("k9", 9, listOf(1, 18, 36, 60), 1.3) })
        assertTrue("open above close", bad { BlinkModelMeta.of("k9", 9, listOf(1, 18, 36, 60), 0.3, close = 0.3, open = 0.4) })
        assertTrue("min run 0", bad { BlinkModelMeta.of("k9", 9, listOf(1, 18, 36, 60), 0.3, minRun = 0) })
    }

    /** The real .json files in assets fit the app (fields read with a regex: no JSON library in unit tests). */
    @Test
    fun theShippedJsonFilesFit() {
        for (choice in listOf(BlinkModelChoice.K9, BlinkModelChoice.K5)) { // v2 has no assets yet
            val f = java.io.File("src/main/assets/${choice.json}")
            assertTrue("${f.path} exists", f.exists())
            val text = f.readText()
            fun num(key: String) = Regex("\"$key\"\\s*:\\s*([0-9.eE+-]+)").find(text)!!.groupValues[1]
            val shape = Regex("\"shape\"\\s*:\\s*\\[([^]]*)]").find(text)!!.groupValues[1].split(",").map { it.trim().toInt() }
            val meta = BlinkModelMeta.of(choice.id, num("temporal_k").toInt(), shape, num("threshold").toDouble(), num("decision_delay_frames").toInt())
            assertEquals(if (choice == BlinkModelChoice.K9) 9 else 5, meta.k)
            assertFalse("no count_rule shipped yet: k5-tuned rule", text.contains("count_rule"))
            assertFalse("k9 / k5 are never approved for main", text.contains("approved_for_main"))
            assertTrue("${choice.tflite} exists", java.io.File("src/main/assets/${choice.tflite}").exists())
        }
    }

    @Test
    fun k9DetectorWaitsForNineFramesAndScoresTheCentreFrame() {
        val m = FakeModel(listOf(0.1f, 0.9f, 0.9f, 0.1f))
        val d = CnnBlinkDetector.from(m, k9Meta)
        // blendshape value = frame number, so the logged blend shows which frame a score belongs to
        val blinks = (1..12).map { d.update(BlinkFrame(it * 66L, it.toFloat(), it.toFloat(), patches(it.toFloat()))) }
        assertEquals(4, m.inputs.size) // windows end at frames 9..12
        val x = m.inputs[0]
        assertEquals(18 * n, x.size)
        for (c in 0 until 18) {
            val frameNo = c / 2 + 1
            assertEquals("channel $c", if (c % 2 == 0) frameNo.toFloat() else frameNo + 0.5f, x[c * n], 0f)
        }
        // closed on the windows ending at frames 10 and 11 = centre frames 6 and 7 (4 frames late), open at 12
        assertEquals(List(11) { false } + true, blinks)
        val b = d.lastBlink!!
        assertEquals(2, b.closedFrames)
        assertEquals(6f, b.blendLeft, 0f) // deepest point = first closed window, centre frame 10 - 4 = 6
    }

    @Test
    fun countRuleFromTheJsonIsUsed() {
        val strict = BlinkModelMeta.of("k9", 9, listOf(1, 18, 36, 60), 0.3, 4, close = 0.6, open = 0.5, minRun = 3)
        val d = CnnBlinkDetector.from(FakeModel(), strict)
        assertFalse(d.onScore(0.55f)); assertFalse(d.eyesClosed) // closes at 0.45 with the k5 rule, not here
        assertEquals(listOf(false, false, false), listOf(0.7f, 0.7f, 0.1f).map { d.onScore(it) }) // 2 frames < min 3
        assertEquals(listOf(false, false, false, true), listOf(0.7f, 0.55f, 0.7f, 0.45f).map { d.onScore(it) })
    }

    @Test
    fun eyeSignalsCountsMainAndShadowAndResetsBothOnUnreliableFrames() {
        val s = EyeSignals()
        // windows from frame 5: open, closed, closed, open -> one 2-frame CNN blink on frame 8
        val cnn = CnnBlinkDetector(FakeModel(List(100) { if (it == 1 || it == 2) 0.9f else 0.1f }))
        s.setDetectors(cnn, BlendshapeBlinkDetector())
        fun f(t: Long, face: Boolean = true, bs: Float = 0f) =
            EyeSignals.Frame(t, 120.0, face, 5.0, 20.0, bs, bs, patches(1f))
        for (i in 1..8) s.onFrame(f(i * 66L, bs = if (i == 3) 0.9f else 0f))
        assertEquals(1, s.blinksTotal) // cnn: closed on windows 2-3, open on window 4
        assertEquals(1, s.shadowBlinksTotal) // blendshape: closed on frame 3, open on frame 4
        s.onFrame(f(600L, face = false))
        assertEquals(0, cnn.bufferedFrames)
    }

    @Test
    fun outcomeHasTheMainCnnScoreAndTheScoreOfEachModel() {
        val s = EyeSignals()
        fun f(t: Long) = EyeSignals.Frame(t, 120.0, true, 5.0, 20.0, 0f, 0f, patches(1f))
        // blendshape main + k9 shadow: cnnScore (main CNN) empty, k9Score filled once its window is full
        s.setDetectors(BlendshapeBlinkDetector(), CnnBlinkDetector(FakeModel(List(10) { 0.2f }), modelId = "k9"))
        val a = (1..6).map { s.onFrame(f(it * 66L)) }
        assertEquals(null, a.last().cnnScore)
        assertEquals(0.2f, a.last().k9Score)
        assertEquals(null, a.last().v2Score)
        // v2 main + k9 shadow
        s.setDetectors(CnnBlinkDetector(FakeModel(List(10) { 0.7f }), modelId = "v2"), CnnBlinkDetector(FakeModel(List(10) { 0.2f }), modelId = "k9"))
        val b = (1..6).map { s.onFrame(f(1000L + it * 66L)) }
        assertEquals(0.7f, b.last().cnnScore)
        assertEquals(0.7f, b.last().v2Score)
        assertEquals(0.2f, b.last().k9Score)
        assertEquals(null, b.first().k9Score) // window not full yet
    }
}
