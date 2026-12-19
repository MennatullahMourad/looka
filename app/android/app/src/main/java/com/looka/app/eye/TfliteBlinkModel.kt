package com.looka.app.eye

import android.content.Context
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * A blink model from assets (blink_k9.tflite = t2-s9-a07-seed1, default; blink_k5.tflite = mpb-cnn-k5-001, kept for
 * comparison) through LiteRT on the CPU. Input float32 [1, 2k, 36, 60] raw gray 0..255, output float32 [1]
 * calibrated blink score. k, the input shape, the threshold and an optional count rule come from the model's .json
 * (BlinkModelMeta); the .tflite's own input tensor must match it.
 * Main detector only for a model whose .json says "approved_for_main": true (BlinkDetectors.plan); otherwise it runs
 * as a debug shadow. The app counts blinks with the blendshape detector until then (decision 2026-11-21).
 * The models are trained on MPEblink (CC BY-NC-SA): non-commercial use only (docs/DATASETS.md).
 * One thread: the models are tiny (~0.11 MB, ~25k params). Not thread-safe: called from the MediaPipe result thread only.
 */
class TfliteBlinkModel private constructor(private val interpreter: Interpreter, inputFloats: Int) : BlinkModel {
    private val inBuf: ByteBuffer = ByteBuffer.allocateDirect(inputFloats * 4).order(ByteOrder.nativeOrder())
    private val out = FloatArray(1)

    override fun score(input: FloatArray): Float {
        inBuf.rewind()
        inBuf.asFloatBuffer().put(input)
        interpreter.run(inBuf, out)
        return out[0]
    }

    companion object {
        /** Reads the .json of one model; throws when a field is missing or does not fit the app. */
        fun readMeta(context: Context, choice: BlinkModelChoice): BlinkModelMeta {
            val j = JSONObject(context.assets.open(choice.json).use { it.readBytes().toString(Charsets.UTF_8) })
            val shape = j.getJSONObject("input").getJSONArray("shape")
            val rule = j.optJSONObject("count_rule")
            fun num(key: String): Double? = rule?.takeIf { it.has(key) }?.getDouble(key)
            fun int(key: String): Int? = rule?.takeIf { it.has(key) }?.getInt(key)
            return BlinkModelMeta.of(
                id = choice.id,
                k = j.getInt("temporal_k"),
                inputShape = List(shape.length()) { shape.getInt(it) },
                threshold = j.getDouble("threshold"),
                decisionDelayFrames = if (j.has("decision_delay_frames")) j.getInt("decision_delay_frames") else null,
                close = num("close"),
                open = num("open"),
                minRun = int("min_run"),
                maxRun = int("max_run"),
                approvedForMain = j.opt("approved_for_main") == true, // only the JSON value true, not "true" / 1
            )
        }

        /** The model and its .json, or throws when a file is missing / does not fit. */
        fun load(context: Context, choice: BlinkModelChoice, threads: Int = 1): LoadedBlinkModel {
            val meta = readMeta(context, choice)
            val bytes = context.assets.open(choice.tflite).use { it.readBytes() }
            val buf = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes)
            buf.rewind()
            val interpreter = Interpreter(buf, Interpreter.Options().setNumThreads(threads))
            val shape = interpreter.getInputTensor(0).shape().toList()
            if (shape != meta.inputShape) {
                interpreter.close()
                throw IllegalArgumentException("${choice.tflite} input ${shape.joinToString("x")} != json ${meta.inputShape.joinToString("x")}")
            }
            return LoadedBlinkModel(TfliteBlinkModel(interpreter, meta.inputFloats), meta)
        }
    }
}
