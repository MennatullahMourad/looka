package com.looka.app.eye

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Android-only: TFLite-backed EyeEncoder and TemporalInfer for the blink v2 split model.
 * Eye model: input [1, 2, 36, 60] → output [1, embSize].
 * Temporal model: 3 inputs (emb [1,W,E], feats [1,W,F], avail [1,W,2]) → output [1] (a single float).
 * Input tensor order for the temporal model is assumed to be (emb=0, feats=1, avail=2);
 * V2ParityCheck verifies this on-device in debug builds.
 *
 * Uses org.tensorflow.lite — not available in JVM unit tests (use fake lambdas there).
 */
object V2TfliteModels {
    fun eyeEncoder(context: Context, embSize: Int): V2BlinkModel.EyeEncoder {
        val interp = Interpreter(loadAsset(context, "blink_v2_eye.tflite"), Interpreter.Options().setNumThreads(1))
        val inBuf = ByteBuffer.allocateDirect(2 * EyeCrop.PATCH_H * EyeCrop.PATCH_W * 4).order(ByteOrder.nativeOrder())
        val outArr = Array(1) { FloatArray(embSize) }
        return V2BlinkModel.EyeEncoder { crops ->
            inBuf.rewind()
            inBuf.asFloatBuffer().put(crops)
            interp.run(inBuf, outArr)
            outArr[0].copyOf()
        }
    }

    fun temporalInfer(context: Context, windowSize: Int, embSize: Int, featSize: Int): V2BlinkModel.TemporalInfer {
        val interp = Interpreter(loadAsset(context, "blink_v2_temporal.tflite"), Interpreter.Options().setNumThreads(1))
        val embBuf   = ByteBuffer.allocateDirect(windowSize * embSize  * 4).order(ByteOrder.nativeOrder())
        val featBuf  = ByteBuffer.allocateDirect(windowSize * featSize * 4).order(ByteOrder.nativeOrder())
        val availBuf = ByteBuffer.allocateDirect(windowSize * 2         * 4).order(ByteOrder.nativeOrder())
        val outArr = FloatArray(1)
        return V2BlinkModel.TemporalInfer { emb, feats, avail ->
            embBuf.rewind();   embBuf.asFloatBuffer().put(emb)
            featBuf.rewind();  featBuf.asFloatBuffer().put(feats)
            availBuf.rewind(); availBuf.asFloatBuffer().put(avail)
            val inputs: Array<Any> = arrayOf(embBuf, featBuf, availBuf)
            val outputs: Map<Int, Any> = mapOf(0 to outArr)
            interp.runForMultipleInputsOutputs(inputs, outputs)
            outArr[0]
        }
    }

    private fun loadAsset(context: Context, name: String): ByteBuffer {
        val bytes = context.assets.open(name).use { it.readBytes() }
        return ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).also { it.put(bytes); it.rewind() }
    }
}
