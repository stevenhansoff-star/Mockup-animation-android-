package com.pullanimator.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.net.Uri
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

class OnnxMocapEngine(private val ctx: Context) {
    data class ModelSpec(val id: String, val url: String, val w: Int, val h: Int, val kpts: Int)

    private val models = mapOf(
        "rtmpose_m" to ModelSpec(
            "rtmpose_m",
            "https://huggingface.co/AXERA-TECH/RTMPose/resolve/main/rtmpose_m_256x192.onnx",
            192, 256, 17
        ),
        "rtmw_x" to ModelSpec(
            "rtmw_x",
            "https://huggingface.co/SceneWorks/dwpose-onnx/resolve/main/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx",
            288, 384, 133
        )
    )

    private val env = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var loadedId: String? = null
    @Volatile var cancelled = false

    fun isModelCached(id: String): Boolean {
        val f = File(ctx.filesDir, "$id.onnx")
        return f.exists() && f.length() > 1_000_000L
    }

    private fun ensureModel(spec: ModelSpec, onProgress: (String) -> Unit): File {
        val f = File(ctx.filesDir, "${spec.id}.onnx")
        if (f.exists() && f.length() > 1_000_000L) return f
        val tmp = File(ctx.filesDir, "${spec.id}.onnx.part")
        onProgress("Downloading ${spec.id} ONNX model...")
        val conn = (URL(spec.url).openConnection() as HttpURLConnection).apply {
            instanceFollowRedirects = true
            connectTimeout = 20000
            readTimeout = 30000
        }
        val total = conn.contentLengthLong
        conn.inputStream.use { inp ->
            FileOutputStream(tmp).use { out ->
                val buf = ByteArray(65536)
                var readSum = 0L
                var n: Int
                var lastPct = -1
                while (inp.read(buf).also { n = it } != -1) {
                    if (cancelled) throw InterruptedException("Cancelled")
                    out.write(buf, 0, n)
                    readSum += n
                    if (total > 0) {
                        val pct = (readSum * 100 / total).toInt()
                        if (pct != lastPct && pct % 5 == 0) {
                            lastPct = pct
                            onProgress("Downloading ${spec.id}... $pct% (${readSum / 1048576}MB)")
                        }
                    }
                }
            }
        }
        tmp.renameTo(f)
        return f
    }

    private fun getSession(spec: ModelSpec, onProgress: (String) -> Unit): OrtSession {
        if (session != null && loadedId == spec.id) return session!!
        session?.close()
        val f = ensureModel(spec, onProgress)
        onProgress("Loading ${spec.id} into ONNX Runtime...")
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            try { addNnapi() } catch (_: Throwable) {}
        }
        session = env.createSession(f.absolutePath, opts)
        loadedId = spec.id
        return session!!
    }

    fun analyzeVideo(
        videoUri: Uri,
        modelId: String,
        fps: Int,
        step: Int,
        onProgress: (String) -> Unit
    ): JSONObject {
        cancelled = false
        val spec = models[modelId] ?: models["rtmpose_m"]!!
        val sess = getSession(spec, onProgress)
        val inputName = sess.inputNames.first()

        val mmr = MediaMetadataRetriever()
        mmr.setDataSource(ctx, videoUri)
        val durMs = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 2000L
        val durFrames = max(2, ((durMs / 1000.0) * fps).toInt())
        val framesOut = JSONArray()

        val mean = floatArrayOf(123.675f, 116.28f, 103.53f)
        val std = floatArrayOf(58.395f, 57.12f, 57.375f)
        val pixels = IntArray(spec.w * spec.h)
        val chw = FloatArray(3 * spec.w * spec.h)

        var f = 0
        val totalSteps = max(1, durFrames / step + 1)
        var idx = 0
        while (f <= durFrames) {
            if (cancelled) {
                mmr.release()
                throw InterruptedException("Cancelled")
            }
            val timeUs = min(durMs * 1000L - 20000L, (f.toLong() * 1_000_000L) / fps).coerceAtLeast(0L)
            val bmp = mmr.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST)
            if (bmp != null) {
                val scaled = Bitmap.createScaledBitmap(bmp, spec.w, spec.h, true)
                scaled.getPixels(pixels, 0, spec.w, 0, 0, spec.w, spec.h)
                val plane = spec.w * spec.h
                for (i in 0 until plane) {
                    val c = pixels[i]
                    val r = ((c shr 16) and 0xff).toFloat()
                    val g = ((c shr 8) and 0xff).toFloat()
                    val b = (c and 0xff).toFloat()
                    // BGR normalized
                    chw[i] = (b - mean[2]) / std[2]
                    chw[plane + i] = (g - mean[1]) / std[1]
                    chw[2 * plane + i] = (r - mean[0]) / std[0]
                }
                if (scaled !== bmp) scaled.recycle()
                bmp.recycle()

                val tensor = OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(chw),
                    longArrayOf(1, 3, spec.h.toLong(), spec.w.toLong())
                )
                tensor.use { t ->
                    sess.run(mapOf(inputName to t)).use { res ->
                        val sx = res[0].value as Array<Array<FloatArray>>
                        val sy = res[1].value as Array<Array<FloatArray>>
                        val kArr = JSONArray()
                        val nk = min(spec.kpts, sx[0].size)
                        for (k in 0 until nk) {
                            val rowX = sx[0][k]
                            val rowY = sy[0][k]
                            var bx = 0; var mx = Float.NEGATIVE_INFINITY
                            for (j in rowX.indices) if (rowX[j] > mx) { mx = rowX[j]; bx = j }
                            var by = 0; var my = Float.NEGATIVE_INFINITY
                            for (j in rowY.indices) if (rowY[j] > my) { my = rowY[j]; by = j }
                            val nx = (bx.toFloat() / 2f) / spec.w.toFloat()
                            val ny = (by.toFloat() / 2f) / spec.h.toFloat()
                            val pt = JSONArray()
                            pt.put(nx.toDouble())
                            pt.put(ny.toDouble())
                            pt.put(min(mx, my).toDouble())
                            kArr.put(pt)
                        }
                        val fObj = JSONObject()
                        fObj.put("f", f)
                        fObj.put("k", kArr)
                        framesOut.put(fObj)
                    }
                }
            }
            idx++
            onProgress("ONNX ${spec.id} analyzing... ${min(100, idx * 100 / totalSteps)}%")
            if (f == durFrames) break
            f = min(durFrames, f + step)
        }
        mmr.release()
        return JSONObject().apply {
            put("model", spec.id)
            put("fps", fps)
            put("dur", durFrames)
            put("frames", framesOut)
        }
    }
}
