package com.pullanimator.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Rect
import android.graphics.RectF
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

    private data class CropMeta(val ox: Float, val oy: Float, val cw: Float, val ch: Float)

    private fun runOnCrop(
        sess: OrtSession,
        inputName: String,
        spec: ModelSpec,
        bmp: Bitmap,
        crop: RectF,
        pixels: IntArray,
        chw: FloatArray
    ): Array<FloatArray> {
        val bw = bmp.width.toFloat()
        val bh = bmp.height.toFloat()
        val sx0 = (crop.left * bw).toInt().coerceIn(0, bmp.width - 1)
        val sy0 = (crop.top * bh).toInt().coerceIn(0, bmp.height - 1)
        val sx1 = (crop.right * bw).toInt().coerceIn(sx0 + 1, bmp.width)
        val sy1 = (crop.bottom * bh).toInt().coerceIn(sy0 + 1, bmp.height)
        val sw = (sx1 - sx0).toFloat()
        val sh = (sy1 - sy0).toFloat()

        // Aspect-preserving letterbox into (spec.w x spec.h) with gray(114) padding
        val scale = min(spec.w.toFloat() / sw, spec.h.toFloat() / sh)
        val dw = sw * scale
        val dh = sh * scale
        val padX = (spec.w - dw) * 0.5f
        val padY = (spec.h - dh) * 0.5f

        val letter = Bitmap.createBitmap(spec.w, spec.h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(letter)
        canvas.drawColor(Color.rgb(114, 114, 114))
        canvas.drawBitmap(bmp, Rect(sx0, sy0, sx1, sy1), RectF(padX, padY, padX + dw, padY + dh), null)

        letter.getPixels(pixels, 0, spec.w, 0, 0, spec.w, spec.h)
        letter.recycle()

        val mean = floatArrayOf(123.675f, 116.28f, 103.53f)
        val std = floatArrayOf(58.395f, 57.12f, 57.375f)
        val plane = spec.w * spec.h
        for (i in 0 until plane) {
            val c = pixels[i]
            val r = ((c shr 16) and 0xff).toFloat()
            val g = ((c shr 8) and 0xff).toFloat()
            val b = (c and 0xff).toFloat()
            chw[i] = (b - mean[2]) / std[2]
            chw[plane + i] = (g - mean[1]) / std[1]
            chw[2 * plane + i] = (r - mean[0]) / std[0]
        }

        val out = Array(spec.kpts) { FloatArray(3) }
        val tensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(chw),
            longArrayOf(1, 3, spec.h.toLong(), spec.w.toLong())
        )
        tensor.use { t ->
            sess.run(mapOf(inputName to t)).use { res ->
                val sx = res[0].value as Array<Array<FloatArray>>
                val sy = res[1].value as Array<Array<FloatArray>>
                val nk = min(spec.kpts, sx[0].size)
                for (k in 0 until nk) {
                    val rowX = sx[0][k]
                    val rowY = sy[0][k]
                    var bx = 0; var mx = Float.NEGATIVE_INFINITY
                    for (j in rowX.indices) if (rowX[j] > mx) { mx = rowX[j]; bx = j }
                    var by = 0; var my = Float.NEGATIVE_INFINITY
                    for (j in rowY.indices) if (rowY[j] > my) { my = rowY[j]; by = j }
                    val lx = bx.toFloat() / 2f
                    val ly = by.toFloat() / 2f
                    // Map back from letterbox -> crop -> full video normalized [0..1]
                    val cx = ((lx - padX) / dw).coerceIn(0f, 1f)
                    val cy = ((ly - padY) / dh).coerceIn(0f, 1f)
                    out[k][0] = (sx0 + cx * sw) / bw
                    out[k][1] = (sy0 + cy * sh) / bh
                    out[k][2] = min(mx, my)
                }
            }
        }
        return out
    }

    private fun boxFromKpts(kpts: Array<FloatArray>): RectF? {
        var x0 = 1f; var y0 = 1f; var x1 = 0f; var y1 = 0f; var cnt = 0
        for (i in 0 until min(17, kpts.size)) {
            if (kpts[i][2] > 0.1f) {
                x0 = min(x0, kpts[i][0]); y0 = min(y0, kpts[i][1])
                x1 = max(x1, kpts[i][0]); y1 = max(y1, kpts[i][1])
                cnt++
            }
        }
        if (cnt < 5 || (x1 - x0) < 0.05f || (y1 - y0) < 0.05f) return null
        val cx = (x0 + x1) * 0.5f
        val cy = (y0 + y1) * 0.5f
        val w = max(0.18f, (x1 - x0) * 1.45f)
        val h = max(0.24f, (y1 - y0) * 1.35f)
        return RectF(
            (cx - w * 0.5f).coerceIn(0f, 0.9f),
            (cy - h * 0.5f).coerceIn(0f, 0.9f),
            (cx + w * 0.5f).coerceIn(0.1f, 1f),
            (cy + h * 0.5f).coerceIn(0.1f, 1f)
        )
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

        val pixels = IntArray(spec.w * spec.h)
        val chw = FloatArray(3 * spec.w * spec.h)
        var trackBox: RectF? = null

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
                if (trackBox == null) {
                    val fullPts = runOnCrop(sess, inputName, spec, bmp, RectF(0f, 0f, 1f, 1f), pixels, chw)
                    trackBox = boxFromKpts(fullPts)
                }
                val kpts = runOnCrop(sess, inputName, spec, bmp, trackBox ?: RectF(0f, 0f, 1f, 1f), pixels, chw)
                val nextBox = boxFromKpts(kpts)
                if (nextBox != null) trackBox = nextBox
                bmp.recycle()

                val kArr = JSONArray()
                for (k in 0 until min(17, kpts.size)) {
                    val pt = JSONArray()
                    pt.put(kpts[k][0].toDouble())
                    pt.put(kpts[k][1].toDouble())
                    pt.put(kpts[k][2].toDouble())
                    kArr.put(pt)
                }
                val fObj = JSONObject()
                fObj.put("f", f)
                fObj.put("k", kArr)
                framesOut.put(fObj)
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
