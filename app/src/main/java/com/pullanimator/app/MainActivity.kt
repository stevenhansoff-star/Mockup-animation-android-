package com.pullanimator.app

import android.annotation.SuppressLint
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.util.Base64
import android.webkit.*
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import java.io.File
import java.io.FileOutputStream
import kotlin.concurrent.thread

class MainActivity : AppCompatActivity() {
    private lateinit var wv: WebView
    private lateinit var engine: OnnxMocapEngine
    private var fileCb: ValueCallback<Array<Uri>>? = null
    private var lastPickedVideo: Uri? = null

    private val pickFile = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
        val uris = WebChromeClient.FileChooserParams.parseResult(res.resultCode, res.data)
        if (uris != null && uris.isNotEmpty()) {
            val u = uris[0]
            val mime = contentResolver.getType(u) ?: ""
            if (mime.startsWith("video/") || u.toString().contains("video", true)) {
                lastPickedVideo = u
            }
        }
        fileCb?.onReceiveValue(uris)
        fileCb = null
    }

    private val pickMocapVideo = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            lastPickedVideo = uri
            val js = "window._onNativeVideoPicked && window._onNativeVideoPicked(${JSONObjectQuote(uri.toString())});"
            wv.post { wv.evaluateJavascript(js, null) }
        }
    }

    private fun JSONObjectQuote(s: String): String =
        org.json.JSONObject.quote(s)

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        engine = OnnxMocapEngine(this)
        wv = WebView(this)
        setContentView(wv)

        wv.settings.apply {
            javaScriptEnabled = true
            domStorageEnabled = true
            allowFileAccess = true
            allowContentAccess = true
            mediaPlaybackRequiresUserGesture = false
            mixedContentMode = WebSettings.MIXED_CONTENT_ALWAYS_ALLOW
        }

        wv.addJavascriptInterface(JsBridge(), "NativeMocap")

        wv.webChromeClient = object : WebChromeClient() {
            override fun onShowFileChooser(
                webView: WebView?,
                filePathCallback: ValueCallback<Array<Uri>>?,
                fileChooserParams: FileChooserParams?
            ): Boolean {
                fileCb?.onReceiveValue(null)
                fileCb = filePathCallback
                val intent = fileChooserParams?.createIntent() ?: Intent(Intent.ACTION_GET_CONTENT).apply {
                    type = "*/*"
                    addCategory(Intent.CATEGORY_OPENABLE)
                }
                pickFile.launch(intent)
                return true
            }
        }

        wv.loadUrl("file:///android_asset/index.html")
    }

    inner class JsBridge {
        @JavascriptInterface
        fun isAvailable(): Boolean = true

        @JavascriptInterface
        fun isModelCached(id: String): Boolean = engine.isModelCached(id)

        @JavascriptInterface
        fun pickVideo() {
            runOnUiThread { pickMocapVideo.launch("video/*") }
        }

        @JavascriptInterface
        fun cancel() {
            engine.cancelled = true
        }

        @JavascriptInterface
        fun runAnalysis(modelId: String, fps: Int, step: Int) {
            val uri = lastPickedVideo
            if (uri == null) {
                wv.post { wv.evaluateJavascript("window._onNativeMocapError('Pick a video first')", null) }
                return
            }
            thread {
                try {
                    val res = engine.analyzeVideo(uri, modelId, fps, step) { msg ->
                        val q = JSONObjectQuote(msg)
                        wv.post { wv.evaluateJavascript("window._onNativeMocapProgress && window._onNativeMocapProgress($q)", null) }
                    }
                    val json = res.toString()
                    wv.post { wv.evaluateJavascript("window._onNativeMocapDone && window._onNativeMocapDone($json)", null) }
                } catch (t: Throwable) {
                    val q = JSONObjectQuote(t.message ?: t.toString())
                    wv.post { wv.evaluateJavascript("window._onNativeMocapError && window._onNativeMocapError($q)", null) }
                }
            }
        }

        @JavascriptInterface
        fun saveDownload(filename: String, base64Data: String) {
            try {
                val bytes = Base64.decode(base64Data.substringAfter("base64,"), Base64.DEFAULT)
                val dir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
                val outFile = File(dir, filename)
                FileOutputStream(outFile).use { it.write(bytes) }
                runOnUiThread {
                    Toast.makeText(this@MainActivity, "Saved to Downloads/$filename", Toast.LENGTH_LONG).show()
                }
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this@MainActivity, "Save failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    @Deprecated("Deprecated in Java")
    override fun onBackPressed() {
        if (wv.canGoBack()) wv.goBack() else super.onBackPressed()
    }
}
