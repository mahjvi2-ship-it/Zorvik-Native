package com.zorvik.copilot

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.util.Size
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import java.util.Collections
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min

data class Detection(
    val label: String,
    val score: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val isDanger: Boolean
)

class MainActivity : ComponentActivity() {
    private lateinit var ortEnv: OrtEnvironment
    private lateinit var ortSession: OrtSession
    private var tts: TextToSpeech? = null
    private var lastAlertTime = 0L

    private val labels = listOf(
        "tempo", "bus", "car", "vehicle_truck", "two_wheelers",
        "tractor", "auto", "bicycle", "concrete_mixer", "truck_tanker"
    )
    private val heavyClasses = setOf(
        "bus", "vehicle_truck", "tractor", "concrete_mixer", "truck_tanker"
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ortEnv = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            try {
                addNnapi()
            } catch (_: Exception) {
            }
        }
        val modelBytes = assets.open("zorvik_master_v2.onnx").readBytes()
        ortSession = ortEnv.createSession(modelBytes, opts)
        tts = TextToSpeech(this) { status ->
            if (status == TextToSpeech.SUCCESS) {
                tts?.language = Locale("en", "IN")
            }
        }
        setContent { ZorvikApp() }
    }

    @Composable
    fun ZorvikApp() {
        val context = LocalContext.current
        var hasPermission by remember {
            mutableStateOf(
                ContextCompat.checkSelfPermission(
                    context,
                    Manifest.permission.CAMERA
                ) == PackageManager.PERMISSION_GRANTED
            )
        }
        val launcher = rememberLauncherForActivityResult(
            ActivityResultContracts.RequestPermission()
        ) { hasPermission = it }

        LaunchedEffect(Unit) {
            if (!hasPermission) launcher.launch(Manifest.permission.CAMERA)
        }

        var detections by remember { mutableStateOf<List<Detection>>(emptyList()) }
        var fps by remember { mutableIntStateOf(0) }
        var inferMs by remember { mutableLongStateOf(0L) }

        if (hasPermission) {
            Box(modifier = Modifier.fillMaxSize()) {
                CameraPreview { list, currentFps, ms ->
                    detections = list
                    fps = currentFps
                    inferMs = ms
                }
                Canvas(modifier = Modifier.fillMaxSize()) {
                    val w = size.width
                    val h = size.height
                    drawLine(
                        Color.Cyan.copy(alpha = 0.5f),
                        Offset(w * 0.5f, h * 0.45f),
                        Offset(w * 0.5f, h * 0.55f),
                        3f
                    )
                    drawLine(
                        Color.Cyan.copy(alpha = 0.5f),
                        Offset(w * 0.45f, h * 0.5f),
                        Offset(w * 0.55f, h * 0.5f),
                        3f
                    )
                    detections.forEach { d ->
                        val boxColor = if (d.isDanger) Color.Red else Color(0xFF00FF88)
                        drawRect(
                            color = boxColor,
                            topLeft = Offset(d.left * w, d.top * h),
                            size = androidx.compose.ui.geometry.Size(
                                (d.right - d.left) * w,
                                (d.bottom - d.top) * h
                            ),
                            style = Stroke(width = if (d.isDanger) 6f else 4f)
                        )
                    }
                }
                Column(
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(16.dp)
                        .background(Color.Black.copy(alpha = 0.7f))
                        .padding(12.dp)
                ) {
                    Text(
                        "ZORVIK VISION v2",
                        color = Color.Cyan,
                        fontWeight = FontWeight.Bold,
                        fontSize = 16.sp
                    )
                    Text(
                        "FPS: $fps | Infer: ${inferMs}ms",
                        color = Color.White,
                        fontSize = 14.sp
                    )
                    Text(
                        "Active Targets: ${detections.size}",
                        color = Color.Green,
                        fontSize = 14.sp
                    )
                    detections.firstOrNull { it.isDanger }?.let {
                        Text(
                            "ALERT: ${it.label.uppercase()} CLOSE!",
                            color = Color.Red,
                            fontWeight = FontWeight.Bold,
                            fontSize = 15.sp
                        )
                    }
                }
            }
        }
    }

    @Composable
    fun CameraPreview(onResults: (List<Detection>, Int, Long) -> Unit) {
        val lifecycleOwner = LocalLifecycleOwner.current
        val executor = remember { Executors.newSingleThreadExecutor() }
        var frameCount = 0
        var lastFpsTime = System.currentTimeMillis()
        var currentFps = 0
        val floatBuffer = remember { FloatBuffer.allocate(1 * 3 * 640 * 640) }
        val intValues = remember { IntArray(640 * 640) }

        AndroidView(
            factory = { ctx ->
                val previewView = PreviewView(ctx)
                val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
                cameraProviderFuture.addListener({
                    val cameraProvider = cameraProviderFuture.get()
                    val preview = Preview.Builder().build().also {
                        it.setSurfaceProvider(previewView.surfaceProvider)
                    }
                    val analyzer = ImageAnalysis.Builder()
                        .setTargetResolution(Size(640, 480))
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()

                    analyzer.setAnalyzer(executor) { imageProxy ->
                        val startNs = System.nanoTime()
                        val bmp = imageProxy.toBitmap()
                        val matrix = Matrix().apply {
                            postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
                        }
                        val rotated = Bitmap.createBitmap(
                            bmp, 0, 0, bmp.width, bmp.height, matrix, true
                        )
                        val resized = Bitmap.createScaledBitmap(rotated, 640, 640, false)
                        resized.getPixels(intValues, 0, 640, 0, 0, 640, 640)

                        floatBuffer.rewind()
                        val stride = 640 * 640
                        for (i in 0 until stride) {
                            val px = intValues[i]
                            floatBuffer.put(i, ((px shr 16) and 0xFF) / 255f)
                            floatBuffer.put(i + stride, ((px shr 8) and 0xFF) / 255f)
                            floatBuffer.put(i + stride * 2, (px and 0xFF) / 255f)
                        }
                        floatBuffer.rewind()

                        val inputTensor = OnnxTensor.createTensor(
                            ortEnv,
                            floatBuffer,
                            longArrayOf(1, 3, 640, 640)
                        )
                        val outputs = ortSession.run(
                            Collections.singletonMap("images", inputTensor)
                        )
                        @Suppress("UNCHECKED_CAST")
                        val outArray = (outputs[0].value as Array<Array<FloatArray>>)[0]
                        inputTensor.close()
                        outputs.close()

                        val parsed = decodeYolo(outArray)
                        val ms = (System.nanoTime() - startNs) / 1_000_000L

                        frameCount++
                        val now = System.currentTimeMillis()
                        if (now - lastFpsTime >= 1000L) {
                            currentFps = frameCount
                            frameCount = 0
                            lastFpsTime = now
                        }

                        val urgent = parsed.firstOrNull { it.isDanger }
                        if (urgent != null && now - lastAlertTime > 2500L) {
                            lastAlertTime = now
                            tts?.speak(
                                "${urgent.label} ahead",
                                TextToSpeech.QUEUE_FLUSH,
                                null,
                                "alert"
                            )
                        }

                        onResults(parsed, currentFps, ms)
                        imageProxy.close()
                    }

                    cameraProvider.unbindAll()
                    cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        analyzer
                    )
                }, ContextCompat.getMainExecutor(ctx))
                previewView
            },
            modifier = Modifier.fillMaxSize()
        )
    }

    private fun decodeYolo(out: Array<FloatArray>): List<Detection> {
        val candidates = ArrayList<Detection>()
        val anchors = out[0].size
        for (i in 0 until anchors) {
            var maxScore = 0f
            var bestCls = -1
            for (c in 0 until 10) {
                val s = out[4 + c][i]
                if (s > maxScore) {
                    maxScore = s
                    bestCls = c
                }
            }
            val label = if (bestCls in labels.indices) labels[bestCls] else "vehicle"
            val minThresh = if (label in heavyClasses) 0.55f else 0.42f
            if (maxScore >= minThresh) {
                val cx = out[0][i] / 640f
                val cy = out[1][i] / 640f
                val w = out[2][i] / 640f
                val h = out[3][i] / 640f
                val l = max(0f, cx - w / 2f)
                val t = max(0f, cy - h / 2f)
                val r = min(1f, cx + w / 2f)
                val b = min(1f, cy + h / 2f)
                val area = (r - l) * (b - t)
                val isDanger = (cx in 0.25f..0.75f) && area >= 0.08f
                candidates.add(Detection(label, maxScore, l, t, r, b, isDanger))
            }
        }
        return nms(candidates, 0.45f)
    }

    private fun nms(boxes: List<Detection>, iouThresh: Float): List<Detection> {
        val sorted = boxes.sortedByDescending { it.score }
        val result = ArrayList<Detection>()
        for (box in sorted) {
            var keep = true
            for (kept in result) {
                val xx1 = max(box.left, kept.left)
                val yy1 = max(box.top, kept.top)
                val xx2 = min(box.right, kept.right)
                val yy2 = min(box.bottom, kept.bottom)
                val inter = max(0f, xx2 - xx1) * max(0f, yy2 - yy1)
                val areaA = (box.right - box.left) * (box.bottom - box.top)
                val areaB = (kept.right - kept.left) * (kept.bottom - kept.top)
                if (inter / (areaA + areaB - inter + 1e-6f) > iouThresh) {
                    keep = false
                    break
                }
            }
            if (keep) result.add(box)
        }
        return result
    }

    override fun onDestroy() {
        super.onDestroy()
        tts?.shutdown()
        ortSession.close()
        ortEnv.close()
    }
}
