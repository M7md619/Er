package com.aitrainer.studio.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import com.aitrainer.studio.data.DatasetManager
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.sqrt

data class Prediction(val label: String, val confidence: Float)

/**
 * محرك تدريب محلي 100% (Offline) يعمل مباشرة على صور ولقطات الداتا سيت.
 * يبني بصمة رقمية (Normalized Color + Edge Descriptor) لكل فئة (Centroid)
 * ويحفظ النموذج المدرّب في ملف JSON دائم داخل ذاكرة التطبيق.
 */
class OnDeviceTrainer(private val context: Context) {

    private val modelFile = File(context.filesDir, "trained_model.json")
    private val prototypes = mutableMapOf<String, FloatArray>()

    init {
        loadModel()
    }

    fun trainOnDataset(
        datasetManager: DatasetManager,
        onProgress: (Int, String) -> Unit
    ): String {
        val labels = datasetManager.getLabels()
        if (labels.isEmpty()) return "لا توجد بيانات للتدريب. أضف صوراً أو فيديو أولاً."

        val allSamples = labels.flatMap { label ->
            datasetManager.getSamplesByLabel(label).map { file -> label to file }
        }
        if (allSamples.isEmpty()) return "الداتا سيت فارغة."

        val sums = mutableMapOf<String, FloatArray>()
        val counts = mutableMapOf<String, Int>()
        var processed = 0

        for ((label, file) in allSamples) {
            val bitmap = BitmapFactory.decodeFile(file.absolutePath)
            if (bitmap != null) {
                val vec = extractFeatureVector(bitmap)
                bitmap.recycle()

                val acc = sums.getOrPut(label) { FloatArray(vec.size) }
                for (i in vec.indices) acc[i] += vec[i]
                counts[label] = (counts[label] ?: 0) + 1
            }

            processed++
            val pct = (processed * 100) / allSamples.size
            onProgress(pct, "جاري تدريب الفئة ($label)... $pct%")
        }

        prototypes.clear()
        for ((label, acc) in sums) {
            val c = (counts[label] ?: 1).toFloat()
            val mean = FloatArray(acc.size) { i -> acc[i] / c }
            normalize(mean)
            prototypes[label] = mean
        }

        saveModel()
        return "اكتمل التدريب! تم تعلم ${prototypes.size} فئة من ${processed} صورة/فريم."
    }

    fun predict(bitmap: Bitmap): Prediction? {
        if (prototypes.isEmpty()) return null
        val vec = extractFeatureVector(bitmap)

        var bestLabel = ""
        var bestScore = -1f
        for ((label, proto) in prototypes) {
            val sim = cosineSimilarity(vec, proto)
            if (sim > bestScore) {
                bestScore = sim
                bestLabel = label
            }
        }
        val confidence = ((bestScore + 1f) / 2f).coerceIn(0f, 1f)
        return Prediction(bestLabel, confidence)
    }

    fun trainedClassesCount(): Int = prototypes.size

    private fun extractFeatureVector(bitmap: Bitmap): FloatArray {
        val size = 16
        val scaled = Bitmap.createScaledBitmap(bitmap, size, size, true)
        val grid = 4
        val cell = size / grid
        // 4x4 grid * (R, G, B, edge) = 64 features
        val vec = FloatArray(grid * grid * 4)
        var idx = 0

        for (gy in 0 until grid) {
            for (gx in 0 until grid) {
                var rSum = 0f
                var gSum = 0f
                var bSum = 0f
                var edgeSum = 0f
                val count = (cell * cell).toFloat()

                for (y in gy * cell until (gy + 1) * cell) {
                    for (x in gx * cell until (gx + 1) * cell) {
                        val p = scaled.getPixel(x, y)
                        val r = Color.red(p) / 255f
                        val g = Color.green(p) / 255f
                        val b = Color.blue(p) / 255f
                        rSum += r
                        gSum += g
                        bSum += b

                        if (x + 1 < size) {
                            val pr = scaled.getPixel(x + 1, y)
                            val diff = kotlin.math.abs(r - Color.red(pr) / 255f) +
                                kotlin.math.abs(g - Color.green(pr) / 255f) +
                                kotlin.math.abs(b - Color.blue(pr) / 255f)
                            edgeSum += diff / 3f
                        }
                    }
                }
                vec[idx++] = rSum / count
                vec[idx++] = gSum / count
                vec[idx++] = bSum / count
                vec[idx++] = edgeSum / count
            }
        }
        if (scaled != bitmap) scaled.recycle()
        normalize(vec)
        return vec
    }

    private fun normalize(v: FloatArray) {
        var norm = 0f
        for (x in v) norm += x * x
        norm = sqrt(norm).coerceAtLeast(1e-6f)
        for (i in v.indices) v[i] /= norm
    }

    private fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        var dot = 0f
        for (i in a.indices) dot += a[i] * b[i]
        return dot
    }

    private fun saveModel() {
        val root = JSONObject()
        for ((label, vec) in prototypes) {
            val arr = JSONArray()
            vec.forEach { arr.put(it.toDouble()) }
            root.put(label, arr)
        }
        modelFile.writeText(root.toString())
    }

    private fun loadModel() {
        if (!modelFile.exists()) return
        try {
            val root = JSONObject(modelFile.readText())
            prototypes.clear()
            val keys = root.keys()
            while (keys.hasNext()) {
                val label = keys.next()
                val arr = root.getJSONArray(label)
                val vec = FloatArray(arr.length()) { i -> arr.getDouble(i).toFloat() }
                prototypes[label] = vec
            }
        } catch (_: Exception) {
        }
    }
}
