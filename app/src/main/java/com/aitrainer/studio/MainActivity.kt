package com.aitrainer.studio

import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.aitrainer.studio.data.DatasetExporter
import com.aitrainer.studio.data.DatasetManager
import com.aitrainer.studio.data.VideoSegmentExtractor
import com.aitrainer.studio.databinding.ActivityMainBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import android.graphics.BitmapFactory
import com.aitrainer.studio.ml.OnDeviceTrainer

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private val datasetManager by lazy { DatasetManager(this) }
    private val trainer by lazy { OnDeviceTrainer(this) }

    private val testImageLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri == null) return@registerForActivityResult
        runTask("جاري اختبار الصورة على النموذج المدرّب...") {
            val bitmap = contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it)
            } ?: return@runTask "تعذر قراءة الصورة."
            val pred = trainer.predict(bitmap)
            bitmap.recycle()
            if (pred == null) {
                "النموذج غير مدرّب بعد. اضغط زر (5. ابدأ التدريب الآن) أولاً."
            } else {
                val pct = (pred.confidence * 100).toInt()
                "النتيجة المتوقعة: ${pred.label} (نسبة الثقة: $pct%)"
            }
        }
    }

    private val pickImagesLauncher = registerForActivityResult(
        ActivityResultContracts.GetMultipleContents()
    ) { uris: List<Uri> ->
        if (uris.isEmpty()) return@registerForActivityResult
        val label = getLabelInput()
        runTask("جاري معالجة ${uris.size} صورة...") {
            val added = datasetManager.importImages(uris, label)
            "تم إضافة $added صورة نظيفة تحت الفئة ($label)."
        }
    }

    private val pickFolderLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocumentTree()
    ) { treeUri: Uri? ->
        if (treeUri == null) return@registerForActivityResult
        runTask("جاري قراءة مجلد الداتا سيت وتوزيع الليبلات تلقائياً...") {
            val added = datasetManager.importFolderDataset(treeUri)
            "تم استيراد $added صورة من المجلد وتوزيع الفئات تلقائياً."
        }
    }

    private val pickVideoLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { videoUri: Uri? ->
        if (videoUri == null) return@registerForActivityResult
        val label = getLabelInput()
        val segSec = binding.etSegmentSec.text.toString().toIntOrNull()?.coerceIn(1, 60) ?: 10
        val framesPerSeg = binding.etFramesPerSegment.text.toString().toIntOrNull()?.coerceIn(1, 10) ?: 3

        runTask("جاري تقطيع الفيديو إلى مقاطع ($segSec ثانية) واستخراج اللقطات...") {
            val extractor = VideoSegmentExtractor(this)
            val saved = extractor.extractAndFilter(
                videoUri = videoUri,
                label = label,
                segmentDurationSec = segSec,
                framesPerSegment = framesPerSeg,
                datasetManager = datasetManager
            ) { progress ->
                lifecycleScope.launch(Dispatchers.Main) {
                    binding.progressBar.progress = progress
                }
            }
            "تم استخراج وحفظ $saved لقطة واضحة من الفيديو للفئة ($label)."
        }
    }

    private val exportZipLauncher = registerForActivityResult(
        ActivityResultContracts.CreateDocument("application/zip")
    ) { destUri: Uri? ->
        if (destUri == null) return@registerForActivityResult
        runTask("جاري تجهيز وتصدير dataset.zip القياسي للتدريب...") {
            val exporter = DatasetExporter(this, datasetManager)
            exporter.exportYoloZip(destUri)
            "تم تصدير dataset.zip بنجاح! ارفعه إلى train_pipeline.py أو Google Colab لإنتاج best.pt و best.onnx."
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        binding.btnPickImages.setOnClickListener {
            pickImagesLauncher.launch("image/*")
        }

        binding.btnPickFolder.setOnClickListener {
            pickFolderLauncher.launch(null)
        }

        binding.btnPickVideo.setOnClickListener {
            pickVideoLauncher.launch("video/*")
        }

        binding.btnExportZip.setOnClickListener {
            if (datasetManager.totalSamples() == 0) {
                Toast.makeText(this, "أضف صوراً أو فيديو أولاً", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            exportZipLauncher.launch("dataset.zip")
        }
        binding.btnTrainNow.setOnClickListener {
            runTask("جاري التدريب داخل الهاتف...") {
                trainer.trainOnDataset(datasetManager) { progress, msg ->
                    lifecycleScope.launch(Dispatchers.Main) {
                        binding.progressBar.progress = progress
                        binding.tvLog.text = msg
                    }
                }
            }
        }

        binding.btnTestImage.setOnClickListener {
            testImageLauncher.launch("image/*")
        }

        updateStats()
    }

    private fun getLabelInput(): String {
        val raw = binding.etLabel.text?.toString()?.trim().orEmpty()
        return raw.ifEmpty { "object" }.replace(Regex("[^a-zA-Z0-9_-]"), "_")
    }

    private fun updateStats() {
        val total = datasetManager.totalSamples()
        val labels = datasetManager.getLabels().size
        binding.tvStats.text = "الإحصائيات: $total صورة | $labels فئة"
    }

    private fun runTask(startMsg: String, block: suspend () -> String) {
        binding.progressBar.visibility = View.VISIBLE
        binding.progressBar.progress = 0
        binding.tvLog.text = startMsg
        lifecycleScope.launch {
            val resultMsg = try {
                withContext(Dispatchers.IO) { block() }
            } catch (e: Exception) {
                "حدث خطأ: ${e.message}"
            }
            binding.progressBar.visibility = View.GONE
            binding.tvLog.text = resultMsg
            updateStats()
        }
    }
}
