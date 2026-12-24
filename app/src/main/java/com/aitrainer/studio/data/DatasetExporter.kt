package com.aitrainer.studio.data

import android.content.Context
import android.net.Uri
import java.io.FileInputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class DatasetExporter(
    private val context: Context,
    private val datasetManager: DatasetManager
) {

    /**
     * Exports a stratified train/val/test YOLO & Classification ready dataset.zip
     * including data.yaml for PyTorch / Ultralytics training.
     */
    fun exportYoloZip(destUri: Uri) {
        val labels = datasetManager.getLabels()
        context.contentResolver.openOutputStream(destUri)?.use { out ->
            ZipOutputStream(out).use { zos ->
                // 1. Add data.yaml
                val yamlContent = buildString {
                    appendLine("path: .")
                    appendLine("train: images/train")
                    appendLine("val: images/val")
                    appendLine("test: images/test")
                    appendLine("names:")
                    labels.forEachIndexed { idx, name ->
                        appendLine("  $idx: $name")
                    }
                }

                zos.putNextEntry(ZipEntry("data.yaml"))
                zos.write(yamlContent.toByteArray(Charsets.UTF_8))
                zos.closeEntry()

                // 2. Split 70% train / 20% val / 10% test per class
                labels.forEachIndexed { classIdx, label ->
                    val files = datasetManager.getSamplesByLabel(label).shuffled()
                    val trainEnd = (files.size * 0.7).toInt().coerceAtLeast(1)
                    val valEnd = (files.size * 0.9).toInt().coerceAtLeast(trainEnd)

                    files.forEachIndexed { i, file ->
                        val split = when {
                            i < trainEnd -> "train"
                            i < valEnd -> "val"
                            else -> "test"
                        }

                        val imgEntryName = "images/$split/${label}_${file.name}"
                        zos.putNextEntry(ZipEntry(imgEntryName))
                        FileInputStream(file).use { fis -> fis.copyTo(zos) }
                        zos.closeEntry()

                        // Full-image bounding box label for YOLO training baseline
                        val txtName = "labels/$split/${label}_${file.nameWithoutExtension}.txt"
                        val labelLine = "$classIdx 0.5 0.5 1.0 1.0" + System.lineSeparator()
                        zos.putNextEntry(ZipEntry(txtName))
                        zos.write(labelLine.toByteArray(Charsets.UTF_8))
                        zos.closeEntry()
                    }
                }
            }
        }
    }
}
