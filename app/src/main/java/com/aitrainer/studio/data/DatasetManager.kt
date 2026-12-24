package com.aitrainer.studio.data

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import java.io.File
import java.io.FileOutputStream
import java.util.UUID

class DatasetManager(private val context: Context) {

    val rootDir: File = File(context.filesDir, "curated_dataset").apply { mkdirs() }

    fun saveBitmap(bitmap: Bitmap, label: String): Boolean {
        val labelDir = File(rootDir, sanitize(label)).apply { mkdirs() }
        val file = File(labelDir, "${UUID.randomUUID()}.jpg")
        FileOutputStream(file).use { out ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, 92, out)
        }
        return true
    }

    fun importImages(uris: List<Uri>, label: String): Int {
        var count = 0
        for (uri in uris) {
            val bitmap = decodeUri(uri) ?: continue
            if (QualityFilter.isSharp(bitmap, threshold = 8.0)) {
                saveBitmap(bitmap, label)
                count++
            }
            bitmap.recycle()
        }
        return count
    }

    fun importFolderDataset(treeUri: Uri): Int {
        val rootDoc = DocumentFile.fromTreeUri(context, treeUri) ?: return 0
        var count = 0
        for (child in rootDoc.listFiles()) {
            if (child.isDirectory) {
                val label = child.name ?: "unknown"
                for (file in child.listFiles()) {
                    if (file.isFile && (file.type?.startsWith("image/") == true)) {
                        val bitmap = decodeUri(file.uri) ?: continue
                        saveBitmap(bitmap, label)
                        bitmap.recycle()
                        count++
                    }
                }
            } else if (child.isFile && (child.type?.startsWith("image/") == true)) {
                val bitmap = decodeUri(child.uri) ?: continue
                saveBitmap(bitmap, "general")
                bitmap.recycle()
                count++
            }
        }
        return count
    }

    fun getLabels(): List<String> {
        return rootDir.listFiles()?.filter { it.isDirectory }?.map { it.name }?.sorted() ?: emptyList()
    }

    fun getSamplesByLabel(label: String): List<File> {
        val dir = File(rootDir, label)
        return dir.listFiles()?.filter { it.isFile && it.extension.lowercase() == "jpg" } ?: emptyList()
    }

    fun totalSamples(): Int {
        return getLabels().sumOf { getSamplesByLabel(it).size }
    }

    private fun decodeUri(uri: Uri): Bitmap? {
        return context.contentResolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream)
        }
    }

    private fun sanitize(name: String): String {
        return name.trim().ifEmpty { "object" }.replace(Regex("[^a-zA-Z0-9_-]"), "_")
    }
}
