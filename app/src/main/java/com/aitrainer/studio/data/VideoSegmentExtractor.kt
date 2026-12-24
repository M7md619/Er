package com.aitrainer.studio.data

import android.content.Context
import android.media.MediaMetadataRetriever
import android.net.Uri

class VideoSegmentExtractor(private val context: Context) {

    fun extractAndFilter(
        videoUri: Uri,
        label: String,
        segmentDurationSec: Int = 10,
        framesPerSegment: Int = 3,
        datasetManager: DatasetManager,
        onProgress: (Int) -> Unit = {}
    ): Int {
        val retriever = MediaMetadataRetriever()
        var savedCount = 0

        try {
            retriever.setDataSource(context, videoUri)
            val totalDurationMs = retriever
                .extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: return 0

            val segmentMs = segmentDurationSec * 1000L
            val stepInsideSegment = segmentMs / framesPerSegment.coerceAtLeast(1)

            var segmentStart = 0L
            while (segmentStart < totalDurationMs) {
                val segmentEnd = (segmentStart + segmentMs).coerceAtMost(totalDurationMs)

                for (i in 0 until framesPerSegment) {
                    val targetTimeMs = segmentStart + (i * stepInsideSegment)
                    if (targetTimeMs >= segmentEnd) break

                    val frame = retriever.getFrameAtTime(
                        targetTimeMs * 1000L,
                        MediaMetadataRetriever.OPTION_CLOSEST_SYNC
                    )

                    if (frame != null) {
                        if (QualityFilter.isSharp(frame, threshold = 10.0)) {
                            datasetManager.saveBitmap(frame, label)
                            savedCount++
                        }
                        frame.recycle()
                    }
                }

                segmentStart += segmentMs
                val progress = ((segmentStart.toDouble() / totalDurationMs) * 100).toInt().coerceIn(0, 100)
                onProgress(progress)
            }
        } finally {
            retriever.release()
        }

        return savedCount
    }
}
