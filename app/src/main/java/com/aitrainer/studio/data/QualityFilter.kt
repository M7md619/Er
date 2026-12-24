package com.aitrainer.studio.data

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.abs

object QualityFilter {

    /**
     * Quick Laplacian-like sharpness score to reject blurry video frames.
     */
    fun isSharp(bitmap: Bitmap, threshold: Double = 18.0): Boolean {
        val scaled = Bitmap.createScaledBitmap(bitmap, 160, 160, true)
        var edgeSum = 0.0
        var count = 0
        for (y in 1 until scaled.height - 1) {
            for (x in 1 until scaled.width - 1) {
                val c = gray(scaled.getPixel(x, y))
                val r = gray(scaled.getPixel(x + 1, y))
                val d = gray(scaled.getPixel(x, y + 1))
                edgeSum += abs(c - r) + abs(c - d)
                count++
            }
        }
        if (scaled != bitmap) scaled.recycle()
        val score = if (count > 0) edgeSum / count else 0.0
        return score >= threshold
    }

    private fun gray(pixel: Int): Int {
        return (Color.red(pixel) * 299 + Color.green(pixel) * 587 + Color.blue(pixel) * 114) / 1000
    }
}
