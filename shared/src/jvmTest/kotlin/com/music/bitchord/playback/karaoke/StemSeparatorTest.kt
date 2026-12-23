package com.music.bitchord.playback.karaoke

import com.music.bitchord.playback.karaoke.StemSeparator.Companion.BINS
import com.music.bitchord.playback.karaoke.StemSeparator.Companion.CHANNELS
import com.music.bitchord.playback.karaoke.StemSeparator.Companion.FFT
import com.music.bitchord.playback.karaoke.StemSeparator.Companion.FRAMES
import com.music.bitchord.playback.karaoke.StemSeparator.Companion.HOP
import com.music.bitchord.playback.karaoke.StemSeparator.Companion.RATE
import com.music.bitchord.playback.karaoke.StemSeparator.Companion.SEGMENT_SAMPLES
import com.music.bitchord.playback.karaoke.StemSeparator.Companion.STEMS
import java.nio.Buffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class StemSeparatorTest {

    private fun multiTone(length: Int, phaseOffset: Double): FloatArray = FloatArray(length) { i ->
        (
            0.45 * sin(2 * PI * 220.0 * i / RATE + phaseOffset) +
                0.25 * sin(2 * PI * 1_470.0 * i / RATE + 0.5 * phaseOffset) +
                0.15 * sin(2 * PI * 8_310.0 * i / RATE - phaseOffset)
            ).toFloat()
    }

    private fun referenceNormalizedSpectrum(left: FloatArray, right: FloatArray): Triple<FloatArray, Float, Float> {
        val paddedSamples = (FRAMES - 1) * HOP
        val half = FFT / 2
        val count = 4 * BINS * FRAMES
        val spectrum = FloatArray(count)
        val norm = 1f / sqrt(FFT.toFloat())
        val channels = arrayOf(left, right)
        val re = FloatArray(FFT)
        val im = FloatArray(FFT)

        for (channel in 0 until CHANNELS) {
            val samples = channels[channel]
            val padded = FloatArray(paddedSamples + FFT)
            fun at(i: Int) = if (i < samples.size) samples[i] else 0f
            for (i in 0 until paddedSamples) padded[half + i] = at(i)
            for (i in 1..half) {
                padded[half - i] = at(i)
                padded[half + paddedSamples - 1 + i] = at(paddedSamples - 1 - i)
            }
            val realBase = (2 * channel) * BINS * FRAMES
            val imagBase = (2 * channel + 1) * BINS * FRAMES
            for (frame in 0 until FRAMES) {
                padded.copyInto(re, 0, frame * HOP, frame * HOP + FFT)
                im.fill(0f)
                KaraokeFft.transform(re, im, inverse = false)
                for (bin in 0 until BINS) {
                    spectrum[realBase + bin * FRAMES + frame] = re[bin] * norm
                    spectrum[imagBase + bin * FRAMES + frame] = im[bin] * norm
                }
            }
        }

        var sum = 0.0
        for (i in 0 until count) sum += spectrum[i]
        val mean = (sum / count).toFloat()
        var squares = 0.0
        for (i in 0 until count) {
            val d = spectrum[i] - mean
            squares += d * d
        }
        val std = sqrt(squares / (count - 1)).toFloat()
        val scale = 1f / (1e-5f + std)
        for (i in 0 until count) spectrum[i] = (spectrum[i] - mean) * scale
        return Triple(spectrum, mean, std)
    }

    private fun assertSpectrumMatchesReference(length: Int) {
        val left = multiTone(length, phaseOffset = 0.2)
        val right = multiTone(length, phaseOffset = 1.1)

        val actual = StemSeparator.buildNormalizedSpectrum(left, right)
        val (expected, expectedMean, expectedStd) = referenceNormalizedSpectrum(left, right)

        assertTrue(abs(actual.mean - expectedMean) < 1e-5f, "mean ${actual.mean} vs $expectedMean")
        assertTrue(abs(actual.std - expectedStd) < 1e-5f, "std ${actual.std} vs $expectedStd")

        val actualBuf = actual.buffer.asFloatBuffer()
        val checkFrames = listOf(0, 1, 2, 3, FRAMES / 2, FRAMES - 2, FRAMES - 1)
        var worst = 0f
        for (ch in 0 until 4) {
            val chBase = ch * BINS * FRAMES
            for (frame in checkFrames) {
                for (bin in 0 until BINS) {
                    val idx = chBase + bin * FRAMES + frame
                    val diff = abs(actualBuf.get(idx) - expected[idx])
                    if (diff > worst) worst = diff
                }
            }
        }
        assertTrue(worst < 1e-4f, "length=$length max abs diff $worst")
    }

    @Test
    fun `paired real FFT spectrum matches single-frame reference on full segment`() {
        assertSpectrumMatchesReference(SEGMENT_SAMPLES)
    }

    @Test
    fun `paired real FFT spectrum matches single-frame reference on short tail segment`() {
        assertSpectrumMatchesReference(10_000)
    }

    @Test
    fun `sharesOf matches naive formula bit for bit and preserves caller position`() {
        val frames = 12
        val totalFloats = STEMS * 4 * BINS * FRAMES
        val raw = ByteBuffer.allocateDirect(totalFloats * Float.SIZE_BYTES).order(ByteOrder.nativeOrder())
        val floats = raw.asFloatBuffer()
        val mean = 0.125f
        val std = 0.75f

        var seed = 1234567
        fun nextFloat(): Float {
            seed = seed * 1103515245 + 12345
            return (((seed ushr 16) and 0x7FFF) / 16384f) - 1f
        }

        for (i in 0 until totalFloats) {
            floats.put(i, nextFloat())
        }
        // Force a zero-power frame across all stems for channel 0, bin 5, frame 3.
        val zeroVal = -mean / std
        for (stem in 0 until STEMS) {
            floats.put(((stem * 4) * BINS + 5) * FRAMES + 3, zeroVal)
            floats.put(((stem * 4 + 1) * BINS + 5) * FRAMES + 3, zeroVal)
        }

        val expected = ByteArray(STEMS * CHANNELS * BINS * frames)
        val power = FloatArray(STEMS)
        for (channel in 0 until CHANNELS) {
            for (bin in 0 until BINS) {
                for (frame in 0 until frames) {
                    var total = 0f
                    for (stem in 0 until STEMS) {
                        val re = floats.get(((stem * 4 + 2 * channel) * BINS + bin) * FRAMES + frame) * std + mean
                        val im = floats.get(((stem * 4 + 2 * channel + 1) * BINS + bin) * FRAMES + frame) * std + mean
                        power[stem] = re * re + im * im
                        total += power[stem]
                    }
                    for (stem in 0 until STEMS) {
                        val share = if (total > 0f) power[stem] / total else 0.25f
                        expected[((stem * CHANNELS + channel) * BINS + bin) * frames + frame] =
                            (share * 255f).roundToInt().toByte()
                    }
                }
            }
        }

        (floats as Buffer).position(17)
        val actual = StemSeparator.sharesOf(floats, mean, std, frames)
        assertEquals(17, (floats as Buffer).position())
        assertEquals(frames, actual.frames)
        assertContentEquals(expected, actual.values)
        for (stem in 0 until STEMS) {
            assertEquals(64, actual.share(stem, 0, 5, 3))
        }
    }
}
