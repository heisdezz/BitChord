package com.music.bitchord.playback.karaoke

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.music.bitchord.playback.smart.AnalysisLog
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Karaoke's stem separator: SCNet (MIT, github.com/starrytong/SCNet), as exported by
 * demixr/scnet-executorch v0.1.2, splitting a 7.8 s segment into drums, bass, other and
 * vocals.
 *
 * The export keeps the STFT and its normalisation outside the model; this does them as the
 * official SCNet does: a rectangular-window, `normalized` STFT of [FFT] every [HOP], centred
 * (reflect-padded), the right edge padded to an odd number of hops, and the whole spectrum
 * shifted and scaled by its mean and standard deviation. The model returns each stem's
 * complex spectrum on the same frames.
 *
 * What Karaoke keeps of that is each stem's share of every bin's power ([Stems]), on the
 * frame grid the cut reads by (frame `f` centred on sample `f * HOP` at [RATE]): the cut then
 * turns each bin to the sliders' levels weighted by those shares, so with every slider at
 * 100% the song plays as it is.
 */
class StemSeparator(
    /** Where the model lives, resolved when a session is first needed. */
    private val modelPath: () -> String,
    private val threads: Int,
) {
    /**
     * Each stem's share of every bin, 0 none of it to 255 all of it, `[stem][channel][bin][frame]`
     * over the segment's real frames.
     */
    class Stems(val values: ByteArray, val frames: Int) {
        fun share(stem: Int, channel: Int, bin: Int, frame: Int): Int =
            values[((stem * CHANNELS + channel) * BINS + bin) * frames + frame].toInt() and 0xFF
    }

    /** The stems of one segment, and how long working them out took (for the device check). */
    class Result(val stems: Stems, val millis: Long)

    @Volatile private var session: OrtSession? = null
    private val lock = Any()

    private fun session(): OrtSession? {
        session?.let { return it }
        synchronized(lock) {
            session?.let { return it }
            return runCatching {
                val path = File(modelPath()).absolutePath
                // Same fallback chain as the Automix trackers, keeping extended fusions if only ALL_OPT fails.
                runCatching { open(path, OrtSession.SessionOptions.OptLevel.ALL_OPT) }
                    .recoverCatching {
                        AnalysisLog.warn("Stem model failed at ALL_OPT; retrying at EXTENDED_OPT", it)
                        open(path, OrtSession.SessionOptions.OptLevel.EXTENDED_OPT)
                    }
                    .recoverCatching {
                        AnalysisLog.warn("Stem model failed at EXTENDED_OPT; retrying at BASIC_OPT", it)
                        open(path, OrtSession.SessionOptions.OptLevel.BASIC_OPT)
                    }
                    .getOrThrow()
                    .also { session = it }
            }.onFailure { AnalysisLog.warn("Stem model unavailable", it) }.getOrNull()
        }
    }

    private fun open(path: String, level: OrtSession.SessionOptions.OptLevel): OrtSession {
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setOptimizationLevel(level)
            // Without the arena a segment peaks at ~0.85 GB on a phone rather than ~1.6 GB,
            // for about a sixth more time.
            setCPUArenaAllocator(false)
            setMemoryPatternOptimization(false)
        }
        return OrtEnvironment.getEnvironment().createSession(path, options)
    }

    /** Lets the model go, with the memory it holds. The next [separate] opens it again. */
    fun close() {
        synchronized(lock) {
            runCatching { session?.close() }
            session = null
        }
    }

    /**
     * The stems of planar stereo at [RATE], at most [SEGMENT_SAMPLES] long (shorter is
     * zero-padded, as at a track's end), or null when the model can't run.
     */
    fun separate(left: FloatArray, right: FloatArray): Result? {
        require(left.size == right.size && left.size in 1..SEGMENT_SAMPLES)
        val active = session() ?: return null
        val started = System.currentTimeMillis()
        return runCatching {
            val prepared = buildNormalizedSpectrum(left, right)
            val shape = longArrayOf(1, 4, BINS.toLong(), FRAMES.toLong())
            OnnxTensor.createTensor(OrtEnvironment.getEnvironment(), prepared.buffer.asFloatBuffer(), shape).use { tensor ->
                active.run(mapOf(active.inputNames.first() to tensor)).use { outputs ->
                    val out = (outputs.get(0) as OnnxTensor).floatBuffer
                    val frames = (left.size - 1) / HOP + 1
                    val stems = sharesOf(out, prepared.mean, prepared.std, frames)
                    Result(stems, System.currentTimeMillis() - started).also {
                        AnalysisLog.warn("stems ${left.size} samples in ${it.millis}ms")
                    }
                }
            }
        }.onFailure { AnalysisLog.warn("Stem separation failed", it) }.getOrNull()
    }

    internal data class PreparedInput(val buffer: ByteBuffer, val mean: Float, val std: Float)

    companion object {
        /** The model's sample rate and the segment it was exported for (~7.8 s). */
        const val RATE = 44_100.0
        const val SEGMENT_SAMPLES = 343_980
        const val SEGMENT_SECONDS = SEGMENT_SAMPLES / RATE

        const val FFT = KaraokeFft.SIZE
        const val HOP = 1024
        const val BINS = FFT / 2 + 1
        const val CHANNELS = 2

        /** SCNet's own right padding: up to a whole number of hops, and an odd one. */
        private const val PADDED_SAMPLES = 345_088
        internal const val FRAMES = PADDED_SAMPLES / HOP + 1

        /** In the model's order. */
        const val STEMS = 4
        const val DRUMS = 0
        const val BASS = 1
        const val OTHER = 2
        const val VOCALS = 3

        /**
         * Builds the normalized `[1, 4, BINS, FRAMES]` direct input tensor on a heap array
         * first, pairing consecutive real STFT frames into one complex FFT each to halve FFT work.
         */
        internal fun buildNormalizedSpectrum(left: FloatArray, right: FloatArray): PreparedInput {
            require(left.size == right.size && left.size in 1..SEGMENT_SAMPLES)
            val count = 4 * BINS * FRAMES
            val spectrum = FloatArray(count)
            spectrumOf(left, 0, spectrum)
            spectrumOf(right, 1, spectrum)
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

            val input = ByteBuffer.allocateDirect(count * Float.SIZE_BYTES).order(ByteOrder.nativeOrder())
            input.asFloatBuffer().put(spectrum)
            return PreparedInput(input, mean, std)
        }

        /** One channel's STFT into input channels `2c` (real) and `2c + 1` (imaginary). */
        private fun spectrumOf(samples: FloatArray, channel: Int, into: FloatArray) {
            // The segment zero-padded to PADDED_SAMPLES, then reflect-padded by FFT / 2 each side.
            val half = FFT / 2
            val padded = FloatArray(PADDED_SAMPLES + FFT)
            fun at(i: Int) = if (i < samples.size) samples[i] else 0f
            for (i in 0 until PADDED_SAMPLES) padded[half + i] = at(i)
            for (i in 1..half) {
                padded[half - i] = at(i)
                padded[half + PADDED_SAMPLES - 1 + i] = at(PADDED_SAMPLES - 1 - i)
            }
            val re = FloatArray(FFT)
            val im = FloatArray(FFT)
            val norm = 1f / sqrt(FFT.toFloat())
            val halfNorm = 0.5f * norm
            val realBase = (2 * channel) * BINS * FRAMES
            val imagBase = (2 * channel + 1) * BINS * FRAMES
            var frame = 0
            while (frame + 1 < FRAMES) {
                padded.copyInto(re, 0, frame * HOP, frame * HOP + FFT)
                padded.copyInto(im, 0, (frame + 1) * HOP, (frame + 1) * HOP + FFT)
                KaraokeFft.transform(re, im, inverse = false)
                // Two real frames packed as z = x + i*y unwind via conjugate symmetry.
                into[realBase + frame] = re[0] * norm
                into[imagBase + frame] = 0f
                into[realBase + frame + 1] = im[0] * norm
                into[imagBase + frame + 1] = 0f
                for (bin in 1 until half) {
                    val mirror = FFT - bin
                    val rIdx = realBase + bin * FRAMES + frame
                    val iIdx = imagBase + bin * FRAMES + frame
                    into[rIdx] = (re[bin] + re[mirror]) * halfNorm
                    into[iIdx] = (im[bin] - im[mirror]) * halfNorm
                    into[rIdx + 1] = (im[bin] + im[mirror]) * halfNorm
                    into[iIdx + 1] = (re[mirror] - re[bin]) * halfNorm
                }
                val nyqR = realBase + half * FRAMES + frame
                val nyqI = imagBase + half * FRAMES + frame
                into[nyqR] = re[half] * norm
                into[nyqI] = 0f
                into[nyqR + 1] = im[half] * norm
                into[nyqI + 1] = 0f
                frame += 2
            }
            if (frame < FRAMES) {
                padded.copyInto(re, 0, frame * HOP, frame * HOP + FFT)
                im.fill(0f)
                KaraokeFft.transform(re, im, inverse = false)
                for (bin in 0 until BINS) {
                    into[realBase + bin * FRAMES + frame] = re[bin] * norm
                    into[imagBase + bin * FRAMES + frame] = im[bin] * norm
                }
            }
        }

        /** Each stem's share of every bin's power, from the model's normalised stem spectra. */
        internal fun sharesOf(out: java.nio.FloatBuffer, mean: Float, std: Float, frames: Int): Stems {
            val values = ByteArray(STEMS * CHANNELS * BINS * frames)
            val view = out.duplicate()
            // Cast to Buffer before calling position(int) to avoid Java 9 covariant NoSuchMethodError on API 26-28.
            val buf = view as java.nio.Buffer
            val reRows = Array(STEMS) { FloatArray(frames) }
            val imRows = Array(STEMS) { FloatArray(frames) }
            val powers = Array(STEMS) { FloatArray(frames) }
            val totals = FloatArray(frames)
            for (channel in 0 until CHANNELS) {
                for (bin in 0 until BINS) {
                    totals.fill(0f)
                    for (stem in 0 until STEMS) {
                        val reOffset = ((stem * 4 + 2 * channel) * BINS + bin) * FRAMES
                        val imOffset = ((stem * 4 + 2 * channel + 1) * BINS + bin) * FRAMES
                        val reRow = reRows[stem]
                        val imRow = imRows[stem]
                        val pRow = powers[stem]
                        buf.position(reOffset)
                        view.get(reRow, 0, frames)
                        buf.position(imOffset)
                        view.get(imRow, 0, frames)
                        for (frame in 0 until frames) {
                            val re = reRow[frame] * std + mean
                            val im = imRow[frame] * std + mean
                            val p = re * re + im * im
                            pRow[frame] = p
                            totals[frame] += p
                        }
                    }
                    for (stem in 0 until STEMS) {
                        val pRow = powers[stem]
                        val outBase = ((stem * CHANNELS + channel) * BINS + bin) * frames
                        for (frame in 0 until frames) {
                            val total = totals[frame]
                            val share = if (total > 0f) pRow[frame] / total else 0.25f
                            values[outBase + frame] = (share * 255f).roundToInt().toByte()
                        }
                    }
                }
            }
            return Stems(values, frames)
        }
    }
}
