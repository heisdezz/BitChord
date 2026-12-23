package com.music.bitchord.playback.karaoke

import com.music.bitchord.playback.karaoke.KaraokeDevice.Verdict
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class KaraokeDeviceTest {

    @Before
    fun setUp() {
        KaraokeDevice.resetForTest(mayRun = true, verdict = Verdict.Unknown)
    }

    @Test
    fun `isHardwareCapable accepts 4GB+ and 4+ core 64-bit non-low-ram devices`() {
        // 8 GB / 8 cores
        assertTrue(KaraokeDevice.isHardwareCapable(false, 7_600_000_000L, 8, true))
        // 6 GB / 8 cores
        assertTrue(KaraokeDevice.isHardwareCapable(false, 5_600_000_000L, 8, true))
        // 4 GB (~3.5 GB reported) / 4 cores
        assertTrue(KaraokeDevice.isHardwareCapable(false, 3_500_000_000L, 4, true))
        // 7-core Snapdragon 8 Elite (12 GB / 7 cores)
        assertTrue(KaraokeDevice.isHardwareCapable(false, 11_400_000_000L, 7, true))
        // Exact boundary
        assertTrue(KaraokeDevice.isHardwareCapable(false, KaraokeDevice.MIN_MEMORY_BYTES, KaraokeDevice.MIN_CORES, true))
    }

    @Test
    fun `isHardwareCapable rejects low-ram, insufficient memory, too few cores, or 32-bit devices`() {
        assertFalse(KaraokeDevice.isHardwareCapable(true, 8_000_000_000L, 8, true))
        assertFalse(KaraokeDevice.isHardwareCapable(false, 2_900_000_000L, 8, true))
        assertFalse(KaraokeDevice.isHardwareCapable(false, 8_000_000_000L, 3, true))
        assertFalse(KaraokeDevice.isHardwareCapable(false, 8_000_000_000L, 8, false))
    }

    @Test
    fun `fast first window settles Capable immediately`() {
        val verdict = KaraokeDevice.record(7.3, 3_000L, throttled = false)
        assertEquals(Verdict.Capable, verdict)
        assertEquals(Verdict.Capable, KaraokeDevice.verdict.value)
        assertFalse(KaraokeDevice.unsupported.value)
    }

    @Test
    fun `device running around 1_22x passes under relaxed MIN_SPEED`() {
        val verdict = KaraokeDevice.record(7.3, 6_000L, throttled = false)
        assertEquals(Verdict.Capable, verdict)
        assertFalse(KaraokeDevice.unsupported.value)
    }

    @Test
    fun `slow cold first window warms up without condemning and fast second passes`() {
        assertEquals(Verdict.Unknown, KaraokeDevice.record(7.3, 12_000L, throttled = false))
        assertFalse(KaraokeDevice.unsupported.value)

        assertEquals(Verdict.Capable, KaraokeDevice.record(7.3, 6_000L, throttled = false))
        assertFalse(KaraokeDevice.unsupported.value)
    }

    @Test
    fun `two consecutive slow warm unthrottled windows settle advisory TooSlow without blocking device`() {
        // Cold warmup window
        assertEquals(Verdict.Unknown, KaraokeDevice.record(7.3, 12_000L, throttled = false))
        assertFalse(KaraokeDevice.unsupported.value)
        // First slow warm window
        assertEquals(Verdict.Unknown, KaraokeDevice.record(7.3, 12_000L, throttled = false))
        assertFalse(KaraokeDevice.unsupported.value)
        // Second consecutive slow warm window records TooSlow but keeps unsupported false on capable hardware
        assertEquals(Verdict.TooSlow, KaraokeDevice.record(7.3, 12_000L, throttled = false))
        assertFalse(KaraokeDevice.unsupported.value)
    }

    @Test
    fun `throttled slow windows never settle TooSlow while throttled fast window passes`() {
        // Cold warmup
        assertEquals(Verdict.Unknown, KaraokeDevice.record(7.3, 12_000L, throttled = false))
        // Repeated throttled slow windows
        repeat(5) {
            assertEquals(Verdict.Unknown, KaraokeDevice.record(7.3, 12_000L, throttled = true))
            assertFalse(KaraokeDevice.unsupported.value)
        }
        // Fast window even while throttled proves capability
        assertEquals(Verdict.Capable, KaraokeDevice.record(7.3, 6_000L, throttled = true))
        assertFalse(KaraokeDevice.unsupported.value)
    }

    @Test
    fun `resetVerdict clears TooSlow while unsupported reflects only hardware capability`() {
        KaraokeDevice.resetForTest(mayRun = true, verdict = Verdict.TooSlow)
        assertFalse(KaraokeDevice.unsupported.value)
        KaraokeDevice.resetVerdict()
        assertEquals(Verdict.Unknown, KaraokeDevice.verdict.value)
        assertFalse(KaraokeDevice.unsupported.value)

        KaraokeDevice.resetForTest(mayRun = false, verdict = Verdict.TooSlow)
        assertTrue(KaraokeDevice.unsupported.value)
        KaraokeDevice.resetVerdict()
        assertEquals(Verdict.Unknown, KaraokeDevice.verdict.value)
        assertTrue(KaraokeDevice.unsupported.value)
    }

    @Test
    fun `inferenceThreadsFor scales between 2 and 4 threads`() {
        assertEquals(2, KaraokeDevice.inferenceThreadsFor(4))
        assertEquals(3, KaraokeDevice.inferenceThreadsFor(6))
        assertEquals(3, KaraokeDevice.inferenceThreadsFor(7))
        assertEquals(4, KaraokeDevice.inferenceThreadsFor(8))
        assertEquals(4, KaraokeDevice.inferenceThreadsFor(12))
    }
}
