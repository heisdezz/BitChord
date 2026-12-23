package com.music.bitchord.playback.karaoke

import android.app.ActivityManager
import android.content.Context
import android.content.SharedPreferences
import android.os.Build
import android.os.PowerManager
import android.system.Os
import android.system.OsConstants
import android.util.Log
import com.music.bitchord.BuildConfig
import com.music.bitchord.playback.smart.AutomixModels
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Whether this phone can run Karaoke: the stem separator ([StemSeparator]) works a 7.8 s
 * segment of a song ahead of the playhead in ~0.85 GB on 2 threads, and has to stay close
 * to real time.
 *
 * Two steps. A device short of memory, cores, or 64-bit support is turned away at once
 * ([mayRun]), before its user downloads a model it can't use. Any other device is timed on
 * the windows it works out ([record]): a window at or above [MIN_SPEED] times real time
 * passes immediately, while a cold first window or a thermally/power-throttled window never
 * condemns the device. Only [SLOW_WINDOWS_BEFORE_UNSUPPORTED] consecutive slow warm,
 * unthrottled windows mark the device too slow and delete its model. The verdict is kept
 * until the app version, model, or check revision changes, or the user toggles Karaoke back
 * on in Settings ([resetVerdict]).
 */
object KaraokeDevice {
    enum class Verdict { Unknown, Capable, TooSlow }

    private val _verdict = MutableStateFlow(Verdict.Unknown)
    val verdict: StateFlow<Verdict> = _verdict.asStateFlow()

    /**
     * Karaoke is out of reach here: too little memory, too few cores, low-RAM, or 32-bit only.
     * Runtime timing ([verdict]) is advisory and no longer locks the user out or deletes the model.
     */
    private val _unsupported = MutableStateFlow(false)
    val unsupported: StateFlow<Boolean> = _unsupported.asStateFlow()

    /** Whether this phone may try Karaoke at all; settles at [install], false until then. */
    @Volatile var mayRun = false
        private set

    private var prefs: SharedPreferences? = null
    private var powerManager: PowerManager? = null
    private var warmedUp = false
    private var consecutiveSlowWindows = 0

    @Synchronized
    fun install(context: Context) {
        val manager = context.getSystemService(ActivityManager::class.java)
        val memory = ActivityManager.MemoryInfo().also { manager?.getMemoryInfo(it) }
        powerManager = context.getSystemService(PowerManager::class.java)
        val cores = cpuCoreCount()
        mayRun = manager != null && isHardwareCapable(
            isLowRamDevice = manager.isLowRamDevice,
            totalMemBytes = memory.totalMem,
            cpuCores = cores,
            has64BitAbi = Build.SUPPORTED_64_BIT_ABIS.isNotEmpty(),
        )
        val stored = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).also { prefs = it }
        // Timed again when the app, the model, or the check itself changes.
        val timedHere = stored.getInt(KEY_VERSION, -1) == BuildConfig.VERSION_CODE &&
            stored.getString(KEY_MODEL, null) == AutomixModels.STEMS.fileName &&
            stored.getInt(KEY_CHECK_REVISION, 0) == CHECK_REVISION
        warmedUp = false
        consecutiveSlowWindows = 0
        _verdict.value = if (timedHere) {
            Verdict.entries.getOrNull(stored.getInt(KEY_VERDICT, 0)) ?: Verdict.Unknown
        } else {
            Verdict.Unknown
        }
        _unsupported.value = !mayRun
        Log.i(TAG, "memory ${memory.totalMem / 1_000_000} MB, $cores cores: " +
            "may run $mayRun, verdict ${_verdict.value}, threads ${inferenceThreads()}")
    }

    /**
     * Thread count for [StemSeparator]: uses up to 4 threads on 8-core SoCs (like Snapdragon 778G
     * with 4× Cortex-A78 performance cores) while staying at 2 on 4-core devices.
     */
    fun inferenceThreads(): Int = inferenceThreadsFor(cpuCoreCount())

    internal fun inferenceThreadsFor(cpuCores: Int): Int = (cpuCores / 2).coerceIn(2, 4)

    /**
     * A full window's steady-state timing: [audioSeconds] of song prepared in [millis].
     * Settles [Verdict.Capable] immediately on a fast window; ignores the cold first window
     * and any thermally or power-save throttled window before counting consecutive slow ones.
     */
    fun record(audioSeconds: Double, millis: Long): Verdict =
        record(audioSeconds, millis, isThrottled())

    @Synchronized
    internal fun record(audioSeconds: Double, millis: Long, throttled: Boolean): Verdict {
        if (_verdict.value != Verdict.Unknown) return _verdict.value
        val speed = audioSeconds * 1000.0 / millis.coerceAtLeast(1)
        if (speed >= MIN_SPEED) {
            warmedUp = true
            consecutiveSlowWindows = 0
            Log.i(TAG, "separated ${"%.1f".format(audioSeconds)} s in $millis ms (${"%.2f".format(speed)}x): Capable")
            return persist(Verdict.Capable)
        }
        if (!warmedUp) {
            warmedUp = true
            Log.i(TAG, "warmup ${"%.1f".format(audioSeconds)} s in $millis ms (${"%.2f".format(speed)}x); waiting for warm window")
            return Verdict.Unknown
        }
        if (throttled) {
            Log.i(TAG, "throttled ${"%.1f".format(audioSeconds)} s in $millis ms (${"%.2f".format(speed)}x); ignoring sample")
            return Verdict.Unknown
        }
        consecutiveSlowWindows++
        if (consecutiveSlowWindows < SLOW_WINDOWS_BEFORE_UNSUPPORTED) {
            Log.i(
                TAG,
                "slow window $consecutiveSlowWindows/$SLOW_WINDOWS_BEFORE_UNSUPPORTED: " +
                    "${"%.1f".format(audioSeconds)} s in $millis ms (${"%.2f".format(speed)}x)",
            )
            return Verdict.Unknown
        }
        Log.i(TAG, "separated ${"%.1f".format(audioSeconds)} s in $millis ms (${"%.2f".format(speed)}x): TooSlow (advisory)")
        return persist(Verdict.TooSlow)
    }

    /** Clears a previous [Verdict.TooSlow] so the user's device is re-timed after toggling Karaoke back on. */
    @Synchronized
    fun resetVerdict() {
        warmedUp = false
        consecutiveSlowWindows = 0
        if (_verdict.value == Verdict.TooSlow) {
            _verdict.value = Verdict.Unknown
            _unsupported.value = !mayRun
            prefs?.edit()?.remove(KEY_VERDICT)?.apply()
        }
    }

    internal fun isHardwareCapable(
        isLowRamDevice: Boolean,
        totalMemBytes: Long,
        cpuCores: Int,
        has64BitAbi: Boolean,
    ): Boolean = !isLowRamDevice &&
        totalMemBytes >= MIN_MEMORY_BYTES &&
        cpuCores >= MIN_CORES &&
        has64BitAbi

    @Synchronized
    internal fun resetForTest(mayRun: Boolean = true, verdict: Verdict = Verdict.Unknown) {
        prefs = null
        powerManager = null
        warmedUp = false
        consecutiveSlowWindows = 0
        this.mayRun = mayRun
        _verdict.value = verdict
        _unsupported.value = !mayRun
    }

    private fun persist(verdict: Verdict): Verdict {
        _verdict.value = verdict
        _unsupported.value = !mayRun
        prefs?.edit()
            ?.putInt(KEY_VERDICT, verdict.ordinal)
            ?.putInt(KEY_VERSION, BuildConfig.VERSION_CODE)
            ?.putString(KEY_MODEL, AutomixModels.STEMS.fileName)
            ?.putInt(KEY_CHECK_REVISION, CHECK_REVISION)
            ?.apply()
        return verdict
    }

    private fun cpuCoreCount(): Int {
        // Prefer configured CPUs so cores parked or hidden by background cpusets during startup don't disqualify the device.
        val configured = runCatching { Os.sysconf(OsConstants._SC_NPROCESSORS_CONF).toInt() }.getOrDefault(0)
        return maxOf(configured, Runtime.getRuntime().availableProcessors())
    }

    private fun isThrottled(): Boolean {
        val power = powerManager ?: return false
        if (power.isPowerSaveMode) return true
        return Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q &&
            power.currentThermalStatus >= PowerManager.THERMAL_STATUS_MODERATE
    }

    private const val TAG = "KaraokeDevice"
    private const val PREFS = "karaoke_device"
    private const val KEY_VERDICT = "verdict"
    private const val KEY_VERSION = "version"
    private const val KEY_MODEL = "model"
    private const val KEY_CHECK_REVISION = "check_revision"
    private const val CHECK_REVISION = 3

    /** Separates 4 GB+ devices (~3.4–3.95 GB after carveout) from 2–3 GB low-RAM phones. */
    internal const val MIN_MEMORY_BYTES = 3_200_000_000L
    /** StemSeparator runs on 2–4 threads, so 4/6/7/8+ core SoCs are all eligible. */
    internal const val MIN_CORES = 4

    /**
     * Near-real-time steady-state floor (~8.1 s budget per 7.3 s step) after warmup.
     * Recorded as an advisory verdict only; never blocks playback or deletes the model.
     */
    internal const val MIN_SPEED = 0.9

    /** Consecutive slow warm, unthrottled windows required before logging [Verdict.TooSlow]. */
    internal const val SLOW_WINDOWS_BEFORE_UNSUPPORTED = 2
}
