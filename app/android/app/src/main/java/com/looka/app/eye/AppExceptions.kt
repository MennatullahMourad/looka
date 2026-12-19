package com.looka.app.eye

/**
 * Monitor every app, with parent-chosen exceptions (architecture v2, Menna 2026-11-28; CONTRACT §5.14 draft).
 * Plain Kotlin, unit-tested. The service reads the app in front from UsageStatsManager (usage-access permission) and
 * asks here whether LOOKA stays quiet.
 *
 * While an excepted app is in front, the EYE alerts stay off (hint / banner / full screen / rest / break / long break):
 * the monitoring is what the parent excepted. The transition dim and lock are the parent's study / sleep rule and are
 * NOT excepted, otherwise opening an excepted app would skip bedtime.
 */
object AppExceptions {
    /** UsageEvents.Event.ACTIVITY_RESUMED (same value as the older MOVE_TO_FOREGROUND). */
    const val ACTIVITY_RESUMED = 1
    private val PACKAGE = Regex("^[A-Za-z][A-Za-z0-9_]*(\\.[A-Za-z0-9_]+)+$")
    const val MAX_PACKAGES = 200

    /** Valid, de-duplicated package names from setExceptions({ packages }); anything else is dropped. */
    fun clean(packages: List<String?>): Set<String> =
        packages.mapNotNull { it?.trim() }.filter { PACKAGE.matches(it) }.take(MAX_PACKAGES).toSet()

    /** The app in front after these usage events (type, package), oldest first; `prev` when none was resumed. */
    fun foreground(prev: String?, events: List<Pair<Int, String>>): String? =
        events.lastOrNull { it.first == ACTIVITY_RESUMED }?.second ?: prev

    /** LOOKA stays quiet: an excepted app (not LOOKA itself) is in front. */
    fun isExcepted(foreground: String?, exceptions: Set<String>, ownPackage: String): Boolean =
        foreground != null && foreground != ownPackage && foreground in exceptions
}
