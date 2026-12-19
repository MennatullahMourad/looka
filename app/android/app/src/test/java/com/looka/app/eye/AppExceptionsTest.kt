package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AppExceptionsTest {
    private val own = "com.looka.app"

    @Test
    fun cleanKeepsValidUniquePackageNames() {
        assertEquals(
            setOf("com.google.android.apps.classroom", "us.zoom.videomeetings"),
            AppExceptions.clean(listOf(" com.google.android.apps.classroom ", "us.zoom.videomeetings", "us.zoom.videomeetings", "", null, "not a package", "nodot", "1bad.start")),
        )
        assertEquals(AppExceptions.MAX_PACKAGES, AppExceptions.clean((1..500).map { "com.app.a$it" }).size)
    }

    @Test
    fun foregroundIsTheLastResumedApp() {
        val r = AppExceptions.ACTIVITY_RESUMED
        assertEquals("us.zoom.videomeetings", AppExceptions.foreground(null, listOf(r to "com.whatsapp", 2 to "com.whatsapp", r to "us.zoom.videomeetings")))
        assertEquals("com.whatsapp", AppExceptions.foreground("com.whatsapp", listOf(2 to "com.whatsapp"))) // only a pause: keep
        assertNull(AppExceptions.foreground(null, emptyList()))
    }

    @Test
    fun exceptedOnlyForAListedAppThatIsNotLooka() {
        val ex = setOf("us.zoom.videomeetings", own)
        assertTrue(AppExceptions.isExcepted("us.zoom.videomeetings", ex, own))
        assertFalse(AppExceptions.isExcepted("com.roblox.client", ex, own))
        assertFalse(AppExceptions.isExcepted(own, ex, own)) // LOOKA itself: the web shows its own alerts
        assertFalse(AppExceptions.isExcepted(null, ex, own))
        assertFalse(AppExceptions.isExcepted("us.zoom.videomeetings", emptySet(), own))
    }
}
