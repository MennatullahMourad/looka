package com.looka.app.eye

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PinHashTest {
    @Test
    fun rightPinMatchesWrongDoesNot() {
        val salt = PinHash.newSalt()
        val h = PinHash.hash("4321", salt)
        assertTrue(PinHash.matches("4321", salt, h))
        assertFalse(PinHash.matches("0000", salt, h))
    }

    @Test
    fun sameSaltSameHashDifferentSaltDifferentHash() {
        val salt = ByteArray(16) { it.toByte() }
        assertArrayEquals(PinHash.hash("1234", salt), PinHash.hash("1234", salt))
        assertFalse(PinHash.hash("1234", salt).contentEquals(PinHash.hash("1234", PinHash.newSalt())))
    }

    @Test
    fun validation() {
        assertTrue(PinHash.isValid("482915"))
        assertFalse(PinHash.isValid("4829"))
        assertFalse(PinHash.isValid("48a915"))
        assertFalse(PinHash.isValid("4829150"))
    }

    @org.junit.Test
    fun weakPins() {
        for (p in listOf("000000", "111111", "123456", "654321", "012345", "890123", "121212")) assertTrue(p, PinHash.isWeak(p))
        for (p in listOf("482915", "130597", "770412")) assertFalse(p, PinHash.isWeak(p))
    }
}
