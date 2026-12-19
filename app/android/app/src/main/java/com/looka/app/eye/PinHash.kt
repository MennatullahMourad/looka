package com.looka.app.eye

import java.security.MessageDigest
import java.security.SecureRandom
import javax.crypto.SecretKeyFactory
import javax.crypto.spec.PBEKeySpec

/**
 * Salted PIN hash (plain Kotlin, unit-tested). The PIN itself is never stored or logged.
 *
 * PBKDF2-HMAC-SHA1 because PBKDF2WithHmacSHA256 needs API 26 and Capacitor's minSdk is 24.
 * A short PIN can always be brute-forced from the hash; the hash only keeps the PIN from
 * sitting in plain text on the phone (local demo protection, not strong security).
 */
object PinHash {
    const val DEFAULT_PIN = "000000" // demo default until the parent sets one
    const val PIN_LENGTH = 6 // Menna 2026-11-28 (was 4); src/lib/pinRules.ts
    const val MAX_TRIES = 5
    const val LOCKOUT_MS = 60_000L
    private const val ITERATIONS = 10_000
    private const val KEY_BITS = 256
    private const val SALT_BYTES = 16

    /** Exactly 6 digits (PinPad.PIN_LENGTH). */
    fun isValid(pin: String): Boolean = pin.length == PIN_LENGTH && pin.all { it in '0'..'9' }

    /** Same rule as isWeakPin in src/lib/pinRules.ts: one digit repeated, counting up / down, or a 2-digit repeat. */
    fun isWeak(pin: String): Boolean {
        if (pin.isEmpty() || !pin.all { it in '0'..'9' }) return true
        val d = pin.map { it - '0' }
        val steps = (1 until d.size).map { (d[it] - d[it - 1] + 10) % 10 }
        if (steps.all { it == 0 } || steps.all { it == 1 } || steps.all { it == 9 }) return true
        if (pin.length >= 4 && pin.length % 2 == 0 && pin == pin.take(2).repeat(pin.length / 2)) return true
        return false
    }

    fun newSalt(): ByteArray = ByteArray(SALT_BYTES).also { SecureRandom().nextBytes(it) }

    fun hash(pin: String, salt: ByteArray): ByteArray {
        val spec = PBEKeySpec(pin.toCharArray(), salt, ITERATIONS, KEY_BITS)
        try {
            return SecretKeyFactory.getInstance("PBKDF2WithHmacSHA1").generateSecret(spec).encoded
        } finally {
            spec.clearPassword()
        }
    }

    /** Constant-time comparison. */
    fun matches(pin: String, salt: ByteArray, expected: ByteArray): Boolean =
        MessageDigest.isEqual(hash(pin, salt), expected)
}
