package com.looka.app.eye

import kotlin.math.sqrt

/**
 * iris_v: how far the iris centre is below (+) or above (-) the eye-corner line, in eye widths.
 * Exact port of iris_vertical in ml/common/blink_features.py (08f6ca2), same operation order, computed in Double
 * like the Python float64; parity: ml/common/fixtures/iris_v_fixture.json (IrisVerticalTest).
 *
 *   A, B = eye corners, C = iris centre (image pixels, x right, y down)
 *   w = |B - A|;  u = (B - A) / w;  n = (-u.y, u.x);  iris_v = dot(C - (A + B) / 2, n) / w
 *
 * Left/right convention (as in the Python file): "left" = the SUBJECT's left eye = corners (362, 263), iris centre
 * 473, blendshape eyeLookDownLeft; "right" = the subject's right eye = corners (33, 133), iris centre 468,
 * eyeLookDownRight. Whether MediaPipe's blendshape "Left" means the subject's or the image's left is not checked,
 * so the reading filter uses the mean of both eyes only.
 */
object IrisVertical {
    /** Landmark indices: corner A, corner B, iris centre. */
    val LEFT = intArrayOf(362, 263, 473)
    val RIGHT = intArrayOf(33, 133, 468)

    /** Points of the mesh with irises; fewer means no iris centre. */
    const val MESH_POINTS = 478

    /** NaN when the eye has no width. */
    fun irisVertical(ax: Double, ay: Double, bx: Double, by: Double, cx: Double, cy: Double): Double {
        val dx = bx - ax
        val dy = by - ay
        val w = sqrt(dx * dx + dy * dy)
        if (w <= 1e-9) return Double.NaN
        val ux = dx / w
        val uy = dy / w
        val nx = -uy
        val ny = ux
        return ((cx - (ax + bx) / 2) * nx + (cy - (ay + by) / 2) * ny) / w
    }
}
