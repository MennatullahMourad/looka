package com.looka.app.eye

/** Same-process link between EyeService and LookaEyePlugin (both live in the app process). */
object EyeBus {
    interface Listener {
        fun onState(state: EyeState)
        fun onEvent(event: EyeEvent)
        /** T5: what the child should see (AlertPolicy), shown by the web while LOOKA is in front */
        fun onNudge(nudge: AlertPolicy.Nudge) {}
    }

    @Volatile var listener: Listener? = null
    @Volatile var service: EyeService? = null
}
