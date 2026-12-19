package com.looka.app;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;
import com.looka.app.eye.LookaEyePlugin;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        // local plugins must be registered before super.onCreate
        registerPlugin(LookaEyePlugin.class);
        super.onCreate(savedInstanceState);
    }
}
