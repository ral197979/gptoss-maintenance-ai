package com.farmconnect.app;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        
        // Additional initialization code can go here
        // Example: Setup status bar, navigation bar styling
        
        // Register custom plugins if needed
        // registerPlugin(CustomPlugin.class);
    }
    
    @Override
    public void onResume() {
        super.onResume();
        // Called when app returns to foreground
    }
    
    @Override
    public void onPause() {
        super.onPause();
        // Called when app goes to background
    }
}
