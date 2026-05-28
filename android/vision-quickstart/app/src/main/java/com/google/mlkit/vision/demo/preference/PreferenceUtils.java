/*
 * VASST — minimal replacement for the original ML Kit sample PreferenceUtils.
 *
 * The upstream sample shipped a 400-line PreferenceUtils that read every
 * configurable demo knob from SharedPreferences — resolution overrides per
 * lens, face-detection landmark mode, pose-detector GPU preference, segmentation
 * mask raw size, etc. VASST exposes none of that surface area to the user
 * (there is no settings screen), so the only reason this class still exists is
 * that the retained VisionProcessorBase and VasstMainActivity call into three
 * of its static methods. Each is replaced here with the fixed VASST default.
 */
package com.google.mlkit.vision.demo.preference;

import android.content.Context;
import android.util.Size;

public final class PreferenceUtils {

  private PreferenceUtils() {}

  /**
   * Returns null so CameraX picks its own resolution. The original
   * implementation let the user choose; VASST does not.
   */
  public static Size getCameraXTargetResolution(Context context, int lensFacing) {
    return null;
  }

  /**
   * Whether the live camera preview is drawn underneath the detection overlay.
   * Always true for VASST — the user (sighted demo-watcher or otherwise) always
   * wants to see what the camera sees.
   */
  public static boolean isCameraLiveViewportEnabled(Context context) {
    return true;
  }

  /**
   * Whether to suppress the "objects=3, ms=27, mem=410MB" detection-info overlay.
   * Always true for VASST — debug HUDs are demo-app clutter that doesn't belong
   * on a blind user's screen.
   */
  public static boolean shouldHideDetectionInfo(Context context) {
    return true;
  }
}
