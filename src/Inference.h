#pragma once

#include <stddef.h>

namespace Inference {
  bool microphone_inference_start();
  void microphone_inference_end();
  // Returns true when a fresh classifier result is available.
  bool process();
  size_t classification_count();
  const char *classification_label(size_t index);
  float classification_value(size_t index);
}
