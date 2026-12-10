#include "src/led.h"
#include "src/Inference.h"
#include <string.h>

#define APPLIANCE_THRESHOLD 0.95f
#define DOORBELL_THRESHOLD 0.85f
#define DOORKNOCK_THRESHOLD 0.9f
#define SMOKE_ALARM_THRESHOLD 0.65f
#define PREDICTION_TIMEOUT 1000

enum class CLASSES {
  NONE = 0,
  APPLIANCE = 1,
  DOORBELL = 2,
  DOORKNOCK = 3,
  SMOKE_ALARM = 4
};

static CLASSES last_class = CLASSES::NONE;
static uint32_t last_prediction = 0;

void setup() {
  Serial.begin(115200);
  setup_leds();
  if (!Inference::microphone_inference_start()) {
    return;
  }
}

void loop() {
  if (!Inference::process()) {
    return;
  }

  const uint32_t now = millis();
  for (size_t ix = 0; ix < Inference::classification_count(); ++ix) {
    const char *label = Inference::classification_label(ix);
    const float value = Inference::classification_value(ix);

    if (strcmp(label, "appliance") == 0 && value > APPLIANCE_THRESHOLD &&
        (last_class != CLASSES::APPLIANCE || now - last_prediction > PREDICTION_TIMEOUT)) {
      Serial.println("Identified appliance!");
      Serial.println(value, 6);
      last_class = CLASSES::APPLIANCE;
      last_prediction = now;
      setColor(GREEN);
    } else if (strcmp(label, "door") == 0 && value > DOORBELL_THRESHOLD &&
               (last_class != CLASSES::DOORBELL || now - last_prediction > PREDICTION_TIMEOUT)) {
      Serial.println("Identified doorbell!");
      Serial.println(value, 6);
      last_class = CLASSES::DOORBELL;
      last_prediction = now;
      setColor(BLUE);
    } else if (strcmp(label, "door_knock") == 0 && value > DOORKNOCK_THRESHOLD &&
               (last_class != CLASSES::DOORKNOCK || now - last_prediction > PREDICTION_TIMEOUT)) {
      Serial.println("Identified door knock!");
      Serial.println(value, 6);
      last_class = CLASSES::DOORKNOCK;
      last_prediction = now;
      setColor(BLUE);
    } else if (strcmp(label, "smoke_alarm") == 0 && value > SMOKE_ALARM_THRESHOLD &&
               (last_class != CLASSES::SMOKE_ALARM || now - last_prediction > PREDICTION_TIMEOUT)) {
      Serial.println("Identified smoke alarm!");
      Serial.println(value, 6);
      last_class = CLASSES::SMOKE_ALARM;
      last_prediction = now;
      setColor(RED);
    }
  }
}
