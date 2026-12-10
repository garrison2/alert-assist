#include "src/led.h"
#include "src/Inference.h"
#include <string.h>

// Add or reorder alert groups here to change priority. Earlier entries win.
enum class AlertId : uint8_t {
  SMOKE_ALARM,
  DOORBELL,
  APPLIANCE,
  COUNT
};

struct ClassRule {
  const char *label;
  float threshold;
  AlertId alert;
};

struct AlertConfig {
  AlertId id;
  uint32_t solid_duration_ms;
  uint32_t blink_on_ms;
  uint32_t blink_period_ms;
  uint32_t blink_duration_ms;
  int red;
  int green;
  int blue;
};

struct AlertState {
  bool started;
  uint32_t first_detected_ms;
};

static const ClassRule CLASS_RULES[] = {
  {"smoke_alarm", 0.65f, AlertId::SMOKE_ALARM},
  {"door",        0.85f, AlertId::DOORBELL},
  {"door_knock",  0.98f, AlertId::DOORBELL},
  {"appliance",   0.95f, AlertId::APPLIANCE},
};

static const AlertId PRIORITY_ORDER[] = {
  AlertId::SMOKE_ALARM,
  AlertId::APPLIANCE,
  AlertId::DOORBELL
};

// Blink in 500 ms on/off cycles for 30 seconds after the solid phase.
// Adjust timing and color independently for each alert group here.
static const AlertConfig ALERT_CONFIGS[] = {
  {AlertId::SMOKE_ALARM,    0,    250,    500,    3000,    RED},
  {AlertId::DOORBELL,       0,    500,    1000,   3000,    BLUE},
  {AlertId::APPLIANCE,      0,    500,    1000,   3000,    GREEN},
};

static AlertState alert_states[(size_t)AlertId::COUNT] = {};

static uint32_t alert_cycle_duration(const AlertConfig &config) {
  return config.solid_duration_ms + config.blink_duration_ms;
}

static void turn_led_off() {
  setColor(HIGH, HIGH, HIGH);
}

static const AlertConfig *find_alert_config(AlertId alert) {
  for (size_t i = 0; i < sizeof(ALERT_CONFIGS) / sizeof(ALERT_CONFIGS[0]); ++i) {
    if (ALERT_CONFIGS[i].id == alert) return &ALERT_CONFIGS[i];
  }
  return 0;
}

static void show_alert(const AlertConfig &config) {
  setColor(config.red, config.green, config.blue);
}

static void update_alerts(uint32_t now) {
  bool detected[(size_t)AlertId::COUNT] = {};
  float detected_value[(size_t)AlertId::COUNT] = {};
  const char *detected_label[(size_t)AlertId::COUNT] = {};

  // Collect every class over its own threshold before applying priority.
  for (size_t i = 0; i < Inference::classification_count(); ++i) {
    const char *label = Inference::classification_label(i);
    const float value = Inference::classification_value(i);
    Serial.print("Alert detected: ");
    Serial.print(label);
    Serial.print(" (confidence ");
    Serial.print(value);
    Serial.println(")");

    for (size_t rule = 0; rule < sizeof(CLASS_RULES) / sizeof(CLASS_RULES[0]); ++rule) {
      if (strcmp(label, CLASS_RULES[rule].label) == 0 && value >= CLASS_RULES[rule].threshold) {
        const size_t alert_index = (size_t)CLASS_RULES[rule].alert;
        if (!detected[alert_index] || value > detected_value[alert_index]) {
          detected_value[alert_index] = value;
          detected_label[alert_index] = CLASS_RULES[rule].label;
        }
        detected[alert_index] = true;
      }
    }
  }

  // Log the highest-priority alert detected in this classifier result.
  for (size_t i = 0; i < sizeof(PRIORITY_ORDER) / sizeof(PRIORITY_ORDER[0]); ++i) {
    const size_t alert_index = (size_t)PRIORITY_ORDER[i];
    if (!detected[alert_index]) continue;
    Serial.print("Alert detected: ");
    Serial.print(detected_label[alert_index]);
    Serial.print(" (confidence ");
    Serial.print(detected_value[alert_index], 6);
    Serial.println(")");
    break;
  }

  for (size_t i = 0; i < (size_t)AlertId::COUNT; ++i) {
    AlertState &state = alert_states[i];
    const AlertConfig *config = find_alert_config((AlertId)i);
    if (config == 0) continue;
    const bool cycle_finished = state.started &&
      now - state.first_detected_ms >= alert_cycle_duration(*config);

    if (detected[i]) {
      if (!state.started || cycle_finished) {
        state.first_detected_ms = now;
      }
      state.started = true;
    } else if (cycle_finished) {
      state.started = false;
    }
  }
}

static void render_alert(uint32_t now) {
  for (size_t i = 0; i < sizeof(PRIORITY_ORDER) / sizeof(PRIORITY_ORDER[0]); ++i) {
    const AlertId alert = PRIORITY_ORDER[i];
    const AlertState &state = alert_states[(size_t)alert];
    if (!state.started) continue;

    const AlertConfig *config = find_alert_config(alert);
    if (config == 0) continue;

    const uint32_t elapsed = now - state.first_detected_ms;
    if (elapsed >= alert_cycle_duration(*config)) continue;
    if (elapsed < config->solid_duration_ms) {
      show_alert(*config);
    } else if (elapsed - config->solid_duration_ms >= config->blink_duration_ms) {
      turn_led_off();
    } else if (config->blink_period_ms == 0 ||
               (elapsed - config->solid_duration_ms) % config->blink_period_ms < config->blink_on_ms) {
      show_alert(*config);
    } else {
      turn_led_off();
    }
    return;  // The first active alert in PRIORITY_ORDER preempts all others.
  }
  turn_led_off();
}

void setup() {
  Serial.begin(115200);
  setup_leds();
  turn_led_off();
  Inference::microphone_inference_start();
}

void loop() {
  if (Inference::process()) {
    update_alerts(millis());
  }
  render_alert(millis());
}
