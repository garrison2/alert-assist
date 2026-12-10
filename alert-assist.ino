#include <alert-assist_inferencing.h>

/* Edge Impulse ingestion SDK
 * Copyright (c) 2022 EdgeImpulse Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */

// If your target is limited in memory remove this macro to save 10K RAM
#define EIDSP_QUANTIZE_FILTERBANK 0

/*
 ** NOTE: If you run into TFLite arena allocation issue.
 **
 ** This may be due to may dynamic memory fragmentation.
 ** Try defining "-DEI_CLASSIFIER_ALLOCATION_STATIC" in boards.local.txt (create
 ** if it doesn't exist) and copy this file to
 ** `<ARDUINO_CORE_INSTALL_PATH>/arduino/hardware/<mbed_core>/<core_version>/`.
 **
 ** See
 ** (https://support.arduino.cc/hc/en-us/articles/360012076960-Where-are-the-installed-cores-located-)
 ** to find where Arduino installs cores on your machine.
 **
 ** If the problem persists then there's not enough memory for this model and application.
 */

/* Includes ---------------------------------------------------------------- */
#define EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW 3
#include <alert-assist_inferencing.h>
#include <PDM.h>
#include <mbed.h>
#include "src/led.h"

static bool microphone_inference_start(uint32_t n_samples);
static int microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr);
static void microphone_inference_end();

#define APPLIANCE_THRESHOLD 0.95
#define DOORBELL_THRESHOLD 0.85
#define DOORKNOCK_THRESHOLD 0.9
#define SMOKE_ALARM_THRESHOLD 0.65

enum class CLASSES {
  NONE = 0,
  APPLIANCE = 1,
  DOORBELL = 2,
  DOORKNOCK = 3,
  SMOKE_ALARM = 4
};

// PDM delivers 1,024 samples (64 ms) per callback. The model slice is 200 ms.
static const uint32_t PDM_CHUNK_SAMPLES = 1024;
static const uint32_t AUDIO_WINDOW_SAMPLES = EI_CLASSIFIER_SLICE_SIZE;
static const uint32_t AUDIO_RING_CAPACITY =
AUDIO_WINDOW_SAMPLES + PDM_CHUNK_SAMPLES;
static int16_t audio_ring[AUDIO_RING_CAPACITY];
static uint32_t signal_window_start = 0;

// Single producer (PDM callback) and single consumer (loop). Each index counts
// all samples ever published; modulo is used only when accessing an array slot.
static volatile uint32_t ring_write_index = 0;
static volatile uint32_t ring_read_index = 0;
static volatile bool ring_window_ready = false;
static volatile bool ring_write_in_progress = false;
static bool have_inference_index = false;

static volatile bool record_ready = false;
static int16_t sampleBuffer[2048];
static bool debug_nn = false;

static CLASSES last_class = CLASSES::NONE;
static uint32_t last_prediction = 0;
#define PREDICTION_TIMEOUT 1000

/**
 * @brief      Arduino setup function
 */
void setup() {
  // put your setup code here, to run once:
  Serial.begin(115200);
  // comment out the below line to cancel the wait for USB connection (needed for native USB)
  Serial.println("Edge Impulse Inferencing Demo");

  // summary of inferencing settings (from model_metadata.h)
  ei_printf("Inferencing settings:\n");
  ei_printf("\tInterval: ");
  ei_printf_float((float)EI_CLASSIFIER_INTERVAL_MS);
  ei_printf(" ms.\n");
  ei_printf("\tFrame size: %d\n", EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE);
  ei_printf("\tSample length: %d ms.\n", EI_CLASSIFIER_RAW_SAMPLE_COUNT / 16);
  ei_printf("\tNo. of classes: %d\n", sizeof(ei_classifier_inferencing_categories) / sizeof(ei_classifier_inferencing_categories[0]));

  run_classifier_init();
  if (microphone_inference_start(EI_CLASSIFIER_SLICE_SIZE) == false) {
    ei_printf("ERR: Could not allocate audio buffer (size %d), this could be due to the window length of your model\r\n", EI_CLASSIFIER_RAW_SAMPLE_COUNT);
    return;
  }
}

/**
 * @brief      Arduino main function. Runs the inferencing loop.
 */
void loop() {
  // Read the newest complete 200 ms window without waiting for another callback.
  if (!ring_window_ready) {
    return;
  }
  __DMB();
  uint32_t write_index = ring_write_index;
  if (have_inference_index && write_index == ring_read_index) {
    return;
  }

  signal_window_start = write_index - AUDIO_WINDOW_SAMPLES;

  uint32_t dropped = 0;
  if (have_inference_index) {
    uint32_t samples_since_last = write_index - ring_read_index;
    if (samples_since_last > AUDIO_WINDOW_SAMPLES) {
      dropped = samples_since_last - AUDIO_WINDOW_SAMPLES;
    }
  }
  ring_read_index = write_index;
  have_inference_index = true;
  if (dropped != 0) {
    ei_printf("Data dropped: %lu samples\n", (unsigned long)dropped);
  }

  signal_t signal;
  signal.total_length = AUDIO_WINDOW_SAMPLES;
  signal.get_data = &microphone_audio_signal_get_data;
  ei_impulse_result_t result = { 0 };

  EI_IMPULSE_ERROR r = run_classifier_continuous(&signal, &result, debug_nn);
  if (r != EI_IMPULSE_OK) {
    ei_printf("ERR: Failed to run classifier (%d)\n", r);
    return;
  }

  uint32_t now = millis();
  for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
    if (strcmp(result.classification[ix].label, "appliance") == 0) {
      if (result.classification[ix].value > APPLIANCE_THRESHOLD && (last_class != CLASSES::APPLIANCE || now - last_prediction > PREDICTION_TIMEOUT)) {
        ei_printf("Identified appliance!\n");
        ei_printf_float(result.classification[ix].value);
        ei_printf("\n");
        last_class = CLASSES::APPLIANCE;
        last_prediction = now;
        setColor(GREEN);
      }
    } else if (strcmp(result.classification[ix].label, "door") == 0) {
      if (result.classification[ix].value > DOORBELL_THRESHOLD && (last_class != CLASSES::DOORBELL || now - last_prediction > PREDICTION_TIMEOUT)) {
        ei_printf("Identified doorbell!\n");
        ei_printf_float(result.classification[ix].value);
        ei_printf("\n");
        last_class = CLASSES::DOORBELL;
        last_prediction = now;
        setColor(BLUE);
      }
    } else if (strcmp(result.classification[ix].label, "door_knock") == 0) {
      if (result.classification[ix].value > DOORKNOCK_THRESHOLD && (last_class != CLASSES::DOORKNOCK || now - last_prediction > PREDICTION_TIMEOUT)) {
        ei_printf("Identified door knock!\n");
        ei_printf_float(result.classification[ix].value);
        ei_printf("\n");
        last_class = CLASSES::DOORKNOCK;
        last_prediction = now;
        setColor(BLUE);
      }
    } else if (strcmp(result.classification[ix].label, "smoke_alarm") == 0) {
      if (result.classification[ix].value > SMOKE_ALARM_THRESHOLD && (last_class != CLASSES::SMOKE_ALARM || now - last_prediction > PREDICTION_TIMEOUT)) {
        ei_printf("Identified smoke alarm!\n");
        last_class = CLASSES::SMOKE_ALARM;
        ei_printf_float(result.classification[ix].value);
        ei_printf("\n");
        last_prediction = now;
        setColor(RED);
      }
    }
  }
}

/**
 * @brief PDM callback: append the received samples to the single-producer ring.
 */
static void pdm_data_ready_inference_callback(void) {
  int bytes_available = PDM.available();
  if (bytes_available <= 0) {
    return;
  }

  if (bytes_available > (int)sizeof(sampleBuffer)) {
    bytes_available = sizeof(sampleBuffer);
  }
  int bytes_read = PDM.read((char *)sampleBuffer, bytes_available);
  if (!record_ready || bytes_read <= 0) {
    return;
  }

  uint32_t write_index = ring_write_index;
  ring_write_in_progress = true;
  __DMB();
  for (int i = 0; i < (bytes_read / (int)sizeof(int16_t)); ++i) {
    audio_ring[(write_index + (uint32_t)i) % AUDIO_RING_CAPACITY] = sampleBuffer[i];
  }

  // Publish sample writes before making their new end index visible to loop().
  __DMB();
  uint32_t new_write_index =
    write_index + (uint32_t)(bytes_read / (int)sizeof(int16_t));
  ring_write_index = new_write_index;
  __DMB();
  ring_write_in_progress = false;
  if (new_write_index >= AUDIO_WINDOW_SAMPLES) {
    ring_window_ready = true;
  }
}

/**
 * @brief Initialize the sample ring and start PDM capture.
 */
static bool microphone_inference_start(uint32_t n_samples) {
  (void)n_samples;

  ring_write_index = 0;
  ring_read_index = 0;
  ring_window_ready = false;
  ring_write_in_progress = false;
  have_inference_index = false;

  PDM.onReceive(&pdm_data_ready_inference_callback);
  PDM.setBufferSize(PDM_CHUNK_SAMPLES * sizeof(int16_t));

  if (!PDM.begin(1, EI_CLASSIFIER_FREQUENCY)) {
    ei_printf("ERR: Failed to start PDM!");
    return false;
  }

  record_ready = true;
  return true;
}

/**
 * Convert a region of the active ring window to float for Edge Impulse.
 */
static int microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr) {
  if (offset + length > AUDIO_WINDOW_SAMPLES) {
    return -1;
  }

  __DMB();
  uint32_t write_index = ring_write_index;
  if ((uint32_t)(write_index - signal_window_start) > AUDIO_RING_CAPACITY) {
    return -1;
  }

  uint32_t ring_offset = (signal_window_start + (uint32_t)offset) % AUDIO_RING_CAPACITY;
  size_t first_length = AUDIO_RING_CAPACITY - ring_offset;
  if (first_length > length) {
    first_length = length;
  }
  numpy::int16_to_float(&audio_ring[ring_offset], out_ptr, first_length);
  if (length > first_length) {
    numpy::int16_to_float(&audio_ring[0], out_ptr + first_length, length - first_length);
  }

  __DMB();
  write_index = ring_write_index;
  if (ring_write_in_progress ||
      (uint32_t)(write_index - signal_window_start) > AUDIO_RING_CAPACITY) {
    return -1;
  }
  return 0;
}

/**
 * @brief      Stop PDM capture
 */
static void microphone_inference_end(void) {
  record_ready = false;
  PDM.end();
}
