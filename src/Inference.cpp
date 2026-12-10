#define EIDSP_QUANTIZE_FILTERBANK 0
#define EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW 3
#include <alert-assist_inferencing.h>
#include <PDM.h>
#include <mbed.h>

#include "Inference.h"
#include "led.h"

namespace Inference {

static volatile bool ring_window_ready = false;
static const uint32_t PDM_CHUNK_SAMPLES = 1024;
static const uint32_t AUDIO_WINDOW_SAMPLES = EI_CLASSIFIER_SLICE_SIZE;
static const uint32_t AUDIO_RING_CAPACITY = AUDIO_WINDOW_SAMPLES + PDM_CHUNK_SAMPLES;
static int16_t audio_ring[AUDIO_RING_CAPACITY];
static uint32_t signal_window_start = 0;
static volatile uint32_t ring_write_index = 0;
static volatile uint32_t ring_read_index = 0;
static volatile bool ring_write_in_progress = false;
static bool have_inference_index = false;
static volatile bool record_ready = false;
static int16_t sampleBuffer[2048];
static bool debug_nn = false;
static ei_impulse_result_t latest_result = { 0 };
static bool latest_result_valid = false;

/** PDM callback: append received samples to the single-producer ring. */
static void pdm_data_ready_inference_callback(void) {
  int bytes_available = PDM.available();
  if (bytes_available <= 0) return;
  if (bytes_available > (int)sizeof(sampleBuffer)) bytes_available = sizeof(sampleBuffer);

  int bytes_read = PDM.read((char *)sampleBuffer, bytes_available);
  if (!record_ready || bytes_read <= 0) return;

  uint32_t write_index = ring_write_index;
  ring_write_in_progress = true;
  __DMB();
  for (int i = 0; i < bytes_read / (int)sizeof(int16_t); ++i) {
    audio_ring[(write_index + (uint32_t)i) % AUDIO_RING_CAPACITY] = sampleBuffer[i];
  }
  __DMB();
  uint32_t new_write_index = write_index + (uint32_t)(bytes_read / (int)sizeof(int16_t));
  ring_write_index = new_write_index;
  __DMB();
  ring_write_in_progress = false;
  if (new_write_index >= AUDIO_WINDOW_SAMPLES) ring_window_ready = true;
}

static int microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr) {
  if (offset + length > AUDIO_WINDOW_SAMPLES) return -1;

  __DMB();
  uint32_t write_index = ring_write_index;
  if ((uint32_t)(write_index - signal_window_start) > AUDIO_RING_CAPACITY) return -1;

  uint32_t ring_offset = (signal_window_start + (uint32_t)offset) % AUDIO_RING_CAPACITY;
  size_t first_length = AUDIO_RING_CAPACITY - ring_offset;
  if (first_length > length) first_length = length;
  numpy::int16_to_float(&audio_ring[ring_offset], out_ptr, first_length);
  if (length > first_length) {
    numpy::int16_to_float(&audio_ring[0], out_ptr + first_length, length - first_length);
  }

  __DMB();
  write_index = ring_write_index;
  if (ring_write_in_progress ||
      (uint32_t)(write_index - signal_window_start) > AUDIO_RING_CAPACITY) return -1;
  return 0;
}

bool microphone_inference_start() {
  ring_write_index = 0;
  ring_read_index = 0;
  ring_window_ready = false;
  ring_write_in_progress = false;
  have_inference_index = false;

  ei_printf("Inferencing settings:\n");
  ei_printf("\tInterval: ");
  ei_printf_float((float)EI_CLASSIFIER_INTERVAL_MS);
  ei_printf(" ms.\n");
  ei_printf("\tFrame size: %d\n", EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE);
  ei_printf("\tSample length: %d ms.\n", EI_CLASSIFIER_RAW_SAMPLE_COUNT / 16);
  ei_printf("\tNo. of classes: %d\n", EI_CLASSIFIER_LABEL_COUNT);
  run_classifier_init();

  PDM.onReceive(&pdm_data_ready_inference_callback);
  PDM.setBufferSize(PDM_CHUNK_SAMPLES * sizeof(int16_t));
  if (!PDM.begin(1, EI_CLASSIFIER_FREQUENCY)) {
    ei_printf("ERR: Failed to start PDM!");
    return false;
  }
  record_ready = true;
  return true;
}

void microphone_inference_end() {
  record_ready = false;
  PDM.end();
}

bool process() {
  if (!ring_window_ready) return false;
  __DMB();
  uint32_t write_index = ring_write_index;
  if (have_inference_index && write_index == ring_read_index) return false;

  signal_window_start = write_index - AUDIO_WINDOW_SAMPLES;
  uint32_t dropped = 0;
  if (have_inference_index) {
    uint32_t samples_since_last = write_index - ring_read_index;
    if (samples_since_last > AUDIO_WINDOW_SAMPLES) dropped = samples_since_last - AUDIO_WINDOW_SAMPLES;
  }
  ring_read_index = write_index;
  have_inference_index = true;
  if (dropped != 0) ei_printf("Data dropped: %lu samples\n", (unsigned long)dropped);

  signal_t signal;
  signal.total_length = AUDIO_WINDOW_SAMPLES;
  signal.get_data = &microphone_audio_signal_get_data;
  latest_result = { 0 };
  latest_result_valid = false;
  EI_IMPULSE_ERROR status = run_classifier_continuous(&signal, &latest_result, debug_nn);
  if (status != EI_IMPULSE_OK) {
    ei_printf("ERR: Failed to run classifier (%d)\n", status);
    return false;
  }
  latest_result_valid = true;
  return true;
}

size_t classification_count() {
  return latest_result_valid ? EI_CLASSIFIER_LABEL_COUNT : 0;
}

const char *classification_label(size_t index) {
  if (!latest_result_valid || index >= EI_CLASSIFIER_LABEL_COUNT) return "";
  return latest_result.classification[index].label;
}

float classification_value(size_t index) {
  if (!latest_result_valid || index >= EI_CLASSIFIER_LABEL_COUNT) return 0.0f;
  return latest_result.classification[index].value;
}

}  // namespace Inference
