#define EIDSP_QUANTIZE_FILTERBANK 0
// 2 slices of a 1000 ms window = a new inference every 500 ms (8000 samples per slice).
#define EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW 2
#include <alert-assist_inferencing.h>
#include <PDM.h>
#include <mbed.h>

#include "Inference.h"
#include "led.h"

namespace Inference {

static const uint32_t PDM_CHUNK_SAMPLES = 1024;
static const uint32_t AUDIO_WINDOW_SAMPLES = EI_CLASSIFIER_SLICE_SIZE;
// Room for the slice being classified plus a full slice (and a PDM chunk) arriving meanwhile.
static const uint32_t AUDIO_RING_CAPACITY = 2 * AUDIO_WINDOW_SAMPLES + PDM_CHUNK_SAMPLES;
static int16_t audio_ring[AUDIO_RING_CAPACITY];
static uint32_t signal_window_start = 0;
static volatile uint32_t ring_write_index = 0;
// Start of the next unconsumed slice; slices are consumed back to back.
static uint32_t ring_read_index = 0;
static volatile bool ring_write_in_progress = false;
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
  ring_write_in_progress = false;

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
  __DMB();
  uint32_t write_index = ring_write_index;
  uint32_t backlog = write_index - ring_read_index;
  // run_classifier_continuous needs consecutive, non-overlapping slices: wait for a full one.
  if (backlog < AUDIO_WINDOW_SAMPLES) return false;

  // If we've fallen so far behind that unread audio is about to be overwritten,
  // skip ahead to the newest full slice and report the gap.
  if (backlog > AUDIO_RING_CAPACITY - PDM_CHUNK_SAMPLES) {
    uint32_t new_read_index = write_index - AUDIO_WINDOW_SAMPLES;
    ei_printf("Data dropped: %lu samples\n", (unsigned long)(new_read_index - ring_read_index));
    ring_read_index = new_read_index;
  }

  signal_window_start = ring_read_index;
  ring_read_index += AUDIO_WINDOW_SAMPLES;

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
