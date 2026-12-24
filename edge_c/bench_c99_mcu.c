/*
 * Native C99 Compilation, Static Footprint & Real-Time Inference Benchmark
 * for edge_c/digital_dna_mcu.h (Zero-Dependency, malloc-free).
 *
 * Build & run:
 *   gcc -std=c99 -O2 -Wall -Wextra -Werror bench_c99_mcu.c -lm -o bench_c99_mcu
 *   ./bench_c99_mcu
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "digital_dna_mcu.h"

static double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void bench_task(
  const char* name,
  const DigitalDnaWeightsF32* wf,
  const DigitalDnaWeightsI8* wi,
  int steps_verify,
  int steps_bench
) {
  DigitalDnaState st_f, st_i;
  digital_dna_reset(&st_f);
  digital_dna_reset(&st_i);

  float obs[DNA_INPUT_DIM];
  float out_f[DNA_OUTPUT_DIM];
  float out_i[DNA_OUTPUT_DIM];

  double max_diff = 0.0;
  double mae_sum = 0.0;
  int samples = 0;

  /* 1) Deterministic 850-step (1.70 s @ 500 Hz) FP32 vs INT8 readout audit */
  for (int s = 0; s < steps_verify; ++s) {
    float t = (float)s * 0.002f;
    for (int j = 0; j < DNA_INPUT_DIM; ++j) {
      obs[j] = sinf(t * (float)(j + 1) * 1.7f + (float)j * 0.3f) * 0.8f;
    }
    digital_dna_step_f32(&st_f, wf, obs, 0.002f, out_f);
    digital_dna_step_i8(&st_i, wi, obs, 0.002f, out_i);
    for (int o = 0; o < DNA_OUTPUT_DIM; ++o) {
      double d = fabs((double)out_f[o] - (double)out_i[o]);
      if (d > max_diff) max_diff = d;
      mae_sum += d;
      samples += 1;
    }
  }

  /* 2) Native throughput benchmark (FP32 & INT8) */
  volatile float sink = 0.0f;
  digital_dna_reset(&st_f);
  for (int j = 0; j < DNA_INPUT_DIM; ++j) obs[j] = 0.25f * sinf((float)(j + 1));

  double t0 = now_sec();
  for (int s = 0; s < steps_bench; ++s) {
    obs[0] = (float)(s & 63) * 0.01f;
    digital_dna_step_f32(&st_f, wf, obs, 0.002f, out_f);
    sink += out_f[0];
  }
  double t1 = now_sec();
  double us_f32 = ((t1 - t0) * 1e6) / (double)steps_bench;

  digital_dna_reset(&st_i);
  double t2 = now_sec();
  for (int s = 0; s < steps_bench; ++s) {
    obs[0] = (float)(s & 63) * 0.01f;
    digital_dna_step_i8(&st_i, wi, obs, 0.002f, out_i);
    sink += out_i[0];
  }
  double t3 = now_sec();
  double us_i8 = ((t3 - t2) * 1e6) / (double)steps_bench;

  /* Print checksum of last FP32 step for cross-language bit-exact check */
  printf(
    "[C99-NATIVE] %-15s | StateSRAM=%zu B | FP32=%.3f us/step | INT8=%.3f us/step | "
    "INT8_MAE=%.4f (Max=%.4f) | LastF32=[%.6f, %.6f, %.6f, %.6f] | sink=%.1f\n",
    name,
    sizeof(DigitalDnaState) + sizeof(obs) + sizeof(out_f),
    us_f32,
    us_i8,
    mae_sum / (double)samples,
    max_diff,
    out_f[0], out_f[1], out_f[5], out_f[7],
    (double)sink * 0.0
  );
}

int main(void) {
  const int verify_steps = 850;
  const int bench_steps = 200000;
  printf("C99 Native MCU Kernel Benchmark (sizeof(DigitalDnaState)=%zu B, total stack/SRAM=%zu B)\n",
         sizeof(DigitalDnaState),
         sizeof(DigitalDnaState) + DNA_INPUT_DIM * sizeof(float) + DNA_OUTPUT_DIM * sizeof(float));
  bench_task("DNA_BASEBALL", &DNA_BASEBALL_F32, &DNA_BASEBALL_I8, verify_steps, bench_steps);
  bench_task("DNA_BIN_SORTING", &DNA_BIN_SORTING_F32, &DNA_BIN_SORTING_I8, verify_steps, bench_steps);
  bench_task("DNA_CLEAR_BINC", &DNA_CLEAR_RED_BINC_F32, &DNA_CLEAR_RED_BINC_I8, verify_steps, bench_steps);
  return 0;
}
