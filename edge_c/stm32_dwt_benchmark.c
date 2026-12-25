/*
 * STM32 ARM Cortex-M4F / Cortex-M7 DWT Cycle-Counter & Exact Binary Size Benchmark
 * Compares 4 zero-heap C99 inference kernels under identical compiler flags (-O2 -std=c99):
 *   -DBENCH_DNA_F32    : Digital DNA 728-param FP32 kernel (digital_dna_step_f32)
 *   -DBENCH_DNA_I8     : Digital DNA 728-param W8A32 INT8 kernel (digital_dna_step_i8)
 *   -DBENCH_MLP256_F32 : Heavy MLP-256 (18->256->256->8, 72,712 params) FP32 kernel
 *   -DBENCH_MLP256_I8  : Heavy MLP-256 (72,712 params) W8A32 INT8 kernel
 *
 * Build for Cortex-M4F (e.g., STM32F407 @ 168 MHz):
 *   arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard \
 *     -std=c99 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections \
 *     -Wl,--gc-sections --specs=nosys.specs -DBENCH_DNA_I8 edge_c/stm32_dwt_benchmark.c -lm -o dna_i8_m4f.elf
 *   arm-none-eabi-size -A dna_i8_m4f.elf
 *
 * Build for Cortex-M7 (e.g., STM32H743 @ 480 MHz):
 *   arm-none-eabi-gcc -mcpu=cortex-m7 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard \
 *     -std=c99 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections \
 *     -Wl,--gc-sections --specs=nosys.specs -DBENCH_DNA_I8 edge_c/stm32_dwt_benchmark.c -lm -o dna_i8_m7.elf
 *   arm-none-eabi-size -A dna_i8_m7.elf
 *
 * On physical STM32 hardware, define -DSTM32_HARDWARE_DWT to enable Cortex-M DWT->CYCCNT
 * per-step average and worst-case cycle measurement (requires CoreDebug DEMCR TRCENA).
 */
#include <stdint.h>
#include <math.h>
#include "digital_dna_mcu.h"

#ifdef STM32_HARDWARE_DWT
#define COREDEBUG_DEMCR  (*(volatile uint32_t *)0xE000EDFCu)
#define DWT_CTRL         (*(volatile uint32_t *)0xE0001000u)
#define DWT_CYCCNT       (*(volatile uint32_t *)0xE0001004u)
#define DWT_LAR          (*(volatile uint32_t *)0xE0001FB0u)

static inline void dwt_init(void) {
  COREDEBUG_DEMCR |= (1u << 24); /* TRCENA */
  DWT_LAR = 0xC5ACCE55u;         /* Unlock DWT on Cortex-M7 */
  DWT_CYCCNT = 0u;
  DWT_CTRL |= 1u;                /* CYCCNTENA */
}
static inline uint32_t dwt_cycles(void) { return DWT_CYCCNT; }
#else
static inline void dwt_init(void) {}
static inline uint32_t dwt_cycles(void) { return 0u; }
#endif

/* ============================================================================
 * Heavy MLP-256 (18 -> 256 -> 256 -> 8, 72,712 params) Zero-Heap C99 Kernels
 * Weights placed in .rodata (const) to reflect true Flash footprint accurately.
 * ============================================================================ */
#include "mlp256_weights_c99.h"

#if defined(BENCH_MLP256_F32)
static void mlp256_step_f32(const float obs[18], float out[8]) {
  static float h0[256];
  static float h1[256];
  for (int i = 0; i < 256; ++i) {
    float s = MLP_B0[i];
    const int r = i * 18;
    for (int j = 0; j < 18; ++j) s += MLP_W0[r + j] * obs[j];
    h0[i] = tanhf(s);
  }
  for (int i = 0; i < 256; ++i) {
    float s = MLP_B1[i];
    const int r = i * 256;
    for (int j = 0; j < 256; ++j) s += MLP_W1[r + j] * h0[j];
    h1[i] = tanhf(s);
  }
  for (int o = 0; o < 8; ++o) {
    float s = MLP_B2[o];
    const int r = o * 256;
    for (int j = 0; j < 256; ++j) s += MLP_W2[r + j] * h1[j];
    out[o] = tanhf(s);
  }
}
#endif

#if defined(BENCH_MLP256_I8)
static void mlp256_step_i8(const float obs[18], float out[8]) {
  static float h0[256];
  static float h1[256];
  for (int i = 0; i < 256; ++i) {
    float acc = 0.0f;
    const int r = i * 18;
    for (int j = 0; j < 18; ++j) acc += (float)MLP_QW0[r + j] * obs[j];
    h0[i] = tanhf(MLP_B0[i] + MLP_SW0 * acc);
  }
  for (int i = 0; i < 256; ++i) {
    float acc = 0.0f;
    const int r = i * 256;
    for (int j = 0; j < 256; ++j) acc += (float)MLP_QW1[r + j] * h0[j];
    h1[i] = tanhf(MLP_B1[i] + MLP_SW1 * acc);
  }
  for (int o = 0; o < 8; ++o) {
    float acc = 0.0f;
    const int r = o * 256;
    for (int j = 0; j < 256; ++j) acc += (float)MLP_QW2[r + j] * h1[j];
    out[o] = tanhf(MLP_B2[o] + MLP_SW2 * acc);
  }
}
#endif

volatile uint32_t g_bench_avg_cycles = 0;
volatile uint32_t g_bench_max_cycles = 0;
volatile float    g_bench_sink       = 0.0f;

int main(void) {
  dwt_init();
  float obs[18];
  float out[8];
  for (int j = 0; j < 18; ++j) obs[j] = 0.05f * (float)(j - 9);

#if defined(BENCH_DNA_F32) || defined(BENCH_DNA_I8)
  DigitalDnaState st;
  digital_dna_reset(&st);
#endif

  /* Warmup */
  for (int w = 0; w < 10; ++w) {
#if defined(BENCH_DNA_F32)
    digital_dna_step_f32(&st, &DNA_BASEBALL_F32, obs, 0.002f, out);
#elif defined(BENCH_DNA_I8)
    digital_dna_step_i8(&st, &DNA_BASEBALL_I8, obs, 0.002f, out);
#elif defined(BENCH_MLP256_F32)
    mlp256_step_f32(obs, out);
#elif defined(BENCH_MLP256_I8)
    mlp256_step_i8(obs, out);
#endif
  }

  const int N_ITERS = 1000;
  uint64_t sum_cyc = 0;
  uint32_t max_cyc = 0;

  for (int it = 0; it < N_ITERS; ++it) {
    obs[0] = (float)(it & 31) * 0.02f - 0.3f;
    obs[1] = out[0];
    uint32_t t0 = dwt_cycles();
#if defined(BENCH_DNA_F32)
    digital_dna_step_f32(&st, &DNA_BASEBALL_F32, obs, 0.002f, out);
#elif defined(BENCH_DNA_I8)
    digital_dna_step_i8(&st, &DNA_BASEBALL_I8, obs, 0.002f, out);
#elif defined(BENCH_MLP256_F32)
    mlp256_step_f32(obs, out);
#elif defined(BENCH_MLP256_I8)
    mlp256_step_i8(obs, out);
#endif
    uint32_t dt_cyc = dwt_cycles() - t0;
    sum_cyc += dt_cyc;
    if (dt_cyc > max_cyc) max_cyc = dt_cyc;
    g_bench_sink += out[it & 7];
  }

  g_bench_avg_cycles = (uint32_t)(sum_cyc / (uint64_t)N_ITERS);
  g_bench_max_cycles = max_cyc;
  return (int)(g_bench_sink * 0.0f);
}
