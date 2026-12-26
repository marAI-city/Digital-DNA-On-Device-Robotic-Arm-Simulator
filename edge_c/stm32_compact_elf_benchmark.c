/*
 * STM32 ARM Cortex-M4F / Cortex-M7 Zero-Heap C99 Binary Size & DWT Benchmark Harness
 * Covers all compact policy families + Heavy MLP-256 under identical compiler flags (-O2 -std=c99).
 */
#include <stdint.h>
#include <math.h>
#include "compact_weights_c99.h"
#if defined(BENCH_DNA_F32) || defined(BENCH_DNA_I8)
#include "digital_dna_mcu_final.h"
#endif
#if defined(BENCH_MLP256_F32) || defined(BENCH_MLP256_I8)
#include "mlp256_weights_c99.h"
#endif

#ifdef STM32_HARDWARE_DWT
#define COREDEBUG_DEMCR  (*(volatile uint32_t *)0xE000EDFCu)
#define DWT_CTRL         (*(volatile uint32_t *)0xE0001000u)
#define DWT_CYCCNT       (*(volatile uint32_t *)0xE0001004u)
#define DWT_LAR          (*(volatile uint32_t *)0xE0001FB0u)
static inline void dwt_init(void) { COREDEBUG_DEMCR |= (1u << 24); DWT_LAR = 0xC5ACCE55u; DWT_CYCCNT = 0u; DWT_CTRL |= 1u; }
static inline uint32_t dwt_cycles(void) { return DWT_CYCCNT; }
#else
static inline void dwt_init(void) {}
static inline uint32_t dwt_cycles(void) { return 0u; }
#endif

#if defined(BENCH_LINEAR152_F32)
static void linear152_step_f32(const Linear152F32 *w, const float obs[18], float out[8]) {
  for (int o = 0; o < 8; ++o) {
    float s = w->b[o];
    const int r = o * 18;
    for (int j = 0; j < 18; ++j) s += w->W[r + j] * obs[j];
    out[o] = tanhf(s);
  }
}
#elif defined(BENCH_LINEAR152_I8)
static void linear152_step_i8(const Linear152I8 *w, const float obs[18], float out[8]) {
  for (int o = 0; o < 8; ++o) {
    float acc = 0.0f;
    const int r = o * 18;
    for (int j = 0; j < 18; ++j) acc += (float)w->W[r + j] * obs[j];
    out[o] = tanhf(w->b[o] + w->sW * acc);
  }
}
#elif defined(BENCH_CMLP_F32)
static void cmlp_step_f32(const CompactMlpF32 *w, const float obs[18], float out[8]) {
  float h0[24], h1[24];
  for (int i = 0; i < 24; ++i) {
    float s = w->b0[i]; const int r = i * 18;
    for (int j = 0; j < 18; ++j) s += w->W0[r + j] * obs[j];
    h0[i] = tanhf(s);
  }
  for (int i = 0; i < 24; ++i) {
    float s = w->b1[i]; const int r = i * 24;
    for (int j = 0; j < 24; ++j) s += w->W1[r + j] * h0[j];
    h1[i] = tanhf(s);
  }
  for (int o = 0; o < 8; ++o) {
    float s = w->b2[o]; const int r = o * 24;
    for (int j = 0; j < 24; ++j) s += w->W2[r + j] * h1[j];
    out[o] = tanhf(s);
  }
}
#elif defined(BENCH_CMLP_I8)
static void cmlp_step_i8(const CompactMlpI8 *w, const float obs[18], float out[8]) {
  float h0[24], h1[24];
  for (int i = 0; i < 24; ++i) {
    float acc = 0.0f; const int r = i * 18;
    for (int j = 0; j < 18; ++j) acc += (float)w->W0[r + j] * obs[j];
    h0[i] = tanhf(w->b0[i] + w->sW0 * acc);
  }
  for (int i = 0; i < 24; ++i) {
    float acc = 0.0f; const int r = i * 24;
    for (int j = 0; j < 24; ++j) acc += (float)w->W1[r + j] * h0[j];
    h1[i] = tanhf(w->b1[i] + w->sW1 * acc);
  }
  for (int o = 0; o < 8; ++o) {
    float acc = 0.0f; const int r = o * 24;
    for (int j = 0; j < 24; ++j) acc += (float)w->W2[r + j] * h1[j];
    out[o] = tanhf(w->b2[o] + w->sW2 * acc);
  }
}
#elif defined(BENCH_CTRNN_F32)
static void ctrnn_step_f32(float v[16], const CtrnnF32 *w, const float obs[18], float dt, float out[8]) {
  float prev[16];
  for (int i = 0; i < 16; ++i) prev[i] = v[i];
  for (int i = 0; i < 16; ++i) {
    float pre = w->b_soma[i];
    for (int j = 0; j < 18; ++j) pre += w->W_in[i * 18 + j] * obs[j];
    for (int j = 0; j < 16; ++j) pre += w->W_rec[i * 16 + j] * prev[j];
    float alpha = dt / (w->tau_m[i] > dt ? w->tau_m[i] : dt);
    v[i] = prev[i] + alpha * (-prev[i] + tanhf(pre));
  }
  for (int o = 0; o < 8; ++o) {
    float s = w->b_out[o];
    for (int i = 0; i < 16; ++i) s += w->W_out[o * 16 + i] * v[i];
    out[o] = tanhf(s);
  }
}
#elif defined(BENCH_CTRNN_I8)
static void ctrnn_step_i8(float v[16], const CtrnnI8 *w, const float obs[18], float dt, float out[8]) {
  float prev[16];
  for (int i = 0; i < 16; ++i) prev[i] = v[i];
  for (int i = 0; i < 16; ++i) {
    float a_in = 0.0f, a_rec = 0.0f;
    for (int j = 0; j < 18; ++j) a_in += (float)w->W_in[i * 18 + j] * obs[j];
    for (int j = 0; j < 16; ++j) a_rec += (float)w->W_rec[i * 16 + j] * prev[j];
    float pre = w->b_soma[i] + w->s_in * a_in + w->s_rec * a_rec;
    float alpha = dt / (w->tau_m[i] > dt ? w->tau_m[i] : dt);
    v[i] = prev[i] + alpha * (-prev[i] + tanhf(pre));
  }
  for (int o = 0; o < 8; ++o) {
    float a_out = 0.0f;
    for (int i = 0; i < 16; ++i) a_out += (float)w->W_out[o * 16 + i] * v[i];
    out[o] = tanhf(w->b_out[o] + w->s_out * a_out);
  }
}
#elif defined(BENCH_MLP256_F32)
static void mlp256_step_f32(const float obs[18], float out[8]) {
  static float h0[256], h1[256];
  for (int i = 0; i < 256; ++i) {
    float s = MLP_B0[i]; const int r = i * 18;
    for (int j = 0; j < 18; ++j) s += MLP_W0[r + j] * obs[j];
    h0[i] = tanhf(s);
  }
  for (int i = 0; i < 256; ++i) {
    float s = MLP_B1[i]; const int r = i * 256;
    for (int j = 0; j < 256; ++j) s += MLP_W1[r + j] * h0[j];
    h1[i] = tanhf(s);
  }
  for (int o = 0; o < 8; ++o) {
    float s = MLP_B2[o]; const int r = o * 256;
    for (int j = 0; j < 256; ++j) s += MLP_W2[r + j] * h1[j];
    out[o] = tanhf(s);
  }
}
#elif defined(BENCH_MLP256_I8)
static void mlp256_step_i8(const float obs[18], float out[8]) {
  static float h0[256], h1[256];
  for (int i = 0; i < 256; ++i) {
    float acc = 0.0f; const int r = i * 18;
    for (int j = 0; j < 18; ++j) acc += (float)MLP_QW0[r + j] * obs[j];
    h0[i] = tanhf(MLP_B0[i] + MLP_SW0 * acc);
  }
  for (int i = 0; i < 256; ++i) {
    float acc = 0.0f; const int r = i * 256;
    for (int j = 0; j < 256; ++j) acc += (float)MLP_QW1[r + j] * h0[j];
    h1[i] = tanhf(MLP_B1[i] + MLP_SW1 * acc);
  }
  for (int o = 0; o < 8; ++o) {
    float acc = 0.0f; const int r = o * 256;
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
  float obs[18], out[8];
  for (int j = 0; j < 18; ++j) obs[j] = 0.05f * (float)(j - 9);
#if defined(BENCH_DNA_F32) || defined(BENCH_DNA_I8)
  DigitalDnaState st; digital_dna_reset(&st);
#elif defined(BENCH_CTRNN_F32) || defined(BENCH_CTRNN_I8)
  float v[16] = {0};
#endif

  const int N_ITERS = 1000;
  uint64_t sum_cyc = 0;
  uint32_t max_cyc = 0;
  for (int it = 0; it < N_ITERS; ++it) {
    obs[0] = (float)(it & 31) * 0.02f - 0.3f;
    obs[1] = out[0];
    uint32_t t0 = dwt_cycles();
#if defined(BENCH_LINEAR152_F32)
    linear152_step_f32(&LIN_F32, obs, out);
#elif defined(BENCH_LINEAR152_I8)
    linear152_step_i8(&LIN_I8, obs, out);
#elif defined(BENCH_CMLP_F32)
    cmlp_step_f32(&CMLP_F32, obs, out);
#elif defined(BENCH_CMLP_I8)
    cmlp_step_i8(&CMLP_I8, obs, out);
#elif defined(BENCH_CTRNN_F32)
    ctrnn_step_f32(v, &CTRNN_F32, obs, 0.002f, out);
#elif defined(BENCH_CTRNN_I8)
    ctrnn_step_i8(v, &CTRNN_I8, obs, 0.002f, out);
#elif defined(BENCH_DNA_F32)
    digital_dna_step_f32(&st, &DNA_BASEBALL_R1_F32, obs, 0.002f, out);
#elif defined(BENCH_DNA_I8)
    digital_dna_step_i8(&st, &DNA_BASEBALL_R1_I8, obs, 0.002f, out);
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
