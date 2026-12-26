"""
Task 8 Priority 1(a): Official ARM Cortex-M4F & Cortex-M7 Linked ELF Binary Audit
for ALL Compact Architectures + Heavy Reference:
  - Linear-152 (152 params: 18->8 tanh; FP32 & W8A32)
  - Compact MLP (1,256 params: 18->24->24->8 tanh; FP32 & W8A32)
  - Standard CTRNN (712 params: 16-soma W_in/W_rec/W_out/b/tau; FP32 & W8A32)
  - 728-param Continuous-Time Core (Single-tau / Dual-tau; FP32 & W8A32)
  - Heavy MLP-256 (72,712 params: 18->256->256->8 tanh; FP32 & W8A32)

Compiles every kernel cleanly with WSL arm-none-eabi-gcc 13.3.1 using identical flags:
  -std=c99 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections -Wl,--gc-sections --specs=nosys.specs -lm
Records exact .text, .rodata, .data, .bss, total Flash, total SRAM, and 10-skill shared-code Flash
(1-skill linked ELF + 9 * single-skill weight .rodata) to:
  presets/training_checkpoints/matched_stage2/task8_arm_elf_all_compact.json
"""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S2_DIR = ROOT / "presets" / "training_checkpoints" / "matched_stage2"
CKPT_DIR = S2_DIR / "checkpoints"
BENCH_DIR = ROOT / "presets" / "training_checkpoints" / "benchmark_suite"
EDGE_DIR = ROOT / "edge_c"


def quantize_i8(arr):
    max_abs = max(max(abs(x) for x in arr), 1e-8)
    scale = float(max_abs / 127.0)
    q = [max(-127, min(127, int(round(x / scale)))) for x in arr]
    return q, scale


def fmt_f32(arr):
    return ", ".join(f"{float(x):.7f}f" for x in arr)


def fmt_i8(arr):
    return ", ".join(str(int(x)) for x in arr)


def generate_compact_headers():
    lin = json.loads((CKPT_DIR / "s2_baseball_linear_152_s101.json").read_text(encoding="utf-8"))["rawVec"]
    cmlp = json.loads((CKPT_DIR / "s2_baseball_compact_mlp_s505.json").read_text(encoding="utf-8"))["rawVec"]
    ctrnn = json.loads((CKPT_DIR / "s2_baseball_ctrnn_s303.json").read_text(encoding="utf-8"))["rawVec"]

    # Linear-152: W(144) + b(8)
    lin_w, lin_b = lin[:144], lin[144:152]
    lin_qw, lin_sw = quantize_i8(lin_w)

    # Compact MLP: W0(432), b0(24), W1(576), b1(24), W2(192), b2(8)
    m_w0, m_b0 = cmlp[0:432], cmlp[432:456]
    m_w1, m_b1 = cmlp[456:1032], cmlp[1032:1056]
    m_w2, m_b2 = cmlp[1056:1248], cmlp[1248:1256]
    m_qw0, m_sw0 = quantize_i8(m_w0)
    m_qw1, m_sw1 = quantize_i8(m_w1)
    m_qw2, m_sw2 = quantize_i8(m_w2)

    # Standard CTRNN: W_in(288), W_rec(256), b_soma(16), W_out(128), b_out(8), tau_m(16)
    c_win, c_wrec = ctrnn[0:288], ctrnn[288:544]
    c_bs, c_wout, c_bo = ctrnn[544:560], ctrnn[560:688], ctrnn[688:696]
    c_tau = [0.010] * 16
    c_qwin, c_swin = quantize_i8(c_win)
    c_qwrec, c_swrec = quantize_i8(c_wrec)
    c_qwout, c_swout = quantize_i8(c_wout)

    hdr = f"""/* Auto-generated frozen Stage-2 compact controller weights for ARM ELF size benchmark. */
#ifndef COMPACT_WEIGHTS_C99_H
#define COMPACT_WEIGHTS_C99_H
#include <stdint.h>

#if defined(BENCH_LINEAR152_F32)
typedef struct {{ float W[144]; float b[8]; }} Linear152F32;
static const Linear152F32 LIN_F32 = {{
  {{ {fmt_f32(lin_w)} }},
  {{ {fmt_f32(lin_b)} }}
}};
#endif

#if defined(BENCH_LINEAR152_I8)
typedef struct {{ int8_t W[144]; float sW; float b[8]; }} Linear152I8;
static const Linear152I8 LIN_I8 = {{
  {{ {fmt_i8(lin_qw)} }},
  {lin_sw:.8f}f,
  {{ {fmt_f32(lin_b)} }}
}};
#endif

#if defined(BENCH_CMLP_F32)
typedef struct {{
  float W0[432]; float b0[24];
  float W1[576]; float b1[24];
  float W2[192]; float b2[8];
}} CompactMlpF32;
static const CompactMlpF32 CMLP_F32 = {{
  {{ {fmt_f32(m_w0)} }}, {{ {fmt_f32(m_b0)} }},
  {{ {fmt_f32(m_w1)} }}, {{ {fmt_f32(m_b1)} }},
  {{ {fmt_f32(m_w2)} }}, {{ {fmt_f32(m_b2)} }}
}};
#endif

#if defined(BENCH_CMLP_I8)
typedef struct {{
  int8_t W0[432]; int8_t W1[576]; int8_t W2[192];
  float sW0; float sW1; float sW2;
  float b0[24]; float b1[24]; float b2[8];
}} CompactMlpI8;
static const CompactMlpI8 CMLP_I8 = {{
  {{ {fmt_i8(m_qw0)} }}, {{ {fmt_i8(m_qw1)} }}, {{ {fmt_i8(m_qw2)} }},
  {m_sw0:.8f}f, {m_sw1:.8f}f, {m_sw2:.8f}f,
  {{ {fmt_f32(m_b0)} }}, {{ {fmt_f32(m_b1)} }}, {{ {fmt_f32(m_b2)} }}
}};
#endif

#if defined(BENCH_CTRNN_F32)
typedef struct {{
  float W_in[288]; float W_rec[256]; float W_out[128];
  float b_soma[16]; float b_out[8]; float tau_m[16];
}} CtrnnF32;
static const CtrnnF32 CTRNN_F32 = {{
  {{ {fmt_f32(c_win)} }}, {{ {fmt_f32(c_wrec)} }}, {{ {fmt_f32(c_wout)} }},
  {{ {fmt_f32(c_bs)} }}, {{ {fmt_f32(c_bo)} }}, {{ {fmt_f32(c_tau)} }}
}};
#endif

#if defined(BENCH_CTRNN_I8)
typedef struct {{
  int8_t W_in[288]; int8_t W_rec[256]; int8_t W_out[128];
  float s_in; float s_rec; float s_out;
  float b_soma[16]; float b_out[8]; float tau_m[16];
}} CtrnnI8;
static const CtrnnI8 CTRNN_I8 = {{
  {{ {fmt_i8(c_qwin)} }}, {{ {fmt_i8(c_qwrec)} }}, {{ {fmt_i8(c_qwout)} }},
  {c_swin:.8f}f, {c_swrec:.8f}f, {c_swout:.8f}f,
  {{ {fmt_f32(c_bs)} }}, {{ {fmt_f32(c_bo)} }}, {{ {fmt_f32(c_tau)} }}
}};
#endif

#endif /* COMPACT_WEIGHTS_C99_H */
"""
    (EDGE_DIR / "compact_weights_c99.h").write_text(hdr, encoding="utf-8")

    c_src = """/*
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
"""
    (EDGE_DIR / "stm32_compact_elf_benchmark.c").write_text(c_src, encoding="utf-8")


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    drive = s[0].lower()
    return f"/mnt/{drive}{s[2:]}"


def run_wsl_compile():
    wsl_edge = win_to_wsl(EDGE_DIR)
    wsl_bench = win_to_wsl(BENCH_DIR)
    wsl_out = win_to_wsl(S2_DIR / "task8_arm_elf_all_compact.json")

    py_inner = f"""
import json, re, subprocess
from pathlib import Path

arm_bin = Path.home() / "arm_tc" / "bin"
gcc = str(arm_bin / "arm-none-eabi-gcc")
size_bin = str(arm_bin / "arm-none-eabi-size")
edge_dir = Path("{wsl_edge}")
bench_dir = Path("{wsl_bench}")
build_dir = Path("/tmp/task8_arm_compact_build")
build_dir.mkdir(parents=True, exist_ok=True)
src_c = edge_dir / "stm32_compact_elf_benchmark.c"
inc_flags = ["-I", str(edge_dir), "-I", str(bench_dir)]
gcc_ver = subprocess.check_output([gcc, "--version"], text=True).splitlines()[0]

mcus = {{
    "cortex_m4f": {{
        "label": "ARM Cortex-M4F (STM32F407-class, 168 MHz, FPv4-SP-D16)",
        "flags": ["-mcpu=cortex-m4", "-mthumb", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard"]
    }},
    "cortex_m7": {{
        "label": "ARM Cortex-M7 (STM32H743-class, 480 MHz, FPv5-SP-D16)",
        "flags": ["-mcpu=cortex-m7", "-mthumb", "-mfpu=fpv5-sp-d16", "-mfloat-abi=hard"]
    }}
}}

# Exact theoretical struct weight size (bytes) per skill for 10-skill shared-code Flash accounting
targets = [
    ("BENCH_LINEAR152_I8",  "Linear-152 W8A32",  180),
    ("BENCH_LINEAR152_F32", "Linear-152 FP32",   608),
    ("BENCH_CTRNN_I8",      "CTRNN W8A32",       844),
    ("BENCH_CTRNN_F32",     "CTRNN FP32",       2848),
    ("BENCH_DNA_I8",        "728p Core W8A32",   912),
    ("BENCH_DNA_F32",       "728p Core FP32",   2912),
    ("BENCH_CMLP_I8",       "Compact MLP W8A32", 1436),
    ("BENCH_CMLP_F32",      "Compact MLP FP32",  5024),
    ("BENCH_MLP256_I8",     "MLP-256 W8A32",    74272),
    ("BENCH_MLP256_F32",    "MLP-256 FP32",    290848),
]

def parse_size(path_bin):
    out_b = subprocess.check_output([size_bin, "-B", str(path_bin)], text=True).splitlines()[1].split()
    text_b, data_b, bss_b = int(out_b[0]), int(out_b[1]), int(out_b[2])
    out_a = subprocess.check_output([size_bin, "-A", str(path_bin)], text=True)
    sec = {{}}
    for line in out_a.splitlines():
        m = re.match(r"^\\s*(\\.[a-zA-Z0-9_.\\-]+)\\s+(\\d+)", line)
        if m:
            sec[m.group(1)] = int(m.group(2))
    rodata_b = sum(v for k, v in sec.items() if k.startswith(".rodata"))
    code_only = sum(v for k, v in sec.items() if k.startswith(".text"))
    return {{
        "berkeley_text_incl_rodata": text_b,
        "section_text_code": code_only,
        "section_rodata": rodata_b,
        "data": data_b,
        "bss": bss_b,
        "total_flash_bytes": text_b + data_b,
        "total_sram_bytes": data_b + bss_b
    }}

results = {{"compiler": gcc_ver, "builds": {{}}}}
for mcu_key, mcu in mcus.items():
    results["builds"][mcu_key] = {{"label": mcu["label"], "targets": {{}}}}
    for tgt, lbl, wbytes in targets:
        elf = build_dir / f"{{tgt.lower()}}_{{mcu_key}}.elf"
        obj = build_dir / f"{{tgt.lower()}}_{{mcu_key}}.o"
        common = mcu["flags"] + [
            "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
            "-ffunction-sections", "-fdata-sections",
            f"-D{{tgt}}",
        ] + inc_flags
        subprocess.check_call([gcc, *common, "-c", str(src_c), "-o", str(obj)])
        subprocess.check_call([gcc, *common, "-Wl,--gc-sections", "--specs=nosys.specs", str(src_c), "-lm", "-o", str(elf)])
        obj_sz = parse_size(obj)
        elf_sz = parse_size(elf)
        # 10-skill shared-code Flash = 1-skill linked ELF + 9 * single-skill weight struct bytes (excluding shared cues/code)
        ten_skill_flash = elf_sz["total_flash_bytes"] + 9 * wbytes
        results["builds"][mcu_key]["targets"][tgt] = {{
            "label": lbl,
            "weight_struct_bytes_nominal": wbytes,
            "object_isolated": obj_sz,
            "linked_elf_with_libm": elf_sz,
            "ten_skill_flash_bytes": ten_skill_flash,
            "ten_skill_flash_kib": round(ten_skill_flash / 1024.0, 2)
        }}
        print(
            f"[{{mcu_key}} | {{lbl:18s}}] OBJ: text={{obj_sz['section_text_code']:4d}}B rodata={{obj_sz['section_rodata']:6d}}B | "
            f"ELF: Flash={{elf_sz['total_flash_bytes']:6d}}B ({{elf_sz['total_flash_bytes']/1024:.2f}} KiB) SRAM={{elf_sz['total_sram_bytes']:4d}}B | "
            f"10-Skill={{ten_skill_flash/1024:.2f}} KiB"
        )

Path("{wsl_out}").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("Saved {wsl_out}")
"""
    subprocess.check_call(["wsl", "python3", "-c", py_inner])


if __name__ == "__main__":
    generate_compact_headers()
    run_wsl_compile()
