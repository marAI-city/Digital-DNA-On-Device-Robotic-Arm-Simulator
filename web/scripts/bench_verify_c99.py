"""
JCDE Digital DNA Benchmark Suite — Host-Side ISO C99 Equivalence & Timing Verification (All 3 V_val-Selected Genes)
Compiles a zero-dependency C99 harness with gcc -std=c99 -O2 -Wall -Wextra -Werror on desktop x86_64
and verifies FP32 & W8A32 readout equivalence against real 600-step 500 Hz MuJoCo traces (c99_r1_traces.json),
plus active inference latency (us/step) on host CPU.
"""
import json, platform, shutil, subprocess, tempfile
from pathlib import Path

ROOT = Path(r"C:\AgentWork\papers\261218_JCDE_DigitalDNA_RoboticArm")
REV_DIR = ROOT / "presets" / "training_checkpoints" / "benchmark_suite"
TRACES_PATH = REV_DIR / "c99_r1_traces.json"
HEADER_PATH = REV_DIR / "digital_dna_mcu_r1.h"

HARNESS_C = r'''
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "digital_dna_mcu_r1.h"

static double now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void run_gene(const char *name, const DigitalDnaGenomeF32 *gf, const DigitalDnaGenomeI8 *gi, const char *trace_txt) {
  FILE *fp = fopen(trace_txt, "r");
  if (!fp) { fprintf(stderr, "Cannot open %s\n", trace_txt); exit(1); }
  int steps = 0;
  if (fscanf(fp, "%d", &steps) != 1) exit(2);
  float *obs_all = (float*)malloc((size_t)steps * 18 * sizeof(float));
  float *ref_all = (float*)malloc((size_t)steps * 8 * sizeof(float));
  for (int s = 0; s < steps; ++s) {
    for (int j = 0; j < 18; ++j) if (fscanf(fp, "%f", &obs_all[s * 18 + j]) != 1) exit(3);
    for (int o = 0; o < 8; ++o)  if (fscanf(fp, "%f", &ref_all[s * 8 + o]) != 1) exit(4);
  }
  fclose(fp);

  DigitalDnaState sf, si;
  digital_dna_reset(&sf);
  digital_dna_reset(&si);
  float of[8], oi[8];
  double f32_mae = 0.0, f32_max = 0.0, i8_mae = 0.0, i8_max = 0.0;
  for (int s = 0; s < steps; ++s) {
    const float *ob = &obs_all[s * 18];
    const float *rf = &ref_all[s * 8];
    digital_dna_step_f32(&sf, gf, ob, 0.002f, of);
    digital_dna_step_i8(&si, gi, ob, 0.002f, oi);
    for (int o = 0; o < 8; ++o) {
      double ef = fabs((double)of[o] - (double)rf[o]);
      double ei = fabs((double)oi[o] - (double)rf[o]);
      f32_mae += ef; if (ef > f32_max) f32_max = ef;
      i8_mae  += ei; if (ei > i8_max)  i8_max  = ei;
    }
  }
  f32_mae /= (double)(steps * 8);
  i8_mae  /= (double)(steps * 8);

  /* Active workload benchmark (500,000 steps cycling over real MuJoCo observations) */
  const int N_BENCH = 500000;
  volatile float sink = 0.0f;
  digital_dna_reset(&sf);
  double t0 = now_us();
  for (int it = 0; it < N_BENCH; ++it) {
    digital_dna_step_f32(&sf, gf, &obs_all[(it % steps) * 18], 0.002f, of);
    sink += of[it & 7];
  }
  double us_f32 = (now_us() - t0) / (double)N_BENCH;

  digital_dna_reset(&si);
  t0 = now_us();
  for (int it = 0; it < N_BENCH; ++it) {
    digital_dna_step_i8(&si, gi, &obs_all[(it % steps) * 18], 0.002f, oi);
    sink += oi[it & 7];
  }
  double us_i8 = (now_us() - t0) / (double)N_BENCH;

  printf("{\"gene\":\"%s\",\"steps\":%d,\"fp32_mae\":%.7f,\"fp32_max\":%.7f,\"w8a32_mae\":%.7f,\"w8a32_max\":%.7f,\"fp32_us\":%.4f,\"w8a32_us\":%.4f,\"sizeof_f32\":%zu,\"sizeof_i8\":%zu,\"sizeof_state\":%zu}\n",
         name, steps, f32_mae, f32_max, i8_mae, i8_max, us_f32, us_i8,
         sizeof(DigitalDnaGenomeF32), sizeof(DigitalDnaGenomeI8), sizeof(DigitalDnaState));
  free(obs_all); free(ref_all);
  (void)sink;
}

int main(int argc, char **argv) {
  if (argc < 4) return 1;
  run_gene("baseball", &DNA_BASEBALL_R1_F32, &DNA_BASEBALL_R1_I8, argv[1]);
  run_gene("bin_sorting", &DNA_BIN_SORTING_R1_F32, &DNA_BIN_SORTING_R1_I8, argv[2]);
  run_gene("clear_red", &DNA_CLEAR_RED_BINC_R1_F32, &DNA_CLEAR_RED_BINC_R1_I8, argv[3]);
  return 0;
}
'''


def main():
    traces = json.loads(TRACES_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        txts = []
        for k in ["baseball", "bin_sorting", "clear_red"]:
            tr = traces[k]
            p = td_p / f"{k}.txt"
            lines = [str(tr["steps"])]
            for ob, ot in zip(tr["obs"], tr["out"]):
                lines.append(" ".join(f"{x:.7f}" for x in ob) + " " + " ".join(f"{x:.7f}" for x in ot))
            p.write_text("\n".join(lines), encoding="utf-8")
            txts.append(str(p))

        c_path = td_p / "verify_r1.c"
        c_path.write_text(HARNESS_C, encoding="utf-8")
        # Use WSL gcc for clean POSIX clock_gettime + -std=c99 -O2 -Wall -Wextra -Werror
        def to_wsl(wp: str) -> str:
            s = wp.replace("\\", "/")
            return f"/mnt/{s[0].lower()}{s[2:]}"

        bin_wsl = "/tmp/verify_r1_host"
        cmd_build = [
            "wsl", "-e", "bash", "-c",
            f"gcc -std=c99 -O2 -Wall -Wextra -Werror -I '{to_wsl(str(REV_DIR))}' '{to_wsl(str(c_path))}' -lm -o {bin_wsl} && "
            f"{bin_wsl} '{to_wsl(txts[0])}' '{to_wsl(txts[1])}' '{to_wsl(txts[2])}'"
        ]
        out = subprocess.check_output(cmd_build, text=True)
        rows = [json.loads(line) for line in out.strip().splitlines() if line.strip()]
        for r in rows:
            g = r["gene"]
            r["maxW"] = traces[g]["maxW"]
            r["maxWeightQuantErr"] = traces[g]["maxWeightQuantErr"]
            r["traceSeed"] = traces[g]["seed"]

        report = {
            "hostPlatform": platform.platform(),
            "hostNote": "Desktop Intel Core i5-14500 x86_64 host-side ISO C99 verification (NOT physical STM32 MCU timing)",
            "compilerFlags": "gcc -std=c99 -O2 -Wall -Wextra -Werror -lm",
            "genes": {r["gene"]: r for r in rows}
        }
        out_p = REV_DIR / "c99_r1_host_verification.json"
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
