#!/usr/bin/env bash
set -euo pipefail

ARM_BIN="$HOME/arm_tc/bin"
GCC="$ARM_BIN/arm-none-eabi-gcc"
SIZE="$ARM_BIN/arm-none-eabi-size"
EDGE_DIR="/mnt/c/AgentWork/papers/261218_JCDE_DigitalDNA_RoboticArm/edge_c"
REV_DIR="/mnt/c/AgentWork/papers/261218_JCDE_DigitalDNA_RoboticArm/presets/training_checkpoints/benchmark_suite"
OUT_JSON="$REV_DIR/p1_3_arm_cross_compile.json"
BUILD_DIR="/tmp/r1_arm_build"
mkdir -p "$BUILD_DIR"

HEADER_INC="$EDGE_DIR"
USE_R1_HEADER=0
if [ -f "$REV_DIR/digital_dna_mcu_r1.h" ]; then
  USE_R1_HEADER=1
fi

GCC_VER="$("$GCC" --version | head -n 1)"
echo "Using: $GCC_VER (USE_R1_HEADER=$USE_R1_HEADER)"

python3 - << 'PYEOF'
import json, os, re, subprocess
from pathlib import Path

arm_bin = Path.home() / "arm_tc" / "bin"
gcc = str(arm_bin / "arm-none-eabi-gcc")
size_bin = str(arm_bin / "arm-none-eabi-size")
edge_dir = Path("/mnt/c/AgentWork/papers/261218_JCDE_DigitalDNA_RoboticArm/edge_c")
rev_dir = Path("/mnt/c/AgentWork/papers/261218_JCDE_DigitalDNA_RoboticArm/presets/training_checkpoints/benchmark_suite")
build_dir = Path("/tmp/r1_arm_build")
build_dir.mkdir(parents=True, exist_ok=True)

gcc_ver = subprocess.check_output([gcc, "--version"], text=True).splitlines()[0]

# If R1 header exists, create a thin wrapper copy in build_dir mapping DNA_BASEBALL_* to DNA_BASEBALL_R1_*
use_r1 = (rev_dir / "digital_dna_mcu_r1.h").exists()
src_c = edge_dir / "stm32_dwt_benchmark.c"
if use_r1:
    text = src_c.read_text(encoding="utf-8")
    text = text.replace('#include "digital_dna_mcu.h"', '#include "digital_dna_mcu_r1.h"')
    text = text.replace('DNA_BASEBALL_F32', 'DNA_BASEBALL_R1_F32')
    text = text.replace('DNA_BASEBALL_I8', 'DNA_BASEBALL_R1_I8')
    src_c_use = build_dir / "stm32_dwt_benchmark_r1.c"
    src_c_use.write_text(text, encoding="utf-8")
    inc_flags = ["-I", str(rev_dir), "-I", str(edge_dir)]
else:
    src_c_use = src_c
    inc_flags = ["-I", str(edge_dir)]

mcus = {
    "cortex_m4f": {
        "label": "ARM Cortex-M4F (STM32F407-class, 168 MHz, FPv4-SP-D16)",
        "flags": ["-mcpu=cortex-m4", "-mthumb", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard"]
    },
    "cortex_m7": {
        "label": "ARM Cortex-M7 (STM32H743-class, 480 MHz, FPv5-SP-D16)",
        "flags": ["-mcpu=cortex-m7", "-mthumb", "-mfpu=fpv5-sp-d16", "-mfloat-abi=hard"]
    }
}

targets = ["BENCH_DNA_F32", "BENCH_DNA_I8", "BENCH_MLP256_F32", "BENCH_MLP256_I8"]
results = {
    "compiler": gcc_ver,
    "usedR1Header": use_r1,
    "physicalHardwareDwtMeasurement": "TODO(미실행 — 실물 STM32 보드 미보유; stm32_dwt_benchmark.c + BUILD_STM32.md 준비 완료)",
    "builds": {}
}

for mcu_key, mcu in mcus.items():
    results["builds"][mcu_key] = {"label": mcu["label"], "targets": {}}
    for tgt in targets:
        elf = build_dir / f"{tgt.lower()}_{mcu_key}.elf"
        obj = build_dir / f"{tgt.lower()}_{mcu_key}.o"
        common = mcu["flags"] + [
            "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
            "-ffunction-sections", "-fdata-sections",
            f"-D{tgt}",
        ] + inc_flags
        # 1. Object file (isolated kernel + rodata, excluding CRT/libm)
        subprocess.check_call([gcc, *common, "-c", str(src_c_use), "-o", str(obj)])
        # 2. Full linked ELF (including newlib-nano/libm tanhf & startup)
        subprocess.check_call([
            gcc, *common, "-Wl,--gc-sections", "--specs=nosys.specs",
            str(src_c_use), "-lm", "-o", str(elf)
        ])

        def parse_size(path_bin):
            # Berkeley format: text data bss dec hex filename
            out_b = subprocess.check_output([size_bin, "-B", str(path_bin)], text=True).splitlines()[1].split()
            text_b, data_b, bss_b = int(out_b[0]), int(out_b[1]), int(out_b[2])
            # SysV format for granular .text vs .rodata
            out_a = subprocess.check_output([size_bin, "-A", str(path_bin)], text=True)
            sec = {}
            for line in out_a.splitlines():
                m = re.match(r"^\s*(\.[a-zA-Z0-9_.\-]+)\s+(\d+)", line)
                if m:
                    sec[m.group(1)] = int(m.group(2))
            rodata_b = sum(v for k, v in sec.items() if k.startswith(".rodata"))
            code_only = sum(v for k, v in sec.items() if k.startswith(".text"))
            return {
                "berkeley_text_incl_rodata": text_b,
                "section_text_code": code_only,
                "section_rodata": rodata_b,
                "data": data_b,
                "bss": bss_b,
                "total_flash_bytes": text_b + data_b,
                "total_sram_bytes": data_b + bss_b
            }

        obj_sz = parse_size(obj)
        elf_sz = parse_size(elf)
        results["builds"][mcu_key]["targets"][tgt] = {
            "object_isolated": obj_sz,
            "linked_elf_with_libm": elf_sz
        }
        print(
            f"[{mcu_key} | {tgt}] "
            f"OBJ: code={obj_sz['section_text_code']}B rodata={obj_sz['section_rodata']}B bss={obj_sz['bss']}B | "
            f"ELF(+libm): Flash={elf_sz['total_flash_bytes']}B SRAM={elf_sz['total_sram_bytes']}B"
        )

out_path = rev_dir / "p1_3_arm_cross_compile.json"
out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"Saved {out_path}")
PYEOF
