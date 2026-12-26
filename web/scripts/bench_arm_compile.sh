#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ARM_BIN="${ARM_GCC_DIR:-$HOME/arm_tc/bin}"
GCC="$ARM_BIN/arm-none-eabi-gcc"
SIZE="$ARM_BIN/arm-none-eabi-size"
EDGE_DIR="$REPO_ROOT/edge_c"
BENCH_DIR="$REPO_ROOT/presets/training_checkpoints/benchmark_suite"
BUILD_DIR="${TMPDIR:-/tmp}/digital_dna_arm_build"
mkdir -p "$BUILD_DIR"

export REPO_ROOT ARM_BIN EDGE_DIR BENCH_DIR BUILD_DIR
GCC_VER="$("$GCC" --version | head -n 1)"
echo "Using: $GCC_VER"

python3 - << 'PYEOF'
import json, os, re, subprocess
from pathlib import Path

arm_bin = Path(os.environ["ARM_BIN"])
gcc = str(arm_bin / "arm-none-eabi-gcc")
size_bin = str(arm_bin / "arm-none-eabi-size")
edge_dir = Path(os.environ["EDGE_DIR"])
bench_dir = Path(os.environ["BENCH_DIR"])
build_dir = Path(os.environ["BUILD_DIR"])
build_dir.mkdir(parents=True, exist_ok=True)

gcc_ver = subprocess.check_output([gcc, "--version"], text=True).splitlines()[0]

use_final = (bench_dir / "digital_dna_mcu_final.h").exists()
src_c = edge_dir / "stm32_dwt_benchmark.c"
if use_final:
    text = src_c.read_text(encoding="utf-8")
    text = text.replace('#include "digital_dna_mcu.h"', '#include "digital_dna_mcu_final.h"')
    text = text.replace('DNA_BASEBALL_F32', 'DNA_BASEBALL_R1_F32')
    text = text.replace('DNA_BASEBALL_I8', 'DNA_BASEBALL_R1_I8')
    src_c_use = build_dir / "stm32_dwt_benchmark_final.c"
    src_c_use.write_text(text, encoding="utf-8")
    inc_flags = ["-I", str(bench_dir), "-I", str(edge_dir)]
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
    "usedFinalHeader": use_final,
    "physicalHardwareDwtMeasurement": "Pending physical STM32 hardware access (stm32_dwt_benchmark.c + BUILD_STM32.md ready)",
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
        subprocess.check_call([gcc, *common, "-c", str(src_c_use), "-o", str(obj)])
        subprocess.check_call([
            gcc, *common, "-Wl,--gc-sections", "--specs=nosys.specs",
            str(src_c_use), "-lm", "-o", str(elf)
        ])

        def parse_size(path_bin):
            out_b = subprocess.check_output([size_bin, "-B", str(path_bin)], text=True).splitlines()[1].split()
            text_b, data_b, bss_b = int(out_b[0]), int(out_b[1]), int(out_b[2])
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

out_path = bench_dir / "p1_3_arm_cross_compile.json"
out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"Saved {out_path}")
PYEOF
