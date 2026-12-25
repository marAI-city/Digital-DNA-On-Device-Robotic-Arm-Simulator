# STM32 Cortex-M4F / Cortex-M7 Cross-Compilation & Hardware DWT Measurement Protocol

This directory includes `stm32_dwt_benchmark.c` to cross-compile and measure exact binary Flash/SRAM footprints (including `libm` `tanhf` code) and on-chip DWT cycle counts for:
1. **Digital DNA FP32** (`-DBENCH_DNA_F32`)
2. **Digital DNA W8A32 INT8** (`-DBENCH_DNA_I8`)
3. **Heavy MLP-256 FP32** (`-DBENCH_MLP256_F32`, 72,712 params)
4. **Heavy MLP-256 W8A32 INT8** (`-DBENCH_MLP256_I8`, 72,712 params)

## 1. Cross-Compilation Commands (`arm-none-eabi-gcc`)

```bash
# Cortex-M4F (STM32F407 / STM32F446 @ 168 MHz, single-precision FPU)
for MODE in BENCH_DNA_F32 BENCH_DNA_I8 BENCH_MLP256_F32 BENCH_MLP256_I8; do
  arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard \
    -std=c99 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections \
    -Wl,--gc-sections --specs=nosys.specs -D$MODE edge_c/stm32_dwt_benchmark.c -lm \
    -o /tmp/${MODE}_m4f.elf
  arm-none-eabi-size /tmp/${MODE}_m4f.elf
done

# Cortex-M7 (STM32H743 @ 480 MHz, FPv5-SP-D16)
for MODE in BENCH_DNA_F32 BENCH_DNA_I8 BENCH_MLP256_F32 BENCH_MLP256_I8; do
  arm-none-eabi-gcc -mcpu=cortex-m7 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard \
    -std=c99 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections \
    -Wl,--gc-sections --specs=nosys.specs -D$MODE edge_c/stm32_dwt_benchmark.c -lm \
    -o /tmp/${MODE}_m7.elf
  arm-none-eabi-size /tmp/${MODE}_m7.elf
done
```

## 2. Physical STM32 Board DWT Cycle-Counter Procedure (Hardware-in-the-Loop)

1. Configure system clock to 168 MHz (STM32F407) or 480 MHz (STM32H743) with Flash ART Accelerator / I-Cache + D-Cache enabled (state cache configuration explicitly).
2. Add `-DSTM32_HARDWARE_DWT` when building with your board's startup/linker script (`STM32F407VGTx_FLASH.ld` or `STM32H743ZITx_FLASH.ld`).
3. Flash via ST-Link / OpenOCD and read `g_bench_avg_cycles` and `g_bench_max_cycles` over SWD/GDB or UART (`us = cycles / F_CPU_MHz`).
4. Verify worst-case execution time against the 500 Hz control deadline (`2,000 us` = `336,000 cycles` at 168 MHz).
