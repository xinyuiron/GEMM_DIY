# BF16 GEMM 后续优化

以 V6 `8×4` 为大矩阵基线。两组 Nsight Compute 报告显示，这个版本的 DRAM 总流量已经接近或低于 cuBLAS。 [8192³ 报告](../ncu_reports/v6_8x4_8192.ncu-rep) · [16384³ 报告](../ncu_reports/v6_8x4_16384.ncu-rep)

| 尺寸 | V6 `8×4` 相比 V5 的 L2 总体命中率 | V6 `8×4` 和 cuBLAS 的 DRAM 总流量（估算） | V6 `8×4` 和 cuBLAS 的 NCU 耗时 |
| --- | --- | --- | --- |
| `8192³` | 91.02% → 95.14% | 1.34 GB / 1.34 GB | 6.718 ms / 6.574 ms |
| `16384³` | 91.15% → 95.42% | 9.81 GB / 10.07 GB | 52.493 ms / 51.150 ms |

## V7 合并 B 的 `ldmatrix`

每个 warp 的每个 `k16` 子步，V6 用四次 `ldmatrix.x4` 加载 A，用四次 `ldmatrix.x2.trans` 加载 B。将相邻的两个 `16×8` B fragment 合成一条 `ldmatrix.x4.trans`。对每一对 fragment，lane 0–15 提供第一块的行地址，lane 16–31 提供第二块的行地址。根据每个地址自己的列号应用 128B swizzle，并把返回的四个寄存器按两个一组分给原有的两个 B fragment。

每个 `k16` 子步的 `LDSM` 预计从 8 条降到 6 条。V6 和 cuBLAS 的操作数布局与 warp 分工可能不同，因此反汇编中的转置指令类别无法直接对应到同一个矩阵。对比 V6 `8×4` 和 V7 可以单独验证这项改动。 [当前实现](mma_bf16_gemm.cu#L1274) · [PTX `ldmatrix` 文档](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#warp-level-matrix-load-instruction-ldmatrix)

## V8 重排 C 并向量化写回

`16384³` 的 SASS 报告中，V6 `8×4` 执行约 419 万条 `STG`，cuBLAS 约 197 万条。V8 复用 V7 的主循环，实验只改变输出阶段。在最后一个 K tile 读完后，把 BF16 输出 fragment 用 `stmatrix` 重排到行主序的 `128×64` C tile。这个 tile 占 16 KiB，可以复用一套已读完的 A stage。同步后让所有 lane 按连续地址做 128-bit store，每 lane 写 8 个 BF16。宽写回需满足 16B 对齐，并保留对其他合法 C 地址的写回路径。对比 V7 和 V8 的动态 `STG`、store sector 和整次 GEMM 耗时。 [当前 C 写回](mma_bf16_gemm.cu#L1318) · [PTX `stmatrix` 文档](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#warp-level-matrix-store-instruction-stmatrix)

## 其他候选实验

### 简化主循环中的 shared memory 地址计算

同一个 warp 在不同 K tile 迭代中，lane、fragment 行列和 swizzle 后的 tile 内偏移规律相同。试着把不随 stage 变化的部分提到外层，使循环里只需组合 stage 基址和相对偏移。先看 SASS 里的整数指令是否真的减少，再检查额外活跃寄存器和 spill。编译器可能已经提取了部分表达式。 [当前地址计算](mma_bf16_gemm.cu#L1252)

### 根据 stall 选择要改的流水线

- 如果 warp 经常在 `ldmatrix` 的结果就绪前等待，把下一个 `k16` fragment 的加载穿插到当前 fragment 的 MMA 中。先单独预取一部分 fragment，观察寄存器数和 issue slot 利用率，再决定是否使用完整的寄存器双缓冲。 [CUTLASS 的寄存器流水线](https://docs.nvidia.com/cutlass/4.3.5/media/docs/cpp/efficient_gemm.html#pipelining)
- 如果主要停在 TMA 的数据就绪等待，先对照一版由发起 TMA 的线程登记到达和事务字节数，计算 warp 按 stage 的 phase 等待。覆盖旧 stage 前仍须保证所有 warp 都读完。若在途预取深度仍不足，再试 TMA 三缓冲。当前两级 tile 占 48 KiB，三级占 72 KiB，后者会减少同一 SM 能同时驻留的 block 数。 [当前同步代码](mma_bf16_gemm.cu#L1199) · [PTX mbarrier 等待语义](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait)

## 对照方法

每版先过现有的 BF16 正确性检查。使用 `8192³` 和 `16384³`，分别对比 V6 `8×4` 与 V7、V7 与 V8 的 CUDA Graph 中位耗时。每次只换一个因素，必要时交替测试顺序。NCU 用来验证指令次数和瓶颈是否变化，优先补采 `MemoryWorkloadAnalysis_Tables`、`WarpStateStats` 和 `SourceCounters`。现有报告的 DRAM 流量为读写合计，单靠这些计数器无法把变化归因到 A 或 B。 [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
