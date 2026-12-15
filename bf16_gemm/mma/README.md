con da

## Kernel V0

[`bf16_gemm_kernel_v0`](mma_bf16_gemm.cu) 是面向 RTX 5090（`sm_120`）的手写 BF16 GEMM 起始版本。它计算 `C = A × B`，输入和输出均为行主序 BF16，乘加过程用 FP32 累加。

### Tiling 与线程分工

每个 block 有 256 个线程，负责 `C` 的一个 `128 × 128` tile。沿 K 方向每次推进 16 个元素，因此每轮读取 `A` 的 `128 × 16` tile 和 `B` 的 `16 × 128` tile。8 个 warp 按 `2 × 4` 排列，各负责一个 `64 × 32` 的输出区域，再分成 `4 × 4` 个 `16 × 8` 的 MMA 子块。

### 从全局内存到 shared memory

每轮 K tile 中，block 的 256 个线程共同搬运 A、B。每个线程分别用一条
`cp.async` 为 A、B 各复制 16 字节（8 个连续的 BF16 元素）。`tid` 是
block 内的线程编号，决定该线程在 shared memory 中写入的位置。

| Tile                | 每个线程的写入起点                   | 行内分工          |
| ------------------- | ------------------------------------ | ----------------- |
| `a_smem[128][16]` | `a_smem[tid / 2][(tid % 2) * 8]`   | 2 个线程搬完一行  |
| `b_smem[16][128]` | `b_smem[tid / 16][(tid % 16) * 8]` | 16 个线程搬完一行 |

全局内存的源地址由当前 block 的 `M/N` 偏移和本轮的 K 偏移决定。A、B
搬入 shared memory 后都保持行主序。`cp.async.wait_all` 等待各线程的
复制完成，随后 `__syncthreads()` 保证整个 block 都可以读取这两个 tile。

### 从 shared memory 到 warp 寄存器

每个 warp 从已就绪的 shared tile 中取出自己需要的 MMA fragment。
这一步使用 warp 内的 `lane_id` 来分配行地址和寄存器数据。

| 输入片段               | 装载指令              | 每个 lane 的结果                     |
| ---------------------- | --------------------- | ------------------------------------ |
| A 的 `16 × 16` 子块 | `ldmatrix.x4`       | 4 个 32 位寄存器，每个打包 2 个 BF16 |
| B 的 `16 × 8` 子块  | `ldmatrix.x2.trans` | 2 个 32 位寄存器，每个打包 2 个 BF16 |

#### 怎样读下面的图

`ldmatrix` 是整个 warp 一起执行的指令。图中的 `T0` 到 `T31` 表示
warp 内的 lane。**提供 shared memory 行地址的 lane 和最后收到元素的
lane 是两套分工。** 对一个 `8 × 8` 的 BF16 子块，8 个 lane 提供 8 行的
起始地址，32 个 lane 各收到一个 32 位寄存器。寄存器里的两个元素按
低 16 位、高 16 位排列。下文的 A、B 下标均相对于当前 MMA fragment。

#### A 的 `16 × 16` fragment

`ldmatrix.sync.aligned.m8n8.x4.shared.b16` 一次装载四个 `8 × 8`
子块。对第 `i` 个 A fragment，起始行为 `warp_m * 64 + i * 16`。
lane `L` 从该起点偏移 `L % 16` 行、`(L / 16) * 8` 列，提供一段
16 字节的行首地址。每个子块对应所有 lane 的一个输出寄存器槽位。

```text
A shared tile   K = 0..7              K = 8..15
              +-------------------+-------------------+
 M =  0..7    | rows from T0..T7  | rows from T16..T23|
              | -> a_reg[i][0]    | -> a_reg[i][2]    |
              +-------------------+-------------------+
 M =  8..15   | rows from T8..T15 | rows from T24..T31|
              | -> a_reg[i][1]    | -> a_reg[i][3]    |
              +-------------------+-------------------+
```

每个子块内部，四个连续 lane 分一行，每个 lane 取相邻两列。下面的图
显示任意一个 `8 × 8` 子块里，各元素对最终进入哪个 lane。

```text
Col pair     (0,1)  (2,3)  (4,5)  (6,7)
Row 0         T0     T1     T2     T3
Row 1         T4     T5     T6     T7
Row 2         T8     T9     T10    T11
Row 3         T12    T13    T14    T15
Row 4         T16    T17    T18    T19
Row 5         T20    T21    T22    T23
Row 6         T24    T25    T26    T27
Row 7         T28    T29    T30    T31
```

令 `g = L / 4`、`p = 2 * (L % 4)`。把子块的行列偏移加进去，就得到
lane `L` 的四个寄存器。每一对都按低位到高位列出。

| 寄存器槽位      | 两个 BF16 元素                   |
| --------------- | -------------------------------- |
| `a_reg[i][0]` | `A[g, p]`、`A[g, p+1]`       |
| `a_reg[i][1]` | `A[g+8, p]`、`A[g+8, p+1]`   |
| `a_reg[i][2]` | `A[g, p+8]`、`A[g, p+9]`     |
| `a_reg[i][3]` | `A[g+8, p+8]`、`A[g+8, p+9]` |

例如 lane 5 提供左上子块第 5 行的地址，最后收到的却是 A 第 1、9 行上
第 2–3 列和第 10–11 列的四对元素。整个 warp 一共收到 `32 × 4 × 2 = 256`
个 BF16，正好覆盖一个 `16 × 16` fragment。

#### B 的 `16 × 8` fragment

`ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16` 从 B 的第
`warp_n * 32 + j * 8` 列起，装载沿 K 方向排列的两个 `8 × 8` 子块。
lane 0–15 用 `L % 16` 提供 16 行的起始地址。lane 16–31 重复传入
有效地址，整个 warp 的 32 个 lane 都接收寄存器。

```text
B shared tile   N = 0..7
              +-------------------+
 K =  0..7    | rows from T0..T7  |
              | -> b_reg[j][0]    |
              +-------------------+
 K =  8..15   | rows from T8..T15 |
              | -> b_reg[j][1]    |
              +-------------------+
```

B 在 shared memory 中保持行主序。`.trans` 改变元素进入寄存器的排列，
使同一个寄存器的两个 BF16 来自**同一列、相邻两行**。下图以 `K=0..7`
的子块为例，每格代表这一列的两个 K 元素。下半子块沿用同样的 lane
分工，K 行号加 8。

```text
Col N          0    1    2    3    4    5    6    7
Rows K 0,1     T0   T4   T8   T12  T16  T20  T24  T28
Rows K 2,3     T1   T5   T9   T13  T17  T21  T25  T29
Rows K 4,5     T2   T6   T10  T14  T18  T22  T26  T30
Rows K 6,7     T3   T7   T11  T15  T19  T23  T27  T31
```

沿用 `g = L / 4`、`p = 2 * (L % 4)`，两个寄存器的低位、高位分别为：

| 寄存器槽位      | 两个 BF16 元素               |
| --------------- | ---------------------------- |
| `b_reg[j][0]` | `B[p, g]`、`B[p+1, g]`   |
| `b_reg[j][1]` | `B[p+8, g]`、`B[p+9, g]` |

例如 lane 5 收到 `B[2,1]`、`B[3,1]` 和 `B[10,1]`、`B[11,1]`。整个
warp 拿到 `32 × 2 × 2 = 128` 个 BF16，正好覆盖一个 `16 × 8` fragment。
这个寄存器布局可以直接供 `mma.sync...row.col` 使用。

[NVIDIA `ldmatrix` 说明](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#warp-level-matrix-load-instruction-ldmatrix) · [NVIDIA `m16n8k16` fragment 布局](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16816-float)

### MMA 累加与写回

每个 warp 将 4 个 A fragment 与 4 个 B fragment 配对，执行 16 次 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`。每个 lane 为每个输出子块保留 4 个 FP32 累加值，贯穿整个 K 循环。V0 使用单缓冲，每轮结束的 `__syncthreads()` 保证各 warp 读完后，下一轮才覆盖同一块 shared memory。

所有 K tile 累加完成后，每个 lane 把同一行的相邻两个 FP32 结果用 `__floats2bfloat162_rn()` 转换并打包，分别对当前行和下方第 8 行做一次 32 位写入，结果落在调用方预分配的 `C` 中。

V0 的常规计算路径处理完整 tile，要求 `M` 和 `N` 是 128 的倍数、`K` 是 16 的倍数。launcher 还检查 A、B 的 16 字节对齐和 C 的 4 字节对齐。运行方法见 [BF16 GEMM benchmark](../README.md#benchmark)。

## Kernel V1

[`bf16_gemm_kernel_v1`](mma_bf16_gemm.cu) 沿用 V0 的 `128 × 128 × 16` tile 和 warp 分工，把全局内存到 shared memory 的搬运改为 TMA。launcher 为行主序的 A、B 创建各自的 `CUtensorMap`。每轮由 block 的 0 号线程发出两条 `cp.async.bulk.tensor.2d`，分别把 `128 × 16` 的 A tile 和 `16 × 128` 的 B tile 搬到 128 字节对齐的缓冲区。

全体线程通过同一个 `tma_ready` 等两笔搬运完成，然后用与 V0 相同的 `ldmatrix` 和 `mma.sync` 在寄存器里做 FP32 累加。循环末尾的 `__syncthreads()` 保证各 warp 读完后，下一轮才覆盖 shared memory。Python 入口为 `bf16_gemm_v1(a, b, c)`，完整 tile 要求 `M`、`N` 是 128 的倍数，`K` 是 16 的倍数。

## Kernel V2

[`bf16_gemm_kernel_v2`](mma_bf16_gemm.cu) 把 block tile 扩大到 `128 × 128 × 64`。每轮沿用 V1 的两条 TMA 指令和同一个 barrier，搬入 `128 × 64` 的 A tile 和 `64 × 128` 的 B tile。两块缓冲区合计占用 32 KiB 静态 shared memory。

搬完后，内层循环按 K 偏移 `0、16、32、48` 依次读取四个子块，每个子块沿用 V1 的 `ldmatrix` 和 `mma.m16n8k16`。四个子块共享这一轮搬入的数据，各 warp 读完后只在外层循环末尾同步一次。Python 入口为 `bf16_gemm_v2(a, b, c)`，完整 tile 要求 `M`、`N` 是 128 的倍数，`K` 是 64 的倍数。

## Kernel V3

[`bf16_gemm_kernel_v3`](mma_bf16_gemm.cu) 沿用 V2 的 `128 × 128 × 64` tile 和四次 `K=16` 子块计算，在 shared memory 中放置两套 A、B 缓冲区。每套缓冲区有各自的 `tma_ready`。当各 warp 用 `ldmatrix` 读取当前缓冲区并执行 MMA 时，TMA 可以同时把下一块 A、B 搬到另一个缓冲区。

```text
                 开始         计算 tile 0     计算 tile 1     计算 tile 2
缓冲区 0        搬入 tile 0    读取 tile 0     搬入 tile 2     读取 tile 2
缓冲区 1           空          搬入 tile 1     读取 tile 1        空
```

以三个 K tile 为例，先预取 tile 0。每轮先用当前缓冲区的 `tma_ready.wait()` 等 A、B 搬完，若还有下一块，就发起 TMA 并保存 token，然后计算当前块。轮末的 `__syncthreads()` 等所有 warp 读完，防止后续 TMA 覆盖仍在读取的缓冲区。

两套 A、B 缓冲区共需 64 KiB 动态 shared memory。launcher 用 `cudaFuncSetAttribute()` 开启所需容量，并在 launch 时申请 64 KiB。静态存放的两个 barrier 单独计入每个 block 的用量。以 RTX 5090 为目标时，这个用量只允许一个 V3 block 驻留在同一个 SM，因此双缓冲的收益需要通过实测判断。 [CUDA shared memory 容量与分配规则](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)

Python 入口为 `bf16_gemm_v3(a, b, c)`，结果写入调用方预分配的 `c`。完整 tile 要求 `M`、`N` 是 128 的倍数，`K` 是 64 的倍数。

## Kernel V4

[`bf16_gemm_kernel_v4`](mma_bf16_gemm.cu#L792) 把 block tile 改为 `128 × 64 × 64`，每个 block 用 128 个线程，4 个 warp 各计算一个 `64 × 32` 的输出区域。A、B 继续用 TMA 双缓冲，两套 tile 共占 48 KiB 动态 shared memory。

TMA 加载 A、B 时使用 **128B swizzle**。从 shared memory 到寄存器时，`ldmatrix` 用 tile 内的行号转换列下标 `col ^ ((row & 7) * 8)`，使原本落在同组 bank 的行段分散。Python 入口为 `bf16_gemm_v4(a, b, c)`。V4 到 V7 的完整 tile 要求均为 `M` 是 128 的倍数、`N` 和 `K` 是 64 的倍数。 [TMA 和 swizzle 笔记](../tma_tutorial.md)

## Kernel V5

[`bf16_gemm_kernel_v5`](mma_bf16_gemm.cu#L968) 延续 V4 的 tile 和主循环，将 C 的输出 tile 按 **M 方向 4 行、N 方向 8 列**分组。二维 grid 的 `blockIdx.x` 表示组内位置，`blockIdx.y` 表示组号。组内先遍历 M，同列的 4 个 block 访问同一段 B，同一行的 8 个 block 访问同一段 A。这样安排是为了让相邻 block 更容易通过 L2 复用输入。尾组里超出范围的 block 会直接退出。Python 入口为 `bf16_gemm_v5(a, b, c)`。

## Kernel V6

[`bf16_gemm_kernel_v6`](mma_bf16_gemm.cu#L1157) 沿用 V5 的二维 grid，把分组大小改成模板参数。在同一套 TMA、`ldmatrix` 和 MMA 计算下，可以比较三种分组对 A、B 的复用。后续版本采用 **`8×4`** 作为大矩阵基线。

| 分组（M × N） | Python 入口                    | 组内复用                              |
| -------------- | ------------------------------ | ------------------------------------- |
| `4×4`       | `bf16_gemm_v6_4x4(a, b, c)`  | 每段 A、B 各供 4 个 block 使用        |
| `8×4`       | `bf16_gemm_v6_8x4(a, b, c)`  | 每段 A 供 4 个 block 使用，B 供 8 个  |
| `4×16`      | `bf16_gemm_v6_4x16(a, b, c)` | 每段 A 供 16 个 block 使用，B 供 4 个 |

## Kernel V7

V7 的两个版本都沿用 V6 `8×4` 的 TMA 双缓冲、`ldmatrix` 和 MMA 主循环。K 循环结束后，复用已读完的 `a_smem[0]` 存放 16 KiB 的 C tile。每个 warp 将 FP32 累加值转成 BF16，再用 `stmatrix.m8n8.x4` 将相邻两个 `16×8` fragment 写入采用 128B swizzle 的 shared memory。

- [`v7_stg128_gcmem`](mma_bf16_gemm.cu#L1355) 在 block 同步后，让每个线程用 `ld.shared.v4.b32` 读出 8 个连续 BF16，再用 `st.global.v4.b32` 写入行主序的 C。后者编译为 `STG.E.128`，每线程每次写 16 字节。
- [`v7_tma_gcmem`](mma_bf16_gemm.cu#L1606) 为 C 创建 128B swizzle 的 tensor map。各线程执行 proxy fence 和 block 同步后，线程 0 使用 TMA 写回整块 C，再用 `commit_group` 和 `wait_group 0` 等待完成。 [TMA 写回步骤](../tma_tutorial.md#3-c-的-tma-写回)

Python 入口为 `bf16_gemm_v7_stg128_gcmem(a, b, c)` 和 `bf16_gemm_v7_tma_gcmem(a, b, c)`。调用方预分配的 C 需要 16 字节对齐。`--kernel v7` 选择 128-bit store 版，`--kernel v7_tma_gcmem` 可单独测试 TMA 写回版。
