# BF16 GEMM 中的 TMA

TMA（Tensor Memory Accelerator）根据 tensor map 异步搬运多维 tile。[V7 kernel](mma/mma_bf16_gemm.cu#L1348) 使用 TMA 搬入 A、B，每个 block 负责一个 `128×64` 的 C tile，K 维每轮推进 64 个元素。V7 用 128-bit global store 写回 C。下面的示例展示如何把同一形状的 C tile 改用 TMA 写回。

```text
全局内存 A、B ── TMA load ──► shared memory ── ldmatrix ──► warp 寄存器
                                                               │ MMA
全局内存 C    ◄── TMA store ── shared memory ◄── stmatrix ── FP32 累加器转 BF16
```

## 1. 先在 launcher 创建 tensor map

Tensor map 描述全局矩阵的基地址、形状、行跨度，以及每次搬运的 tile 形状和 shared memory swizzle。矩阵用行主序存储，所以约定 **连续的列维度在前，行维度在后**。下面的 A、B、C 是全局内存中的数据指针。 [项目里的 descriptor 构造函数](mma/mma_bf16_gemm.cu#L122)

```cpp
const auto a_map = make_tensor_map_swizzle_128B(A, K, M, BK, BM);
const auto b_map = make_tensor_map_swizzle_128B(B, N, K, BN, BK);
const auto c_map = make_tensor_map_swizzle_128B(C, N, M, BN, BM);
```

| 矩阵 | 全局形状（行 × 列） | descriptor 中的 `box_dims`（列, 行） | 每次搬运的全局起点（列, 行） |
| --- | --- | --- | --- |
| A | `M×K` | `{BK, BM}` | `{k0, m0}` |
| B | `K×N` | `{BN, BK}` | `{n0, k0}` |
| C | `M×N` | `{BN, BM}` | `{n0, m0}` |

例如 C 的 `global_dims` 是 `{N, M}`，行跨度是 `N * sizeof(at::BFloat16)` 字节，`box_dims` 是 `{64, 128}`。launcher 先检查整 tile 形状和三个全局数据指针的 16B 对齐。kernel 以 `const __grid_constant__ CUtensorMap` 接收每个 descriptor。内联 PTX 使用 `"l"(&c_map)` 传 descriptor 的 64 位地址，使用 `"r"` 传两个有符号 32 位坐标和经 `__cvta_generic_to_shared` 转换后的 32 位 shared 地址。 [NVIDIA TMA tensor map 和对齐要求](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#using-tma-to-transfer-multi-dimensional-arrays)

## 2. A、B 加载用 `mbarrier`

PTX 的内存空间顺序是 **目的地、来源**。A、B 加载的目的地是 shared memory，来源是 global memory。单个线程发起两次搬运，两次都关联当前 stage 的同一个 barrier。

```ptx
cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [a_dst], [a_map_addr, {k0, m0}], [bar_addr];

cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes
    [b_dst], [b_map_addr, {n0, k0}], [bar_addr];
```

1. `tid == 0` 初始化 stage 的 barrier，预计整个 block 都要参与。初始化之后执行 `fence_proxy_async(space_shared)`，让 TMA 能看到 barrier 的初始状态。随后整个 block 执行 `__syncthreads()`。
2. `tid == 0` 发出两条 TMA load，再用 `barrier_arrive_tx(ready, 1, tile_bytes)` 登记自己到达，并登记这一轮要等的字节数。V7 每轮 A 是 16 KiB，B 是 8 KiB，共 **24 KiB**。其他线程只调用 `ready.arrive()`。`arrive` 可以在数据仍在搬运时返回。
3. 各线程用本轮的 token 调用 `ready.wait(std::move(token))`。这轮要等**所有线程都到达、A 和 B 都搬完**。通过后各 warp 才能用 `ldmatrix` 读取当前 stage。双缓冲里还要保证所有 warp 读完旧 stage，才能把它交给下一次 TMA load 覆盖。

`arrive` 记录当前线程到了这一轮的会合点。token 标识它到达的是哪一轮。真正等待结果的是 `wait`。 [V7 的加载和等待逻辑](mma/mma_bf16_gemm.cu#L1403) · [NVIDIA 的多维 TMA 加载示例](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#using-tma-to-transfer-multi-dimensional-arrays)

## 3. C 的 TMA 写回示例

K 主循环结束后，可以复用已读完的 16 KiB `a_smem[0]` 来存放 C tile。每个 warp 把 FP32 累加值成对转成 BF16，用 `stmatrix.sync.aligned.m8n8.x4.shared.b16` 把两个相邻的 `16×8` fragment 写入 shared memory。这一步沿用 V7 的重排，随后可以按下面的流程发出 TMA store。 [V7 的 C 重排代码](mma/mma_bf16_gemm.cu#L1516)

1. 所有执行了 `stmatrix` 的线程先调用 `fence_proxy_async(space_shared)`，让普通 shared store 对 TMA 可见。然后整个 block 用 `__syncthreads()` 会合，确保发起线程等到其他 warp 都写完。
2. `tid == 0` 发出二维 TMA store。shared memory 是来源，global memory 是目的地。目标操作数包含 `c_map` 的地址和 `{n0, m0}`。源 shared memory 地址放在独立的一对方括号里。
3. 同一个线程调用 `cp.async.bulk.commit_group` 提交本次 store，再用 `cp.async.bulk.wait_group 0` 等待写回完成。这条 store 通过线程自己的 bulk group 跟踪完成，不传 barrier 地址。

```ptx
cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group
    [c_map_addr, {n0, m0}], [c_src];
cp.async.bulk.commit_group;
cp.async.bulk.wait_group 0;
```

加载的 **barrier wait** 决定各 warp 何时可以读 shared memory。写回前的 **proxy fence 加 block 同步** 决定 TMA 何时可以读 shared memory。写回后的 **bulk group wait** 决定发起线程何时可以确认传输完成。 [NVIDIA 的多维 TMA 写回示例](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#using-tma-to-transfer-multi-dimensional-arrays)

## 4. 128B swizzle 要与读写地址配对

示例中的 A、B、C shared tile 每行都是 64 个 BF16，正好 128B。每行分成八段，每段 16B。在 tile 起点按 1024B 对齐时，可以用下面的公式算行内的物理列位置。

```cpp
const auto physical_col = logical_col ^ ((row & 7) * 8);
```

- **A、B 加载时**，TMA 根据 descriptor 把数据排列到 swizzled shared memory，`ldmatrix` 根据上式寻找每段数据的地址。
- **C 写回时**，`stmatrix` 先按上式把结果放到 swizzled shared memory，TMA 再根据同样使用 128B swizzle 的 `c_map` 恢复顺序，让全局 C 保持行主序。

以 C 为例，128B 的行跨度会让相邻行的同一列段落在同一组 shared memory bank。XOR 把连续八行对应的 16B 段分散到八组 bank，每段内部的八个 BF16 仍然连续。 [NVIDIA 的 128B swizzle 示例](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#tma-swizzle)
