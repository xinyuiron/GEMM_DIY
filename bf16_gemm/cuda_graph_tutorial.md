# CUDA Graph 入门

CUDA Graph 适合反复提交同一组 CUDA 操作，例如用固定尺寸的 A、B、C 重复测量 BF16 GEMM。PyTorch 用 `torch.cuda.graph()` 捕获工作，用 `graph.replay()` 提交已经捕获的工作。

## 捕获、实例化与重放

CUDA Graph 是一张有向无环图。节点可以是 kernel 启动、内存复制等操作，边表示依赖关系。下面的例子在同一条 stream 上提交两个 kernel，第二个 kernel 等第一个完成后再读取它的输出。 [NVIDIA CUDA Graphs 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)

```text
GPU 工作：x ──► [mul: tmp = x × 2] ──► [add: y = tmp + 1]

普通执行：CPU 每轮调用 mul 和 add，分别提交 CUDA 工作
捕获阶段：CPU 调用 mul 和 add，CUDA 记录节点、参数和依赖
重放阶段：CPU 调用一次 graph.replay()，CUDA 提交整张图
```

1. **捕获。** `with torch.cuda.graph(graph, stream=stream):` 内的 Python 代码会执行。算子提交的 CUDA 工作被记录成图节点，此时还没有执行这些节点。对 kernel 节点，CUDA 会记录 kernel、启动配置和参数，其中张量参数对应设备内存地址。
2. **实例化。** 退出 `with` 时，默认构造的 `torch.cuda.CUDAGraph()` 会完成捕获并生成可执行图。CUDA 在这个阶段验证图并提前完成部分启动准备。
3. **重放。** `graph.replay()` 将可执行图异步提交到当前 CUDA stream。CUDA 按图中的依赖执行节点，CPU 每轮只需提交一次图。对一组耗时很短的 kernel，这能减少逐个提交带来的 CPU 开销和 GPU 等待。 [PyTorch CUDA Graph 说明](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs)

## 示例一：用同一张图计算两组输入

下面的代码可以直接在支持 CUDA 的 PyTorch 环境里运行。分配、预热、捕获、输入更新和重放都在同一条独立 stream 上，因此每次 `copy_()` 都排在对应的重放之前。

```python
import torch

stream = torch.cuda.Stream()
graph = torch.cuda.CUDAGraph()

with torch.cuda.stream(stream):
    x = torch.zeros(4, device=stream.device)
    tmp = torch.empty_like(x)
    y = torch.empty_like(x)

    # 在捕获前预热，完成算子首次执行所需的准备工作。
    for _ in range(3):
        torch.mul(x, 2, out=tmp)
        torch.add(tmp, 1, out=y)

    with torch.cuda.graph(graph, stream=stream):
        torch.mul(x, 2, out=tmp)
        torch.add(tmp, 1, out=y)

    for value in (3, 4):
        new_x = torch.full_like(x, value)
        x.copy_(new_x)
        graph.replay()
        # 在 capture 之外读取结果。tolist() 会等待所需的 CUDA 工作完成。
        result = y.tolist()
        assert result == [value * 2 + 1] * 4
        print(result)
```

输出依次为 `[7.0, 7.0, 7.0, 7.0]` 和 `[9.0, 9.0, 9.0, 9.0]`。

- **固定地址，更新内容。** `x.copy_(new_x)` 把数据写入捕获时使用的输入缓冲区。`x = new_x` 只会更新 Python 变量绑定，图里的设备指针仍指向原缓冲区。重放期间保留 `x`、`tmp`、`y` 的引用。切换形状、布局或缓冲区时，这种用法需要重新捕获。
- **注意输出覆盖。** 每轮重放都写同一个 `y`。如果需要在 GPU 上保留某一轮的结果，可以在下一次重放前用 `y.clone()` 保存。
- **注意同步位置。** 把 `.item()`、`.tolist()` 等需要 CPU 等待 GPU 的操作放在捕获范围外。若更新输入和重放使用不同的 stream，让重放所在的 stream 通过 `wait_stream()` 或 CUDA Event 等待输入就绪。 [PyTorch 捕获约束与多 stream 用法](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs)

## 示例二：测量一批 GEMM 的平均 GPU 耗时

下面是一个独立可运行的计时示例。一张图捕获 100 次 BF16 GEMM，每次重放都执行这 100 次。CUDA Event 记录同一条 stream 上重放前后的时间，除以 100 就得到每次 GEMM 的平均耗时。 [PyTorch CUDA Event 文档](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.Event.html)

```python
from statistics import median

import torch

iterations = 100
samples = 7
stream = torch.cuda.Stream()
graph = torch.cuda.CUDAGraph()
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

with torch.cuda.stream(stream):
    a = torch.randn((512, 512), device=stream.device, dtype=torch.bfloat16)
    b = torch.randn_like(a)
    c = torch.empty_like(a)

    for _ in range(5):
        torch.mm(a, b, out=c)

    with torch.cuda.graph(graph, stream=stream):
        for _ in range(iterations):
            torch.mm(a, b, out=c)

    # 首次重放和正确性验证放在计时区间外。
    c.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(c, a @ b)

    times_ms = []
    for _ in range(samples):
        start.record(stream)
        graph.replay()
        end.record(stream)
        end.synchronize()
        times_ms.append(start.elapsed_time(end))

latency_us = median(times_ms) * 1_000 / iterations
print(f"{latency_us:.3f} µs/GEMM")
```

`end.synchronize()` 让 CPU 等到结束事件完成，再读取两个事件之间的 GPU 时间。最终结果是每轮重放内的单次 GEMM 平均耗时，再对多轮取中位数。如果想测 Python 发起一次普通调用到 GPU 完成的总延迟，可以先排空该 stream，再用 `time.perf_counter()` 计量一次普通调用和随后的 `stream.synchronize()`。

## 对照项目的 BF16 GEMM benchmark

项目的 `benchmark()` 用同样的方式测量 `torch.matmul`、`bf16_gemm_cublas` 和 `bf16_gemm_v0`。每种实现都使用预先分配的 `a`、`b`、`c`，分别预热、捕获、校验和计时。进入 `bf16_gemm/` 后，可以运行下面的命令。 [benchmark 源码](./__init__.py)

```bash
python __init__.py --shape 2048 2048 2048 --warmup 20 --iterations 100 --samples 7
```

如果 V1 的 launcher 在启动 kernel 前调用 `cuTensorMapEncodeTiled` 为 A 和 B 创建 TMA descriptor，并按值传给 kernel，计时边界如下。 [V1 CUDA 源码](./mma/mma_bf16_gemm.cu)

| 阶段 | CPU 上的 descriptor 编码 | GPU 上的 V1 kernel |
| --- | --- | --- |
| 普通预热 | 每次调用 launcher 时执行 | 执行 |
| 捕获 | 每次调用 launcher 时执行，descriptor 随 kernel 参数被记录 | 记录节点 |
| 计时重放 | 复用记录的 descriptor | 执行，包含 TMA 搬运、同步、MMA 和 C 写回 |

因此，这个 benchmark 的 `µs/GEMM` 反映重放期间的 GPU 工作，`cuTensorMapEncodeTiled` 的 CPU 开销发生在区间外。若只用 `copy_()` 更新 A、B 的内容，且地址、形状、步长均相同，已有 descriptor 仍可复用。若切换了 A、B 的缓冲区地址，就要重新编码 descriptor，并重新捕获这张图。
