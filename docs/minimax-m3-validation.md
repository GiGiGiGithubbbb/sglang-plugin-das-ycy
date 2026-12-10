# MiniMax-M3 非 PD 验证

> 用途：复现 MiniMax-M3 分批迁入后的组件与组合验收，固定实际源码、provider 和初始化条件。PD 部署不在本轮范围。

## 版本与范围

official 固定为 `baa9befa381511cd4d56f83980951e5a45fffc6d`。
plugin 功能基点为 `84d150a1ffd2e4659d76dd98f4e5391d0730507e`，
adapter 功能基点为 `a47cc5e58ac4db1e8c022b11f20269d2ad607aa3`。
本轮验证修复使用新的分支，不改写已发布的分批提交。

CPU 接线、设备数值、变输入 Graph、完整服务与性能分别记录。
组件结果不作为整模精度或服务性能结果；迁入前性能不作为当前分支结果。

## 使用 hcu-plugin-dev 验证

输入：上述三个源码目录、兼容 FlashMLA 的解包目录、固定来源参考树与空闲 HCU。
在与 Torch/DTK 匹配的 Python 中执行；使用 `-S` 防止解释器启动阶段提前加载其他安装态 adapter。
`PLUGIN_ROOT`、`ADAPTER_ROOT`、`OFFICIAL_PYTHON`、`FLASHMLA_PYTHON`、`REFERENCE_ROOT`
由执行环境显式提供，不写入共享脚本。

```bash
HCU_ADAPTER_HOST=none python3 -S "$PLUGIN_ROOT/tools/run_minimax_tests.py" \
  --official-python "$OFFICIAL_PYTHON" \
  --adapter-root "$ADAPTER_ROOT" \
  --flashmla-python "$FLASHMLA_PYTHON" \
  --metadata-site "$VALIDATION_SITE" \
  --reference-root "$REFERENCE_ROOT" \
  minimax_fp8_gpu
```

对每个 GPU 测试模块使用独立进程，保留退出状态和完整日志。
入口设置与服务一致的 LightOp/Channel-FP8 条件，拒绝显式关闭这些条件的验收；
在模块导入前注册 typed env，并检查实际 adapter/plugin/official 模块来源。
FlashMLA 预检要求 `flash_mla_sparse_fwd` 和 `msa128_expand_block_indexes`，
日志记录 provider 的 Python/native 文件摘要；缺少目录或接口直接失败。
其他执行配置通过环境传入，入口不会安装包或修改容器全局配置。

容器保留其他版本的安装态 metadata 时，从本次源码构建 wheel，使用
`pip install --no-deps --target "$VALIDATION_SITE" ...` 安装到隔离目录，
通过 `--metadata-site "$VALIDATION_SITE"` 指定。不能让旧 distribution 的
entry point 指向当前源码里已退役的函数，也不能伪造函数补齐旧 metadata。
diffusion 消费者测试使用 official 支持的
`SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cuda`，选择与 adapter 一致的 CUDA 平台语义；
设备仍为真实 HIP，不据此声明 diffusion 模型部署通过。

本机使用的兼容 wheel：
`flash_mla-1.2.0+das.opt0.dtk2610-cp312-cp312-linux_x86_64.whl`，
SHA256 `75f3f07937a3b8a8329a2f59db209e2e52310d66425fc2c4a0cf83493a4137f8`。
wheel 为外部依赖，不随 plugin/adapter 提交交付；解包目录须来自该固定产物。

GPU 模块：`minimax_fp8_gpu`、`minimax_speculative_gpu`、
`minimax_prefill_indexer_gpu`、`minimax_flash_mla_prefill_gpu`、
`minimax_fp8_kv_store_gpu`、`minimax_verify_shared_gpu`、
`minimax_verify_page128_gpu`、`minimax_draft_window_gpu`、
`minimax_router_gemv_gpu`、`minimax_fused_qkv_gpu`、`minimax_qknorm_route_gpu`。
`-k` 可选取单个测试，未选中测试时拒绝成功退出。

完整单元测试包含在导入期使用 GPU/provider 的模块，应在 GPU 可见的环境执行：

```bash
HCU_ADAPTER_HOST=none python3 -S "$PLUGIN_ROOT/tools/run_minimax_tests.py" \
  --official-python "$OFFICIAL_PYTHON" \
  --adapter-root "$ADAPTER_ROOT" \
  --flashmla-python "$FLASHMLA_PYTHON" \
  --metadata-site "$VALIDATION_SITE" \
  --reference-root "$REFERENCE_ROOT" --unit
```

这条 lane 不声明为纯 CPU 测试。外部 GPU 可见性只过滤一次：例如物理卡 1
通过 `ROCR_VISIBLE_DEVICES=1 HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0`
暴露为逻辑卡 0，不能将物理索引在两层重复过滤。

本次 gfx938 环境为测试进程显式设置 `HCC_AMDGPU_TARGET=gfx938`。
DTK 编译助手启动 Python 版 ninja 包装器时会再次触发解释器初始化；本次在任务
私有 `PATH` 中使用直接执行同一 ninja 包原生二进制的 launcher，避免递归 bootstrap。
未替换系统 ninja，也未修改容器的全局包。其他设备须使用其实际编译目标。

## 修复与参考边界

- public FP8 测试验证公开返回类型、scale 和变输入 Graph，移除已退役的私有包装标记假设。
- Top1 在独立 stream 预热后 capture，保留 hidden、token 与 position 的回放断言。
- GPU 模块导入和直接执行均注册 typed env，避免只在 `__main__` 中初始化。
- BF16 对拍保留 official 参考算法，将测试参考的 Triton schedule 限定为
  `num_warps=4, num_stages=1, use_tma=False`，作用域退出后恢复 autotuner 的配置列表与缓存。
  当前 DTK 上默认多阶段参考编译失败，单独关闭 TMA 也失败；这次只修正
  测试参考的编译条件，不声明修复生产路径默认 autotuning。
  FlashMLA 输出同时与独立 dense oracle 对照，另验证 BF16 变 Q Graph；
  数值门槛保持不变。
- diffusion 的 `current_platform` 在 official 中存在。此前失败由容器残留
  distribution entry point 指向已退役的 adapter 函数触发；用当前候选 wheel
  metadata 和 official 平台覆盖配置验证，避免误归因为 API 缺失。

## 验证记录

### 2026-12-10 最新 release 组合候选

plugin 以 `0e6cbbfa6f23a9a974988ec1116707a3779787b2` 为基点合并原非 PD
02–09 批次，验证期间同步到
`112419012d06cd39e954c79290c5e2cb3563df21`；配套 adapter 从
`8c161ec046c886d4a977d62e874a71141a7ea0a4` 建立并同步到
`8ee781160ec2036aab3be2bb0d16442fb01a0b58`。PD draft 不在范围内。
最终检查为 L0 通过、964/964 Hook 应用、
11 个设备模块 21 项通过、prefill sync CPU 7 项和四进程 Gloo 通过。

最终完整 unittest 为 528 项、4 errors、16 skipped；四项错误集合与同步前
相同，并在干净 plugin 基点定向复现。当前 official 树的 multimodal platforms 未导出
`current_platform`，因此相关错误仍按现状披露；下方 2026-12-07 记录属于旧
组合的历史结果。此次没有重跑整模生成、准确率或性能，不能把历史服务数据
转授给最新组合分支。

2026-12-07，nmz26，既有 `sglang_0.5.22_ycy_minimaxm3`，Python 3.12。
本轮日志与结果在外部执行证据目录保存，原失败与修正后的执行分别保留。

当前组件结果：完整单元测试 400 项、14 skipped、无错误；上述 11 个设备模块
合计 21 项通过；routing CPU 7 项通过；official loader 实际应用 852/852 Hook，
错误 0。完整单元测试的 skipped 项没有据此获得 GPU/部署结论。

扩展 adapter 门禁仍需单列：通用 W8A8 INT8 MoE 的 `[33-2]` 用例在候选组合
与纯 upstream adapter 基点均出现相同超限（1/4224 元素，绝对误差
0.0224609375，门槛 0.02）。未改变该阈值，也未归为本轮 M3 新增回归。
通用 FP8 Linear 则在 official `torch._scaled_mm` 的 Graph capture 阶段卡住；
完全不加载 adapter/plugin 的 Torch 最小程序在相同 dtype/shape/output dtype
与 side-stream 预热后仍报 hipBLASLt capture error。该依赖问题与 M3 已验证的
LightOp 组件路径分别记录，不能把组件通过写成 adapter 全门通过。

扩展门禁的最终范围如下；统计含 skip，不能只取 passed 数量作为结论。

| 检查 | 实际结果 | 结论与边界 |
|---|---|---|
| adapter kernels remainder | 612 passed / 158 skipped / 16 failed / 6 deselected / 2 xfailed | 16 项失败均在 upstream adapter 基点定向复现；6 个通用 FP8 Linear 因上述 capture 卡住单列 |
| adapter CPU / bridge / vendor | 1141 passed / 487 skipped / 19 failed / 1 deselected | 19 含 4 个失败 subtest，均有基点复验；本轮 native extend 新增的 WARNING 已改为 INFO |
| adapter ops | RoPE、RMSNorm、BF16 GEMM、公开 Graph、allreduce gate 通过；FA 53 skipped | kernels 未通过，整条 ops 未通过 |
| 两仓 L0 | 通过 | 结构与文档检查，不代表设备全门通过 |

kernels 的其他失败为 2 个 GDN 缺少 cutlass、10 个 diffusion 快路径断言、
1 个 per-token FP8 dtype ABI、2 个 sampling 返回 dtype 断言。
CPU/bridge/vendor 的基点失败涉及 diffusion、HiCache native op/空传输 subtest、
8 个 QSA vendor 用例及启动日志分类。日志分类仍有 2 个原有 WARNING，
本轮新增项已消除；未修改无关功能或放宽测试阈值。

正式数据集模型准确率、BF16 整模、EAGLE3 整模和 PD 均未在本轮执行。
上述基点失败与独立依赖限制仍需在后续上游 PR 中披露，完整 adapter 门禁未通过。

## FP8 IFB 整模与性能

同日使用 Channel FP8 W8A8 模型，TP8 / attention DP8 / EP8 / CP1，FP8 KV、
page64，无 speculative。启用 full decode Graph，prefill Graph 为 disabled；
native extend、LightOp Channel-FP8、legacy M3 DeepEP 和 stack1 QKnorm/KV 路由启用。
实际 CLI 的 chunked prefill 16384 经 official DP 规则归一化为每份 2048，
max prefill tokens 为 16384。8 个 rank 完成 batch size `[1, 2, 3, 4, 8, 16]` 捕获。

三组完整回答匹配预期且正常 stop。性能各执行三轮，缓存前缀目标 16384 token，
按 DP rank 固定路由；warmup 与前缀预填不计入表中性能。

| 场景 | 每轮测量条件 | 三轮吞吐（token/s） | 三轮平均 TTFT（ms） |
|---|---|---|---|
| Prefill | 缓存 16K + 新增 4096，输出 1，C1，4 请求 | 2171.33 / 2170.44 / 2168.86 | 1886.03 / 1886.92 / 1888.23 |
| Decode | 缓存 16K，输出 512，C4，16 请求 | 103.12 / 103.16 / 102.88 | 469.24 / 474.48 / 472.05 |

Prefill 吞吐为新增输入 token 数除以测量墙钟时间；decode 使用 benchmark 的
`decode_output_tps_total`（扣除每请求首 token，窗口扣除首个 TTFT）。
decode 每用户平均为 26.21–26.29 token/s。Prefill 每轮另有 1 个 warmup，
decode 每轮另有 4 个；60 个测量请求、15 个 warmup 均成功。
Prefill 缓存最小命中 16384，decode 为 16320，符合 page64 容差。

decode 测试前后跨 rank 指标增量为 `decode_cuda_graph=30645`、`decode_none=15`，
计数包含 seed/warmup，属于 forward 次数，不是输出 token 数。该证据确认实际使用
Graph，不据此声称所有 forward 均走 Graph。服务前后生产源码与 wheel 摘要一致；
服务已停止，端口关闭，8 卡均回到 0% 使用率和 2 MiB 显存占用。
该性能仅适用于上述并发与缓存条件，不代表完整模型准确率。

相关入口：[开发 Skill](../skills/hcu-plugin-dev/SKILL.md)、
[测试契约](../skills/hcu-plugin-dev/references/test-contract.md)、
[开发迁移记录](hcu-sglang-development.md)。
