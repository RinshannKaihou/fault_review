# 框架外盲区

这里的失败**没有可分析的训练步或前向**，或检测器原理上全盲。不要把它们硬塞进 `HW`/`LOSS` 充条数。

## B.1 编排层假活

调度器显示 Running、GPU util > 0，step 不涨（卡在数据加载或集体通信）。见 `OBS.03`。隐藏态 / loss 探针没有新样本。

## B.2 单模型自参照看不见的带毒 ckpt

`HW.05`：发布权重已经是被 SDC 烤过的自洽流形。没有干净参照 ckpt，geometric / 谱 / loss 都说「正常」。这是训练编目对推理监控的主要输入。

## B.3 监控文件存在但为空

`OBS.01` / `OBS.02`。任何基于 JSONL 的检测器都没有输入。

## B.4 RL 里 KL 探针的符号抵消

`RL-KL.01`：K1 有符号，TIM 已经在扭曲目标时探针仍可贴零。不是「没故障」，是选错了观测。

## B.5 与推理目录的职责切分

| 盲区 | 不写进训练主编目的原因 |
|---|---|
| PD 分离健康检查绿、控制路径死 | 推理 serving，见推理附录 C.6 |
| 采样层 / 解码循环 post-forward | 推理结构性盲点 |
| 纯推理 KV 串扰 | 推理 `K*` / §8 |

训推 logprob 不一致（TIM）**要写在训练目录** `RL-RO`：它改的是 RL 目标，不是某个用户请求的 serving 输出。

## B.6 msprobe 精度对拍把反号 Inf 归一化成相同值

`Ascend/msprobe #655` + 修复 [!1123](https://gitcode.com/Ascend/msprobe/merge_requests/1123)（open）：`handle_inf_nan()` 只检查 Inf/NaN 位置，+Inf 与 -Inf 位置匹配时双双替换为 0——**正负无穷符号相反本应判不一致，对拍却显示一致**（CPU 复现：actual=[1,inf] vs expected=[1,-inf] 返回 `(False,'')` 且两输入都被改成 [1,0]）。精度对拍工具把「符号翻转级」的数值分歧归一化成相等，训练侧 NPU/CPU 对比的绿灯可能来自工具缺陷而非模型一致。观测/评测工具假一致，按口径记盲区不占故障条目；修复 PR 要求在归一化前先拒绝符号不匹配的 Inf。

2026-10-27 回访：上游给出第二版修复 [!1125](https://gitcode.com/Ascend/msprobe/merge_requests/1125)（open，2026-10-26）——改为分别用 isposinf/isneginf 校验正负无穷位置、全部通过后才置 0，任一不匹配返回 'Nan' 由上层报错，并同步更新报错文案；与 !1123 并行未合入。

## B.7 mssanitizer UB 检测以物理上限 248KB 为界，漏检 SIMT DCache 越界

`Ascend/mssanitizer #239`（open，2026-10-27，A5 + CANN 9.3.0 weekly）：SIMT VF 内 UB 越界场景（官方示例 cann/asc-devkit examples/05_simd_simt_hybrid/01_trouble_shooting/simd_simt_ub_usage_limit）实测工具未能检出。工具助手分析：A5 的 UB 检测方案以物理内存上限 248KB（256KB−8KB 预留）为有效范围；但混合场景下 SIMT 需要用到 DCache（GM 的缓存），越界到 DCache 属非法行为、被踩踏后造成难以定位的精度问题——检测边界按物理 UB 上限划，覆盖不了 DCache 区。观测/检测工具漏检面按口径记盲区不占故障条目；同工具同日新增 `--error-exitcode` 选项（!434，open）支持按检出结果返回退出码。

## B.8 msprobe nan_check 落盘 tensor 命名错位（调用次数与参数序号）

`Ascend/msprobe #676` / `#677`（open，2026-11-07/08，msprobe 26.0.0 e7bc732，vllm 0.30.0+empty + vllm_ascend 0.19.1rc2）：nan_check 的 is_nan 模式在 api 输出含 NaN 时落盘 tensor 文件，但命名与真实调用错位——#676：落盘文件名中的 `{API调用次数}` 从 0 重新计数，`Torch.vllm.all_reduce.2.forward` 的 dump data_name 指向的 pt 文件看起来属于 `all_reduce.0`；#677：图模式命名格式变成 `{api_type}.{api_name}.{input/output}.{参数序号}{API调用次数}`（与 tensor 场景字段序不一致），且 output 命名少一位 `{参数序号}`（如 `Torch.vllm.all_reduce.output.0.pt` 无调用序号）。NaN 取证时按文件名对回 API/轮次会定位到错误的调用点，污染「哪一层先出 NaN」的结论。观测工具落盘命名缺陷按口径记盲区不占故障条目。

## B.9 mssanitizer 检测流程缺陷：MC2 保护区初始化/IPC 边界与 fixpipe quantPre 误报

`Ascend/mssanitizer #251`（closed，2026-11-09）：MC2 检测的保护区初始化、IPC 资源边界及 ELF 加载处理流程存在问题（正文未展开机制细节）。`#252`（closed，2026-11-09，A5）：fixpipe quantPre 位宽解码漏配导致**误报**——检测器把合法的 fixpipe 量化前置操作报为越界/异常。两类都是检测工具自身缺陷：#252 假阳性会侵蚀告警可信度（狼来了效应），#251 流程缺陷可能漏检；正文均为标题级、修复已闭环（closed），按口径记盲区跟踪，不转述为模型计算已损坏。

## B.10 CANN runtime mstx 打点通道静默全失效（版本组合回归）

`cann/runtime #1359`（2026-11-10，open）：合入 PR !6030（msproftx 资源命名）后的 runtime 配未适配的旧 mstx 客户端时，`mstxRangeStartA` 全部返回 0（MSTX_INVALID_RANGE_ID）、`host/data/` 不落 tx 原始数据、runtime 侧无任何报错日志。代码级根因：mstx 客户端对 `InitInjectionMstx` 结果全有或全无——失败即把 mark/range 指针全部置 0 并钉 FAILED；profapi 侧 `GetModuleTableFunc` 按对端枚举上限遍历、未知模块（CORE_MEM）走 default 判 MSTX_FAIL，触发全清空。修复 !6213（merged，按本仓实现清单遍历注册表）。profiling 打点整体无数据且无告警属观测通道静默失明，按口径记盲区不占故障条目。

## B.11 torchair eager-override 对融合 kernel 喂零，精度对拍失去意义

`Ascend/torchair !3823`（open，2026-10-09，基于 #3816）：AscendC 后端复用 inductor lowering 后，融合 kernel 的 aten 子图只能在 codegen 期用启发式从 `IR.origins` + `read_writes` 事后重建；`aggregate_origins` 跨 kernel 累积未 realize 输入、`origin_node` 多为 None 时退化为 `origins[0]` 猜测、matmul→epilogue 的寄存器内传递对 `read_writes` 不可见。`TORCHINDUCTOR_ASCENDC_EAGER_OVERRIDE` 还原不出的 fragment 输入会 `fabricate`（喂零），`eager_fn` 拿零当真实张量重放——精度对拍显示一致，但参考语义已错。PR 用 `traced_graph` 在 lowering 期记录精确 aten 子图，把“事后启发式”换成“编译期记录”。观测/验证工具假一致，按口径记盲区不占故障条目。

## B.12 算子仓内部单测参考脚本（golden / UT）与 msprobe 对拍溢出假绿

`cann/ops-nn #8064`（`tests/assets/golden.py` 标量 `IndexError` 与广播除数错，原 `TRN-0613`）、`foreach log` 族 UT 漏校验（原 `TRN-0600`）以及 `Ascend/msprobe` Cosine 比对大数溢出/`nan_check` 反向落盘方向错（原 `TRN-0576`、`TRN-0628`）：均为测试资产或离线诊断工具自身缺陷，模型训练前反向计算本身未受损，统一归入盲区记录（原条目已 `retired`）。另 `cann/runtime #1357`（`aicpu_sched` 死 worker 致同步挂死，原 `TRN-0713`）并入 `B.1` 编排层假活。

2026-11-29 同族新增：`cann/ops-nn` 的 CrossEntropyLoss UT verifier 接受出参元素数不匹配（[#10491](https://gitcode.com/cann/ops-nn/issues/10491)，open）、Logit/LogitGrad/SquaredRelu/Heaviside 内核测试对不一致输出仍报通过（[#9356](https://gitcode.com/cann/ops-nn/issues/9356)、[#9357](https://gitcode.com/cann/ops-nn/issues/9357)、[#9354](https://gitcode.com/cann/ops-nn/issues/9354)、[#9353](https://gitcode.com/cann/ops-nn/issues/9353)，closed）、L2Loss 比较脚本忽略不匹配文件并把空数据判通过（[#10194](https://gitcode.com/cann/ops-nn/issues/10194)，open）；`cann/ops-transformer` 的 FlashAttn compare_two_way 把全 NaN/Inf 输出判为精度通过（[#8969](https://gitcode.com/cann/ops-transformer/issues/8969)，open，A2 已复现）、QuantAllReduce 精度检查接受同时截断的 CPU/设备结果文件（[#6064](https://gitcode.com/cann/ops-transformer/issues/6064)，closed）、RecurrentGatedDeltaRule TTK 比较器把少量 NaN/Inf 判通过（[#6066](https://gitcode.com/cann/ops-transformer/issues/6066)，open）。这些是算子仓自测/对拍器的假绿：kernel 已算出错值而测试仍 PASS，训练侧若依赖这些用例做回归会漏掉真实数值缺陷。按口径记盲区，不占故障条目。

2026-12-04 同族新增：`cann/ops-nn` 的 `aclnnRmsNormGrad` TTK 执行器用 cpu/gpu 参考计算多维 gamma 的 dgamma/dx 时结果错误（[#11894](https://gitcode.com/cann/ops-nn/issues/11894)，open）；`cann/ops-transformer` 的 `flash_attn` golden 对 sink 的 LSE padding 处理与算子契约不一致（[#9282](https://gitcode.com/cann/ops-transformer/issues/9282)，closed）。两者都是参考/对拍资产与算子契约分叉，不能作为 kernel 正确性的证据。

2026-12-05 同族新增：`cann/ops-nn` 的 `RmsNormGrad` golden.py 缺 ACLNN/E2E 注册键，整条精度比对不可用（[#11996](https://gitcode.com/cann/ops-nn/issues/11996)，closed，!18760）；`cann/ops-transformer` 的 sparse 系列 CPU golden 与 A5 kernel 行为不一致，且 TTK replay 路径依赖输入阶段快照（[#9371](https://gitcode.com/cann/ops-transformer/issues/9371) / [#9372](https://gitcode.com/cann/ops-transformer/issues/9372)，open，9.3.0 回移）。前者让该算子的对拍直接空转，后者让 replay 参考与实际输入阶段错配，均属测试资产假绿/假红。

## B.13 mssanitizer memcheck 跨 kernel GM 影子残留与分步单元素写致 out of bounds 误报

`Ascend/mssanitizer #272`（open，2026-11，910B2 / CANN 9.3.0）：memcheck 的 GM per-core 归属影子在 kernel 结束后未归还，下一个 kernel 复用同一段 GM 时把合法写报成 `out of bounds`。最小场景单次 `aclrtMalloc` 4096B：kernel1 由 8 个 block 各写 512B，kernel2 由 1 个 block 重写整段，主机侧 1024 个 float 全为 1.0（VERIFY_OK），kernel2 仍报 `out of bounds of size 3584`（=4096−512，即 kernel1 其它 7 个切片）；PyTorch 内存池复用场景第 17 次分配报 16 条（2×3584 + 14×3072），数值全部正确。`PYTORCH_NO_NPU_MEMORY_CACHING=1` 仅规避复用，`--log-level=error` 会关掉整个越界检查，都不是修复。修复 MR [!498](https://gitcode.com/Ascend/mssanitizer/merge_requests/498) / [!499](https://gitcode.com/Ascend/mssanitizer/merge_requests/499)（open，2026-11）针对影子归属残留。

`#273`（open，2026-11，A3 910_93 / CANN 9.3.0.P009 / mssanitizer 26.3.0）：单个 kernel、单次 `aclrtMemcpy` 分配、无内存池复用，kernel 以每 36B 一跳做分步单元素写（合法索引 [0,tokensNum)）时，8 条报错地址全部落在 256B 输出张量内部（0x15000–0x150fc），前后各 4KB 守卫逐字节零改写；同进程 InplaceIndexAdd 再报 8 条 size 68。真越界阳性对照仍能报出，属地址归属判定误报。两类都是检测工具假阳性：告警会侵蚀越界检查可信度，按口径记盲区，不转述为模型计算已损坏。

2026-12-05 同工具新增：[#290](https://gitcode.com/Ascend/mssanitizer/issues/290)（open）解析算子二进制 `.init_array_sanitizer_file_mapping` 段时，`sh_size` ≥4G 会绕过 1GB 保护上限，直接跳过且不产生任何告警。这是检测器对超大段的静默放行，属漏检面。

2026-12-09 同类新增：[#295](https://gitcode.com/Ascend/mssanitizer/issues/295)（open）`fused_floyd_attention_grad` 同步误报；[#296](https://gitcode.com/Ascend/mssanitizer/issues/296)（open，910B/arch22）racecheck 对 FlashAttentionScoreGrad 的清零序列误报 UB-WAR/UB-WAW，竞争双方值均为常量 0、不影响结果；[#297](https://gitcode.com/Ascend/mssanitizer/issues/297)（open）initcheck 把 AscendC::SetSysWorkspace 首次读取 `__BLOCK_LOCAL__` 全局指针 `g_sysWorkspaceReserved` 报为 8 字节 PRIVATE 未初始化读。三条均属检测工具假阳性，不转述为模型计算已损坏。

2026-12-11 同类新增：[#292](https://gitcode.com/Ascend/mssanitizer/issues/292)（open，950PR / CANN 9.3.0.P255 / mssanitizer 26.3.0）racecheck 把 GDN chunk32 用 mode 4 旗标保护的 AIV L1 复用报成 `Potential WAW hazard at L1`：AIC 读完上一块后 AIV 才写下一块，实际有序；26.2.0 按 Wait 推断核内闭环、26.3.0 改为按配对 Set 起点追踪，初始 H 上传那 8 对因此落进 WAW 判定，每个用例 18 条。属同步保护语义未被检测器建模的假阳性，不转述为模型计算数据竞争。

## B.14 msprobe 采集链静默丢层/覆盖/错位（CORE 过滤、热更新覆盖、异常不回滚、反向错位）

`Ascend/msprobe` 2026-12-01 一批 open issue，均 CPU 可复现、dump 流程无告警：

- [#734](https://gitcode.com/Ascend/msprobe/issues/734)：`api_risk_level.py` 的 `CORE_API_SET` 中 `"chain_matmul"` 与 `'linear'` 之间缺逗号，Python 隐式拼接成不存在的 `"chain_matmullinear"`；`linear` 不在 CORE 集合，`risk_level=CORE` + L1/mix 时 `_should_collect_by_risk_level` 把**所有 Linear 层数据静默过滤**（`get_api_risk_level('linear')` 返回 FOCUS）。
- [#735](https://gitcode.com/Ascend/msprobe/issues/735)：配置热更新（改 level/scope/rank 或 false→true 重开）直接重建 `DataCollector`、不 flush 旧缓存；旧 collector 构造时注册的 `atexit` 回调不注销，进程退出按 LIFO 依次写回同一 `dump.json`，**最早一轮旧数据覆盖后续所有正确数据**。
- [#736](https://gitcode.com/Ascend/msprobe/issues/736)：API forward pre-hook 在采集抛异常时不回滚 `inner_api_count`/`inner_switch`/GC 状态，`forward_hook` 的递减不会执行；此后该线程所有 API hook 在 `_should_execute_hook` 被直接跳过，**API 级 dump 全部静默失效**。
- [#737](https://gitcode.com/Ascend/msprobe/issues/737)：eager 场景 `F.linear` 反向把 `dx/dW/db` 按 `db、dx、dWᵀ` 错序保存（Qwen3 单步训练 `lm_head` 的 `[320,128]` 权重梯度被存成 `[128,320]` 转置），`torch.broadcast_tensors` 反向只记第一支，异步 `all_reduce` 在两个 rank 都缺输出。

这些是精度对拍工具自身的漏采/错采：dump 缺层、缺梯度或张量错位会让「NPU vs CPU 对拍通过/失败」的结论失真，按口径记盲区不占故障条目。

2026-12-04 同族新增：[#743](https://gitcode.com/Ascend/msprobe/issues/743) 配置加载用 `(mtime_ns, size)` 判重，等长改写（内容变、大小不变）被当成未变化而静默不重载；包内默认 `config.json` 缺失时仅传参构造 `PrecisionDebugger` 直接抛异常。[#744](https://gitcode.com/Ascend/msprobe/issues/744) `precision="high"` 时 dump 的 `mean`、`norm` 统计值丢失，只剩部分统计字段。两者都让精度对拍看到不完整或陈旧的采集配置，属观测工具漏采。

2026-12-05 同族新增：[#740](https://gitcode.com/Ascend/msprobe/issues/740)（open）缓存长度恰为 flush 阈值整数倍时，`update_data` 对重复 key 置脏且长度不变，`flush_data_periodically` 的取模判断再次命中，产生重复全量写盘并阻塞训练线程的同步 IO；[#745](https://gitcode.com/Ascend/msprobe/issues/745) / [#746](https://gitcode.com/Ascend/msprobe/issues/746)（open）图模式低精采集把 fp8 存成 `Float8_e4m3fn`，`torch.load` 读取失败，fp8 张量无法回读。前者是采集开销/重复写，后者是 fp8 dump 不可用。

2026-12-06 同族新增（DeepInfer 整网采样面）：[#747](https://gitcode.com/Ascend/msprobe/issues/747)（open）无法 dump 出 DeepEP 仓自定义算子（class 类对象接口）；[#748](https://gitcode.com/Ascend/msprobe/issues/748)（open）对 `deep_gemm.bf16_gemm_nt` 这类 output 内置在入参里的接口采集不到输出；[#749](https://gitcode.com/Ascend/msprobe/issues/749)（open）整网 dump 需手工配置算子 API 路径；[#750](https://gitcode.com/Ascend/msprobe/issues/750)（open）不同模式 dump 方式不一致；[#751](https://gitcode.com/Ascend/msprobe/issues/751)（open）不支持在注册属性之前 import 属性。五条都使 DeepSeek-V4.1 Flash 整网精度 FAIL 的定位链缺层或缺算子，属采集覆盖面缺口，不转述为模型计算已损坏。

2026-12-11 同族新增（monitor 控制面与 bf16 dump 口径）：[#752](https://gitcode.com/Ascend/msprobe/issues/752)（open，master c93ecf2 与 26.3.0 均复现）monitor 动态启停三项停止语义失效——运行中把 `dynamic_on` 写 false 被静默忽略、监测继续；`collect_times` 改 0 因 `step_final_hook` 先写数据后判停而多采一步；提前停止时回写配置只翻 `dynamic_on=false`、`collect_times=0` 残留，用户按文档只改回 true 会只采一步又停。用户以为已经关掉的监控仍在采、以为重启的监控只采一步，监控数据的启停边界不可信。[#758](https://gitcode.com/Ascend/msprobe/issues/758)（open，mindstudio-probe 26.2.0 / 910C / CANN 9.1.0）mindspore 侧把 bf16 tensor 隐式转 fp32 后再算 md5/dump，pytorch 侧不转；训推对齐（mindformers vs vllm）时运行张量完全一致，统计量 md5 却对不齐，属比较口径不一致的假红。两者都让精度对拍结论失真，按口径记盲区。

## B.15 torchtitan SDCReplayer 不覆盖模块自管反向状态，重放梯度乘 (k+1) 且签名不报

`pytorch/torchtitan #6411`（open，2026-11-26）：`torchtitan/observability/sdc_replayer.py` 的 `SDCReplayer` 只快照/恢复/哈希 RNG 状态、已注册 `module._buffers` 和标准 `parameter.grad`。对 host-offload 的稀疏 embedding、外部 FP32 梯度缓冲或自定义 backward 累加器，模块自管状态（如 `self._pending_sparse_grad`）既不重置也不计入 `_signature()`。设 `num_replays=k`：参考执行累加 G，每次重放又累加一份 G，`optimizer.step()` 前变成 `(k+1)G`；`_signature()` 看不到这份状态，`SDCReplayMismatch` 不会触发。CPU 最小复现（`CustomGradModule`，`num_replays=2`）期望 `[2,2,2,2]`，实际 `[6,6,6,6]`，无异常。SparseAdam/Adam 等尺度不变优化器会把 `(k+1)x` 梯度吸收成短跑中约 1e-4 的 loss 漂移，常规测试很难发现。属可靠性工具对自定义反向状态的漏检面，按口径记盲区，不占故障条目。

## B.16 Slurm 启动脚本在训练步失败后仍返回 0

`OpenRLHF/OpenRLHF #1462`（open，2026-11-30，main 83b31ec）：`examples/scripts/train_nonrl_slurm.sh` 在前台 `srun` 之后又写一行时间戳；若训练进程以非零码退出、但写日志成功，脚本最终返回 0。报告者用本地 `srun` stub 退出 17 实测：marker 与末尾时间戳都写入日志，wrapper 仍退出 0。带 `afterok` 验证作业的流水线会把失败训练当成成功；Ray Slurm 示例有同样的尾部日志命令。属编排层假绿，没有可分析的训练步，按口径记盲区不占故障条目。

## B.17 mssanitizer 动态插桩漏 noinline 子函数致 100% 假阴性、反汇编器误解码致 initcheck 误报

2026-12-13 同工具新增两条，均 Ascend 950PR / CANN 9.2.0 / mssanitizer 26.2.0，属检测工具自身的漏检与误报，不转述为模型计算已损坏：

- [#302](https://gitcode.com/Ascend/mssanitizer/issues/302)（open）：`mssanitizer --tool=memcheck` 等多 TilingKey 工具走 `bisheng-tune --action=instru-probe --tiling-key=<key>` 插桩时，只对函数名匹配 `<key>` 的顶层入口 `*_mix_aic/*_mix_aiv` 插桩，静默跳过入口调用的 `__attribute__((noinline))` 子函数；`bisheng-tune` 退出码 0，最终输出 `No error detected.`，即使人为构造严重 GM 读写越界正控用例也 100% 假阴性。ops-transformer 多个大型算子（如 GenericBlockSparseAttention 的 `GbsaInferMxfp4Head`）正实际使用 noinline 子函数。
- [#303](https://gitcode.com/Ascend/mssanitizer/issues/303)（open）：`hiipu64` 反汇编器（`llvm-objdump`/`bisheng-tune` 共用）在 `MMAD.*` 的第 4 操作数 `rs3=X7`（bits[31:28]=0xF 且 bits[6:0]=0x1d）时无条件误解码为 `VAG_V310`，`--mcpu=dav-c310-cube` 也一样。插桩因此漏报该 `MMAD` 对 L0C 的初始化写，`initcheck` 对随后合法的 `FIX_L0C_TO_UB` 报 `uninitialized read`（GBSA MXFP8、tiling key 9250002900000341 实测 8192 字节误报）；`racecheck`/`memcheck` 同时丢失该指令对 L0A/L0B/L0C 的访存记录。

两条都让「sanitizer 无报错」失去证明力：一条是漏报导致问题被放过，一条是误报侵蚀告警可信度；按口径记盲区，不占故障条目。

## B.18 参考/采集/冒烟脚本自身假绿与漏采（2026-12-16 新增）

2026-12-16 扫描新增的观测与测试资产缺陷，均使「对拍通过 / 用例通过 / 监控无告警」结论失真，按口径记盲区，不占故障条目：

- `Ascend/msprobe #763`（open，2026-12-15，950DT×8 / CANN 9.3.0 / PyTorch 2.10）：nan_check 的 `_custom_api_writes` 硬编码只把参数名 `out` 识别为输出，DeepGEMM-Ascend `bf16_gemm_nt(a,b,d)` 的输出入参 `d` 实际已 NaN，`dump.json` 仍标 `is_nan=0` 且不落盘任何 `.pt`，属自定义算子 nan_check 漏报。https://gitcode.com/Ascend/msprobe/issues/763
- `cann/ops-transformer #9905`（open，2026-12-15，950PR/960DT）：SparseFlashAttention 的普通 CPU 参考在 BF16 极值时整行重算 QK，会改写同行已算好的有限分数并影响 softmax 权重；同时 TTK 种子未传给 pytest 备数的 PyTorch RNG，同 seed 重备输入会变。TTK 参考与种子口径失真。https://gitcode.com/cann/ops-transformer/issues/9905
- `cann/ops-transformer #9936`（open，2026-12-15，960DT）：KvQuantSparseFlashAttentionV2 的 CPU 参考在无可见 KV 行上写 sink 和 1，而设备保留初始值（attention 0 / softmax_max -Inf / softmax_sum 0），导致统计量对拍假红；同套测试代码同样不传 TTK 种子。https://gitcode.com/cann/ops-transformer/issues/9936
- `cann/runtime #2087`（open，2026-12-15）：预冒烟清单没有有效用例时脚本仍报告全部成功，属冒烟门禁假绿。https://gitcode.com/cann/runtime/issues/2087
