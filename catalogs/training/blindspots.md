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

2026-12-18 同工具新增：`Ascend/mssanitizer #306`（open，910B）算子卡死误报，增大 cache-size 参数可规避但工具未提示该参数；`#307`（open，Ascend310P3/dav_m200，CANN 9.3.T5，mssanitizer 27.0.0.dev）memcheck 把 count 模式 mask 当作元素个数，且对 UB 地址未做基址归一化，导致访问长度恒为 2^40−256 的量级误报与海量 size=32 越界误报（同一二进制精度 Pass），均为工具侧假阳性，不转述为模型计算已损坏。https://gitcode.com/Ascend/mssanitizer/issues/306 https://gitcode.com/Ascend/mssanitizer/issues/307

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

2026-12-18 再次上报：[#769](https://gitcode.com/Ascend/msprobe/issues/769)（open）与 B.14 的 #743 同机制（配置加载按 `(mtime_ns, size)` 判重漏检等长改写，默认 `config.json` 缺失时仅传参构造 `PrecisionDebugger` 抛异常不可操作），不新增机制。

2026-12-18 同族新增（DeepInfer 采集面与工具构建）：`Ascend/msprobe #766`（open）eager statistics 默认只自动注册 `_C_ascend` 命名空间自定义算子，vllm-ascend 的 `vllm_ascend::` / `vllm::` 算子全部漏采（1083 条 dump 仅 36 类算子、自定义算子只覆盖 `_C_ascend`）；`#768`（open，950DT×8×2/CANN 节点、vllm-ascend 0.34.0）eager L1 全量 statistics `list=[]` 对 uint16/uint64 张量 `torch.max` 触发 aclnnMax EZ1001，Tensor API hook 无兜底，vllm worker 退出、服务 504；`#767`（open）带 `include-mod=aclgraph_dump` 编译安装后拉起图模式服务报错。均使精度监测缺层或直接打断服务，按口径记盲区、不转述为模型计算已损坏。https://gitcode.com/Ascend/msprobe/issues/766 https://gitcode.com/Ascend/msprobe/issues/767 https://gitcode.com/Ascend/msprobe/issues/768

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

2026-12-17 同族新增（测试资产/对拍器假绿，均按口径记盲区，不占故障条目）：

- `cann/ops-nn #12919`（open，2026-12-16）：ScatterList 内核 UT 比较 int8 输出时，把相差 128 的两个值判为一致，错误结果可判 PASS。https://gitcode.com/cann/ops-nn/issues/12919
- `cann/ops-nn #12963`（open，2026-12-16）：experimental/matmul 两个样例的 verify_result.py 直接 np.isclose/np.fromfile，单元素文件会广播、末尾不足一元素的字节被忽略，截断或缺元素的结果文件被判 pass 且退出码 0。https://gitcode.com/cann/ops-nn/issues/12963
- `cann/ops-nn #12970`（open，2026-12-16）：scripts/ci/ops_test_util.py 宽松解析精度 CSV，未闭合引号会吞掉后续 FAIL 行，检查与 summary 均返回 0。https://gitcode.com/cann/ops-nn/issues/12970
- `cann/ops-nn #12975`（closed，2026-12-16）：QBMMAQ 的 WeightNZ 转置 ST 在入参校验报 EZ0027 无法进入比对；QBMMIA 的 Golden 用 x2_scale.dtype 是否含 e8m0 判断 MX，ACLNN 将 E8M0 升 FP32 后 3D scale 被误判成 HiFloat8 单元素 scale；公共比对器用 1-precision 计算超差比例还会在 1/1000 边界浮点舍入误判失败。https://gitcode.com/cann/ops-nn/issues/12975
- `cann/ops-nn #12990`（closed，2026-12-16）：10 个算子的接口 UT 因命名/路径/CMake 注册问题未被编译，测试门禁漏跑。https://gitcode.com/cann/ops-nn/issues/12990
- `cann/ops-nn #12993`（open，2026-12-16）：dynamic_dual_level_mx_quant 的 golden 缺 aclnn/e2e 注册且 input hook 不支持可选输入，精度对拍资产不完整。https://gitcode.com/cann/ops-nn/issues/12993
- `cann/ops-transformer #9957`（closed，2026-12-16）：moe_init_routing_v3 的 HiFloat8 golden 在 qm=7/8 边界对 NaN 的处理与 kernel 不一致，参考语义待对齐。https://gitcode.com/cann/ops-transformer/issues/9957

2026-12-18 同族新增（测试资产/对拍器/CI 门禁假绿，均按口径记盲区，不占故障条目）：

- `cann/ops-nn #13103`（open，Ascend950/CANN9.2.1）：dynamic_block_quant 的 golden 对中间 FP32 商做 `np.round(out_f32, 8)` 十进制预舍入，引入与算子实现不一致的 rounding 偏差，可误判或掩盖真实误差。https://gitcode.com/cann/ops-nn/issues/13103
- `cann/ops-nn #13144`（open）：dequant_swiglu_quant 的 Torch 第三方参考把一维逐行 activation_scale 按最后一维广播（非方阵报错、方阵乘到列上），arch35 专项 Golden 把全零行 scale 写成 1（kernel 给 0），另 3 处文档与实现不一致；修复 PR `!20709`（open）只改测试参考与文档、算子实现未变。https://gitcode.com/cann/ops-nn/issues/13144 https://gitcode.com/cann/ops-nn/merge_requests/20709
- `cann/ops-nn #13155`（open）：swiglu_mx_quant 与 swiglu_mx_quant_with_dual_axis 的 9.3.0 分支缺少 master 已合入（#20133/#20517）的第三方参考、input hook、比较器与文档修复，对拍资产不完整。https://gitcode.com/cann/ops-nn/issues/13155
- `cann/ops-nn #13048`（closed）：FakeQuantWithMinMaxVarsPerChannel golden 与 opencann 已验证版本不一致，且模块顶层 import torch 在无 torch 的 TF 端点加载即失败。https://gitcode.com/cann/ops-nn/issues/13048
- `cann/ops-nn #13101`（open）：activation/swi_glu arch35 ST CSV 多条用例把 output shape 写成输入 shape（未沿 split 维减半），与算子真实输出不一致。https://gitcode.com/cann/ops-nn/issues/13101
- `cann/ops-transformer #10056`（open）：GMM TTK E2E 基础设施中，非 FP4 分支的非连续 NZ 权重视图未恢复连续基张量与图内视图，TTK 一维展平的私有类型输出（float4_e1m2/hifloat8）未恢复形状，测试比对失真。https://gitcode.com/cann/ops-transformer/issues/10056
- `cann/ops-transformer #10069`（open）：scripts/ci/check_examples_ut.py 的 `^[MADRC]\t` 剥前缀解析会丢弃 git rename/copy（R100/C75 带相似度与两路径）和 typechange/非 ASCII 路径条目，纯 rename PR 解析出 0 个算子、examples/UT 门禁静默放行。https://gitcode.com/cann/ops-transformer/issues/10069

## B.19 HCCL 测试/调优脚本与 runtime/build 门禁假绿（2026-12-18 扫描）

2026-12-18 新增的一批测试、调优、构建与预冒烟脚本缺陷，均会让「测试通过 / 构建成功 / 版本匹配」结论失真，按口径记盲区，不占训练故障条目，也不转述为通信或计算已损坏：

- HCCL 工具链：`cann/hccl #1203`（open）hccl4py 性能阈值 NaN 时逐项 FAIL 但汇总可能成功；`#1204`（open）多进程测试收到成功消息后忽略子进程异常退出，可能误报通过；`#1194`（open）hccl4py 把超指针宽度的整数地址静默截断；`#1197`（open）调优 CSV 中不存在的日期会覆盖真实采样结果。同批 `#1195/#1198/#1199/#1200/#1201/#1202` 为 batch_send_recv、探测名单、告警与日志覆盖类工具缺陷。https://gitcode.com/cann/hccl/issues/1203 https://gitcode.com/cann/hccl/issues/1204 https://gitcode.com/cann/hccl/issues/1194 https://gitcode.com/cann/hccl/issues/1197
- runtime / hcomm 预冒烟与版本检查：`cann/runtime #2117`（open）version.info 缺失时 ver_check.sh 返回 0 并报 matched；`#2110`（open）安装失败后仍启动预冒烟测试；`#2107`（open）复用工作区会运行上次解包的 rtstest_host；`#2108/#2109/#2116` 为 CDPATH、分支变量未生效、动态 stub wrapper map fail-open。`cann/hcomm #1737`（open）pre_smoke.sh 失败仍假绿退出 0。https://gitcode.com/cann/runtime/issues/2117 https://gitcode.com/cann/runtime/issues/2110 https://gitcode.com/cann/hcomm/issues/1737
- 算子仓 CI 与参考资产：`cann/ops-nn #13277`（open）ut.sh/compile.sh 在缺 pr_filelist.txt 或未知 task_name/ut_type 时跳过构建/测试仍成功；`#13184`（open）compile_single 残留单算子包覆盖 Pre_compile 产物；`cann/ops-transformer #10076`（open）check_examples_ut.py PR 模式漏检 engram 算子 UT；`cann/ops-math #6356`（open）aclnnOneHot 参考实现未使用 offValue 且越界索引被 clamp 到末类，属参考侧缺陷。https://gitcode.com/cann/ops-nn/issues/13277 https://gitcode.com/cann/ops-nn/issues/13184 https://gitcode.com/cann/ops-transformer/issues/10076 https://gitcode.com/cann/ops-math/issues/6356
- 构建与示例门禁：`cann/ge #1126–#1132`（open）AIR 增量构建配置失败后仍执行旧 Makefile 返回成功、Ninja 配置后仍调用 make、OM2 头文件/符号导出/文档检查漏检；`cann/ops-math #6344`（open）Asin 示例拷贝失败后仍以 0 退出。均属构建/示例门禁假绿。https://gitcode.com/cann/ge/issues/1126 https://gitcode.com/cann/ops-math/issues/6344

## B.20 测试/构建/监控工具假绿与观测缺陷（2026-12-19 批次）

2026-12-19 扫描新增的一批 CI、构建、预冒烟与观测工具缺陷，均使「测试通过 / 构建成功 / 监控有数据」结论失真，按口径记盲区，不占训练故障条目，也不转述为模型计算已损坏：

- CI 测试漏跑：`Ascend/pytorch #7035`（open）测试文件只要含任意 `@runIfVersion` 装饰器，在非版本化任务中会被 `version_filter.filter_test_files(None, None)` 整文件丢弃，文件内未装饰用例也不执行（PR #51832 的流水选出 20 个文件，调度 5 个 UT 任务却 0 用例执行）；修复 PR `!52095` open。https://gitcode.com/Ascend/pytorch/issues/7035
- 构建/版本门禁假绿：`cann/hcomm #1747`（open）`build.sh --cb_test_verify` 实际构建调用被注释、只 grep 日志导致假绿（PR `!7931` open）；`#1755`（open）`ver_check.sh` 在 version.info 缺失时仍返回 0 放行（PR `!7943` open）；`cann/runtime #2118`（open）`install_deps.sh` 的 `run_command` 失败退出码恒为 0，且管道用法写坏 kitware.list（PR `!7965` open）；`#2127`（open）compile.sh/ut.sh 优先切 gcc-16 但 lib_cache 选择只认 15./14.，gcc 16 静默链接 ubuntu20 旧缓存（PR `!7978` open）。https://gitcode.com/cann/hcomm/issues/1747 https://gitcode.com/cann/hcomm/issues/1755 https://gitcode.com/cann/runtime/issues/2118 https://gitcode.com/cann/runtime/issues/2127
- 观测/性能采集工具缺陷：`cann/runtime #2120`（open）`msprof op` 输出目录权限校验失败时打印 ERROR 但进程退出码为 0 且不生成任何 profile 数据；`#2124`（open）adump `SendFile` 对 ≥4GB 文件长度截断、mmRead 返回 0 时死循环（PR `!7975` open）；同批 `#2123`（open）`RecvResponse` 未校验应答报文长度致堆越界读（PR `!7974` open）、`#2125`（open）`AdxDevCommShortLink` 失败路径对未初始化 result 执行 strlen 致越界读（PR `!7976` open）。https://gitcode.com/cann/runtime/issues/2120 https://gitcode.com/cann/runtime/issues/2124 https://gitcode.com/cann/runtime/issues/2123 https://gitcode.com/cann/runtime/issues/2125
- 2026-12-20 同族新增：`cann/ops-nn #13301`（open）AddRmsNorm golden 在 TTK Promote 模式下未遵循 FP32 溢出/下溢边界语义；`#13302`（open）rms_norm/inplace_add_rms_norm/add_rms_norm_cast golden 存在 FP32 边界语义与 XpuRef 参数绑定缺陷；修复 PR `!20796`/`!20797` open。https://gitcode.com/cann/ops-nn/issues/13301 https://gitcode.com/cann/ops-nn/issues/13302

## B.21 测试/构建/观测工具假绿与源码审计缺口（2026-12-21 扫描）

2026-12-21 批次新增的观测、测试资产、构建/版本门禁与工具缺陷，均使「精度通过 / 构建成功 / 配置正确」结论失真，按口径记盲区，不占训练故障条目，也不转述为模型计算已损坏：

- 测试/参考资产假绿与漏测：`cann/ops-nn #13308`（open）FlatQuant quantScale 单侧为 NaN 时 ULP 比对仍返回 100%；`#13309`（open）部分 Kernel UT 驱动/样例不校验数据准备、文件 I/O 或 compare 退出码，异常时可能静默通过；`#13310`（closed，!21094 merged）GeGluGradV2 FP16 溢出回归输出改成 NaN 仍比对返回 0。`cann/ops-math #6379`（open）aclnnDiagFlat 的 ATK 参考实现对 3D+ 输入报错（测试参考侧）。`cann/ops-transformer #10128`（open）LightningIndexerKLLoss tiling UT 未接入构建，启用后暴露空 shape host 除零与秩校验缺失。https://gitcode.com/cann/ops-nn/issues/13308 https://gitcode.com/cann/ops-nn/issues/13309 https://gitcode.com/cann/ops-nn/issues/13310 https://gitcode.com/cann/ops-math/issues/6379 https://gitcode.com/cann/ops-transformer/issues/10128
- 版本/构建/脚本门禁假绿或 fail-open：`cann/ops-nn #13354`（open）`check_build_dependencies.py` 等值比较按短边 zip 截断，9.2 与 9.2.1 互判相等静默放行；`#13331`（open）`parse_ini_to_json.py` 在缺输入、较短重写留旧 JSON 尾巴、缺 output0 时仍退出 0；`#13322`（open）`check_experimental_example.sh` 不检查示例构建退出码；`#13323`（open）`format_cpp.sh` 无效目录静默成功且排除规则失效；`#13321`（open）`build.sh` clean 系列对含空格路径无保护、可能静默漏清/误删；`#13332`（open）`build.sh --pkg --static` 缺库或残留同名目录仍成功发布不完整/过期静态包。`cann/ops-transformer #10133`（open）`repack_custom_operator.sh` 只校验 kernel+json 总数，残缺交付件仍打 run 包。`cann/runtime #2132`（open）`prereq_check.bash` stdin 关闭时无限刷屏、缺工具只 WARNING 直接放行；`#2133`（open）`cmake/stub/h2c.py` 对 include guard/#elif/#else 处理坏产出不可编译 stub；`#2134`（open）`gen_stubapi.py` 空/缺 include 目录 fail-open，写四个空 stub.cpp 仍退出 0。`cann/hcomm #1756`（open）`cluster_link_diag` 并行执行器子进程启动失败仍报退出码 0；`#1758`（open）`parser_ini.py` 校验失败仍写 json 并退出 0；`#1762`（open）`migrate_config` v1→v2 迁移静默丢分组主机与凭据。https://gitcode.com/cann/ops-nn/issues/13354 https://gitcode.com/cann/ops-nn/issues/13331 https://gitcode.com/cann/ops-nn/issues/13322 https://gitcode.com/cann/ops-nn/issues/13323 https://gitcode.com/cann/ops-nn/issues/13321 https://gitcode.com/cann/ops-nn/issues/13332 https://gitcode.com/cann/ops-transformer/issues/10133 https://gitcode.com/cann/runtime/issues/2132 https://gitcode.com/cann/runtime/issues/2133 https://gitcode.com/cann/runtime/issues/2134 https://gitcode.com/cann/hcomm/issues/1756 https://gitcode.com/cann/hcomm/issues/1758 https://gitcode.com/cann/hcomm/issues/1762
- 观测/DFX 与解析工具：`cann/hcomm #1757`（open）`ccuTaskException.cc` 四处 TLV 查询未校验 `outBuff.opRet` 与返回长度、错用 `inBuff.dataLen` 拷贝数据；`cann/ge #1143`（open）base/common 与 compiler 多处核心解析工具将有符号 char 传入 `<cctype>` 函数触发 C/C++ 未定义行为；`cann/hccl #1209`（open）`alg_env_config.cc` `IsValidNumberFormat` 直接将有符号 char 传入 `std::isdigit` 触发未定义行为。https://gitcode.com/cann/hcomm/issues/1757 https://gitcode.com/cann/ge/issues/1143 https://gitcode.com/cann/hccl/issues/1209

## B.22 观测/对拍工具缺陷与构建脚本 fail-open（2026-12-22 扫描）

2026-12-22 批次新增的工具/脚本缺陷，均使「无异常 / 对拍一致 / 构建成功」结论失真，按口径记盲区，不占故障条目，也不转述为模型计算已损坏：

- msprobe overflow_check / compare 工具族（均 open，2026-12-21）：`#776` extra_info=false dump 缺 construct.json/stack.json 时在 RankPath 校验处崩溃且报错不带文件名；`#777` 位置参数 dist.recv(y,0) 的 dump 在 graph.py:203 对 input_args 中 null 调 .get 抛 AttributeError；`#778` 多通信组（TP/DP）首溢节点定位错误或漏报（_search_first_anomaly 分组条件写反）；`#779` 并列异常时首个溢出 rank 依赖 set 迭代序每次随机且违反 src 早于 dst 文档规则；`#780` -i 传 dump 根目录或 rank 目录时静默输出“无异常”、退出码 0；`#781` ms_graph_compare 输出行序随 pandas 版本和目录顺序变化；`#782` torchair compare 比对两次 GE dump 报 TypeError 不生成结果；`#783` torchair compare 把融合 GE 与关闭融合 GE 的 MatMulV2 输入误报精度不一致（cosine 0.0213/0.0221）；`#784` acl_save 父目录不存在时按文档示例即 SIGABRT；`#785` AclGraphDumper.start 对无参数模型采集开关留 CPU、图捕获报 107030；`#786` vllm 0.30.0 开 kv_trace 首个请求即 EngineCore 崩溃。https://gitcode.com/Ascend/msprobe/issues/776 https://gitcode.com/Ascend/msprobe/issues/777 https://gitcode.com/Ascend/msprobe/issues/778 https://gitcode.com/Ascend/msprobe/issues/779 https://gitcode.com/Ascend/msprobe/issues/780 https://gitcode.com/Ascend/msprobe/issues/781 https://gitcode.com/Ascend/msprobe/issues/782 https://gitcode.com/Ascend/msprobe/issues/783 https://gitcode.com/Ascend/msprobe/issues/784 https://gitcode.com/Ascend/msprobe/issues/785 https://gitcode.com/Ascend/msprobe/issues/786
- mssanitizer `#308`（open，2026-12-21）：racecheck 在 Ascend310P3（dav_m200）上有三类稳定误报（SyncAll 屏障建模、同 pipe 写序、框架 spill 区地址）。https://gitcode.com/Ascend/mssanitizer/issues/308
- torchtitan/torchair 工具：`Ascend/torchair #1151`（closed）Inductor CV 融合混合核在 Profiling 中被误报为 AI_VECTOR_CORE；`#1152`（open）AF 精度工具在 CPP wrapper 下无法生成 eager_fn，缺少精度检查和性能对比入口。https://gitcode.com/Ascend/torchair/issues/1151 https://gitcode.com/Ascend/torchair/issues/1152
- runtime/hcomm 观测脚本：`cann/runtime #2139`（open）prof_collect.sh 在 perf 采集或投递失败时仍报成功并删除源数据；`#2142`（open）msprof opType 跨 session 累积且 finalize 不清理，旧 optype 配置持续生效导致算子被错误过滤；`#2135-#2138`（open）h2c/动态桩生成器改写 extern 接口名、输出重名静默覆盖、缺 NULL 定义、宏对齐识别失败。`cann/hcomm #1767`/`#1775`（open）cluster_link_diag 远程命令失败不查退出码仍报 done、disp_file 目标路径处理错误。https://gitcode.com/cann/runtime/issues/2139 https://gitcode.com/cann/runtime/issues/2142 https://gitcode.com/cann/runtime/issues/2135 https://gitcode.com/cann/runtime/issues/2136 https://gitcode.com/cann/runtime/issues/2137 https://gitcode.com/cann/runtime/issues/2138 https://gitcode.com/cann/hcomm/issues/1767 https://gitcode.com/cann/hcomm/issues/1775
- 构建/CI 门禁 fail-open：`cann/ops-nn #13408`（ops_run_repackage.sh 缺 kernel/config SOC 目录静默跳过仍归档）、`#13492`（build_binary_opc.sh 子任务失败裸 return 退出码 0）、`#13493`（check_example.sh/check_pkg.sh 对缺失/不可解析 PR 文件清单静默通过）、`#13521`/`#13522`（generate_cpp_cov.sh 守卫失效与 lcov/genhtml 失败静默放行、install_deps.sh run_command 恒 exit 0）；`cann/ops-transformer #10134`（parse_changed_files/get_soc_version 解析失败 exit 0 空输出跳过 UT/打包）、`#10150`（aicpu_parser_ini_to_json.py 输入 ini 缺失只 warning 写空 {} 并 exit 0）、`#10175`（merge_aicpu_info_json.sh 无效输入写 {} 并 exit 0）、`#10179`（merge_proto.py 合并 REG_OP 静默漏注册、带空格整段丢弃、注释内 REG_OP 被抽出、同名首胜丢弃、空合并写空头 exit 0）。https://gitcode.com/cann/ops-nn/issues/13408 https://gitcode.com/cann/ops-nn/issues/13492 https://gitcode.com/cann/ops-nn/issues/13493 https://gitcode.com/cann/ops-nn/issues/13521 https://gitcode.com/cann/ops-nn/issues/13522 https://gitcode.com/cann/ops-transformer/issues/10134 https://gitcode.com/cann/ops-transformer/issues/10150 https://gitcode.com/cann/ops-transformer/issues/10175 https://gitcode.com/cann/ops-transformer/issues/10179

## B.23 测试/参考/观测工具假绿与漏采（2026-12-23 扫描）

2026-12-23 批次新增的 golden/UT/CSV 门禁与 msprof、torch.Event 工具缺陷，均使「精度通过 / 用例通过 / 计时正常」结论失真，按口径记盲区，不占故障条目：

- 测试资产与参考实现：`cann/ops-nn #13547`（open）内核单元测试运行脚本未真正执行参数化测试；`#13581`（open）卷积 golden 插件错误/能力缺失；`#13582`（open）SigmoidBackward golden 未对复数取共轭且按 gradOutput dtype 回写；`#13587`（open）AddLayerNormQuant 参考实现大幅值溢出且 TTK ACLNN 模式缺 TestSpec；`#13588`（open）AdaLayerNormQuant ATK 参考在 BF16 大幅值下中间结果溢出；`#13556`（closed）HardShrink GEIR bf16/fp16 golden 对 scalar lambd 二次舍入；`#13600`（closed）Norm 系列 golden 的 rstd/dtype/quant_mode 语义错误。`cann/ops-math #6504`（open）ReduceStdWithMean golden ThirdPartyImpl 未升精度致 fp16 cross_check NaN/Inf mismatch 且 0 维标量 shape 错误；`#6498`（open）SelectTopK 的 ST 参考值在三维输入沿第 0 轴时错位。`cann/ops-transformer #10181`（open）StemIndexer 在 sparse_seq_len 不匹配时可同时打印 ERROR 和精度通过；`#10187`（closed）CSV 解析器把 FRACTAL_NZ_C0_32 误解析为 ND。https://gitcode.com/cann/ops-nn/issues/13547 https://gitcode.com/cann/ops-nn/issues/13581 https://gitcode.com/cann/ops-nn/issues/13582 https://gitcode.com/cann/ops-nn/issues/13587 https://gitcode.com/cann/ops-nn/issues/13588 https://gitcode.com/cann/ops-nn/issues/13556 https://gitcode.com/cann/ops-nn/issues/13600 https://gitcode.com/cann/ops-math/issues/6504 https://gitcode.com/cann/ops-math/issues/6498 https://gitcode.com/cann/ops-transformer/issues/10181 https://gitcode.com/cann/ops-transformer/issues/10187
- msprof / 计时 / profiler 观测工具：`cann/runtime #2149`（open）msprof HDC FileChunkReq 未校验文件名与 DataModule 可路径穿越写文件；`#2151`（open）未校验 ChunkSizeInBytes 堆越界读并崩溃；`#2152`（open）RecvPacket 未校验 tlv_req.len 堆越界读；`#2153`（open）job_ctx JSON 无嵌套深度限制且 O(n²) 拷贝可栈溢出/CPU 耗尽；`#2154`（open）ProfAclMgr::InitClientUploader 按值传参丢 transport 空指针解引用。`Ascend/pytorch #7086`（open）torch.Event 同时 enable_timing 与 blocking 时 elapsed_time 假 0.0ms（事件计时静默丢失）；`#7091`（open）profiler GC 记录解析 tid 复用 PID 下标，所有 GC 事件线程 ID 恒等于进程 ID。https://gitcode.com/cann/runtime/issues/2149 https://gitcode.com/cann/runtime/issues/2151 https://gitcode.com/cann/runtime/issues/2152 https://gitcode.com/cann/runtime/issues/2153 https://gitcode.com/cann/runtime/issues/2154 https://gitcode.com/Ascend/pytorch/issues/7086 https://gitcode.com/Ascend/pytorch/issues/7091

## 盲区 · PrepareWyReprBwd 的 dbeta 标杆累加时两次降精（2026-12-23）

[flashserve/flash-linear-attention-npu #1557](https://github.com/flashserve/flash-linear-attention-npu/issues/1557)。报告显示高精度路径把中间归约值和 dbeta 块再次转为 k 的类型。k 为 BF16 而 beta 为 FP32 时，172 个混合精度用例中有 111 个 dbeta 槽失败。维护者确认额外舍入会影响判定。 独立接口因弃用而关闭，融合反向接口的标杆需另测。

冻结内核输出，分别用全精度累加和逐次降精的标杆打分，单独追踪移除两次降精后仍失败的样例。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1557#issuecomment-7976604227)

## 盲区 · ChunkBwdDqkwg 测试两侧造数不一致（2026-12-23）

[flashserve/flash-linear-attention-npu #1558](https://github.com/flashserve/flash-linear-attention-npu/issues/1558)。chunk_bwd_dqkwg 的两侧分别采样，随机种子和造数精度都会影响输入。报告中只固定种子仍然全败。维护者确认同时固定种子和原始 dtype 后，定长用例能获得相同输入。 独立接口因弃用而关闭。剩余 dg 偏差单列于 #1572。

生成一次原始输入并回放给两条路径，先逐张量比对，再独立评估 dg 的相消偏差。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1558#issuecomment-7976606278)

## 测试盲区 · 重建输入丢失 requires_grad，旋转位置编码反向的两路输出恒为零（2026-12-23）

#157 报告 npu_rotary_mul_backward 的 dx 通过，但 dcos 和 dsin 全零。!230 保留插件设置的 requires_grad 后，提交者报告真机三种类型、两种模式共 90 例全部通过。 输入插件执行后，框架从原数组重建张量，丢失求导标记。上层接口因而没有将 x 送到底层反向计算。

分别开启和关闭旋转因子的求导标记，逐项核对 dx、dcos 和 dsin，并在设备调用前记录 requires_grad。

[ops-test-kit #157](https://gitcode.com/cann/ops-test-kit/issues/157) · [ops-test-kit !230](https://gitcode.com/cann/ops-test-kit/merge_requests/230)

## 测试盲区 · PyTorch 多输出反向测试跳过可求导分量（2026-12-23）

#646 中 torch.sort 返回 values 和整数 indices，容器本身不带 requires_grad。!764 已逐个筛选可导输出并核对输入梯度。 仅前向通过掩盖梯度未生成。

同时检查前向值、索引和梯度数量，单独篡改梯度应失败。

[ops-test-kit #646](https://gitcode.com/cann/ops-test-kit/issues/646) · [ops-test-kit !764](https://gitcode.com/cann/ops-test-kit/merge_requests/764)

## 测试盲区 · TensorList 输入反向测试只比较前向输出（2026-12-23）

#647 的 cat、stack 和 hstack 漏采列表里的梯度。!765 补齐列表、元组展开，报告三例分别比对 3、4、3 项。 只遍历顶层输入会漏掉全部列表成员。

保留调用层级，按输入顺序核查每一项梯度和缺失项。

[ops-test-kit #647](https://gitcode.com/cann/ops-test-kit/issues/647) · [ops-test-kit !765](https://gitcode.com/cann/ops-test-kit/merge_requests/765)

## 测试盲区 · PyTorch 反向只接受实浮点输入，复数梯度缺失（2026-12-23）

#649 复现 complex64 可求导却未启用 requires_grad，!767 已扩展梯度资格检查。 复数前向通过不能证明反向正确。

分别用实数、复数与整型输入，核查可导集合和设备、参考两端梯度。

[ops-test-kit #649](https://gitcode.com/cann/ops-test-kit/issues/649) · [ops-test-kit !767](https://gitcode.com/cann/ops-test-kit/merge_requests/767)

## 测试盲区 · 原地算子反向多轮执行未关联原始输入梯度（2026-12-23）

#652 在 relu_、sigmoid_ 等上报告通过但没有输入梯度。!773 改为保留原始输入的求导关系并逐轮处理。 仅验证改写后的前向结果，无法覆盖反向。

执行多轮原地和等价非原地操作，核对每轮梯度和输出槽。

[ops-test-kit #652](https://gitcode.com/cann/ops-test-kit/issues/652) · [ops-test-kit !773](https://gitcode.com/cann/ops-test-kit/merge_requests/773)

## 测试盲区 · 关键字张量没有进入反向梯度采集（2026-12-23）

#655 中 torch.cov 的 aweights 仅通过 kwargs 传参。!777 已按绑定顺序纳入关键字张量并排除 out。 位置参数的梯度正常会掩盖其他输入漏检。

对 aweights 单独构造梯度偏差，与整数 fweights 和 out 缓冲区区分。

[ops-test-kit #655](https://gitcode.com/cann/ops-test-kit/issues/655) · [ops-test-kit !777](https://gitcode.com/cann/ops-test-kit/merge_requests/777)

## 测试盲区 · TF ResourceApply 三方参考未传资源句柄，优化器核验退化为两方（2026-12-23）

!796 指出 XPU 服务把浮点张量直接传给 ResourceApplyAdaMax 等接口，第三方调用被拒。补丁用变量句柄传参并回读最终状态，在 TF 2.6.5 的 CPU 路径验证，PR 仍开放。 三方检查缺失了对更新后变量和累积状态的独立核验。尚无修复后 GPU 证据。

检查远端是否收到资源句柄，比较更新后 var、m、v 或 accum 的逐槽结果及回包来源。

[ops-test-kit !796](https://gitcode.com/cann/ops-test-kit/merge_requests/796)

## 测试盲区 · 测试导入顺序混用不同的 OPP 库（2026-12-23）

讨论最终定位到测试先加载 torch_npu，其他 OPP 提前注册后与 wheel 冲突。 测试初始化直接报错，未证实内核计算失真。

隔离进程，先加载 fla_npu，核实实际加载的 tiling 库。

[flash-linear-attention-npu #250](https://github.com/flashserve/flash-linear-attention-npu/issues/250) · [#250 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/250#issuecomment-5551305243)

## 测试盲区 · GQA 标杆只遍历 Q/K 的头数（2026-12-23）

H_qk=4、H_do=16 时，标杆后十二个头保持全零。#364 调整固定与变长参考。 标杆循环上界和映射错误，有合入修正。

遍历所有 dO 头，并用分组比例映射至 Q/K 头。

[flash-linear-attention-npu #305](https://github.com/flashserve/flash-linear-attention-npu/issues/305) · [flash-linear-attention-npu PR #364](https://github.com/flashserve/flash-linear-attention-npu/pull/364)

## 测试盲区 · DV Local 测试错误生成非单调累计门控（2026-12-23）

维护者确认每个有效块内 g 应单调不增，原测试直接构造随机非单调 g，导致两端指数截断不同。 数据未按真实门控累计过程生成，修正参考和文档，缺少合法输入失效。

按段和块重置累计门控，覆盖同值和单调下降两种输入。

[flash-linear-attention-npu #456](https://github.com/flashserve/flash-linear-attention-npu/issues/456) · [flash-linear-attention-npu PR #466](https://github.com/flashserve/flash-linear-attention-npu/pull/466) · [#456 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/456#issuecomment-5548687694)

## 测试盲区 · KDA 示例余弦判据与低幅值参考不一致（2026-12-23）

A3 两个样例余弦失败但绝对误差通过。用户报告同机替代参考余弦不低于 0.999997，SFT 超过 773 步未见相同偏差。 更像测试判据敏感性问题，尚未确认设备缺陷。

固定随机数并分幅度报告余弦与绝对误差。

[flash-linear-attention-npu #891](https://github.com/flashserve/flash-linear-attention-npu/issues/891)

## 测试盲区 · KDA 反向 ATK 使用已移除的布局参数（2026-12-23）

接口改用一个 layout 后，执行器仍传旧的输入及输出布局参数，导致 TypeError。#1286 已修正。 测试没执行到算子，导致精度看护失效。

确认执行计数及输出分槽校验结果，防止把全量调用异常计为零失败。

[flash-linear-attention-npu #1285](https://github.com/flashserve/flash-linear-attention-npu/issues/1285) · [flash-linear-attention-npu PR #1286](https://github.com/flashserve/flash-linear-attention-npu/pull/1286)

## 测试盲区 · KDA 高精度测试输出路径修正（2026-12-23）

合入的测试改动修复六条 KDA 高精度参考输出路径，另存历史失败输入。 改动限于 ATK，未证实算子本身故障。

检查六个输出的 CPU 参考计算和类型，逐条回放旧失败输入。

[flash-linear-attention-npu PR #1579](https://github.com/flashserve/flash-linear-attention-npu/pull/1579)

## 测试盲区 · 单测沿用错误的算子注册名，推导回调未被真实入口调用（2026-12-23）

UpsampleTrilinear3dBackward 的定义与 tiling 使用 Backward 后缀，#957 指出形状推导注册名却以 Grad 结尾。注册表单测也查询同一错误名称。 直接调用函数能检查推导逻辑，但无法证明真实算子能找到回调。单测若复制注册代码里的字符串，也会遗漏这类错误。

从正式算子定义取名称查询注册表，断言可找到对应推导回调，再通过图接口验证动态形状和 dtype。

[ops-cv #957](https://gitcode.com/cann/ops-cv/issues/957)

## 测试盲区 · 只测单个通道块，跨块步长错误未被发现（2026-12-23）

ThreeInterpolateBackward 的 #2229 报告现有单测通道数均不超过 16。相同探针下，C 为 16 时无错，C 为 32 时有 16 个通道出错，两次接口均返回成功。 !3614 引用 #2229 并已合入，说明修改了 ThreeInterpolateBackward 的搬运。未附原 C=32 样本对照或新增单测清单，不能判断该回归是否已受覆盖。 在 5HD 格式中仅有一个通道块时不会发生跨块取数。报告怀疑是跨块步长问题，未据此认定具体代码根因。

为各通道和点位赋不同值，交叉测试 C 为 16、17、32、33 和多个点数，单独检查第二块首个有效通道。

[ops-cv #2229](https://gitcode.com/cann/ops-cv/issues/2229) · [ops-cv !3614](https://gitcode.com/cann/ops-cv/merge_requests/3614)

## 测试盲区 · 串行累加参考无法单独验证设备上的半精度多次累加（2026-12-23）

#2237 指出 ThreeInterpolateBackward 的单测按服务端串行累加结果做逐位校验。报告中 arch22 的 48 项累加得到 3.087891，FP32 对照为 3.062099。#1404 提供 arch35 的独立累加位宽案例。 !2069 已合入，将逐次 FP16 累加改为以 FP32 按行累加，最后再舍入。 服务端参考与设备原子累加的执行路径和舍入次数可能不同。只验证服务端的逐位一致性无法判断设备多次累加的偏差，也不能将一个架构上的修复推广至另一个。

构造多个输入贡献到同一目标的用例，分别比较设备、逐步 FP16 舍入和 FP32 累加后一次回转的结果，按接口约定评估误差。

[ops-cv #2237](https://gitcode.com/cann/ops-cv/issues/2237) · [ops-cv #1404](https://gitcode.com/cann/ops-cv/issues/1404) · [ops-cv !2069](https://gitcode.com/cann/ops-cv/merge_requests/2069)

## 测试盲区 · 单测缺少独立初始化，批量运行时失败（2026-12-23）

!3707 已合入，报告指出 UpsampleTrilinear3dBackward 单测在与其他算子一起运行时因初始化状态未设置而失败。 单独运行通过不能证明用例独立于其他套件的执行顺序。提案未指出生产算子存在数值错误。

分别独立执行、全量执行和改变套件顺序，确认先初始化再调用，并在结束后恢复状态。

[ops-cv !3707](https://gitcode.com/cann/ops-cv/merge_requests/3707)

## 测试盲区 · Kernel 标量被扩成长度一，原生零维路径未覆盖（2026-12-23）

#432、!532 指出 ApplyAdamV2 输入被提升为 (1,) 而输出仍为 ()，tiling 失败且未发射。!654 已合入并报告原生零维动态与二进制通路均可执行。 错误的维度提升使标量验证失败或改测向量。

分别传入 ()、(1,) 和 (0,)，检查输入输出物理描述及实际发射次数。

[ops-test-kit !532](https://gitcode.com/cann/ops-test-kit/merge_requests/532) · [ops-test-kit #432](https://gitcode.com/cann/ops-test-kit/issues/432) · [ops-test-kit !654](https://gitcode.com/cann/ops-test-kit/merge_requests/654)

## 测试盲区 · 局部 dV 测试执行器没有使用门控类型和变长元数据（2026-12-23）

#462 的补充回归记录说明 #465 改为按配置构造门控、cu_seqlens、chunk_indices。A2 复测 200 组各三种子加三组定向用例，603/603 通过。#473 为回移。 用例中的 g_dtype 及变长配置没有实际传给执行器，报告覆盖范围大于实际调用范围。

保存每例实际 dtype、序列边界和块索引。核对设备与 CPU 标杆的实参与计划配置，单独统计各组合。

[flash-linear-attention-npu #462](https://github.com/flashserve/flash-linear-attention-npu/issues/462) · [flash-linear-attention-npu PR #473](https://github.com/flashserve/flash-linear-attention-npu/pull/473) · [flash-linear-attention-npu PR #465](https://github.com/flashserve/flash-linear-attention-npu/pull/465) · [#462 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/462#issuecomment-5550291622) · [#462 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/462#issuecomment-5553491313) · [代码 executor_chunk_bwd_dv_local.py](https://github.com/flashserve/flash-linear-attention-npu/blob/a8268703b4cfa63b8d47cc8e2fd2ad35eac3ebd6/tests/atk/chunk_bwd_dv_local/executor_chunk_bwd_dv_local.py)

## 测试盲区 · A5 合并前反向的冒烟测试排除了两个稳定超差用例（2026-12-23）

A2 通过 84/84，A5 通过 82/84。种子 20260849、20260854 的最大相对误差比分别为 6.0784、10.7367，上限 5。迁移后完整重放仍为这两条超差。 merge_fwd_bwd_kernel 的 arch35 默认集合排除 ID 32、37，自动回归不能反映完整矩阵。

默认结果同时列出排除项及原因。固定种子全量重跑，逐项对比设备输出与双标杆，查明哪个输出首次偏离。

[flash-linear-attention-npu PR #1431](https://github.com/flashserve/flash-linear-attention-npu/pull/1431) · [代码 README.md](https://github.com/flashserve/flash-linear-attention-npu/blob/308d928cbd602950bc95f4f03e9a310e3e0bd41a/tests/atk/smoke/cases/merge_fwd_bwd_kernel/README.md) · [代码 suite.json](https://github.com/flashserve/flash-linear-attention-npu/blob/308d928cbd602950bc95f4f03e9a310e3e0bd41a/tests/atk/smoke/cases/merge_fwd_bwd_kernel/suite.json)

## 测试盲区 · AllReduce 样例 make test 重复失败调用假绿（2026-12-24）

ACLCHECK/HCCLCHECK 失败时再次执行传入函数，且 std::thread 不把返回值传主线程；注入首次错误后 make test 仍成功。

在注入错误下跑 examples/build.sh 核对退出码与 retcode，确认失败只执行一次并传播到主线程。

[cann/hccl #1233](https://gitcode.com/cann/hccl/issues/1233)

## 测试盲区 · TTK pyi 解析未归一化 PEP 604 联合类型（2026-12-24）

Tensor | None 被误判非张量，可选参数张量数少计 1，E2E 输入张量数校验错误；不涉及算子数值。

用含 PEP 604 可选张量参数的原生 torch API 构造 E2E 用例，核对解析出的张量参数数与实际签名一致。

[cann/ops-test-kit #708](https://gitcode.com/cann/ops-test-kit/issues/708)

## 测试盲区 · TTK ONNX 显式 opset 仍按最新 schema 且上限写死（2026-12-24）

onnx.8.Clip 等显式 opset 用最新 schema 校验/建模，ATC_MAX_OPSET 固定 18；invalid opset 用例被错误归因。

按声明 opset 生成并校验模型，放开 opset 上限配置，逐条核对 checker 拒绝与 golden 失败分类。

[cann/ops-test-kit #710](https://gitcode.com/cann/ops-test-kit/issues/710) · [cann/ops-test-kit #711](https://gitcode.com/cann/ops-test-kit/issues/711)

## 测试盲区 · KDA ATK 保留已废弃 ACLNN 负向校验用例（2026-12-24）

kda_recoverssm_commit_compact_fused 切自动生成 aclnn_inner 后，ATK 仍保留 19 类 57 条 ACLNN 侧 GetWorkspaceSize 负向用例，清单失真。

按自动生成接口的契约清理负向用例并重冻结 ATK 清单，保留全部正向精度覆盖。

[flash-linear-attention-npu #1747](https://github.com/flashserve/flash-linear-attention-npu/issues/1747)

## 观测盲区 · msprobe compare 多卡非法 dump 静默跳过且 Err_message 清空误报 pass（2026-12-26）

多卡比对某 rank dump 数据非法时退出码 0 仍打印 compare ends successfully；dump.json 缺失时 Pool(0) 崩溃/部分 rank 静默跳过；Err_message 被 ApiData 初始化清空，未比对成功行显示 pass 且无原因。

以缺失/非法 dump 与 0 维 tensor 构造多卡 compare，断言非零退出并保留失败原因；核对 pass 行确实执行了比对。

[Ascend/msprobe #792](https://gitcode.com/Ascend/msprobe/issues/792) · [Ascend/msprobe #793](https://gitcode.com/Ascend/msprobe/issues/793) · [Ascend/msprobe #800](https://gitcode.com/Ascend/msprobe/issues/800)

## 测试盲区 · ops-cv 精度状态缺列/表头用例被判 PASS（2026-12-26）

ops_test_util 缺 precision_status 列时把结果记为 PASS；ST 精度检查将只有表头或用例行缺少状态的结果判为通过。

构造缺列/空结果表跑检查，要求缺失状态判 FAIL 并打印列名。

[cann/ops-cv #2954](https://gitcode.com/cann/ops-cv/issues/2954) · [cann/ops-cv #2961](https://gitcode.com/cann/ops-cv/issues/2961)

## 测试盲区 · ops-math ut_runner 吞加载异常与 golden 资产缺陷（2026-12-26）

torch_extension_ut_runner 吞掉测试文件加载异常致 CI 假绿；equal/not_equal golden 缺 TestSpec 致整表无 golden、标量弱类型比较不一致；select customize_inputs 返回 None 致整表 INPUT_GEN_FAILURE。

注入测试加载异常应非零退出；补齐 golden 并逐表核对输入生成状态。

[cann/ops-math #6576](https://gitcode.com/cann/ops-math/issues/6576) · [cann/ops-math #6554](https://gitcode.com/cann/ops-math/issues/6554) · [cann/ops-math #6555](https://gitcode.com/cann/ops-math/issues/6555)

## 测试盲区 · ops-nn 样例 NaN 误报 PASS 与缺 TTK golden（2026-12-26）

多个算子样例的精度校验把 NaN 输出误报为 PASS；RmsNormHiF4Quant/AddRmsNormHiF4Quant 缺 TTK golden 且精度脚本有多处缺陷；SwigluGroupGrad 样例在 960DT 跳过仍以成功退出。

对 NaN 输出样例断言 FAIL；补齐 golden 并检查跳过分支退出码。

[cann/ops-nn #13774](https://gitcode.com/cann/ops-nn/issues/13774) · [cann/ops-nn #13770](https://gitcode.com/cann/ops-nn/issues/13770) · [cann/ops-nn #13771](https://gitcode.com/cann/ops-nn/issues/13771)

## 测试盲区 · ops-test-kit ACLNN XPU 采集 dtype/溢出归一化与 complex32 视图（2026-12-26）

远端 XPU 采集缺失输出 dtype 传递及 aclnn/golden.py 溢出归一化致跨 dtype/溢出边界误报；complex32 视图 XPU 派发越过切片（含转置静默漏检）、非连续转储及空 complex32/0D complex64 输入缺陷。

用跨 dtype/溢出边界与 complex32 转置视图用例核对采集 dtype、转储与 golden 判定。

[cann/ops-test-kit #717](https://gitcode.com/cann/ops-test-kit/issues/717) · [cann/ops-test-kit #720](https://gitcode.com/cann/ops-test-kit/issues/720)

## 构建盲区 · parser_ini 校验失败仍写 json 并退出 0（2026-12-26）

cmake/scripts/parser_ini.py 校验失败仍写 json 且 exit 0，坏 ini 构建假绿并安装坏算子配置。

用非法 ini 跑构建脚本，断言非零退出且不产出 json/不安装配置。

[cann/hcomm #1758](https://gitcode.com/cann/hcomm/issues/1758)

## 标杆盲区 · MegaMhc Golden 与内核舍入顺序不一致（2026-12-26）

MegaMhc Golden 的 FP32 乘加和 RMSNorm 舍入与内核不一致，BF16 Streaming Post 及投影结果受累加顺序影响；属参考实现/舍入口径差异而非已证实内核错值。

固定输入对比 FP32/FP64 高精参考并统一 Golden 累加顺序后再判定。

[cann/ops-transformer #10296](https://gitcode.com/cann/ops-transformer/issues/10296)

## 评测/测试盲区 · BoolQ 尾批覆盖与 LPT 分片枚举顺序（2026-12-26）

BoolQ 批量评测重复使用第一条回答、尾批覆盖前一题结果；LPT 分片耗时并列时依赖文件枚举顺序，多机可能重复测/漏测。

用尾批与并列耗时用例断言逐题独立答案与分片无重复/遗漏。

[Ascend/MindSpeed-LLM #2043](https://gitcode.com/Ascend/MindSpeed-LLM/issues/2043) · [Ascend/pytorch #7162](https://gitcode.com/Ascend/pytorch/issues/7162)

## 测试盲区 · cross_check 第三方非有限时误报有限值（2026-12-27）

TTK cross_check 在 GPU 参考 Inf/NaN 而 NPU/CPU 有限时走特殊值严格相等，NPU 与按输出 dtype 舍入的 CPU 仅差 1–2 ULP 也被报 NaN/Inf mismatch；#487（BNInference，4,325,724 元素中 1,152,498 个特殊位失败，最大 2 ULP）、#553（GNTrainingUpdate 第三方全 NaN）、#586（ApplyAdamWQuant 1 ULP）为同族。属比较器把无效第三方参考当严格基准，不代表 NPU 计算错误。

[cann/ops-test-kit #487](https://gitcode.com/cann/ops-test-kit/issues/487) · [cann/ops-test-kit #553](https://gitcode.com/cann/ops-test-kit/issues/553) · [cann/ops-test-kit #586](https://gitcode.com/cann/ops-test-kit/issues/586)

## 测试盲区 · ops-math golden/compare 资产缺陷（2026-12-27）

Slice golden 对 size=-1 返回形状 (0,3) 而非 (7,3)；real_div compare_data 把 int32 误读为 np.float32，0x7fc00001/0x7fc00000 均被判 NaN 漏报；Abs golden 对 complex32 平方下溢/上溢且 bool 输入 torch.abs 抛错。均属测试标杆/比较器缺陷，不转述为模型计算故障。

[cann/ops-math #5664](https://gitcode.com/cann/ops-math/issues/5664) · [cann/ops-math #5686](https://gitcode.com/cann/ops-math/issues/5686) · [cann/ops-math #6416](https://gitcode.com/cann/ops-math/issues/6416)

## 标杆盲区 · MegaMhc HF32 中点舍入不一致（2026-12-27）

MegaMhc 开启 HF32 投影时 Streaming 取偶而通用 Cube/Golden 远离零舍入（1+2^-11 → 1.0 vs 1+2^-10），致 BF16 Streaming 与 Golden 比对超差（MegaMhc_L1_normal_distribution_045 1/16 元素、匹配率 93.75%<99%）；属参考/舍入口径差异，接续 2026-12-26 #10296，不认定为内核错值。PR !20714/#20770 在改 golden/舍入口径。

[cann/ops-transformer #10415](https://gitcode.com/cann/ops-transformer/issues/10415)

## 观测盲区 · msprobe custom_api 漏采与 vllm_kv_guard 不兼容（2026-12-27）

msprobe PyTorch eager 配置 custom_api=['torch.ops.msprobe_demo'] 后 torch.ops 自定义算子执行成功但 dump.json 无记录（#804）；vllm_kv_guard 仍调用新版 vllm 已删除/搬迁的 worker.use_v2_model_runner、block_tables.kernel_block_sizes、CachedRequestData.resumed_req_ids，新镜像下兼容性失效且关闭 kv_trace 才正常（#805）。均属观测工具覆盖/兼容问题。

[Ascend/msprobe #804](https://gitcode.com/Ascend/msprobe/issues/804) · [Ascend/msprobe #805](https://gitcode.com/Ascend/msprobe/issues/805)

## 编排盲区 · verl 训练器在 rollout worker 死亡后无限等待（2026-12-27）

verl V1 trainer 在 AgentLoopWorkerTQ 进程被 OOM killer 等杀死后，StreamingDataloader.sample() 一直等待该 worker 未完成的 prompts，sync 模式默认无异常、进度停在 running:2/finished:14 且 GPU 0%，colocate_async 同样卡住；属编排假活/无训练步可分析的盲区。

[verl-project/verl #9547](https://github.com/verl-project/verl/issues/9547)


## 测试盲区 · flash_attn 分阶段 golden 缓存未区分输入生成设备（2026-12-28）

`flash_attn` 的 pytest 在分阶段执行时可先后以 CPU gen,golden、NPU gen、CPU golden 写入同一输出目录；`inputs_digest` 只记录 seed、键名、形状与类型，生成输入却按参考设备选择 RNG，缓存检查无法区分输入已变，第三步复用旧 `golden.pt` 返回成功。实测第二步同输入在空目录重算 out 有 639/640 个值不同、lse 5/5 不同；自动 ID 在 run,compare 路径还会跳过输入指纹。属测试标杆/输入缓存与比较器盲区，不代表 NPU 计算错误。修复 PR !20823（open）按输入生成设备区分 golden 缓存并校验保存指纹。

[cann/ops-transformer #10472](https://gitcode.com/cann/ops-transformer/issues/10472) · [cann/ops-transformer !20823](https://gitcode.com/cann/ops-transformer/merge_requests/20823)
