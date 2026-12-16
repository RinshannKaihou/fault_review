# 推理编目观测与评测盲区（2026-10-13 结构化切换后）

本文件记录推理侧测试资产假绿、离线比对工具失真与运行时假活盲区（补充冻结档案 `FAULT_MASTER_REFERENCE.zh.md` 附录 C/D，供每日扫描查重与 `fault-rag` 负结果检索）。

## IB.1 算子仓内部单测与比对脚本假绿（非推理算子缺陷）

- [cann/ops-math #4777](https://gitcode.com/cann/ops-math/issues/4777) / `#4778`（原 `INF-2565`）：仓库内部单测脚本 `compare_data.py` dtype 错配且空目录时直接报绿灯通过。
- [cann/hccl #1001](https://gitcode.com/cann/hccl/issues/1001)（2026-11-19）：自定义 AllGather / ReduceScatter 样例的 `VerifyResult` 只用 `abs(error) > 1e-5` 判失败，NaN 与任何数比较都为 false，因此单点 NaN 或全 NaN 输出仍打印 `Passed` 并返回 0；修复 PR [!4154](https://gitcode.com/cann/hccl/merge_requests/4154) 建议在误差判断前加 `std::isfinite`。属样例校验器假绿，不代表集合通信算子已损坏。
- [flashinfer-ai/flashinfer #9829](https://github.com/flashinfer-ai/flashinfer/issues/9829)（2026-11-21）：`fused_add_rmsnorm` 的 Trace 参考实现漏加更新后的 residual，参考值本身错；按参考对拍会给出错误结论，属评测/参考实现缺陷。
- 同类算子单测参考脚本或 `zip` 截断漏检问题（原 `INF-1708`、`INF-1761`、`INF-1908`、`INF-1989`、`INF-2003`）：均为测试基础设施缺陷，不代表线上推理算子损坏，统一记入本盲区（原条目已标 `retired`）。
- 2026-11-27 批次集中暴露的 UT 假绿：[cann/ops-math #5322](https://gitcode.com/cann/ops-math/issues/5322) / [#5323](https://gitcode.com/cann/ops-math/issues/5323) / [#5324](https://gitcode.com/cann/ops-math/issues/5324) / [#5325](https://gitcode.com/cann/ops-math/issues/5325) / [#5326](https://gitcode.com/cann/ops-math/issues/5326) / [#5327](https://gitcode.com/cann/ops-math/issues/5327) / [#5328](https://gitcode.com/cann/ops-math/issues/5328)、[cann/ops-nn #10343](https://gitcode.com/cann/ops-nn/issues/10343) / [#10383](https://gitcode.com/cann/ops-nn/issues/10383) / [#10386](https://gitcode.com/cann/ops-nn/issues/10386) / [#10388](https://gitcode.com/cann/ops-nn/issues/10388) / [#10391](https://gitcode.com/cann/ops-nn/issues/10391)、[cann/ops-transformer #8897](https://gitcode.com/cann/ops-transformer/issues/8897) / [#8898](https://gitcode.com/cann/ops-transformer/issues/8898) / [#8904](https://gitcode.com/cann/ops-transformer/issues/8904) / [#8908](https://gitcode.com/cann/ops-transformer/issues/8908) / [#8924](https://gitcode.com/cann/ops-transformer/issues/8924)：内核 UT 写出输出但不与 golden 比较、或忽略 `compare_data.py` 的失败退出码；#10343 的 GeluMul UT 把 golden 与自身比较，错误输出仍 PASSED；[#8955](https://gitcode.com/cann/ops-transformer/issues/8955) / [#8956](https://gitcode.com/cann/ops-transformer/issues/8956) 对整型 `expanded_row_idx` 用相对容差，off-by-one 被漏检。这些只说明测试判定不可信，不能据此推断算子已损坏。
- 2026-11-28 批次新增两处评测侧假绿：[cann/ops-transformer #8969](https://gitcode.com/cann/ops-transformer/issues/8969)（A2 已复现）的 `FlashAttn compare_two_way` 把全 NaN/Inf 输出判为精度通过——NaN 与阈值比较恒为 false；[cann/ops-transformer #8974](https://gitcode.com/cann/ops-transformer/issues/8974) 的 `GroupedMatmulAdd` FP16 golden 在累加前提前舍入，参考结果本身偏低，按它对拍会把正确实现判错。两者均属参考/判定侧缺陷，不代表算子数值已损坏。

## IB.2 运行时守护进程假活与后台线程死锁

- [cann/runtime #1357](https://gitcode.com/cann/runtime/issues/1357)（原 `INF-2496`）：`aicpu_sched` 工作线程初始化异常退出后进程状态仍存活，主机侧同步等待永久挂起（与附录 C.6 健康检查假阳性同属活性盲区）。

## IB.3 监控/精度工具与测试判定盲区（2026-12-01 批次）

- [Ascend/msprobe #736](https://gitcode.com/Ascend/msprobe/issues/736)：一次被捕获的算子异常后 `inner_api_count`/`inner_switch` 异常路径未回滚，当前线程后续 API 级 dump 静默失效；属监控工具盲区，不能据此认为模型计算已损坏。
- [Ascend/msprobe #735](https://gitcode.com/Ascend/msprobe/issues/735)：配置热更新后 dump 数据丢失，进程退出时退役 `DataCollector` 通过 atexit 用旧缓存覆盖最终 `dump.json`。
- [Ascend/msprobe #734](https://gitcode.com/Ascend/msprobe/issues/734)：`risk_level=CORE` 时 Linear/GEMM 算子数据被静默丢弃（`CORE_API_SET` 隐式字符串拼接），属采集覆盖缺口。
- [cann/ops-transformer #18039](https://gitcode.com/cann/ops-transformer/merge_requests/18039)：`masked_causal_conv1d` 前后向样例按 8 位读取半精度输出，样例跑通不代表 kernel 正确。
- [cann/ops-transformer #6060](https://gitcode.com/cann/ops-transformer/issues/6060)：精度汇总工具把未产生有效结果的 CSV 记为通过。
- [cann/ops-nn #9358](https://gitcode.com/cann/ops-nn/issues/9358)：AddLayerNorm 内核测试把参考结果与自身比较；[#10720](https://gitcode.com/cann/ops-nn/issues/10720)/[#10722](https://gitcode.com/cann/ops-nn/issues/10722)/[#10761](https://gitcode.com/cann/ops-nn/issues/10761)/[#10719](https://gitcode.com/cann/ops-nn/issues/10719) 的比较脚本会忽略错误长度、截断输出或超阈值结果。
- [tenstorrent/tt-metal #67969](https://github.com/tenstorrent/tt-metal/issues/67969)：32-rank all-gather 与 ring indexer 精度测试默认只在模拟器运行，真机覆盖缺失。
- 2026-12-02 修复进展：IB.3 首条 [msprobe #736](https://gitcode.com/Ascend/msprobe/issues/736) 的 dump 静默失效由 [!1233](https://gitcode.com/Ascend/msprobe/merge_requests/1233) / [!1234](https://gitcode.com/Ascend/msprobe/merge_requests/1234)（merged）修复；[#735](https://gitcode.com/Ascend/msprobe/issues/735) 的 `dump.json` 丢失由 [!1239](https://gitcode.com/Ascend/msprobe/merge_requests/1239)（open）修复；[#734](https://gitcode.com/Ascend/msprobe/issues/734) 的 CORE 档丢 linear/chain_matmul 由 [!1230](https://gitcode.com/Ascend/msprobe/merge_requests/1230) / [!1232](https://gitcode.com/Ascend/msprobe/merge_requests/1232)（merged）修复。合入不等于发布版本已携带，发布状态未核实。

## IB.4 2026-12-02 批次新增的参考/判定侧缺陷

- [cann/ops-nn #11794](https://gitcode.com/cann/ops-nn/issues/11794)：`aclnnRmsNorm` 的 TTK 执行器 cpu/gpu 参考在 fp16 大值输入下先做平方而溢出，与 golden 不一致；是测试参考实现缺陷，不代表算子数值错。[#18339](https://gitcode.com/cann/ops-nn/merge_requests/18339) 把参考提升到 float64 计算。
- [cann/ops-nn #11699](https://gitcode.com/cann/ops-nn/issues/11699)：`BatchNormGradExt2` 的 golden dx 参照精度不足，dx 逐元素链多一次舍入；按该 golden 对拍会把正确实现判错。
- [cann/ops-nn #11757](https://gitcode.com/cann/ops-nn/issues/11757)：`aclnnConvolutionBackward` 部分用例运行失败，属用例/环境问题，未见算子静默错误证据。
- [cann/ops-math #5635](https://gitcode.com/cann/ops-math/issues/5635)：`ConcatV2` 融合测试在 NDEBUG 下跳过图操作，测试跑通不代表图路径被验证；[#8468](https://gitcode.com/cann/ops-math/merge_requests/8468) 修复该测试。

## IB.5 2026-12-03 批次新增的监控/精度工具盲区

- [Ascend/msprobe #744](https://gitcode.com/Ascend/msprobe/issues/744)：`precision="high"` 且 Tensor 为 BF16 时本应升精到 FP32 再算 mean/norm，实际直接跳过，精度对比的统计量缺失；属监控数据缺口，不能据此判断模型计算已损坏。
- [Ascend/msprobe #743](https://gitcode.com/Ascend/msprobe/issues/743)：配置热更新按 `(mtime_ns, size)` 判重，等长改写会静默漏检；包内默认 `config.json` 缺失时仅传参构造 `PrecisionDebugger` 直接抛异常。
- [Ascend/msprobe #741](https://gitcode.com/Ascend/msprobe/issues/741)：`dump_enable` 动态启停非幂等，每次热更新重复 patch 全局方法，Megatron micro-step 计数漂移、配置写坏时 hook 层数无上限叠加；属采集侧自身状态污染。

## IB.6 2026-12-05 批次新增的参考/仿真侧盲区

- [cann/ops-transformer #9395](https://gitcode.com/cann/ops-transformer/issues/9395)：极简 FlashAttention 样例比较器把意外 NaN 判为通过（比较逻辑未把非有限值当作失败），修复 PR [!18654](https://gitcode.com/cann/ops-transformer/merge_requests/18654) 改为显式拒绝非有限输出；样例跑通不代表 kernel 数值正确。
- [tenstorrent/tt-metal #68556](https://github.com/tenstorrent/tt-metal/issues/68556)：Quasar 仿真器上 `eltwise_unary_typecast` 的 Int32→Int8 对负数返回错误值（golden `-g` 变成 `-(128-g)`，1024 个输出中 489 个错），`ttsim` 又跳过该 `SFP_STOCH_RND instr_mod1=13` 用例；属仿真器实现与覆盖盲区，不能据此判定真机 kernel 已损坏。

## IB.7 2026-12-06 批次新增的测试/工具判定盲区

- [cann/ops-math #5792](https://gitcode.com/cann/ops-math/issues/5792) / [!8764](https://gitcode.com/cann/ops-math/merge_requests/8764) / [!8766](https://gitcode.com/cann/ops-math/merge_requests/8766)：`torch_extension_ut_runner.py` 在测试文件加载失败时仍以退出码 0 结束，CI 把未执行的用例当通过。
- [cann/ops-transformer #9415](https://gitcode.com/cann/ops-transformer/issues/9415) / [!18720](https://gitcode.com/cann/ops-transformer/merge_requests/18720) / [!18724](https://gitcode.com/cann/ops-transformer/merge_requests/18724)：`convert_yaml.py` 在输入缺失、YAML 解析失败或写输出失败时返回 0，构建步骤假成功。
- [cann/ops-nn !18904](https://gitcode.com/cann/ops-nn/merge_requests/18904)：`CrossEntropyLoss` UT 的 `verify.py` 未校验元素数量，广播后的错误 shape 也能通过比较。
- [cann/ops-nn #12059](https://gitcode.com/cann/ops-nn/issues/12059)：`install_deps.sh` 依赖命令失败时返回成功，环境缺依赖被掩盖。
- [cann/ops-math #5791](https://gitcode.com/cann/ops-math/issues/5791) / [!8763](https://gitcode.com/cann/ops-math/merge_requests/8763) / [!8767](https://gitcode.com/cann/ops-math/merge_requests/8767)：`insert_kernel_src.py` 在 ALL fallback 紧跟芯片专属项时重复插入 `kernelSrc.value`，编译配置重复但构建不报错。
- [cann/ops-transformer #9414](https://gitcode.com/cann/ops-transformer/issues/9414) / [!18719](https://gitcode.com/cann/ops-transformer/merge_requests/18719) / [!18725](https://gitcode.com/cann/ops-transformer/merge_requests/18725)：`gen_coverage.py` 的 `-f` 多值只保留首个、空参数触发 IndexError，覆盖率统计漏掉过滤组。
- [vllm-ascend #24781](https://github.com/vllm-project/vllm-ascend/pull/24781)：`spec_acceptance` 检测器只校验单字段范围，`low_threshold > high_threshold` 时低侧对健康流量持续误报、高侧永不触发；`accepted_token_num` 超过 `draft_len+1` 时接受率可大于 1 并误触高侧阈值。属监控读数/告警判定缺陷，不代表投机解码计算错误。

## IB.8 2026-12-07 批次新增的监控/测试判定盲区

- [Ascend/msprobe #752](https://gitcode.com/Ascend/msprobe/issues/752)：monitor 动态启停三处语义失效——运行中写 `dynamic_on: false` 被静默忽略（只处理 true 分支）、`collect_times=0` 因先写数据后判停而多采一步、提前停止后配置把 `collect_times=0` 留在用户文件里，按文档只改 `dynamic_on=true` 重启只采一步又停。监控开关的实际覆盖与文档承诺不一致。
- [cann/ops-nn #12129](https://gitcode.com/cann/ops-nn/issues/12129)：Ascend950 Median 系列 OOM 插桩读取 Tiling 尾部偏移错误，观测到的显存读数与实际分配不对应；属监控插桩缺陷，不能据此判定算子真实 OOM 行为。
- [cann/ops-nn #12117](https://gitcode.com/cann/ops-nn/issues/12117)：`add_layer_norm_quant` 的 `golden.py` 未声明 int8 量化容差，ST 精度用例大面积失败；属测试基线缺省导致的 false red，不代表 kernel 计算已损坏。

## IB.9 2026-12-10 第二轮批次的测试/工具判定盲区

- [tt-metal #69256](https://github.com/tenstorrent/tt-metal/issues/69256)：`test_topk.py` 无法覆盖 K=64——测试 kernel 不论 K 大小每行只产出一个 value tile，K=64 的边界路径没有有效用例；属测试覆盖盲区，不能据此判定 topk 实现正确。
- [flashinfer #10677](https://github.com/flashinfer-ai/flashinfer/issues/10677)：`test_vllm_custom_allreduce.py` 的 1e-3 容差下 1/4096 元素达 0.00146 即整例失败；同一实现其余 4095 个元素一致，属容差与归约顺序敏感导致的 false red，不能作为 allreduce 静默错值的证据。
- [cann/ops-nn #12343](https://gitcode.com/cann/ops-nn/issues/12343)：`unique_consecutive` Kernel ST 的 8 条整型用例 dtype 与取值域不相交，无法生成有效输入；用例形式存在但实际未覆盖目标分支。
- [cann/ops-nn #12385](https://gitcode.com/cann/ops-nn/issues/12385)：Ascend C 完整 `-g` 编译时 `.ascendc_tiling.*` 删除失败被静默忽略，调试版与生产版 kernel 布局不一致；属构建工具静默降级，可能让带调试信息的验证结果无法代表发布产物。

## IB.10 2026-12-11 批次的精度对拍/通信 dump 盲区

- [Ascend/torchair !3823](https://gitcode.com/Ascend/torchair/merge_requests/3823)：`TORCHINDUCTOR_ASCENDC_EAGER_OVERRIDE` 依赖 `precision_check._extract_aten_fragment` 从 `IR.origins`/`read_writes` 事后重建融合 kernel 的 aten 子图；provenance 被跨 kernel 累积、`origin_node` 常为 `None`、matmul→epilogue 的寄存器内传递对 `read_writes` 不可见，导致还原不出的 fragment 输入退化为 `fabricate`（喂零）。`eager_fn` 拿零当真实张量重放，精度对拍结果静默错误；属对拍工具盲区，不能据此判定融合 kernel 已损坏。修复 PR 改用 `traced_graph` 在 lowering 期记录精确 aten 子图（open）。
- [Ascend/msprobe #728](https://gitcode.com/Ascend/msprobe/issues/728)：分布式通信 dump 的输入输出错配、异步路径漏采；dump 文件不能直接作为通信算子输入/输出正确性的证据，需与显式 IPC/Notify 对照或 kernel 侧计数交叉验证。

## IB.11 2026-12-13 批次的测试/构建假绿盲区

- [cann/ops-transformer #9760](https://gitcode.com/cann/ops-transformer/issues/9760)：4 个 attention pytest 启动脚本吞掉失败退出码，pytest 失败或零用例仍返回 0；CI 绿不能作为这些 attention 用例通过的证据，需核对报告中的实际用例数与 fail 计数。
- [cann/ops-transformer #9781](https://gitcode.com/cann/ops-transformer/issues/9781)、[#9784](https://gitcode.com/cann/ops-transformer/issues/9784)：`compile.sh` 的构建失败断言在保存 `BUILD_EXIT_CODE` 后仍断言 0，`build_opp_kernel_static.py` 另有四层吞错，static 编译失败仍可能返回成功并缺失 kernel resource；以构建退出码判断产物完整性的流水线存在假绿窗口。


## IB.12 2026-12-14 批次的测试/参考/构建假绿盲区

- [cann/ops-nn #12663](https://gitcode.com/cann/ops-nn/issues/12663)：FlatQuant 内核 UT 在量化系数全零或输出文件缺失时仍返回成功，测试通过不能证明量化计算已执行。
- [cann/ops-nn #12667](https://gitcode.com/cann/ops-nn/issues/12667)：Loss 内核 UT 比较脚本忽略不足一个 float32 的尾部字节，尾部错误可被比较器跳过。
- [cann/ops-nn #12734](https://gitcode.com/cann/ops-nn/issues/12734)：InplaceAddRmsNorm golden 参考实现大幅值行的中间精度溢出，upstream 参考本身可能给错值。
- [cann/ops-math #6137](https://gitcode.com/cann/ops-math/issues/6137)：HistogramV2 Golden 整数分桶溢出且输入适配器改变反向范围用例，golden/适配器不能作为该算子正确性的唯一依据。
- [cann/ops-math #6131](https://gitcode.com/cann/ops-math/issues/6131)：FloorDiv FP32 内核 UT 缺少本次输出时可误用遗留的 FP16 数据通过，用例覆盖存在假绿窗口。
- [cann/ops-transformer #9863](https://gitcode.com/cann/ops-transformer/issues/9863)：PartialRotaryMul 测试 Golden 解析缺失，且 Grad 必需输出漏比较，测试通过不代表全部输出正确。
- [cann/ops-nn #12689](https://gitcode.com/cann/ops-nn/issues/12689)：GroupNorm ACLNN 测试 Golden 未注册且调用签名不匹配，用例/参考侧问题会掩盖算子判断。

## IB.13 2026-12-15 批次的监控/参考/测试盲区

- [Ascend/msprobe #763](https://gitcode.com/Ascend/msprobe/issues/763)：msprobe `nan_check` 的 `_custom_api_writes` 硬编码只认参数名 `out`；DeepGEMM-Ascend 所有 `*_gemm_*` 的输出入参名为 `d`（DeepSelect 为 `output_idx`），`_custom_api_writes` 返回空后只检查函数返回值 None，导致输出已含 NaN 仍标 `is_nan=0`、0 个 `.pt` 落盘。属监控工具盲区，不能据此判断模型计算未损坏；也说明非 `out` 命名的写入型入参覆盖缺口。
- [cann/ops-transformer #9905](https://gitcode.com/cann/ops-transformer/issues/9905)：SparseFlashAttention 普通 CPU 参考在 BF16 极值时用更高精度重算整行 QK，会覆盖同一行其他 KV 已算好的有限分数并改变 softmax 权重（Prefill 000171/000034）；TTK 用例种子未传给 pytest 备数用的 torch RNG，同进程/换进程同种子备数会变。属参考实现/备数缺陷而非算子已损坏；修复 !19335（master）/ !19784（9.3.0）。
- [cann/ops-transformer #9936](https://gitcode.com/cann/ops-transformer/issues/9936)：QSFAV2 在 Ascend 960 对无可见 KV 的有效 Q 行跳过计算，设备保留初始值（attention 0、softmax_max -Inf、softmax_sum 0），原 CPU 参考在跳过前写入 sink 和 1，造成统计输出 false red（TND_TND 20 空 KV batch×48 头、Prefill 000000 前 96 行×128 头）；同套 TTK 种子未传给备数 RNG。修复 !19827；属参考/测试口径问题，不代表 960 算子统计存错值。
- [tenstorrent/tt-metal #69761](https://github.com/tenstorrent/tt-metal/issues/69761)：`test_log_sigmoid` 在不同区间分别按各自宽松容差比较，把 `logsigmoid_kernel` 三段近似的 4e5 ULP / 3.6% 误差当作预期写进测试，导致测试通过长期掩盖 fp32/bf16 精度缺陷（已收 `INF-0101` 并补证据）；测试绿灯不能证明 log_sigmoid 达到 float32 精度。
