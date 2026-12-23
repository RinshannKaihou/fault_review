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

## IB.14 2026-12-16 批次的测试/参考/校验盲区

- [cann/ops-nn #12963](https://gitcode.com/cann/ops-nn/issues/12963)：experimental/matmul 的 `verify_result.py` 直接用 `np.isclose` 比较单元素/残缺二进制文件，广播与 `np.fromfile` 忽略尾部不足一元素字节会让截断结果或多余 1 字节的文件判 PASS，`run.sh` 返回 0；样例测试通过不能证明输出长度完整。
- [cann/ops-nn #12970](https://gitcode.com/cann/ops-nn/issues/12970)：`scripts/ci/ops_test_util.py` 默认宽松 CSV 解析，未闭合引号把后续 `FAIL` 行吞进上一字段，`check_precision`/`summarize` 仍返回 0，失败用例静默消失；精度 CSV 绿灯需先确认解析未丢行。
- [cann/ops-nn #12919](https://gitcode.com/cann/ops-nn/issues/12919)：ScatterList 内核 UT 用 NumPy int8 标量相减/取绝对比较，0 与 128 相差 128 时溢出成负数，错误输出被误判一致；主机侧结果验收存在假绿。
- [cann/ops-nn #12975](https://gitcode.com/cann/ops-nn/issues/12975)：QBMMIA Golden 以 `x2_scale.dtype` 是否含 e8m0 判断 MX，ACLNN 将 E8M0 升 FP32 后三维 MX scale 会被误判成 HiFloat8 单元素 scale；公共比对工具用 `1 - precision` 计算超差比例，1000 元素恰好 1 个超差且 ptol=0.001 时浮点减法可致误报。属 Golden/比较器口径问题。
- [cann/ops-math #6260](https://gitcode.com/cann/ops-math/issues/6260)：`experimental/math/is_close` 的 `GetAttrs` 只用 `rtol < 0 || atol < 0` 校验非负，IEEE NaN 使比较恒 false，`rtol/atol=NaN` 时返回 GRAPH_SUCCESS 把非法容差传入核内；参数校验被绕过，不能据此判断 is_close 语义正确。

## IB.15 2026-12-17 批次的监控/诊断工具盲区

- [Ascend/msprobe #766](https://gitcode.com/Ascend/msprobe/issues/766)：eager statistics 默认只自动注册 `_C_ascend` 命名空间的自定义算子，vllm-ascend 的 `vllm_ascend::` / `vllm::` 算子（A5 attention/indexer 等）全部漏采；dump.json 中自定义算子只有 `_C_ascend` 5 类，不能据此判断这些算子未执行或计算正确。属采集覆盖缺口。
- [Ascend/msprobe #768](https://gitcode.com/Ascend/msprobe/issues/768)：eager L1 statistics `list=[]` 对 uint16/uint64 张量执行 `torch.max` 触发 aclnnMax EZ1001（161002），Tensor API hook 无兜底，未捕获异常使 vllm worker 退出、服务 504；属监控采集自身的致命失败，不能当成模型计算错误。
- [cann/ge #1124](https://gitcode.com/cann/ge/issues/1124)：多流偏差诊断只要初始化/预热记录带 Stream ID 就把整份文件视为有流号，稳态窗口无一条可用流号仍输出 `parallel_status: NO_STREAM_SPLIT` 而不是 `UNKNOWN_NO_STREAM_ID`；诊断结论不可信。
- [cann/ge #1125](https://gitcode.com/cann/ge/issues/1125)：重复验证同一份报告时 advisor 复用固定采集目录中的旧 `op_summary.csv`，本轮未导出新 CSV 仍生成 mismatch_diagnoses，解释的是上一轮性能数据；诊断结果与本次验证无对应关系。

## IB.16 2026-12-18 批次的监控/参考/评测盲区

- [Ascend/msprobe #769](https://gitcode.com/Ascend/msprobe/issues/769)：配置热更新签名只看 `(st_mtime_ns, st_size)`，在 FAT/exFAT 或秒级 SMB/NFS/overlay 上等长改写且同一时间窗时签名不变，配置热更新被静默跳过且无日志；默认 config.json 缺失时裸 FileCheckException 无路径信息。
- [Ascend/mssanitizer !561](https://gitcode.com/Ascend/mssanitizer/merge_requests/561)：310P（M200）上 COUNT 模式 repeat 解析窄化 32 位、M200 未读物理核编号致寄存器槽冲突，造成接近 1 TiB 访问范围/回绕尾地址与大量 32B 异常 record 的工具侧误报；不能据此判断算子真实越界。
- [cann/ops-nn #13236](https://gitcode.com/cann/ops-nn/issues/13236)：atk 参考实现 `process_cube_math_type` 条件在全 fp32 输入时恒真，把 cubeMathType 重置为 0 并按普通 fp32 matmul 算基准，而 NPU 按用例透传 cubeMathType=1 走 HF32，0.56% 相对误差被判为 NPU 精度缺陷；属精度测试参考配置问题。
- [vllm-ascend #27087](https://github.com/vllm-project/vllm-ascend/pull/27087)：投机解码接受率指标分母使用总轮次而非各位置 draft 数，不同长度的 draft 会让未触达位置影响汇总（如 2/2 与 2/8 错算）；该 PR 只改 benchmark/nightly 报表，推理路径不变。


## IB.17 2026-12-19 批次的监控/参考/测试与构建盲区

- [cann/ops-math #6368](https://gitcode.com/cann/ops-math/issues/6368) 与 [PR !9700](https://gitcode.com/cann/ops-math/merge_requests/9700)：`aclnn_silent_check_v2` 的 `CheckAttrParams` 对 `cThreshL1/cThreshL2/beta1` 用顺序浮点比较（`<=`/`<`/`>`），IEEE NaN 使比较恒 false：NaN 阈值/beta1 与 `+Inf/-Inf` 阈值被静默放行返回 `ACLNN_SUCCESS` 并下发 `l0op::SilentCheckV3`，静默检测可能失效或输出全 NaN。属监控/检测工具自身的参数校验盲区，不能据此判断模型计算正常。
- [cann/ops-nn #13301](https://gitcode.com/cann/ops-nn/issues/13301) 与 [#13302](https://gitcode.com/cann/ops-nn/issues/13302)：TTK 默认 mix_tolerance/cross_check 触发 Promote 把 FP32 输入升 FP64 后，`add_rms_golden_v2` 等 golden 全程 FP64，绕过算子文档要求的 FP32 溢出/下溢边界语义（残差/分母 Inf→应输出 rstd=0/y=0 或 NaN，golden 给有限值；分母下溢→应输出 Inf，golden 给有限值），造成合法用例误判 FAIL；`rms_norm`/`inplace_add_rms_norm`/`add_rms_norm_cast` golden 还有 XpuRef 参数绑定缺陷。属参考实现口径问题，非算子错值。
- [cann/ops-transformer !20223](https://gitcode.com/cann/ops-transformer/merge_requests/20223)：`flash_attention_score` 空输入 tiling 函数声明返回 bool 却在 `attention_out/softmax_sum` 判空或 null 时 `return ge::GRAPH_FAILED(0xFFFFFFFF)`，隐式转 true 被当成命中空输入分支、在未设置 tilingKey/tilingData/workspace 时返回 `GRAPH_SUCCESS`；arch35 csv 中 23 条原本缺输出 shape 的用例因此被误标 SUCCESS。属测试资产/校验路径假绿。
- [Ascend/pytorch #7035](https://gitcode.com/Ascend/pytorch/issues/7035)：版本装饰器按整文件过滤，含未装饰用例的文件被整体跳过仍未执行，测试漏跑；CI 绿灯不能证明所有用例已跑。
- [cann/runtime #2127](https://gitcode.com/cann/runtime/issues/2127)：compile.sh/ut.sh 优先切 gcc-16，但 lib_cache 选择只认 15./14.，gcc 16 静默链接 ubuntu20 旧缓存，构建产物来源不可信。
- [cann/runtime #2120](https://gitcode.com/cann/runtime/issues/2120)：msprof op 输出目录权限校验失败时打印 ERROR 但进程退出码 0 且不生成 profile 数据，采集失败被脚本当成成功。
- [cann/hcomm #1747](https://gitcode.com/cann/hcomm/issues/1747) / [!7931](https://gitcode.com/cann/hcomm/merge_requests/7931) 与 [#1755](https://gitcode.com/cann/hcomm/issues/1755) / [!7943](https://gitcode.com/cann/hcomm/merge_requests/7943)：build.sh `--cb_test_verify` 实际构建调用被注释只 grep 日志、ver_check.sh 在 version.info 缺失时返回 0，两处验证脚本 fail-open 假绿。
- [vllm-ascend #27087](https://github.com/vllm-project/vllm-ascend/pull/27087) 沿用 R.20/IB.16（接受率分母口径）；[vllm-ascend !27215](https://github.com/vllm-project/vllm-ascend/pull/27215) 注意到 CPU 测试需通过计数 kernel 索引写入来检测行重叠，因同值覆盖会被数值对比隐藏——测试设计参考。

## IB.18 2026-12-20 批次的监控/参考/测试与构建盲区

- [cann/ops-nn #13310](https://gitcode.com/cann/ops-nn/issues/13310) 与 [PR !21094](https://gitcode.com/cann/ops-nn/merge_requests/21094)：GeGluGradV2 的 FP16 溢出回归中输出为 NaN 时 ULP 比对仍返回成功，测试判定把非有限输出当成通过；属纯训练反向算子的测试盲区。
- [cann/ops-nn #13308](https://gitcode.com/cann/ops-nn/issues/13308)：FlatQuant 的 quantScale 单侧为 NaN 时 ULP 比对仍返回 100% 通过，NaN 参与比较被静默当成匹配。
- [cann/ops-nn #13309](https://gitcode.com/cann/ops-nn/issues/13309)：部分算子 Kernel UT 驱动及样例未校验数据准备、文件 I/O 或比对退出码，异常时可能静默通过，CI 绿灯不能证明 kernel 结果被真正比较。
- [cann/ops-nn #13332](https://gitcode.com/cann/ops-nn/issues/13332) 与 [#13315](https://gitcode.com/cann/ops-nn/issues/13315)-[#13325](https://gitcode.com/cann/ops-nn/issues/13325) / [PR !21097](https://gitcode.com/cann/ops-nn/merge_requests/21097) / [!21098](https://gitcode.com/cann/ops-nn/merge_requests/21098) / [!21099](https://gitcode.com/cann/ops-nn/merge_requests/21099) / [!21101](https://gitcode.com/cann/ops-nn/merge_requests/21101)：build.sh --pkg --static 缺库/残留目录仍成功发布不完整包，format_cpp.sh/check_experimental_example.sh/merge_ini_files/ops_run_repackage 路径或退出码处理 fail-open，构建/打包验证假绿。
- [cann/ops-transformer #10128](https://gitcode.com/cann/ops-transformer/issues/10128) 与 [PR !20229](https://gitcode.com/cann/ops-transformer/merge_requests/20229) / [!20230](https://gitcode.com/cann/ops-transformer/merge_requests/20230)：LightningIndexerKLLoss 的 tiling UT 从未注册进 CMakeLists（死代码），启用后暴露空 shape host 除零与秩校验缺失；测试未接入构建使缺陷长期无看护。
- [cann/hcomm #1757](https://gitcode.com/cann/hcomm/issues/1757) / [PR !7945](https://gitcode.com/cann/hcomm/merge_requests/7945)：ccuTaskException.cc 4 处 CCU 故障定界 TLV 查询未校验 outBuff.opRet 与返回长度，按 inBuff.dataLen 拷贝，设备失败时把全零/截断脏数据当真实寄存器值上报，误导通信异常定界。
- [cann/hcomm #1762](https://gitcode.com/cann/hcomm/issues/1762)：cluster_link_diag migrate_config v1→v2 只读 deploy.host_to_user_pair，分组主机、password_env、su_password、deploy 级覆盖与多用户信息静默丢失，probe.scope 仍引用不存在的分组。
- [cann/runtime #2132](https://gitcode.com/cann/runtime/issues/2132) / [PR !7982](https://gitcode.com/cann/runtime/merge_requests/7982)：prereq_check.bash 非静默模式 stdin 关闭时无限刷屏死循环，缺工具只打 WARNING 不确认直接放行，预检查 fail-open；[#2133](https://gitcode.com/cann/runtime/issues/2133) / [!7983](https://gitcode.com/cann/runtime/merge_requests/7983)：cmake/stub/h2c.py 忽略 include guard 配 #else 产出不可编译 stub、#elif 被静默丢弃、无配对 #else 直接崩溃；[#2128](https://gitcode.com/cann/runtime/issues/2128) / [!7980](https://gitcode.com/cann/runtime/merge_requests/7980)：aicpu_schedule 两处绑核 cpu_set_t 未 CPU_ZERO 就 CPU_SET，栈随机位混入亲和掩码。
- [vllm-ascend #27284](https://github.com/vllm-project/vllm-ascend/issues/27284)：MRV2 与 MRV1 固定 seed 输出对比（top-5 集合/rank 一致、共享候选最大 logprob 差 2.13e-6），属版本/runner 对比报告，不构成故障判定。
- [vllm #75962](https://github.com/vllm-project/vllm/pull/75962)：GLM SharedExpert 测试参考未按 UE8M0 scale floor 对齐，属测试参考口径。
- [NVIDIA/TensorRT-LLM #24359](https://github.com/NVIDIA/TensorRT-LLM/issues/24359) / [#24361](https://github.com/NVIDIA/TensorRT-LLM/pull/24361)：MMMU Pro 评测解析 labeled answers 与进度评分隔离问题，属评测 harness 盲区，不是模型计算故障。
- [flashinfer #11121](https://github.com/flashinfer-ai/flashinfer/pull/11121) / [#11122](https://github.com/flashinfer-ai/flashinfer/pull/11122)：确定性链式投机采样 trace 参考实现与 merge_state trace 参考实现的问题，生产 CUDA kernel/公共 API 未改，属参考/导出定义偏差。
- [tt-metal #70682](https://github.com/tenstorrent/tt-metal/issues/70682)：LLK reuse-dest golden 缺少 Float32×Float32 DEST_TO_SRCA 在 LoFi 的乘法覆盖，属测试 golden 覆盖盲区。
- [cann/ops-math #6385](https://gitcode.com/cann/ops-math/issues/6385)：cross 空张量 SIGFPE/TQue 深度不匹配/屏障缺失，当前仅源码审计与 Host 测试，未见板上静默错值实测，留观。
- [cann/ops-nn #13343](https://gitcode.com/cann/ops-nn/issues/13343) / [PR !21134](https://gitcode.com/cann/ops-nn/merge_requests/21134)：MaxPoolWithArgmaxV3/MaxPool3DWithArgmaxV2 InferShape 忽略 DivRtn 失败，非法 strides 返回 4294967296 或负输出维度；属非法几何参数校验缺失（GIGO）与 Host InferShape 报错路径。

## IB.19 2026-12-21 批次的监控/参考/测试与构建盲区

- [cann/ops-nn #13354](https://gitcode.com/cann/ops-nn/issues/13354)：`scripts/check_build_dependencies.py` 的 `check_build_dep_item` 在等值分支提前返回、`check_eq` 用 zip 截短比较，导致 `9.2` 与 `9.2.1` 双向判相等，错误依赖版本被静默放行；属构建依赖校验 fail-open。
- [cann/runtime #2134](https://gitcode.com/cann/runtime/issues/2134) / [PR !7984](https://gitcode.com/cann/runtime/merge_requests/7984)：`stub/gen_stubapi.py` 对空/不存在的 include 目录不校验，仍写四个空 stub.cpp 并 exit 0；缺分类头文件也按 0 函数处理，非法参数抛 IndexError；属代码生成工具 fail-open（PR 转 fail-closed）。
- [tt-metal #70818](https://github.com/tenstorrent/tt-metal/issues/70818)：`comp_pcc` 对仅含次正规值的计算张量返回 `(True, inf)`——float32 平方全部下溢到 0，PCC 分母为 0 被判通过；属数值比对盲区，会让该场景的错误结果假绿。
- [sglang #60145](https://github.com/sgl-project/sglang/issues/60145)：SAIL Kimi K3 的既有测试 `test_kimi_k3_packed_modules_mapping.py:90-101` 的 test double 提供了已被删除的 `_is_mxfp4_moe` 方法，恰好掩盖了 MXFP4 专家权重被跳过写入的缺陷；属测试替身与真实实现漂移的盲区。
- [vllm #76519](https://github.com/vllm-project/vllm/issues/76519)：sparse_nccl 与 CuTe-DSL w13 交错布局不兼容的拒绝保护只在 `use_load_plan` 路径运行，默认路径无校验/告警，导致在线权重更新 99.9% 元素被写坏却无任何拒绝；属防护路径覆盖盲区。
- [vllm #76394](https://github.com/vllm-project/vllm/issues/76394) / [#76393](https://github.com/vllm-project/vllm/issues/76393) / [#76395](https://github.com/vllm-project/vllm/issues/76395) 与 [sglang #60225](https://github.com/sgl-project/sglang/issues/60225) / [#60224](https://github.com/sgl-project/sglang/issues/60224) / [#60223](https://github.com/sgl-project/sglang/issues/60223)：多个 kernel wrapper 只校验部分张量或部分维度（列宽、输出 stride、page_table 宽度/ID），其余越界/错位走静默路径，现有单元测试未覆盖这些组合；与 R.23 所列 stride/边界候选同批，作为后续测试覆盖缺口记录。

## IB.20 2026-12-22 批次的监控/参考/测试与构建盲区

- [cann/ops-transformer #10179](https://gitcode.com/cann/ops-transformer/issues/10179) / [PR !20327](https://gitcode.com/cann/ops-transformer/merge_requests/20327)：`merge_proto.py` 合并 REG_OP 时带空格写法整段静默丢弃、注释内 REG_OP 被抽出、同名不同定义首胜丢弃、空合并写空头并 exit 0；属注册代码生成 fail-open。
- [cann/ops-transformer #10181](https://gitcode.com/cann/ops-transformer/issues/10181) / [PR !20330](https://gitcode.com/cann/ops-transformer/merge_requests/20330)：StemIndexer 在 sparse_seq_len 不匹配时同时打印 ERROR 与精度通过，优化后 Python 路径未传播失败检查，测试判定可假绿。
- [cann/ops-nn #13587](https://gitcode.com/cann/ops-nn/issues/13587) / [#13588](https://gitcode.com/cann/ops-nn/issues/13588)：AddLayerNormQuant、AdaLayerNormQuant 的 ATK 参考实现在 BF16 大幅值输入下中间结果溢出，属 golden 参考实现口径问题；[#13556](https://gitcode.com/cann/ops-nn/issues/13556) 的 HardShrink GEIR golden 对标量 lambd 二次舍入，也已 closed 且属测试口径。
- [cann/ops-math #6504](https://gitcode.com/cann/ops-math/issues/6504) / [PR !9829](https://gitcode.com/cann/ops-math/pull/9829)：ReduceStdWithMean 的 third_party golden 未升精度致 fp16 cross_check NaN/Inf mismatch，且 0 维标量 `_np_to_torch` 形状错；[#6507](https://gitcode.com/cann/ops-math/issues/6507) / [PR !9835](https://gitcode.com/cann/ops-math/pull/9835) 的 erfc golden 重构同属测试参考口径。
- [tenstorrent/tt-metal #71049](https://github.com/tenstorrent/tt-metal/pull/71049) 的 topk stable golden 未规范化有符号零/bf16 denormal；[#71182](https://github.com/tenstorrent/tt-metal/pull/71182) 修 `comp_pcc` 对平方下溢的极小值仍判通过（延续 #70818 的数值比对盲区，PR 均 open）。
- [cann/ge #1166](https://gitcode.com/cann/ge/issues/1166)：`SerializeModelMetaDynamicInfo` 用 `std::stoll` 无 try/catch 且不检查 `pos`，`0,1abc,2` 被静默解析成 `[0,1,2]`，空段/超范围则崩溃；属 OM2 元数据解析 fail-open。
- [sglang #60567](https://github.com/sgl-project/sglang/issues/60567) 与 [#60579](https://github.com/sgl-project/sglang/issues/60579)：结构化输出预校验分别漏掉 xgrammar 多分支 allOf 与 structural_tag 内嵌 schema 关键字（uniqueItems/not/contains），把本应拒绝的 schema 当合法约束编译成无约束 JSON；相关机制已并入 INF-0980 / INF-1004。
