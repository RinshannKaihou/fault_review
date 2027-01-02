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

## 盲区 · TTK 的绝对 RMSE 配合固定下限造成大数误报（2026-12-23）

[cann/ops-test-kit #665](https://gitcode.com/cann/ops-test-kit/issues/665)。Ascend 950PR 的 aclnnBatchNormReduce 正式轮 240 例中有 10 例失败，聚焦轮另有 16 例中的 2 例失败。报告给出的 12 个失败槽均为 1–6 ULP。维护方在主机端确认仅按二的幂整体缩放即可翻转判定。 FP32 大值归约输出在与标杆相差少量 ULP 时，cross_check 直接累加绝对误差平方，并按固定的 2^-14 夹底计算 RMSE 比值，可能单项超限。比较器误报不能据此认定内核算错。 issue open。!795 与同根因 #664 共用修复，使用相对误差均方根。MR 仍 open，未合入。

已核 TTK 64bfa8a2 的 cross_check.py 第 197–205、262–266 行及 !795 差异。本机 NumPy 2.4.4 复算一个 FP32 元素，第三方与 golden 相同，输出相差 1 ULP。参考值从 1 放大到 65536 后原 RMSE 比值从 0.001953125 升至 128，越过 2。按 !795 的相对式两次均约 0.001953。仅验证标量判据，未在 NPU 上复跑。

在同一误差 ULP 下成比例放大三路输入，检查单纯改变尺度是否翻转判定。 [MR !795](https://gitcode.com/cann/ops-test-kit/merge_requests/795) · [源码 L197-L205](https://gitcode.com/cann/ops-test-kit/blob/64bfa8a25c4d546070620cedfefb498fff6fc154/ttk/core_modules/common/comparison/cross_check.py#L197-L205) · [源码 L262-L266](https://gitcode.com/cann/ops-test-kit/blob/64bfa8a25c4d546070620cedfefb498fff6fc154/ttk/core_modules/common/comparison/cross_check.py#L262-L266)

同因补查见 [ops-test-kit #664](https://gitcode.com/cann/ops-test-kit/issues/664)。第三方参考误差为零时也可触发同一判据。复核时应等比例缩放三路输入，保持 ULP 距离不变。

## 盲区 · TTK 在比较 FP16 与 BF16 时类型提升失败（2026-12-23）

[cann/ops-test-kit #666](https://gitcode.com/cann/ops-test-kit/issues/666)。报告方在 Ascend 950PR、CANN 9.3.0、NumPy 2.x 环境下记录 aclnnAcosh 13/13、aclnnAtanh 2/2 个跨类型用例比较失败。 cross_check 的右嵌套 np.promote_types 会先合并无共同 dtype 的 FP16 与 BF16，导致 COMPARE_FAILURE。维护方已核实为比较阶段异常，未见算子数值损坏证据。 issue open。!804 仍 open，修改三个判据的类型提升及日志，未覆盖 XPU 输出 dtype 与插件 golden_mode，不能视为整单解决。

已核 TTK 64bfa8a2 的 cross_check.py 第 148 行及 !804 差异。本机 NumPy 2.4.4、ml_dtypes 0.6.0 枚举 fp16、bf16、fp32、fp64 的三元组合，原表达式在 10/64 组抛 DTypePromotionError，按 !804 从 FP32 逐项提升后 0/64 抛错，带 FP64 的组合保留 FP64。仅复算类型表达式，未在 NPU 上复跑。

枚举输入、输出与参考的类型排列，确认比较阶段保留 FP64 并正确处理 FP16/BF16 的混用。 [MR !804](https://gitcode.com/cann/ops-test-kit/merge_requests/804) · [源码 L148](https://gitcode.com/cann/ops-test-kit/blob/64bfa8a25c4d546070620cedfefb498fff6fc154/ttk/core_modules/common/comparison/cross_check.py#L148)

## 盲区 · KDA 前向参考的 FP16 溢出和指数域错配（2026-12-23）

[flashserve/flash-linear-attention-npu #1559](https://github.com/flashserve/flash-linear-attention-npu/issues/1559)。维护者在 CPU 对照中发现，公开参考的 FP16 乘数令 qk 出现 11 个 NaN 和 10 个 Inf。另一个独立问题是 use_exp2=False 未正确传递，输入两个 −1 时 gk 末值应为 −2，实际约 −2.88539。 PR #1617 尚未合入，仅处理参数和指数域。FP16 溢出需单独跟进。

分别检查中间值有限性和自然对数域的累计值，保留默认 base-2 路径作对照。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1559#issuecomment-7976806994) · [PR #1617](https://github.com/flashserve/flash-linear-attention-npu/pull/1617)

## 测试盲区 · 按 zip 配对会忽略未匹配的输出或参考文件（2026-12-23）

#861 的公开复核确认文件数量不同时多余项未比对。!1464 涉及 23 份脚本，!2814 涉及另外一组报告。两份提案均关闭未合入。 直接 zip 两个列表只检查较短的部分。即使公共前缀完全正确，也无法证明所有预期输出均生成并通过。

用缺一份、多一份、同数量错文件名三组反例，先核对标识集合与数量，再逐一比对内容。

[ops-cv #861](https://gitcode.com/cann/ops-cv/issues/861) · [ops-cv !1464](https://gitcode.com/cann/ops-cv/merge_requests/1464) · [ops-cv #1967](https://gitcode.com/cann/ops-cv/issues/1967) · [ops-cv !2814](https://gitcode.com/cann/ops-cv/merge_requests/2814)

## 测试盲区 · 单元测试运行内核后不校验输出，未写回也能通过（2026-12-23）

#879 排查 28 个测试文件的 63 项用例，公开跟进抽样确认。#878 单列同类拷贝与映射分支。!1503 已为 col2im 补上已知值断言，其余所列提案关闭未合入。 测试输入全零、未初始化或输出预先写有参考值，计算后直接释放输出。即使分支跳过写回，也没有有效断言发现差异。

为不同位置构造可辨识的非零输入，参考与实测分配独立缓冲，输出预填哨兵。故意跳过写回应失败。

[ops-cv #878](https://gitcode.com/cann/ops-cv/issues/878) · [ops-cv !1486](https://gitcode.com/cann/ops-cv/merge_requests/1486) · [ops-cv #879](https://gitcode.com/cann/ops-cv/issues/879) · [ops-cv !1491](https://gitcode.com/cann/ops-cv/merge_requests/1491) · [ops-cv !1492](https://gitcode.com/cann/ops-cv/merge_requests/1492) · [ops-cv !1495](https://gitcode.com/cann/ops-cv/merge_requests/1495) · [ops-cv !1496](https://gitcode.com/cann/ops-cv/merge_requests/1496) · [ops-cv !1497](https://gitcode.com/cann/ops-cv/merge_requests/1497) · [ops-cv !1498](https://gitcode.com/cann/ops-cv/merge_requests/1498) · [ops-cv !1499](https://gitcode.com/cann/ops-cv/merge_requests/1499) · [ops-cv !1500](https://gitcode.com/cann/ops-cv/merge_requests/1500) · [ops-cv !1501](https://gitcode.com/cann/ops-cv/merge_requests/1501) · [ops-cv !1502](https://gitcode.com/cann/ops-cv/merge_requests/1502) · [ops-cv !1503](https://gitcode.com/cann/ops-cv/merge_requests/1503) · [代码 test_col2im.cpp](https://gitcode.com/cann/ops-cv/blob/90f60b24d2627ebab431454ef51dbd4856c982aa/image/col2im/tests/ut/op_kernel/test_col2im.cpp)

## 测试盲区 · 比较失败只打印日志，脚本和上层测试仍返回成功（2026-12-23）

#880 报告 24 个 kernel UT，同系列另有逐算子复报。跟进确认脚本与 C++ 两层失效，!1487 和 !2827 的差异可核。所列提案关闭未合入，后续多份报告因受理材料未补齐而关闭。 脚本丢弃 compare_data 或 process 的布尔结果，退出码仍为 0。多数外层 C++ 用例又忽略 system 状态，即使只修其中一层，自动验收仍可能漏掉错误。

令结果明显超差，依次断言比较器返回失败、子进程退出非零、C++ 用例失败。再用损坏输入区分校验失败和执行异常。

[ops-cv #880](https://gitcode.com/cann/ops-cv/issues/880) · [ops-cv !1487](https://gitcode.com/cann/ops-cv/merge_requests/1487) · [ops-cv !1488](https://gitcode.com/cann/ops-cv/merge_requests/1488) · [ops-cv !1489](https://gitcode.com/cann/ops-cv/merge_requests/1489) · [ops-cv !1490](https://gitcode.com/cann/ops-cv/merge_requests/1490) · [ops-cv #1980](https://gitcode.com/cann/ops-cv/issues/1980) · [ops-cv !2827](https://gitcode.com/cann/ops-cv/merge_requests/2827) · [ops-cv #1982](https://gitcode.com/cann/ops-cv/issues/1982) · [ops-cv !2831](https://gitcode.com/cann/ops-cv/merge_requests/2831) · [ops-cv #1984](https://gitcode.com/cann/ops-cv/issues/1984) · [ops-cv !2829](https://gitcode.com/cann/ops-cv/merge_requests/2829) · [ops-cv #1985](https://gitcode.com/cann/ops-cv/issues/1985) · [ops-cv !2832](https://gitcode.com/cann/ops-cv/merge_requests/2832) · [ops-cv #1986](https://gitcode.com/cann/ops-cv/issues/1986) · [ops-cv !2833](https://gitcode.com/cann/ops-cv/merge_requests/2833) · [ops-cv #1987](https://gitcode.com/cann/ops-cv/issues/1987) · [ops-cv !2834](https://gitcode.com/cann/ops-cv/merge_requests/2834) · [ops-cv #1988](https://gitcode.com/cann/ops-cv/issues/1988) · [ops-cv !2835](https://gitcode.com/cann/ops-cv/merge_requests/2835) · [ops-cv #1989](https://gitcode.com/cann/ops-cv/issues/1989) · [ops-cv !2836](https://gitcode.com/cann/ops-cv/merge_requests/2836) · [ops-cv #1990](https://gitcode.com/cann/ops-cv/issues/1990) · [ops-cv !2837](https://gitcode.com/cann/ops-cv/merge_requests/2837) · [ops-cv #1991](https://gitcode.com/cann/ops-cv/issues/1991) · [ops-cv !2838](https://gitcode.com/cann/ops-cv/merge_requests/2838) · [ops-cv #1992](https://gitcode.com/cann/ops-cv/issues/1992) · [ops-cv !2839](https://gitcode.com/cann/ops-cv/merge_requests/2839) · [ops-cv #1993](https://gitcode.com/cann/ops-cv/issues/1993) · [ops-cv !2840](https://gitcode.com/cann/ops-cv/merge_requests/2840) · [ops-cv #1994](https://gitcode.com/cann/ops-cv/issues/1994) · [ops-cv !2841](https://gitcode.com/cann/ops-cv/merge_requests/2841) · [ops-cv #1995](https://gitcode.com/cann/ops-cv/issues/1995) · [ops-cv !2842](https://gitcode.com/cann/ops-cv/merge_requests/2842) · [ops-cv #1996](https://gitcode.com/cann/ops-cv/issues/1996) · [ops-cv !2843](https://gitcode.com/cann/ops-cv/merge_requests/2843) · [ops-cv #1997](https://gitcode.com/cann/ops-cv/issues/1997) · [ops-cv !2844](https://gitcode.com/cann/ops-cv/merge_requests/2844) · [ops-cv #1998](https://gitcode.com/cann/ops-cv/issues/1998) · [ops-cv !2845](https://gitcode.com/cann/ops-cv/merge_requests/2845)

**补充复核（2026-12-23）**　#1788 报告两条内核单测未传递比较脚本的失败状态，文件未配对或元素数不同也可能误过。!2495 已合入，另含索引位宽修复。 比较器的失败结果必须传递到单测断言。该问题与 #880 同因。 令一份输出数值错误，再分别删除一份文件和截断一个元素，断言脚本及上层单测均失败。

[ops-cv #1788](https://gitcode.com/cann/ops-cv/issues/1788) · [ops-cv !2495](https://gitcode.com/cann/ops-cv/merge_requests/2495)

**补充复核（2026-12-23）**　!3487 从实际 CLI 提取入口并替换比较函数，说明比较失败未反映在退出状态。该提案已关闭。 与 #880 的脚本层丢弃比较结果同因。 分别令比较函数返回真和假，断言进程退出码及调用方断言一致。

[ops-cv !3487](https://gitcode.com/cann/ops-cv/merge_requests/3487)

## 测试盲区 · 池化值与索引输出参数传反，测试未检查任一缓冲（2026-12-23）

公开跟进核实 RoiPoolingWithArgMax 的测试实参与 kernel 形参顺序相反。!1494 提案已关闭。 输出数据和索引分别使用浮点、整数缓冲，两个槽位次序错误且均无数值检查，运行成功不能发现写错目标。

用每个窗口具有唯一最大值的输入，同时验证池化值、索引 dtype 和索引对应的实际元素。

[ops-cv #881](https://gitcode.com/cann/ops-cv/issues/881) · [ops-cv !1494](https://gitcode.com/cann/ops-cv/merge_requests/1494)

## 测试盲区 · 只打印比较结果或把执行成功写成精度通过（2026-12-23）

Fast Kernel Launch pytest 只输出 torch.allclose 布尔值。!1992 已合入实际断言。ImgWarpResize GEIR 示例执行后无条件宣称精度通过，!2320 已修改为检查输出维度。 测试进程可能成功退出，底层比较结果却是 false。形状校验也不能证实数值正确。

保持形状不变，只改一个输出值，检查 pytest 与示例的最终结论。报告应区分执行、形状和数值三项。

[ops-cv #1211](https://gitcode.com/cann/ops-cv/issues/1211) · [ops-cv !1992](https://gitcode.com/cann/ops-cv/merge_requests/1992) · [ops-cv #1485](https://gitcode.com/cann/ops-cv/issues/1485) · [ops-cv !2320](https://gitcode.com/cann/ops-cv/merge_requests/2320) · [代码 test_upsamplenearest3d.py](https://gitcode.com/cann/ops-cv/blob/ddd12ed53e65a7cf39db84c61fe4ba52ed4eb5f2/examples/fast_kernel_launch_example/tests/upsample_nearest3d/test_upsamplenearest3d.py)

**补充复核（2026-12-23）**　GEIR 示例运行图并导出结果后打印精度通过，未展示参考计算或数值核对。!3314 关闭未合入。 与 #1211 同属把执行成功写成精度通过。 注入错误结果，确认示例明确报告未校验或比较失败。

[ops-cv #2449](https://gitcode.com/cann/ops-cv/issues/2449) · [ops-cv !3314](https://gitcode.com/cann/ops-cv/merge_requests/3314)

## 测试盲区 · 误差阈值比较放过有限值与 NaN 或无穷的差异（2026-12-23）

共享 AICPU CompareResult 和两个 FP16 样例均有报告。!2597 已合入非有限值分支和回归。!1989、!2810 关闭未合入，#1240 涉及的旧实验目录另有下线说明。 比较器只在误差大于阈值时判错，NaN 与阈值的有序比较为假。相对误差还可能因参考为无穷而生成 NaN。AICPU 共享实现还涉及复数分量。

在实测和参考两侧分别放置 NaN、正负无穷和有限值，按语义逐项断言，复数实虚部分开验证。

[ops-cv #1240](https://gitcode.com/cann/ops-cv/issues/1240) · [ops-cv !1989](https://gitcode.com/cann/ops-cv/merge_requests/1989) · [ops-cv #1769](https://gitcode.com/cann/ops-cv/issues/1769) · [ops-cv !2597](https://gitcode.com/cann/ops-cv/merge_requests/2597) · [ops-cv #1963](https://gitcode.com/cann/ops-cv/issues/1963) · [ops-cv !2810](https://gitcode.com/cann/ops-cv/merge_requests/2810) · [代码 aicpu_test_utils.cpp](https://gitcode.com/cann/ops-cv/blob/8bf22944fff919cf4c6e022c45f66e8a1fb8fee8/tests/ut/op_kernel_aicpu/utils/aicpu_test_utils.cpp)

## 测试盲区 · 测试标杆与内核在半整数位置使用不同舍入规则（2026-12-23）

Yuv444ToYuv422 的两个旧参考对 0.5 和 2.5 给出 0、2，设备 roundf 得到 1、3。!1990 未合入，跟进说明旧实验目录已下线。 NumPy 默认舍入到最近偶数，与设备在半整数处远离零的规则不同。故障属于历史判据差异，不能外推到当前主线实现。

选择恰好半整数及两侧相邻可表示数，核对舍入、裁剪和转整顺序。

[ops-cv #1241](https://gitcode.com/cann/ops-cv/issues/1241) · [ops-cv !1990](https://gitcode.com/cann/ops-cv/merge_requests/1990)

**补充复核（2026-12-23）**　!3950 已合入，报告 950 上原有 2.5 转为 3，改为与 910B 一致的半值取偶，15 个 L0 用例逐字节一致。 与 #1241 同属半整数规则分歧，但这里是 YUV4442YUV422 的设备侧修改。不能据此判断原实验目录的 Yuv444ToYuv422 已修复。 分别对两个实现核对半整数及其左右值，再按奇偶图宽分开验证色度通道。

[ops-cv !3950](https://gitcode.com/cann/ops-cv/merge_requests/3950)

## 测试盲区 · 把 ND 存储格式当作图像通道布局（2026-12-23）

Rgb2yuv422 主参考将合法 NHWC [1,2,4,3] 读作通道数为 2，辅助参考又固定认末维通道。!1991 已合入。 ND 描述存储，逻辑通道轴由 data_format 决定。忽略属性会使合法布局被拒或按错误通道读取。

对语义等价的 NCHW、NHWC 输入使用相同 ND 标记，分别核验三通道提取及输出转换。

[ops-cv #1242](https://gitcode.com/cann/ops-cv/issues/1242) · [ops-cv !1991](https://gitcode.com/cann/ops-cv/merge_requests/1991)

## 测试盲区 · 同尺寸快捷分支漏检 dtype，标杆跳过了梯度散射（2026-12-23）

#1342 以 CPU 调用复现。!2124 已关闭，!2326 已合入，修改 golden 和边界用例。 ResizeBilinearV2Grad 设备的 ALL_COPY 要求空间尺寸与输入输出 dtype 均相同。旧参考只检查尺寸，FP32 梯度配低精度图像、显式非默认比例时误走拷贝。

固定空间尺寸，交叉切换图像与梯度精度及 scales，分别验证全拷贝和散射分支的输出。

[ops-cv #1342](https://gitcode.com/cann/ops-cv/issues/1342) · [ops-cv !2124](https://gitcode.com/cann/ops-cv/merge_requests/2124) · [ops-cv !2326](https://gitcode.com/cann/ops-cv/merge_requests/2326)

## 测试盲区 · 参考实现共用错误裁剪规则，彼此一致仍可能同时出错（2026-12-23）

Crop 的 golden 与 Torch third_party 都经 _normalize 构造尺寸。!2325 关闭，!2327 已合入前缀保持逻辑。 直接使用目标张量完整形状会裁掉 axis 之前本应原样保留的维度。两个参考共享预处理，因此相互对照也发现不了这一偏差。

让目标与输入的批次和通道维不同，独立按 x_shape[:axis]+size_shape[axis:] 验算形状和内容。

[ops-cv #1497](https://gitcode.com/cann/ops-cv/issues/1497) · [ops-cv !2325](https://gitcode.com/cann/ops-cv/merge_requests/2325) · [ops-cv !2327](https://gitcode.com/cann/ops-cv/merge_requests/2327)

## 测试盲区 · 第三方参考的参数绑定失败和默认值回退（2026-12-23）

多个 resize 测试入口存在输入名与实例参数冲突、设备属性丢失或三方适配偏差。!2350、!2442 已合入，涉及的算子有重叠。 按名字绑定参数时，算子 self 与实例槽可冲突。构造参数绑定异常被忽略后，device 或 input_formats 丢失，参考可能按错误默认值生成。单纯加载失败未算作数值错判。

显式指定非常用布局和设备，观察第三方实现收到的实参及运行后端。核对实际发现的用例清单和独立参考输出。

[ops-cv #1520](https://gitcode.com/cann/ops-cv/issues/1520) · [ops-cv !2350](https://gitcode.com/cann/ops-cv/merge_requests/2350) · [ops-cv #1599](https://gitcode.com/cann/ops-cv/issues/1599) · [ops-cv !2442](https://gitcode.com/cann/ops-cv/merge_requests/2442)

**补充复核（2026-12-23）**　Dilation2DBackpropInput 的 TF 参考因 pads 等参数发生 GOLDEN_FAILURE。!3172、!3173 已合入，作者报告在 CPU 服务端补适配后各 4 例拿到三方输出，未做真实 950 与 GPU 对照。 同 #1520，测试框架参数不能直接作为三方接口的实参。 分别运行 VALID 和 SAME，检查第三方参考确实返回，并记录实际参与交叉比较的参数。

[ops-cv #2312](https://gitcode.com/cann/ops-cv/issues/2312) · [ops-cv !3172](https://gitcode.com/cann/ops-cv/merge_requests/3172) · [ops-cv !3173](https://gitcode.com/cann/ops-cv/merge_requests/3173)

**补充复核（2026-12-23）**　!3538 说明服务端按位置传张量、按名称传标量且不下发纯输出，旧逻辑读取 aligned 等参数时触发 IndexError，进而返回 GOLDEN_FAILURE。!3538 尚未合入，!3709 已关闭。 同 #1520，适配器与实际第三方参数绑定方式不一致。 分别用位置和按名方式传参，检查同值等价、缺失必填参数时明确失败。

[ops-cv !3538](https://gitcode.com/cann/ops-cv/merge_requests/3538) · [ops-cv !3709](https://gitcode.com/cann/ops-cv/merge_requests/3709)

## 测试盲区 · 相近比例的对数公式用于极小正比值时产生负无穷（2026-12-23）

RotatedBoxEncode 在 wa=16777220、wg=1 时，Host 与 Torch 参考可同时给出错误的负无穷。!3142 已合入，另三份关联提案未合入。 FP32 中先减后除使 (wg-wa)/wa 舍入到 -1，再计算 log1p 会丢失原本有限的 log(wg/wa)。补丁对远比例改用直接比值。仅按可迁移的参考数值问题登记。

比较极小正比例、接近 1 和分支阈值两侧，与 FP64 直接比值对数对照，单独检查有限性。

[ops-cv #1521](https://gitcode.com/cann/ops-cv/issues/1521) · [ops-cv !2352](https://gitcode.com/cann/ops-cv/merge_requests/2352) · [ops-cv !2409](https://gitcode.com/cann/ops-cv/merge_requests/2409) · [ops-cv !3051](https://gitcode.com/cann/ops-cv/merge_requests/3051) · [ops-cv !3142](https://gitcode.com/cann/ops-cv/merge_requests/3142)

## 测试盲区 · float64 未注册容差而沿用 float32 的宽松判据（2026-12-23）

#1632 仍开放，早期提案 !2492 关闭。已合入的 !2553 明确补齐同一 golden 的 float64 档和 Torch 入口。 GridSampler2D 自定义核不接收 float64。aclnn 和 Torch 走内置 AICPU，旧容差表缺双精度档，降精度可能漏检。!2553 在相应位置采用 binary_equal。

构造 float32 舍入后不可区分的相邻双精度值，检查实际调用路径与最终容差档，避免向自定义核误归因。

[ops-cv #1632](https://gitcode.com/cann/ops-cv/issues/1632) · [ops-cv !2492](https://gitcode.com/cann/ops-cv/merge_requests/2492) · [ops-cv !2553](https://gitcode.com/cann/ops-cv/merge_requests/2553)

## 测试盲区 · 插值过零点的相对误差放大及标杆精度与设备不一致（2026-12-23）

九个缩放算子的参考逻辑和判据有公开复核。!2491 已合入，修改九份 golden。 纯相对误差会放大近零结果的舍入噪声。部分参考经框架升精度后以 FP64 生成权重或累加，偏离被测 FP32 路径，部分等尺寸和显式 scales 分支也不一致。

分别比较过零点、同尺寸、非默认比例与混合精度，保留高精度真值和按算子契约计算的参考，分开判断容差与索引错误。

[ops-cv #1752](https://gitcode.com/cann/ops-cv/issues/1752) · [ops-cv !2491](https://gitcode.com/cann/ops-cv/merge_requests/2491)

## 测试盲区 · 空产物、缺文件或字节不完整时，比较器仍可能成功（2026-12-23）

#1930 的复核称五处中一处已修、四处仍有问题。其他样本涉及缺失文件被跳过、空输入通过、尾部残字节被忽略或长度不一致。抽查 !2824、!2825、!2848 和 !2876 的校验改动。该批提案已关闭，不能据此认定已修复。 逐元素全称判断对空数组可返回真，按完整元素读取时可能忽略尾字节，广播还可掩盖形状差异。跳过缺失样本且不记失败也会高估通过率。

按清单核对有效样本数、文件是否存在、精确字节数和形状，注入缺失、零字节、残字节及可广播的错形状。合法空结果另按预期形状处理。

[ops-cv #1930](https://gitcode.com/cann/ops-cv/issues/1930) · [ops-cv !2940](https://gitcode.com/cann/ops-cv/merge_requests/2940) · [ops-cv !2952](https://gitcode.com/cann/ops-cv/merge_requests/2952) · [ops-cv #1964](https://gitcode.com/cann/ops-cv/issues/1964) · [ops-cv !2811](https://gitcode.com/cann/ops-cv/merge_requests/2811) · [ops-cv #1977](https://gitcode.com/cann/ops-cv/issues/1977) · [ops-cv !2824](https://gitcode.com/cann/ops-cv/merge_requests/2824) · [ops-cv #1978](https://gitcode.com/cann/ops-cv/issues/1978) · [ops-cv !2825](https://gitcode.com/cann/ops-cv/merge_requests/2825) · [ops-cv #1979](https://gitcode.com/cann/ops-cv/issues/1979) · [ops-cv !2826](https://gitcode.com/cann/ops-cv/merge_requests/2826) · [ops-cv #1999](https://gitcode.com/cann/ops-cv/issues/1999) · [ops-cv !2846](https://gitcode.com/cann/ops-cv/merge_requests/2846) · [ops-cv #2000](https://gitcode.com/cann/ops-cv/issues/2000) · [ops-cv !2847](https://gitcode.com/cann/ops-cv/merge_requests/2847) · [ops-cv #2001](https://gitcode.com/cann/ops-cv/issues/2001) · [ops-cv !2848](https://gitcode.com/cann/ops-cv/merge_requests/2848) · [ops-cv #2002](https://gitcode.com/cann/ops-cv/issues/2002) · [ops-cv !2849](https://gitcode.com/cann/ops-cv/merge_requests/2849) · [ops-cv #2004](https://gitcode.com/cann/ops-cv/issues/2004) · [ops-cv !2851](https://gitcode.com/cann/ops-cv/merge_requests/2851) · [ops-cv #2029](https://gitcode.com/cann/ops-cv/issues/2029) · [ops-cv !2876](https://gitcode.com/cann/ops-cv/merge_requests/2876)

## 测试盲区 · 比较器把参考值与自身比较，实测输出未参与（2026-12-23）

!2830 的差异显示 ResizeUpsampleTrilinear 310P 脚本使用 np.isclose(tmp_gold,tmp_gold,...)。该提案关闭未合入。 参考与自身比较时，任意错误的实测文件都不能改变结论。两个脚本还丢弃比较结果。

仅修改实测输出一个足以超差的元素，确认比较布尔值、进程状态和外层测试都失败。

[ops-cv #1983](https://gitcode.com/cann/ops-cv/issues/1983) · [ops-cv !2830](https://gitcode.com/cann/ops-cv/merge_requests/2830)

## 测试盲区 · TTK 按完整 API 名找不到指定标杆，回退仍可能报通过（2026-12-23）

Dilation2DBackpropInput 的 TF E2E 测试显式指定插件，日志仍为 Scanned 0 custom golden.e2e functions，默认 CPU 参考可给出 PASS。!2958 已合入，作者报告九例命中独立标杆，三组定向梯度与手算一致。!4047 另报告 ExtractImagePatches 的 TF 通路未解析标杆，提案仍开放。 短名注册无法匹配用例中的完整 API 名，默认 CPU 参考又能正常执行，精度栏通过不能证明指定标杆曾参与计算。

分别按短名和完整 API 调用，记录实际匹配的 Spec、函数命中次数与参数。指定插件未命中时中止精度验收，并用手算小样本复核。

[ops-cv #2094](https://gitcode.com/cann/ops-cv/issues/2094) · [ops-cv !2958](https://gitcode.com/cann/ops-cv/merge_requests/2958) · [ops-cv !4047](https://gitcode.com/cann/ops-cv/merge_requests/4047)

## 测试盲区 · 精度报告表头错位，失败样本细项显示为缺失（2026-12-23）

原始失败样本三项精度 91.25%、82.50%、73.75% 在报告中均显示为 N/A。跟进确认表头与数据列不一致。!3169 关闭未合入。 汇总脚本预置单一 precision 列，读取时却按动态、常量、二进制三项指标取列。错误发生在报告层，已有材料未显示 PASS/FAIL 翻转。

用三个互不相同的已知指标构造失败记录，逐列核对源文件、CSV 汇总、终端表格和最终状态。

[ops-cv #2310](https://gitcode.com/cann/ops-cv/issues/2310) · [ops-cv !3169](https://gitcode.com/cann/ops-cv/merge_requests/3169)

## 测试盲区 · 特定 dtype 的失败未计入总失败数（2026-12-23）

GammaCorrection 的示例仅记录三项 BF16 路径的非零状态。!3319 提出将其计入总失败数，关闭未合入，未核实上板现象。 汇总结果只依赖 totalFailures，遗漏支持 BF16 平台上的数值不匹配时仍可能打印 ALL PASS。

单独令 BF16 结果不匹配，确认汇总失败且退出非零。平台不支持时单列跳过原因。

[ops-cv #2454](https://gitcode.com/cann/ops-cv/issues/2454) · [ops-cv !3319](https://gitcode.com/cann/ops-cv/merge_requests/3319)

## 测试盲区 · ST 合并未保留文件或记录边界，结果行被丢弃或粘连（2026-12-23）

含空格的 kernel case_result.csv 被略过，!3463 已关闭未合入。另一个样例的首文件以 a,FAIL 结束且无末尾换行，下一文件的 b,PASS 与之拼接为 FAILb。!3977 已合入逐行合并修复。 路径按空白切分会丢失文件，直接追加文本会破坏 CSV 的行边界。两者都会让汇总结果与原始测试集合不一致。

文件名含空格、缺末尾换行、首文件仅含表头时，逐项核对原始文件清单和汇总中的用例标识、列数、FAIL 数。

[ops-cv #2598](https://gitcode.com/cann/ops-cv/issues/2598) · [ops-cv !3463](https://gitcode.com/cann/ops-cv/merge_requests/3463) · [ops-cv #2868](https://gitcode.com/cann/ops-cv/issues/2868) · [ops-cv !3977](https://gitcode.com/cann/ops-cv/merge_requests/3977)

## 测试盲区 · where 未选中的 log1p 分支在反向产生 NaN（2026-12-23）

RotatedBoxEncode 参考前向改为分区选式后，TorchImpl 在极端比例下仍可能产生非有限参考梯度。!3471 已合入。 远比例时 FP32 仍可使 t=-1。where 前向选择有限分支，未使用的 log1p 分支仍参与求导，零上游梯度乘无穷导数产生 NaN。修复将该分支输入下限设为 -0.5。

同时检查前向和两个输入的参考梯度，覆盖 t=-1 及 &#124;t&#124;=0.5 附近。保留 FP64 对照。

[ops-cv #2618](https://gitcode.com/cann/ops-cv/issues/2618) · [ops-cv !3471](https://gitcode.com/cann/ops-cv/merge_requests/3471) · [代码 golden.py](https://gitcode.com/cann/ops-cv/blob/d12063f045676899be7d9909879b60fef75f8c39/objdetect/rotated_box_encode/tests/assets/golden.py)

## 测试盲区 · 日志管道掩盖测试进程提前失败（2026-12-23）

本地检查用例令 kernel UT 退出 7 且不打印规定关键字，tee 成功后流程继续。PreSmoke 的示例也可提前失败仍报成功。!3570 已合入本地三条日志管道的退出状态检查，!3606 和 !3667 关闭。 只检查 tee 的返回值和固定日志文字，测试未跑完且没有输出失败标记时会漏报。

用不含失败关键字的非零退出和含失败标记的零退出分别验证，检查子进程与汇总退出码，并确认全量流程完成必要的诊断收尾。

[ops-cv #2659](https://gitcode.com/cann/ops-cv/issues/2659) · [ops-cv !3606](https://gitcode.com/cann/ops-cv/merge_requests/3606) · [ops-cv #2687](https://gitcode.com/cann/ops-cv/issues/2687) · [ops-cv !3570](https://gitcode.com/cann/ops-cv/merge_requests/3570) · [ops-cv !3667](https://gitcode.com/cann/ops-cv/merge_requests/3667)

## 测试盲区 · 仿真器中止内核，单测仍按 tiling 成功报告通过（2026-12-23）

GridSample 四个用例在 CPU 仿真中触发 TransDataTo5HD 尺寸检查失败，内核被中止，测试仍显示 OK。!3620 合入的处理是以 #if 0 暂停这四例，!3623 尚开放，#2668 仍开放。 用例只断言 tiling 成功，仿真器的异常未传给测试框架，也没有核对输出。暂时停用用例仍缺少相应覆盖。

恢复用例前，用非法尺寸确认内核中止能使测试失败，使用合法尺寸与预填哨兵逐项核验写回，另记录实际执行的测试数。

[ops-cv #2668](https://gitcode.com/cann/ops-cv/issues/2668) · [ops-cv !3620](https://gitcode.com/cann/ops-cv/merge_requests/3620) · [ops-cv !3623](https://gitcode.com/cann/ops-cv/merge_requests/3623)

## 测试盲区 · 当前包未生效，样例或 ST 仍可能使用旧包（2026-12-23）

示例安装入口返回 17，旧包足以让随后运行的示例返回 0。!3725 已合入，安装失败时跳过示例并返回 17。另有跳过编译时 touch 保留同名非空旧包的报告，!3726 已关闭未合入。 仅看示例是否运行成功、或按包是否非空判断本轮构建，均无法确认实际测试了当前代码。

预装旧版本后模拟安装失败，再用已有非空包进入跳过编译分支。校验安装退出码、包来源和被测版本，失败或跳过时不得生成当前版本通过结论。

[ops-cv #2707](https://gitcode.com/cann/ops-cv/issues/2707) · [ops-cv !3725](https://gitcode.com/cann/ops-cv/merge_requests/3725) · [ops-cv #2708](https://gitcode.com/cann/ops-cv/issues/2708) · [ops-cv !3726](https://gitcode.com/cann/ops-cv/merge_requests/3726)

## 测试盲区 · 参考实现遗漏连续切片的存储偏移，裁剪读到前一批（2026-12-23）

Crop 的 Torch 参考对 arange(32).reshape(2,1,4,4)[1:] 取 axis=2、offsets=[1]、目标 [1,1,2,2] 时，得到 [[5,6],[9,10]]，直接切片及 NumPy 标杆为 [[21,22],[25,26]]。!3797 为未合入提案。 该视图已经连续，contiguous() 后仍有 16 个元素的起始偏移。as_strided_copy 所需的绝对偏移只计入裁剪距离。

用跨批次值互异的输入，覆盖零偏移、连续非零偏移、转置视图。连续化后重新读取 storage_offset，再叠加裁剪距离并与直接切片对照。

[ops-cv #2756](https://gitcode.com/cann/ops-cv/issues/2756) · [ops-cv !3797](https://gitcode.com/cann/ops-cv/merge_requests/3797)

## 测试盲区 · 合法空输入在标杆生成或序列化阶段失败（2026-12-23）

AnchorResponseFlags 对空框返回 Torch 张量，调用 NumPy 的 tobytes 时报错。!3798 报告 FP16、FP32 空框及单框 CPU 对照，提案未合入。!2316 已修复最近邻参考在零 batch 时 reshape 中无法推断 -1 的问题。 空输入可能仍需输出定长全零标志，也可能要求返回具有明确形状的空张量。标杆分支漏掉类型转换或依赖含零乘积推断维度，导致合法边界未进入数值核验。

输入 (0,4) 空框、特征图 [2,3]、每点 2 个锚框时核对 12 个 uint8 零标志和序列化。输入 (0,2,3,4) 放大至 [6,8] 时核对 (0,2,6,8) 的空结果及 dtype。

[ops-cv #2757](https://gitcode.com/cann/ops-cv/issues/2757) · [ops-cv !3798](https://gitcode.com/cann/ops-cv/merge_requests/3798) · [ops-cv !2316](https://gitcode.com/cann/ops-cv/merge_requests/2316)

## 测试盲区 · 浮点数值相等掩盖逐位比较中的正负零差异（2026-12-23）

Scharr 对照脚本默认声称逐位一致。!3800 已将浮点相等改为 uint32 位模式比较。 数值上 +0 与 -0 相等，直接比较浮点数组不能验证位级契约。只在要求位级一致的模式下构成漏检。

用仅符号位相反的零值检查默认逐位模式，并将其与非零容差的数值模式分开测试。

[ops-cv #2762](https://gitcode.com/cann/ops-cv/issues/2762) · [ops-cv !3800](https://gitcode.com/cann/ops-cv/merge_requests/3800) · [代码 compare_with_cv2.py](https://gitcode.com/cann/ops-cv/blob/bb0b3c6a928affc0271a34753791c02a07fd3b5d/experimental/image/scharr/tests/golden/compare_with_cv2.py)

## 测试盲区 · 将实测梯度放在 allclose 的参考侧，阈值随误差变化（2026-12-23）

ThreeInterpolateBackward 5HD 测试以 1 为真值，1.0011005 被放过，0.9989005 被拒。公开跟进确认参数顺序有误。!3840 仍开放。 np.allclose 按第二个参数的幅度计算相对容差。旧脚本传入 golden、real_result，补丁改为实测在前，固定参考在后。

按 atol=0.0001、rtol=0.001，用同一真值两侧边界样本校验比较器返回值和进程退出码。

[ops-cv #2794](https://gitcode.com/cann/ops-cv/issues/2794) · [ops-cv !3840](https://gitcode.com/cann/ops-cv/merge_requests/3840)

## 测试盲区 · 显式缩放与形状比不符时，参考是否钳位决定梯度归属（2026-12-23）

!3779 记录梯度和由 −66 变为 7 的实例，并按接口约定确认此处属于既定行为。已合入文档和参考修订，未修改设备核。 指定平台在 align_corners=false、正 scales 与形状比不一致时不把越界索引钳到末个源位置。按钳位公式构建参考或强求梯度总和守恒会误判。

分别验证默认、与形状一致及不一致的显式比例，按接口定义逐位置展开累加区间。

[ops-cv #2799](https://gitcode.com/cann/ops-cv/issues/2799) · [ops-cv !3779](https://gitcode.com/cann/ops-cv/merge_requests/3779)

## 测试盲区 · Python 优化模式移除断言，初始化和精度检查一并消失（2026-12-23）

ConnectedComponentsWithStats 的 ST 在 -O 下跳过 assert 内的 cc_init，却标记初始化成功并调用 cc_finalize，返回码及输出对比也被删去。!4018 用主机替身覆盖普通、-O、-OO 三种模式。!3985 在 RotatedOverlaps 中另报告系数偏差漏检。两项提案均未合入。 依赖 assert 执行必要调用或判定，启用优化后测试代码的执行路径发生变化。

把初始化、状态检查和数值比较移出 assert，在三种模式下构造失败码、错误统计量和系数偏差，检查异常、退出码、初始化与清理计数。

[ops-cv #2902](https://gitcode.com/cann/ops-cv/issues/2902) · [ops-cv !4018](https://gitcode.com/cann/ops-cv/merge_requests/4018) · [ops-cv !3985](https://gitcode.com/cann/ops-cv/merge_requests/3985)

## 测试盲区 · 输出缺项被 NumPy 广播补齐，容差比较误通过（2026-12-23）

!3488 的四个比较脚本覆盖 AddExample、DeformableRoiPoolGrad、RoiAlignRotated 和 RotatedFeatureAlign。作者报告单个实测值对四个相同参考值原先通过，新增形状检查后拒绝，完整等值输出仍通过。提案未合入。 比较器在核对形状前进行 NumPy 运算，广播把一个值复用到多个位置，无法识别截短的输出。

先核对 shape 和元素数，再做误差计算。把相同常数截为一个元素，另用同元素数不同形状、完整等值输出做对照。

[ops-cv !3488](https://gitcode.com/cann/ops-cv/merge_requests/3488)

## 测试盲区 · 按逐位或过严精度标准验收浮点散射累加（2026-12-23）

!3641 记录多次 FP16 上板匹配率低于 99%，按该算子归约注记调整至 2 ULP。!4034 将另一算子的 binary_equal 改为 cross_check L0。两项均已合入。 多个贡献值在 FP16 舍入后原子累加，或以不同顺序进行浮点散射，允许误差取决于实际计算路径。按纯搬运判断会误拒合规输出。

按算子精度标准验证允许误差，保留更高精度参考和超限反例。单项 2 ULP 不能推广到其他内核。

[ops-cv !3641](https://gitcode.com/cann/ops-cv/merge_requests/3641) · [ops-cv !4034](https://gitcode.com/cann/ops-cv/merge_requests/4034)

**补充复核（2026-12-23）**　#2677 原报告把误差归于 FP16 累加。!3641 按该算子的归约注记将验收标准从 1 ULP 调整到 2 ULP，已合入。 同 !3641 的判据案例。仅凭原阈值下的失败率无法判定输出超出规定容差。 保留相同输入和高精参考，同时记录 1 ULP 与 2 ULP 的覆盖率及超过规定边界的样本。

[ops-cv #2677](https://gitcode.com/cann/ops-cv/issues/2677)

## 测试盲区 · 符号零注入覆盖多行输入，错误采样索引仍能通过（2026-12-23）

UpsampleNearest3D 和 ResizeNearestNeighborV2 的 ST 都有此现象。!3704、!3778 已合入，!3851 回合至 9.3.0 分支。!3701 关闭。 输入钩子将每行前两列都覆写为同样的符号零。输出只采首列的用例中，选对或选错高度索引都会得到相同结果。修订后只改开头两个位置。

让各行、通道和深度可区分，分别变更采样索引，确认错误结果会导致失败，同时保留符号零覆盖。

[ops-cv !3701](https://gitcode.com/cann/ops-cv/merge_requests/3701) · [ops-cv !3704](https://gitcode.com/cann/ops-cv/merge_requests/3704) · [ops-cv !3778](https://gitcode.com/cann/ops-cv/merge_requests/3778) · [ops-cv !3851](https://gitcode.com/cann/ops-cv/merge_requests/3851)

**补充复核（2026-12-23）**　#2714 第五项记录测试输入钩子使高度采样错误无法被检测。对应 !3704 已合入。 与 !3701 相同，特殊值覆盖多个候选行会让错误取点产生相同输出。 给不同高度设置独立行标识，并确认特殊值注入后各候选行仍能区分。

[ops-cv #2714](https://gitcode.com/cann/ops-cv/issues/2714)

**补充复核（2026-12-23）**　#2798 对 UpsampleNearest2D 与 1D 提供了补充验证。设备导出结果能区分第 0 和第 7 行的采样值，修改后两组 ST 各 5 例通过。 与 !3701 相同，向多行同一列写入相同的符号零会削弱错行检测能力。 同时验证符号位和行号。将正确采样行替换为另一行，确保错误结果无法通过。

[ops-cv #2798](https://gitcode.com/cann/ops-cv/issues/2798)

## 测试盲区 · 非精确最近邻的反向标杆误用 nearest-exact（2026-12-23）

!3785 指出 UpsampleNearest2dGrad 的文档规定 exact_mode=false，UT 生成脚本却调用 nearest-exact。原有 4×4→16×16 的两套索引相同。提案报告更正后另三组非整数比例的 FP16、FP32 结果均与独立累加一致，尚未合入。 两套算法的像素坐标规则不同，整数倍采样掩盖了把梯度加到相邻格点的偏差。

加入 2×3→3×5、3×4→5×7 及缩小用例，按非精确规则 floor(i×输入尺寸/输出尺寸) 逐点累加，再单独验收 Exact 算子。

[ops-cv !3785](https://gitcode.com/cann/ops-cv/merge_requests/3785)

## 测试盲区 · 低精度输入落盘前已用未舍入的梯度生成标杆（2026-12-23）

四个上采样反向 UT 先以随机 FP32 梯度求参考，再将梯度舍入为 FP16 或 BF16 写入文件。!3801 的 CPU 回读试验中，原有 12 项有 7 项失败，提案调整后全部通过，尚未合入。 设备与标杆使用的起始数值不同，比较结果混入输入量化误差。

按实际 dtype 写入再回读输入，从同一批已量化的数值升到 FP32 计算参考，覆盖 FP16、BF16、FP32 及梯度累加。

[ops-cv !3801](https://gitcode.com/cann/ops-cv/merge_requests/3801)

## 测试盲区 · 标杆转置到通道优先计算后按错误顺序落盘（2026-12-23）

UpsampleNearest UT 把 NHWC 转为 NCHW 调用 PyTorch，写参考文件前漏转回 NHWC。!3802 报告三种 dtype 的三通道测试均失败，修正后连同单通道对照共六项通过。仅 CPU 验证，提案未合入。 单通道时两种内存次序相同，现有用例没有暴露多通道错排。

从真实文件回读互异的三通道像素，以 2×3→4×6 空间复制为独立参考，按 NHWC 逐元素核对两种通道数和各个 dtype。

[ops-cv !3802](https://gitcode.com/cann/ops-cv/merge_requests/3802)

## 测试盲区 · 单测未核对输入读取长度，短文件可改变后续比对范围（2026-12-23）

!3913 报告 PixelShuffle 中读取短文件会改写共用字节数，后续写出或比对只处理部分数据。!3900 的 AddExample 首次读取还会改变第二次读取上限。多份上采样和检测算子的 UT 提案也报告输入生成或读取失败后继续运行。!3902 关闭并归入 !3901，本组未见合入。 测试驱动未分开保存按形状计算的期望长度和读取器回填的实际长度。另有驱动忽略准备命令状态，可能沿用旧输入。

对输入和参考分别保留固定的期望字节数。依次构造短读、文件缺失、数据生成失败和合法空输入，要求异常时停止启动内核，并检查输出长度和比较进程状态。

[ops-cv !3913](https://gitcode.com/cann/ops-cv/merge_requests/3913) · [ops-cv !3900](https://gitcode.com/cann/ops-cv/merge_requests/3900) · [ops-cv !3901](https://gitcode.com/cann/ops-cv/merge_requests/3901) · [ops-cv !3902](https://gitcode.com/cann/ops-cv/merge_requests/3902) · [ops-cv !3903](https://gitcode.com/cann/ops-cv/merge_requests/3903) · [ops-cv !3904](https://gitcode.com/cann/ops-cv/merge_requests/3904) · [ops-cv !3905](https://gitcode.com/cann/ops-cv/merge_requests/3905) · [ops-cv !3906](https://gitcode.com/cann/ops-cv/merge_requests/3906) · [ops-cv !3907](https://gitcode.com/cann/ops-cv/merge_requests/3907) · [ops-cv !3908](https://gitcode.com/cann/ops-cv/merge_requests/3908) · [ops-cv !3909](https://gitcode.com/cann/ops-cv/merge_requests/3909) · [ops-cv !3910](https://gitcode.com/cann/ops-cv/merge_requests/3910) · [ops-cv !3911](https://gitcode.com/cann/ops-cv/merge_requests/3911) · [ops-cv !3914](https://gitcode.com/cann/ops-cv/merge_requests/3914) · [ops-cv !3942](https://gitcode.com/cann/ops-cv/merge_requests/3942) · [ops-cv !3943](https://gitcode.com/cann/ops-cv/merge_requests/3943) · [ops-cv !3944](https://gitcode.com/cann/ops-cv/merge_requests/3944) · [ops-cv !3945](https://gitcode.com/cann/ops-cv/merge_requests/3945) · [ops-cv !3947](https://gitcode.com/cann/ops-cv/merge_requests/3947) · [ops-cv !3948](https://gitcode.com/cann/ops-cv/merge_requests/3948) · [ops-cv !3803](https://gitcode.com/cann/ops-cv/merge_requests/3803)

## 测试盲区 · Kernel 常量依赖输入按错参数名匹配，显式值失效（2026-12-23）

#13 的第 2 项与 !12 显示 attr_inputs 查找使用动态函数参数而非 op_info 的实际输入名。 指定的控制输入未真正进入本次测试。

用与随机默认值明显不同的常量，核对构图及执行两端实际值。

[ops-test-kit #13](https://gitcode.com/cann/ops-test-kit/issues/13) · [ops-test-kit !10](https://gitcode.com/cann/ops-test-kit/merge_requests/10) · [ops-test-kit !12](https://gitcode.com/cann/ops-test-kit/merge_requests/12)

## 测试盲区 · BF16 类对象解析失败，stat_rel_err 误用 FP32 阈值（2026-12-23）

#35 正文与 !39 均定位到 _dtype_str 把 ml_dtypes.bfloat16 类名转成带多余字符的字符串，查表失败后回退到 2⁻¹³。 低精度结果被更严阈值误拒，原报告标题只写 float16，正文指向 BF16。

用同一 BF16 数组分别传类型对象和 dtype 实例，核对标准名称、阈值及结果。

[ops-test-kit #35](https://gitcode.com/cann/ops-test-kit/issues/35) · [ops-test-kit !39](https://gitcode.com/cann/ops-test-kit/merge_requests/39)

## 测试盲区 · worker 级随机播种让同一用例输入随并发调度变化（2026-12-23）

#45 记录固定种子两轮结果不同。!404 已按种子与用例名派生并重新播种。 对照实验未保持输入一致。与上游算子插件自己漏传 PyTorch 种子分开。

固定种子和用例名，交换顺序、并发数后逐字节比输入。

[ops-test-kit #45](https://gitcode.com/cann/ops-test-kit/issues/45) · [ops-test-kit !404](https://gitcode.com/cann/ops-test-kit/merge_requests/404)

## 测试盲区 · 没有实际执行精度比较仍被算为通过（2026-12-23）

#46 和 !404 区分全局关闭参考、算子缺失、输入缺失，分别按跳过或失败统计。 未比较与显式豁免混在一起会高估通过率。

逐项关闭标杆、删去输入、令算子缺失，检查明细和汇总。

[ops-test-kit #46](https://gitcode.com/cann/ops-test-kit/issues/46) · [ops-test-kit !404](https://gitcode.com/cann/ops-test-kit/merge_requests/404)

## 测试盲区 · 原地或别名输入未逐轮复位，更新反复累加污染标杆与实测（2026-12-23）

#47、#171、#475、#539 分别覆盖 E2E、TF mutable-ref、别名写入和自定义 torch_graph。!245、!558、!635 已修正相关分支。 多轮设备测试与单轮参考使用的初值不同，精度或确定性误报。

用非幂等更新，对照单轮、多轮、预热后第一个状态与标杆初值。

[ops-test-kit #47](https://gitcode.com/cann/ops-test-kit/issues/47) · [ops-test-kit #171](https://gitcode.com/cann/ops-test-kit/issues/171) · [ops-test-kit #475](https://gitcode.com/cann/ops-test-kit/issues/475) · [ops-test-kit #539](https://gitcode.com/cann/ops-test-kit/issues/539) · [ops-test-kit !56](https://gitcode.com/cann/ops-test-kit/merge_requests/56) · [ops-test-kit !65](https://gitcode.com/cann/ops-test-kit/merge_requests/65) · [ops-test-kit !245](https://gitcode.com/cann/ops-test-kit/merge_requests/245) · [ops-test-kit !548](https://gitcode.com/cann/ops-test-kit/merge_requests/548) · [ops-test-kit !558](https://gitcode.com/cann/ops-test-kit/merge_requests/558) · [ops-test-kit !635](https://gitcode.com/cann/ops-test-kit/merge_requests/635)

**补充复核（2026-12-23）**　#136 报告原地预热改变性能采样数据，!200 已合入，!201 已关闭。 与已有原地输入跨轮污染同因，材料主要覆盖性能采集。 分别记录预热前后与正式采样的原地输入值。

[ops-test-kit !201](https://gitcode.com/cann/ops-test-kit/merge_requests/201) · [ops-test-kit #136](https://gitcode.com/cann/ops-test-kit/issues/136) · [ops-test-kit !200](https://gitcode.com/cann/ops-test-kit/merge_requests/200)

## 测试盲区 · 余弦比较未处理零范数，窄类型点积先溢出（2026-12-23）

#57 的第 3 项和 !110 的 130 个 int8 127 均可复现相同向量失败。!402 已改为分块 FP64 累积并明确双零、单侧零规则。 点积和范数的中间结果会先于最终相似度失真。

比较相同全零、一侧零、相同大整数向量并核对相似度。

[ops-test-kit #57](https://gitcode.com/cann/ops-test-kit/issues/57) · [ops-test-kit !110](https://gitcode.com/cann/ops-test-kit/merge_requests/110) · [ops-test-kit !402](https://gitcode.com/cann/ops-test-kit/merge_requests/402)

## 测试盲区 · 确定性等级在部分执行通路未生效（2026-12-23）

#63、#87 涉及 E2E 和批一致性场景。#132、#182 分别追到 Kernel 和 GEIR 的 --dl 未传递，!68、!102、!393、!265 修正相关通路。 用例声明确定性但后端未启用该等级，结果无法证明相应能力。

分别核对后端配置、图选项和实际重复执行状态。

[ops-test-kit #63](https://gitcode.com/cann/ops-test-kit/issues/63) · [ops-test-kit #87](https://gitcode.com/cann/ops-test-kit/issues/87) · [ops-test-kit #132](https://gitcode.com/cann/ops-test-kit/issues/132) · [ops-test-kit #182](https://gitcode.com/cann/ops-test-kit/issues/182) · [ops-test-kit !68](https://gitcode.com/cann/ops-test-kit/merge_requests/68) · [ops-test-kit !102](https://gitcode.com/cann/ops-test-kit/merge_requests/102) · [ops-test-kit !265](https://gitcode.com/cann/ops-test-kit/merge_requests/265) · [ops-test-kit !393](https://gitcode.com/cann/ops-test-kit/merge_requests/393)

## 测试盲区 · ACLNN 低比特和非连续输出回读混用存储长度与元素数（2026-12-23）

#65、#163 的读回尺寸已由相关 MR 修正。#676 另复现奇数个 4 位输出解包后多出填充项，!807 提议截断。 主机侧误读或 reshape 失败使设备产物不能按实际形状比对。

用奇偶元素数、非连续输出和屏蔽槽，分别核对存储长度、解包长度及有效项。

[ops-test-kit #65](https://gitcode.com/cann/ops-test-kit/issues/65) · [ops-test-kit #163](https://gitcode.com/cann/ops-test-kit/issues/163) · [ops-test-kit #676](https://gitcode.com/cann/ops-test-kit/issues/676) · [ops-test-kit !74](https://gitcode.com/cann/ops-test-kit/merge_requests/74) · [ops-test-kit !177](https://gitcode.com/cann/ops-test-kit/merge_requests/177) · [ops-test-kit !198](https://gitcode.com/cann/ops-test-kit/merge_requests/198) · [ops-test-kit !250](https://gitcode.com/cann/ops-test-kit/merge_requests/250) · [ops-test-kit !667](https://gitcode.com/cann/ops-test-kit/merge_requests/667) · [ops-test-kit !807](https://gitcode.com/cann/ops-test-kit/merge_requests/807)

**补充复核（2026-12-23）**　!158 明确关联 #65，!173 对多条通路提出按实际字节长度解包四位输出。 同一输出回读问题的补充资料。 核对奇偶长度、载体字节数和实际解包值。

[ops-test-kit !158](https://gitcode.com/cann/ops-test-kit/merge_requests/158) · [ops-test-kit !173](https://gitcode.com/cann/ops-test-kit/merge_requests/173)

## 测试盲区 · stat_rel_err 的固定近零地板放大相消残差（2026-12-23）

#76 对照中好坏内核失败集合无差别，!402 将固定 1e-7 替换为按输出 dtype 取值。 近零点的正常低精度舍入主导最大相对误差。

在同一归约输入下分 FP16、BF16、FP32 检查近零噪声和注入的真实偏差。

[ops-test-kit #76](https://gitcode.com/cann/ops-test-kit/issues/76) · [ops-test-kit !402](https://gitcode.com/cann/ops-test-kit/merge_requests/402)

## 测试盲区 · Kernel 三方执行仍收到定制前的输入（2026-12-23）

#77 报告 customize_inputs 后 GPU 看到原数据，!88 修复 Kernel 自定义输入传递。 设备和第三方在比较两个不同的样本。

令插件替换为特征鲜明的常量，分别读取三路输入。

[ops-test-kit #77](https://gitcode.com/cann/ops-test-kit/issues/77) · [ops-test-kit !88](https://gitcode.com/cann/ops-test-kit/merge_requests/88)

## 测试盲区 · 非连续输入在搬运或图克隆时变稠密（2026-12-23）

#79 的步长 (4608,36,4,1) 最终变成 (4096,32,4,1)。!87 修正设备搬运，!300 涉及 SuperKernel 自动克隆。 用例名标注非连续，执行时未走目标分支。

核对源视图、设备入参和 tiling 收到的 stride。

[ops-test-kit #79](https://gitcode.com/cann/ops-test-kit/issues/79) · [ops-test-kit !87](https://gitcode.com/cann/ops-test-kit/merge_requests/87) · [ops-test-kit !300](https://gitcode.com/cann/ops-test-kit/merge_requests/300)

## 测试盲区 · 输出槽缺失仍被其他槽或其他模式的结果掩盖（2026-12-23）

#94 指出 zip 截短输出和参考。#597 维护者复现 Eager 无输出但 ACLGraph 通过使总判通过，以及一对二数值输出仍进入自定义比较器。!746 已关闭未合并。 与 INF-1761 同属截短配对，TTK 是独立实现。须区分数值槽与明确豁免的辅助槽。

双向增删末尾数值槽，另在 Eager 与图并跑时清空 Eager，检查单模式与总判定。

[ops-test-kit #94](https://gitcode.com/cann/ops-test-kit/issues/94) · [ops-test-kit #597](https://gitcode.com/cann/ops-test-kit/issues/597) · [ops-test-kit !111](https://gitcode.com/cann/ops-test-kit/merge_requests/111) · [ops-test-kit !746](https://gitcode.com/cann/ops-test-kit/merge_requests/746)

## 测试盲区 · NPUSim 已执行但归档前缀不匹配，被误列为精度失败（2026-12-23）

#98 报告 SIM_RECORD_FAILED 后直接标记精度失败，!137 兼容了实际归档前缀。 结果尚未参与数值比较就被判为精度异常。

分别模拟缺少结果、可解析归档和真实精度失败，核查状态与执行日志。

[ops-test-kit #98](https://gitcode.com/cann/ops-test-kit/issues/98) · [ops-test-kit !137](https://gitcode.com/cann/ops-test-kit/merge_requests/137)

## 测试盲区 · cross_check 计算大值差平方时溢出，RMSE 比值异常（2026-12-23）

#104 在极大输入上观察到误报，#126 和 !204 追到 FP32 平方溢出及 inf/inf 处理。!204 已处理非有限比值和溢出场景。 统计量中间上溢被当作设备精度更差。与按固定地板缩放 RMSE 的 #665 分开。

用极大有限值比较相同输出和不同幅度的扰动，逐项核对高精度 RMSE。

[ops-test-kit #104](https://gitcode.com/cann/ops-test-kit/issues/104) · [ops-test-kit #126](https://gitcode.com/cann/ops-test-kit/issues/126) · [ops-test-kit !144](https://gitcode.com/cann/ops-test-kit/merge_requests/144) · [ops-test-kit !186](https://gitcode.com/cann/ops-test-kit/merge_requests/186) · [ops-test-kit !204](https://gitcode.com/cann/ops-test-kit/merge_requests/204)

## 测试盲区 · GEIR 动态 shape 或未知秩在传递中变成具体维度（2026-12-23）

#107 记录 ori_shape 为正值，#512 指出 −2 到运行时 Tensor 前失效。!148 与 !602、!615 对应编译和运行时传递。 动态用例显示通过时实际可能只测了静态分支。

记录图描述、原始 shape 和运行时 Tensor，验证 −1、−2 都到达目标接口。

[ops-test-kit #107](https://gitcode.com/cann/ops-test-kit/issues/107) · [ops-test-kit #512](https://gitcode.com/cann/ops-test-kit/issues/512) · [ops-test-kit !148](https://gitcode.com/cann/ops-test-kit/merge_requests/148) · [ops-test-kit !602](https://gitcode.com/cann/ops-test-kit/merge_requests/602) · [ops-test-kit !615](https://gitcode.com/cann/ops-test-kit/merge_requests/615)

## 测试盲区 · 量化判据的适用性检查排除合法输入和输出（2026-12-23）

#110 的整型 zero_points 与 #465 的 uint8 量化输出均被旧判据拦截。!167、!542 已分别修正。 真实量化场景无法按预期精度口径核验。

混用浮点输入、整数偏移和 uint8 输出，检查 quant 路由并对照纯整数用例。

[ops-test-kit #110](https://gitcode.com/cann/ops-test-kit/issues/110) · [ops-test-kit #465](https://gitcode.com/cann/ops-test-kit/issues/465) · [ops-test-kit !167](https://gitcode.com/cann/ops-test-kit/merge_requests/167) · [ops-test-kit !542](https://gitcode.com/cann/ops-test-kit/merge_requests/542)

## 测试盲区 · 三方参考未收到输入布局或输出类型，按默认参数计算（2026-12-23）

#124 的 Kernel format 通道由 !183 补充，#549 的 ACLNN 输出类型由 !660 修正。#705 指出 ACLNN、E2E 仍缺输入格式且 E2E 缺输出类型，!841 待合并。 远端按 NCHW、int32 或输入类型推导参考，可能误判 NHWC、int64 或指定输出类型。

逐通路记录远端实参，覆盖 NHWC、int64 和低精度输入高精度输出。

[ops-test-kit #124](https://gitcode.com/cann/ops-test-kit/issues/124) · [ops-test-kit #549](https://gitcode.com/cann/ops-test-kit/issues/549) · [ops-test-kit #705](https://gitcode.com/cann/ops-test-kit/issues/705) · [ops-test-kit !183](https://gitcode.com/cann/ops-test-kit/merge_requests/183) · [ops-test-kit !645](https://gitcode.com/cann/ops-test-kit/merge_requests/645) · [ops-test-kit !660](https://gitcode.com/cann/ops-test-kit/merge_requests/660) · [ops-test-kit !841](https://gitcode.com/cann/ops-test-kit/merge_requests/841)

## 测试盲区 · XPU 派发把名为 self 的实际张量当作方法占位符（2026-12-23）

#129、#418、#419 涉及 self 丢失。!512 处理首位后，#589 在 SoftplusBackward 第二个输入名为 self 时再次复现，!685 修正。 必需的输入可能被丢弃或只按错误的参数通道送达。

覆盖 self 为首位和非首位，分别核对类方法和普通函数接收的数据。

[ops-test-kit #129](https://gitcode.com/cann/ops-test-kit/issues/129) · [ops-test-kit #418](https://gitcode.com/cann/ops-test-kit/issues/418) · [ops-test-kit #419](https://gitcode.com/cann/ops-test-kit/issues/419) · [ops-test-kit #589](https://gitcode.com/cann/ops-test-kit/issues/589) · [ops-test-kit !512](https://gitcode.com/cann/ops-test-kit/merge_requests/512) · [ops-test-kit !685](https://gitcode.com/cann/ops-test-kit/merge_requests/685)

## 测试盲区 · 小张量混入边界值改变 dtype 或漏掉必现值（2026-12-23）

#131 的正负零范围在拼接后被提升到 double。#269 中容量恰好足够仍丢失值，!191 和 !431 分别修复。 边界测例未按声明的类型和值集生成。

用容量小于、等于和大于必现集合的张量，核对 dtype 和有符号零。

[ops-test-kit #131](https://gitcode.com/cann/ops-test-kit/issues/131) · [ops-test-kit #269](https://gitcode.com/cann/ops-test-kit/issues/269) · [ops-test-kit !191](https://gitcode.com/cann/ops-test-kit/merge_requests/191) · [ops-test-kit !358](https://gitcode.com/cann/ops-test-kit/merge_requests/358) · [ops-test-kit !431](https://gitcode.com/cann/ops-test-kit/merge_requests/431)

## 测试盲区 · 全值域线性抽样几乎只覆盖大数（2026-12-23）

#135 和 !205 显示极宽区间约 97% 样本处于 1e37 到 1e38 量级，改为指数分布。 极值主导造成大量溢出，小量级和近零路径覆盖不足。

按数量级分桶检查正负、近零、常规和边界覆盖。

[ops-test-kit #135](https://gitcode.com/cann/ops-test-kit/issues/135) · [ops-test-kit !205](https://gitcode.com/cann/ops-test-kit/merge_requests/205)

## 测试盲区 · 三方或标杆装配把纯输出、原地输入和展平索引混用（2026-12-23）

#141 跳过纯输出未推进索引。#537 的 xlogy_ 将 self 当成纯输出丢失。#567 的 TensorList 将展平索引和顶层槽混比。!404、!635、!672 分别修正。 参数位置移动或输入被丢弃，参考端不再接收设备使用的参数。

将纯输出放在中间，加入原地输入和多成员列表，用不同哨兵值检查三端逐槽绑定。

[ops-test-kit #141](https://gitcode.com/cann/ops-test-kit/issues/141) · [ops-test-kit #567](https://gitcode.com/cann/ops-test-kit/issues/567) · [ops-test-kit #537](https://gitcode.com/cann/ops-test-kit/issues/537) · [ops-test-kit !355](https://gitcode.com/cann/ops-test-kit/merge_requests/355) · [ops-test-kit !672](https://gitcode.com/cann/ops-test-kit/merge_requests/672) · [ops-test-kit !635](https://gitcode.com/cann/ops-test-kit/merge_requests/635) · [ops-test-kit !404](https://gitcode.com/cann/ops-test-kit/merge_requests/404)

**补充复核（2026-12-23）**　!633 关联 #537，双身份槽被当作纯输出剔除，!635 已处理相关问题。 与 #141 的实参索引错配同组。 记录 self、纯输出与三方输入各槽位的映射。

[ops-test-kit !633](https://gitcode.com/cann/ops-test-kit/merge_requests/633)

## 测试盲区 · FRACTAL_Z_C04 备数时通道补齐和分块排布错误（2026-12-23）

#142 的权重转换问题由 !421 重写，公开报告用 GE 参考对拍十组。 预期权重和设备读取顺序可能不同。

构造带通道标识的权重，覆盖非对齐通道及批维并逐元素核对。

[ops-test-kit #142](https://gitcode.com/cann/ops-test-kit/issues/142) · [ops-test-kit !356](https://gitcode.com/cann/ops-test-kit/merge_requests/356) · [ops-test-kit !421](https://gitcode.com/cann/ops-test-kit/merge_requests/421)

## 测试盲区 · GEIR 动态输出追加形状元数据后仍用旧比较判据（2026-12-23）

#147 记录动态输出协议缺失。#634 维护者确认扩充输出槽后判据未同步。!209、!510 分别处理协议与重解析，#634 仍为开放状态。 新增 shape 槽缺少判据或以错误类型读取，造成比对异常。

追加元数据后核对槽数、实际 dtype 和形状，特别检查设备 int64 与声明 int32 的差异。

[ops-test-kit #147](https://gitcode.com/cann/ops-test-kit/issues/147) · [ops-test-kit #634](https://gitcode.com/cann/ops-test-kit/issues/634) · [ops-test-kit !209](https://gitcode.com/cann/ops-test-kit/merge_requests/209) · [ops-test-kit !510](https://gitcode.com/cann/ops-test-kit/merge_requests/510)

**补充复核（2026-12-23）**　#48 的 BroadcastGradientArgs 在精度比对时报错。已合入的 !138 在输出形状未知时按扩充后的输出类型重新解析判据。 动态输出实际槽位与Golden生成前的比较计划可能错位，表现为比较中断。 用多个动态输出逐项核对计算后的形状、类型、元数据槽和判据个数。

[ops-test-kit !138](https://gitcode.com/cann/ops-test-kit/merge_requests/138) · [ops-test-kit #48](https://gitcode.com/cann/ops-test-kit/issues/48)

**补充复核（2026-12-23）**　!424 描述 NonZero 追加形状槽后仍使用原判据，方案已关闭，主线 !510 另行修正。 属于 #147 和 #634 已有故障，其他示例改动不作为设备算错证据。 核对声明与运行时 dtype，验证形状槽的独立判据。

[ops-test-kit !424](https://gitcode.com/cann/ops-test-kit/merge_requests/424)

## 测试盲区 · TF E2E 零维标量转换成一维张量（2026-12-23）

#152 的标量经 ascontiguousarray 后成为长度 1 的向量，!218 修正零维传递。 被测算子收到的入参阶数与声明不同。

对同一输入分别声明 () 和 (1,)，逐步核对 NumPy、TF 与图签名。

[ops-test-kit #152](https://gitcode.com/cann/ops-test-kit/issues/152) · [ops-test-kit !218](https://gitcode.com/cann/ops-test-kit/merge_requests/218)

**补充复核（2026-12-23）**　#608 在 Torch 的 DATA 与 PERF 通路中复现 ascontiguousarray 将两种 FP8 标量升为 (1,)，!704 提议跳过标量整理。 !704 补充 Ascend 950PR 的 DATA 和 PERF 实测，六组对照中标量由 (1,) 恢复为零维。 与 #152 相同的零维转换机制，影响范围扩展到远端 Torch 参考。 比较原始标量、传输字节与 torch.clone 返回的形状和位模式。

[ops-test-kit #608](https://gitcode.com/cann/ops-test-kit/issues/608) · [ops-test-kit !704](https://gitcode.com/cann/ops-test-kit/merge_requests/704)

## 测试盲区 · 命令和用例模式错配时静默切换测试通路（2026-12-23）

#158 中 aclnn 命令读取 Kernel CSV 却走 Kernel，!233 已改为 CLI 选择的模式为准。 被报告通过的通路可能没有执行。

交叉传入不兼容 CSV 并核对实际后端和失败原因。

[ops-test-kit #158](https://gitcode.com/cann/ops-test-kit/issues/158) · [ops-test-kit !233](https://gitcode.com/cann/ops-test-kit/merge_requests/233)

## 测试盲区 · GEIR 预填输出 dtype，算子的 InferDataType 回调未被验证（2026-12-23）

#159 指出构图直接指定输出类型，!246 已加入类型推导支持。 预先代填正确答案会绕过待测推导代码。

注入可识别的推导结果，验证回调执行及实际 dtype。

[ops-test-kit #159](https://gitcode.com/cann/ops-test-kit/issues/159) · [ops-test-kit !246](https://gitcode.com/cann/ops-test-kit/merge_requests/246)

## 测试盲区 · Golden 抛异常后未恢复上下文 dtype，污染后续建图（2026-12-23）

!164 指出 Promote 在生成器退出异常时跳过类型还原，GEIR 后续可能仍看到升档类型。已改为 finally 恢复。 只用于参考计算的类型泄漏到设备侧，改变待测条件。

让标杆抛出可控异常，核对前后上下文和后续图输入类型。

[ops-test-kit !164](https://gitcode.com/cann/ops-test-kit/merge_requests/164)

## 测试盲区 · cross_check 特殊位错误要求第三方也一致（2026-12-23）

#168 报告 NPU 与参考相同仍误报，!242 明确特殊位满足 NPU 与第三方或与 golden 一方一致即通过。 单侧第三方非有限值会牵连正确设备输出。

分别覆盖第三方单侧 NaN、同号无穷、异号无穷与全部不一致。

[ops-test-kit #168](https://gitcode.com/cann/ops-test-kit/issues/168) · [ops-test-kit !242](https://gitcode.com/cann/ops-test-kit/merge_requests/242)

## 测试盲区 · 超大张量切换随机源，未按同一规则混入边界值（2026-12-23）

#169 指出超过一千万元素的 FP16、BF16 改走 torch.rand。!247 统一随机依赖并恢复边界值混入。 同 seed 和分布在尺寸阈值两侧的覆盖规则变化。

跨阈值复测随机可重复性和必现值覆盖。

[ops-test-kit #169](https://gitcode.com/cann/ops-test-kit/issues/169) · [ops-test-kit !247](https://gitcode.com/cann/ops-test-kit/merge_requests/247)

## 测试盲区 · 零步长输出视图要求同一存储承载不同的期望值（2026-12-23）

#172 的 ThnnFusedGruCellGrad 三例稳定失败。维护者确认广播输出视图缺少前置校验。 给相同物理位置安排互不一致的期望值，合法结果无法满足。

执行前核对输出视图是否重叠，区分可广播输入和实际可写输出。

[ops-test-kit #172](https://gitcode.com/cann/ops-test-kit/issues/172)

## 测试盲区 · 混合容差固定绝对上限与大值域舍入预算不一致（2026-12-23）

#177 的 AddRmsNormDynamicQuantV2 匹配率 100% 仍失败。!259 区分逐点比例与全局硬上限，!292 已按最大有限误差点的低精度 ULP 调整上限。 局部匹配率达标仍可能被与量级无关的硬阈值误拒。

固定 ULP 距离并放大数值，分别记录匹配率和最大误差约束。

[ops-test-kit #177](https://gitcode.com/cann/ops-test-kit/issues/177) · [ops-test-kit !259](https://gitcode.com/cann/ops-test-kit/merge_requests/259) · [ops-test-kit !292](https://gitcode.com/cann/ops-test-kit/merge_requests/292)

## 测试盲区 · ACLNN 执行失败被归入跳过，汇总漏计异常（2026-12-23）

#178 的 tiling 拦截没有写入结果。!255 在 950DT 上复测 sFA_exception_000189，原 SKIP/NA 改为 FAIL 并记录 127 与 128 的形状差异。 执行异常被当作未测，自动汇总无法发现这类失败。

混合一条发生 tiling 拦截的用例和正常用例，核对 CSV 逐行状态、错误原因和失败总数。

[ops-test-kit #178](https://gitcode.com/cann/ops-test-kit/issues/178) · [ops-test-kit !255](https://gitcode.com/cann/ops-test-kit/merge_requests/255)

## 测试盲区 · GEIR 将未打包 4 位输入直接写为设备字节流（2026-12-23）

#179 的 float4、int4 在主机一元素一字节，设备每字节读两项。!260 在写入前完成打包。 设备读取的元素序列与参考不同。

用可辨识的高低半字节交替序列，逐项解码核验。

[ops-test-kit #179](https://gitcode.com/cann/ops-test-kit/issues/179) · [ops-test-kit !260](https://gitcode.com/cann/ops-test-kit/merge_requests/260)

## 测试盲区 · 比较失败或执行异常未传递到批次退出状态（2026-12-23）

#188 的 E2E 自定义比较失败、#303 的 GEIR ERROR 记录都可能以 0 退出。!269、!468 分别修正。 上层若只读进程状态，会把有失败的批次当作成功。

混入单条失败与单条执行异常，检查明细、失败总数和退出状态。

[ops-test-kit #188](https://gitcode.com/cann/ops-test-kit/issues/188) · [ops-test-kit #303](https://gitcode.com/cann/ops-test-kit/issues/303) · [ops-test-kit !269](https://gitcode.com/cann/ops-test-kit/merge_requests/269) · [ops-test-kit !391](https://gitcode.com/cann/ops-test-kit/merge_requests/391) · [ops-test-kit !468](https://gitcode.com/cann/ops-test-kit/merge_requests/468)

## 测试盲区 · 批切片失败后退回整张量比较，失去逐样本对应关系（2026-12-23）

!192 将整份输出摘要集合改为同一关系位置逐例核验，不可切片的输出标记为 unsupported 并记录原因。 整组比较不能证明指定切片正确，切片失败也可能被当成通过。

保持整体数据集合相同，交换两个逻辑样本，另测试无效切片。

[ops-test-kit !192](https://gitcode.com/cann/ops-test-kit/merge_requests/192)

## 测试盲区 · Golden 参数绑定丢失默认值或使后续实参左移（2026-12-23）

#202 的前置空缺使后续值绑定错误，#203 的 pyi 默认 pad=0 被改为 None。维护者确认 !393 保留默认参数占位。 参考函数实际执行的参数与调用方预期不同。

省略中间默认参数，核对其默认值和后续具名参数的实收值。

[ops-test-kit #202](https://gitcode.com/cann/ops-test-kit/issues/202) · [ops-test-kit #203](https://gitcode.com/cann/ops-test-kit/issues/203) · [ops-test-kit !305](https://gitcode.com/cann/ops-test-kit/merge_requests/305) · [ops-test-kit !288](https://gitcode.com/cann/ops-test-kit/merge_requests/288) · [ops-test-kit !393](https://gitcode.com/cann/ops-test-kit/merge_requests/393)

**补充复核（2026-12-23）**　!381 已合入，补齐前序缺省参数占位防止后续实参左移。 与 #202 同一绑定缺陷。 跳过一个有默认值的参数，观察后续值绑定对象。

[ops-test-kit !381](https://gitcode.com/cann/ops-test-kit/merge_requests/381)

## 测试盲区 · ACLGraph 或 SuperKernel 编译失败回退后仍报通过（2026-12-23）

#215 给出 QFA 编译失败后调用现有实现，#230 涉及普通 ACLGraph。!299、!320 已把要求的在线编译失败传递给判定。 正确结果可能来自未指定的另一条路径。

强制预期编译失败并核对实际执行来源，不能因备用路径成功而通过。

[ops-test-kit #215](https://gitcode.com/cann/ops-test-kit/issues/215) · [ops-test-kit #230](https://gitcode.com/cann/ops-test-kit/issues/230) · [ops-test-kit !299](https://gitcode.com/cann/ops-test-kit/merge_requests/299) · [ops-test-kit !320](https://gitcode.com/cann/ops-test-kit/merge_requests/320)

## 测试盲区 · 标杆升档或设备搬运只复制逻辑视图，丢失底层存储和偏移（2026-12-23）

#225、#430 的 FRACTAL_NZ 标杆由 !362、!523 分别修正。#648 的 as_strided 以 12 元素存储构造 4 元素视图，!766 仍待合并。 算子或标杆需要完整物理存储，普通复制会截短视图之外的数据。

构造非零偏移和外部哨兵值，比较升档及设备搬运后的完整基底与视图。

[ops-test-kit #225](https://gitcode.com/cann/ops-test-kit/issues/225) · [ops-test-kit #430](https://gitcode.com/cann/ops-test-kit/issues/430) · [ops-test-kit #648](https://gitcode.com/cann/ops-test-kit/issues/648) · [ops-test-kit !362](https://gitcode.com/cann/ops-test-kit/merge_requests/362) · [ops-test-kit !523](https://gitcode.com/cann/ops-test-kit/merge_requests/523) · [ops-test-kit !766](https://gitcode.com/cann/ops-test-kit/merge_requests/766)

## 测试盲区 · 整数先转 float64，超出 2⁵³ 时区间端点失真（2026-12-23）

#227 的下界 9007199254740993 被舍入为 9007199254740992。!258 涉及直接按整数造数，!393 保留整数端点。 抽样和边界注入可能产生声明外的整数。

以大整数单点和窄区间覆盖 int64、uint64 边界。

[ops-test-kit #227](https://gitcode.com/cann/ops-test-kit/issues/227) · [ops-test-kit !258](https://gitcode.com/cann/ops-test-kit/merge_requests/258) · [ops-test-kit !317](https://gitcode.com/cann/ops-test-kit/merge_requests/317) · [ops-test-kit !393](https://gitcode.com/cann/ops-test-kit/merge_requests/393)

## 测试盲区 · 非对称区间被当作对称全值域，生成越界数据（2026-12-23）

#228 的 [−1,最大有限值] 会产生低于 −1 的数。维护者确认 !393 已要求两侧端点各自接近极限。 单侧极值触发全值域采样后忽略另一端边界。

对两种方向的非对称范围核对最小值、最大值和越界数。

[ops-test-kit #228](https://gitcode.com/cann/ops-test-kit/issues/228) · [ops-test-kit !316](https://gitcode.com/cann/ops-test-kit/merge_requests/316) · [ops-test-kit !393](https://gitcode.com/cann/ops-test-kit/merge_requests/393)

## 测试盲区 · FP8 requant 用 int8 计算编码差导致正负值误判相同（2026-12-23）

#232 指出 E5M2 的 +1 和 −1 编码之差为 128，int8 回绕后取绝对值仍为负。维护者说明 !393 已先加宽至 int16。 相反符号的大差异未计入超差。

对调操作数并遍历正负边界编码，以宽整数计算差值作对照。

[ops-test-kit #232](https://gitcode.com/cann/ops-test-kit/issues/232) · [ops-test-kit !359](https://gitcode.com/cann/ops-test-kit/merge_requests/359) · [ops-test-kit !393](https://gitcode.com/cann/ops-test-kit/merge_requests/393)

## 测试盲区 · LI 与 QLI 的批比较误把物理 K 补齐差异视为数值失败（2026-12-23）

!235 说明在有效 Q 相同但 K 补齐不同的场景下出现误报，修正累计长度约束和有效行校验。 有效样本应由逻辑长度决定，与 QSLI 针对物理 S 的检查属于相近案例。

固定有效 Q、K 和索引，仅调整物理 K 长度，再对有效位置注入偏差。

[ops-test-kit !235](https://gitcode.com/cann/ops-test-kit/merge_requests/235)

## 测试盲区 · ELEWISE 按逐轴最大值推导广播结果，空维被扩大（2026-12-23）

#241 的 (0,) 与 (1,) 推成 (1,)，不兼容的 (4,8) 与 (3,8) 仍被接受。!422 已修复。 参考输出形状和用例有效性都可能失真。

对照标准广播语义核验零维长度、单例维和互不兼容维度。

[ops-test-kit #241](https://gitcode.com/cann/ops-test-kit/issues/241) · [ops-test-kit !325](https://gitcode.com/cann/ops-test-kit/merge_requests/325) · [ops-test-kit !422](https://gitcode.com/cann/ops-test-kit/merge_requests/422)

## 测试盲区 · TensorList 首项为 None 时分组或范围广播错误（2026-12-23）

#245 首项空槽导致整组被识别为单张量，!423 修复解析。#402 指出归一化仍可能只看首项，!496 尚未合并。 可选槽位置改变了其他成员的备数范围。

在首、中、末三处插空，每个成员设置不同范围再检查实际值。

[ops-test-kit #245](https://gitcode.com/cann/ops-test-kit/issues/245) · [ops-test-kit #402](https://gitcode.com/cann/ops-test-kit/issues/402) · [ops-test-kit !423](https://gitcode.com/cann/ops-test-kit/merge_requests/423) · [ops-test-kit !496](https://gitcode.com/cann/ops-test-kit/merge_requests/496)

**补充复核（2026-12-23）**　!329 对 #245 同类的首槽为空场景追加测试。 主线 !423 已包含相关生产修复。 交叉变换首槽与末槽为空的位置，检查成员边界。

[ops-test-kit !329](https://gitcode.com/cann/ops-test-kit/merge_requests/329)

## 测试盲区 · E8M0 编码辅助函数把指数码再次当数值转换（2026-12-23）

#247 中 1.0 编码成 64，维护者确认 !393 重构已删除该旧函数。 位编码和数值转换混用使量化 scale 失真，仅限旧路径。

以 1、2、4 等幂对照原始指数码和解码值。

[ops-test-kit #247](https://gitcode.com/cann/ops-test-kit/issues/247) · [ops-test-kit !331](https://gitcode.com/cann/ops-test-kit/merge_requests/331) · [ops-test-kit !393](https://gitcode.com/cann/ops-test-kit/merge_requests/393)

## 测试盲区 · DHWCN 分块转换注册到错误的目标格式（2026-12-23）

#254 请求 NC1HWC0 却得到六维 NDC1HWC0，正确目标反而不可用。!423 修正注册键。 结果数组维数与声明布局冲突。

检查目标格式、阶数和逆转换逐值一致性。

[ops-test-kit #254](https://gitcode.com/cann/ops-test-kit/issues/254) · [ops-test-kit !337](https://gitcode.com/cann/ops-test-kit/merge_requests/337) · [ops-test-kit !423](https://gitcode.com/cann/ops-test-kit/merge_requests/423)

## 测试盲区 · 元素数量校验太晚，广播或空数组捷径造成假通过（2026-12-23）

#257 的 int8 [7] 与 [7,7,7] 被视为相同。#292 的输出和 golden 皆空，第三方仍非空时也能通过。!402 增加双边及三方长度预检。 同一输出槽内部未先核对元素数，与输出槽总数漏查是不同环节。

覆盖一对多、两空一非空、两空一缺失，要求在广播及空数组短路前返回明确结果。

[ops-test-kit #257](https://gitcode.com/cann/ops-test-kit/issues/257) · [ops-test-kit #292](https://gitcode.com/cann/ops-test-kit/issues/292) · [ops-test-kit !340](https://gitcode.com/cann/ops-test-kit/merge_requests/340) · [ops-test-kit !382](https://gitcode.com/cann/ops-test-kit/merge_requests/382) · [ops-test-kit !402](https://gitcode.com/cann/ops-test-kit/merge_requests/402)

## 测试盲区 · 单标杆沿用被测精度，舍入误差可能被抵消（2026-12-23）

!136 补充 E2E 三方标杆升精度，!257 进一步修正 mix_tolerance 和 mixed 默认使用同类型参考的问题。四种通路按类型映射生成高一档精度的参考。 设备和参考在同一精度下舍入，可能同时抹去偏差。此机制与升档后声明类型丢失分开核验。

固定临界输入，分别生成同类型和升精度的参考，检查实际计算类型与最终误差。

[ops-test-kit !257](https://gitcode.com/cann/ops-test-kit/merge_requests/257) · [ops-test-kit !136](https://gitcode.com/cann/ops-test-kit/merge_requests/136)

## 测试盲区 · 布尔均匀输入由连续浮点转换，几乎没有 False（2026-12-23）

#263 给出 40000 个默认样本全为 True。!431 已改为在布尔离散域取样。 测试无法覆盖依赖 False 的分支。

固定种子，比较默认与显式零一区间的两个取值计数。

[ops-test-kit #263](https://gitcode.com/cann/ops-test-kit/issues/263) · [ops-test-kit !344](https://gitcode.com/cann/ops-test-kit/merge_requests/344) · [ops-test-kit !431](https://gitcode.com/cann/ops-test-kit/merge_requests/431)

## 测试盲区 · 大张量造数中断后结果缺行，批次仍通过（2026-12-23）

!264 记录 10.7 亿元素输入触发约 34 GB 峰值，进程中止后输出条数减少但批次仍返回 0。合并变更按 400 万元素分块。 计算进程未完成的样本被漏掉，剩余样本全部成功会掩盖覆盖损失。

核对计划、实际执行、结果三组用例 ID，在小规模模拟中断并检查总判定。

[ops-test-kit !264](https://gitcode.com/cann/ops-test-kit/merge_requests/264)

## 测试盲区 · 整型随机输入向外取整混入非法端点（2026-12-23）

#265 对 [1.5,2.5] 除 2 外还生成 1 和 3。!431 向内取整，!468 另规定无可表示整数时告警回退。 随机抽样与必现值注入都可能引入区间外的数据。

用含一个整数、多个整数和无整数的区间分别检验。

[ops-test-kit #265](https://gitcode.com/cann/ops-test-kit/issues/265) · [ops-test-kit !346](https://gitcode.com/cann/ops-test-kit/merge_requests/346) · [ops-test-kit !431](https://gitcode.com/cann/ops-test-kit/merge_requests/431) · [ops-test-kit !468](https://gitcode.com/cann/ops-test-kit/merge_requests/468)

## 测试盲区 · 远端重建输入只按内容字节查配方，shape 与 dtype 可错配（2026-12-23）

#275 指出相同原始字节可对应不同张量描述，维护者确认 !393 已整体移除免上传配方路径。 旧流程能给参考端重建不同逻辑张量。

用相同字节、不同形状和类型的输入，核对两端张量元数据。

[ops-test-kit #275](https://gitcode.com/cann/ops-test-kit/issues/275) · [ops-test-kit !360](https://gitcode.com/cann/ops-test-kit/merge_requests/360) · [ops-test-kit !393](https://gitcode.com/cann/ops-test-kit/merge_requests/393)

## 测试盲区 · HIFLOAT8 原始编码距离不代表数值相邻距离（2026-12-23）

#286 在 AddRmsNormQuant 回归中指出码 95 与 88 数值相邻，95 与 87 超出一步。维护者确认该项仍未解决，!371、!380 仅为已关闭提案。 把编码差等同于 ULP 会误判跨编码段的量化结果。

按解码出的有限数排序，以数值序位差对照原始编码差。

[ops-test-kit #286](https://gitcode.com/cann/ops-test-kit/issues/286) · [ops-test-kit !371](https://gitcode.com/cann/ops-test-kit/merge_requests/371) · [ops-test-kit !380](https://gitcode.com/cann/ops-test-kit/merge_requests/380)

## 测试盲区 · 确定性摘要丢失输出边界、类型和空槽（2026-12-23）

#287 的 ([1,2],[3]) 和 ([1],[2,3]) 拼接字节一致。!402 为每槽补入位置、dtype、shape、长度和 None 标记。 多输出重分组或换槽会被当成同一轮结果。

保持原始字节不变，只改边界、形状或空槽位置，逐轮核验。

[ops-test-kit #287](https://gitcode.com/cann/ops-test-kit/issues/287) · [ops-test-kit !372](https://gitcode.com/cann/ops-test-kit/merge_requests/372) · [ops-test-kit !402](https://gitcode.com/cann/ops-test-kit/merge_requests/402)

## 测试盲区 · 极大有限 FP64 区间被裁半或计算中点时溢出（2026-12-23）

#288、#289 使用 [1e308,1.5e308] 复现。!441 修正均匀采样边界和正态采样中点。 合法区间被倒置或中间值成为非有限数。

对极大同号区间及跨零区间检查有限性和边界。

[ops-test-kit #288](https://gitcode.com/cann/ops-test-kit/issues/288) · [ops-test-kit #289](https://gitcode.com/cann/ops-test-kit/issues/289) · [ops-test-kit !373](https://gitcode.com/cann/ops-test-kit/merge_requests/373) · [ops-test-kit !441](https://gitcode.com/cann/ops-test-kit/merge_requests/441)

## 测试盲区 · 批一致性比较忽略声明的切片步长与批轴（2026-12-23）

#298 中 Compressor 对非单位步长只看起止点，#330 的摘要固定沿首轴取样。维护者确认 !393 和后续 !517 已改为按声明索引。 样本坐标错误可使不等数据通过，或让相同数据失败。

用非首轴和隔行采样，交换样本后再仅篡改一个目标样本。

[ops-test-kit #298](https://gitcode.com/cann/ops-test-kit/issues/298) · [ops-test-kit #330](https://gitcode.com/cann/ops-test-kit/issues/330) · [ops-test-kit !387](https://gitcode.com/cann/ops-test-kit/merge_requests/387) · [ops-test-kit !414](https://gitcode.com/cann/ops-test-kit/merge_requests/414) · [ops-test-kit !517](https://gitcode.com/cann/ops-test-kit/merge_requests/517) · [ops-test-kit !393](https://gitcode.com/cann/ops-test-kit/merge_requests/393)

## 测试盲区 · ACLGraph 在恢复原地输入后才采集结果（2026-12-23）

#331 指出关闭 task profiling 后读到恢复值。维护者给出 !179 和实机对照，确认已修正。 回读时机晚于复位，正确输出被覆盖。

用前后值不同的原地操作，切换 profiling，核对回读与复位顺序。

[ops-test-kit #331](https://gitcode.com/cann/ops-test-kit/issues/331) · [ops-test-kit !179](https://gitcode.com/cann/ops-test-kit/merge_requests/179)

## 测试盲区 · ACLNN 三方 ScalarList 仅下发首元素（2026-12-23）

#333 的 ScalarList 摊平后按参数名一一分配，!419 已按 scalar_list_dist 重新分组。 多项标量属性被压缩为单项。

构造各项不同的列表，核对远端类型、长度和顺序。

[ops-test-kit #333](https://gitcode.com/cann/ops-test-kit/issues/333) · [ops-test-kit !419](https://gitcode.com/cann/ops-test-kit/merge_requests/419)

## 测试盲区 · Golden 将最大有限值当作舍入溢出阈值（2026-12-23）

#336、#337 给出最大有限值与实际舍入边界间的误报，#356 记录示例中 ±Inf 与 ±65504 的差异。!434 已按具体格式的舍入边界改写。 本应舍入为有限值的参考过早变成 Inf。

在各精度最大值、舍入中点内外及饱和模式分别核对。

[ops-test-kit #336](https://gitcode.com/cann/ops-test-kit/issues/336) · [ops-test-kit #337](https://gitcode.com/cann/ops-test-kit/issues/337) · [ops-test-kit #356](https://gitcode.com/cann/ops-test-kit/issues/356) · [ops-test-kit !434](https://gitcode.com/cann/ops-test-kit/merge_requests/434)

## 测试盲区 · 恰好达到 ptol 边界时浮点相减误拒（2026-12-23）

#371 与 #660 均指向先算匹配率再做 1−匹配率，后者复现 FP8 requant 和 FP16 close 恰有 1/1000 超差仍失败。!787 提议直接比较失配计数。 浮点抵消让本应允许的等号边界变为严格超出。

在同一千元素张量中注入 0、1 和 2 个超差，核对比例和判决。

[ops-test-kit #371](https://gitcode.com/cann/ops-test-kit/issues/371) · [ops-test-kit #660](https://gitcode.com/cann/ops-test-kit/issues/660) · [ops-test-kit !463](https://gitcode.com/cann/ops-test-kit/merge_requests/463) · [ops-test-kit !787](https://gitcode.com/cann/ops-test-kit/merge_requests/787)

## 测试盲区 · 压缩可选空槽后执行参数或 atomic 初始化标记错位（2026-12-23）

#380 观测到可选输出 B 的正确值写入 A 对应位置，release 对照正常。!522 复核 #381 在线参数占位，#532 维护者确认初始化位置错配。 测试框架把设备缓冲区和参数对应错误，可能误报或清错输出。

用中间空槽、末尾非空槽和有无 workspace 的组合，核对槽映射、初值和回读。

[ops-test-kit #380](https://gitcode.com/cann/ops-test-kit/issues/380) · [ops-test-kit #381](https://gitcode.com/cann/ops-test-kit/issues/381) · [ops-test-kit #532](https://gitcode.com/cann/ops-test-kit/issues/532) · [ops-test-kit !522](https://gitcode.com/cann/ops-test-kit/merge_requests/522) · [ops-test-kit !619](https://gitcode.com/cann/ops-test-kit/merge_requests/619)

**补充复核（2026-12-23）**　!598 的回归构造 x、weight、空 bias、scale 和 group_list，补丁要求空槽占位并按原下标绑定后两项。提案已关闭。 补充同类空槽压缩风险，未证实线上运行结果发生错位。 给 scale 和 group_list 使用不同哨兵值，对照空位前后的实参身份。

[ops-test-kit !598](https://gitcode.com/cann/ops-test-kit/merge_requests/598)

## 测试盲区 · XPU 参考按物理存储而非逻辑视图取数（2026-12-23）

#382 的非连续输入缺少有效比对，!507 将 transpose、slice、as_strided 和 broadcast 还原成算子消费的逻辑视图再派发。 同一份底层字节可代表不同逻辑输入。

对照算子实际读取的逻辑元素与远端接收的输入形状、顺序和数量。

[ops-test-kit #382](https://gitcode.com/cann/ops-test-kit/issues/382) · [ops-test-kit !507](https://gitcode.com/cann/ops-test-kit/merge_requests/507)

## 测试盲区 · ACLNN Promote 把纯输出占位和实际 HIF8 输入混为一类（2026-12-23）

#384 和 !476 处理不应升档的纯输出模板，#513 和 !682 修正真实输入按存储载体转换的路径。 生成标杆阶段可能提前失败，与设备计算无关。

分别设置 HIF8 输入、纯输出和 FP32 scale，检查插件是否取得正确的真实输入。

[ops-test-kit #384](https://gitcode.com/cann/ops-test-kit/issues/384) · [ops-test-kit #513](https://gitcode.com/cann/ops-test-kit/issues/513) · [ops-test-kit !476](https://gitcode.com/cann/ops-test-kit/merge_requests/476) · [ops-test-kit !682](https://gitcode.com/cann/ops-test-kit/merge_requests/682)

## 测试盲区 · Promote 覆写声明 dtype，插件按升档后类型走错分支（2026-12-23）

#389 的缓存存储类型和 #522 的 ACLNN 分支依赖原始 dtype。#626 后 !828 已为 Kernel 透传原始输出类型，!743 仍是更广的提案。 计算精度与接口声明承担不同作用，部分修复不覆盖全部通路。

对同一用例分别记录原声明、实际工作 dtype、插件选择的分支及最终量化类型。

[ops-test-kit #389](https://gitcode.com/cann/ops-test-kit/issues/389) · [ops-test-kit #522](https://gitcode.com/cann/ops-test-kit/issues/522) · [ops-test-kit #626](https://gitcode.com/cann/ops-test-kit/issues/626) · [ops-test-kit !379](https://gitcode.com/cann/ops-test-kit/merge_requests/379) · [ops-test-kit !481](https://gitcode.com/cann/ops-test-kit/merge_requests/481) · [ops-test-kit !743](https://gitcode.com/cann/ops-test-kit/merge_requests/743) · [ops-test-kit !828](https://gitcode.com/cann/ops-test-kit/merge_requests/828)

## 测试盲区 · Promote 后特殊位用不同精度的有限值直接判等（2026-12-23）

#390、#426 在第三方非有限时复现，FP32 正确舍入值不等于高精度参考原值。!518 已按声明输出 dtype 折回参照值。 跨精度精确判等会拒绝正确舍入。折回后仍差 1 ULP 的情况另行留观。

第三方设为 Inf 或 NaN，分别喂入正确舍入、相差 1 ULP 和显著错误的输出。

[ops-test-kit #390](https://gitcode.com/cann/ops-test-kit/issues/390) · [ops-test-kit #426](https://gitcode.com/cann/ops-test-kit/issues/426) · [ops-test-kit !483](https://gitcode.com/cann/ops-test-kit/merge_requests/483) · [ops-test-kit !518](https://gitcode.com/cann/ops-test-kit/merge_requests/518)

## 测试盲区 · 多卡 E2E 把逻辑 rank 当成物理设备编号（2026-12-23）

#398 选择设备 2、5 时，两个 worker 仍使用 0、1。!501 已按 device_ids 映射，提交说明为主机侧核查，实机多卡覆盖待确认。 报告的设备集合与实际测试硬件可能不同，无法证明指定设备已经验证。

用非连续设备编号逐 rank 对照请求设备、选中设备及通信 rank。

[ops-test-kit #398](https://gitcode.com/cann/ops-test-kit/issues/398) · [ops-test-kit !492](https://gitcode.com/cann/ops-test-kit/merge_requests/492) · [ops-test-kit !501](https://gitcode.com/cann/ops-test-kit/merge_requests/501)

## 测试盲区 · 远端传输扩展低精度张量时类型元数据丢失（2026-12-23）

#400、#459 记录 FP8 NPZ 无法回读及 4 位载体退化。!501、!436 修正序列化，#291 评论确认 FP8、FP4 已可往返恢复。 低精度三方验证可能提前失败或按错误的物理类型解读。

对 FP8、FP4 逐维检查往返后的符号、字节、形状和语义类型。

[ops-test-kit #400](https://gitcode.com/cann/ops-test-kit/issues/400) · [ops-test-kit #459](https://gitcode.com/cann/ops-test-kit/issues/459) · [ops-test-kit #291](https://gitcode.com/cann/ops-test-kit/issues/291) · [ops-test-kit !494](https://gitcode.com/cann/ops-test-kit/merge_requests/494) · [ops-test-kit !501](https://gitcode.com/cann/ops-test-kit/merge_requests/501) · [ops-test-kit !436](https://gitcode.com/cann/ops-test-kit/merge_requests/436) · [ops-test-kit !378](https://gitcode.com/cann/ops-test-kit/merge_requests/378)

## 测试盲区 · TF complex32 视图按逻辑形状截断交错实虚数据（2026-12-23）

!416 记录以 FP16 存储的 complex32 少了末尾长度为 2 的分量维度，真机实际只处理一半数据。修复后设备输入恢复完整分量。 工作量及输入覆盖不符合声明，证据未指向内核数值错误。与 PyTorch 参考错误解释实虚分量分属不同通路。

分别给实部与虚部设置独立标记，逐层检查存储、TF 视图及实际设备收到的分量数量。

[ops-test-kit !416](https://gitcode.com/cann/ops-test-kit/merge_requests/416)

## 测试盲区 · TF 动态图批跑复用同名节点，沿用上条用例常量（2026-12-23）

#457 指出复用 worker 后 paddings 和 block_shape 串用，!515 已为每个用例生成独立节点名。 !737 明确 !515 处理了静态和动态图，但 eager 包装仍沿用默认名。DenseBincount 的 size 被同一会话按名称复用，已补唯一节点名。 图模式实际常量取决于执行顺序，单独运行可能正常。

同算子以不同常量正反序批跑，与逐例独立进程结果对照。

[ops-test-kit #457](https://gitcode.com/cann/ops-test-kit/issues/457) · [ops-test-kit !515](https://gitcode.com/cann/ops-test-kit/merge_requests/515) · [ops-test-kit !737](https://gitcode.com/cann/ops-test-kit/merge_requests/737)

## 测试盲区 · 真实比较与空输出捷径在结果表中无法区分（2026-12-23）

#464 的 BitwiseAnd 三批分别为 38、76、33 例均报 PASS，下游判为零条有测量。!536 补上实际输出形状。 缺少被比较元素的存在性证据，不能据此认定这些用例实际未执行。

用非空、合法空和缺失输出三种情况检查 metrics 与形状字段。

[ops-test-kit #464](https://gitcode.com/cann/ops-test-kit/issues/464) · [ops-test-kit !536](https://gitcode.com/cann/ops-test-kit/merge_requests/536)

## 测试盲区 · ONNX 模型指定旧 opset 却按当前最新签名装配（2026-12-23）

#472 的 Squeeze、Unsqueeze 在属性迁为输入后，模型 opset 与建模依据不一致。!545 已支持按声明版本定位 schema。 测试不能代表目标接口版本。

用同一算子的两个 opset 分别检查参数位置、属性和节点约束。

[ops-test-kit #472](https://gitcode.com/cann/ops-test-kit/issues/472) · [ops-test-kit !545](https://gitcode.com/cann/ops-test-kit/merge_requests/545)

## 测试盲区 · GEIR 将多维静态空输出恢复为一维空数组（2026-12-23）

#484 转 #485 跟踪，INTrainingUpdateV2 的合法输出被重建为 (0,) 造成 shape 误报。!571 已按声明形状还原。 零字节无法唯一确定空张量的维度。

在不同轴包含零的多组静态 shape 上核对输出描述和回读形状。

[ops-test-kit #484](https://gitcode.com/cann/ops-test-kit/issues/484) · [ops-test-kit #485](https://gitcode.com/cann/ops-test-kit/issues/485) · [ops-test-kit !564](https://gitcode.com/cann/ops-test-kit/merge_requests/564) · [ops-test-kit !571](https://gitcode.com/cann/ops-test-kit/merge_requests/571)

## 测试盲区 · 第三方非有限时强制有限结果逐位一致，误报正常舍入（2026-12-23）

#487 维护者复现 FP32 差 2 ULP 被误标 NaN/Inf mismatch，采纳有限容差方案。#553 复现第三方全无效时无法降级，#550、#586 补充训练算子触发例。 折回输出 dtype 后仍可能有 1 至 3 ULP 的正常误差。局部和整组非有限的处理方案尚待落地。

分别设第三方局部及全部非有限，对正常舍入、显著超差和分类错误做回归。

[ops-test-kit #487](https://gitcode.com/cann/ops-test-kit/issues/487) · [ops-test-kit #550](https://gitcode.com/cann/ops-test-kit/issues/550) · [ops-test-kit #553](https://gitcode.com/cann/ops-test-kit/issues/553) · [ops-test-kit #586](https://gitcode.com/cann/ops-test-kit/issues/586)

## 测试盲区 · 克隆非连续输入时遗漏共轭或取负标记（2026-12-23）

#493 从底层存储重建视图后数值改变，!576 已保留两种标记。 物理数据相同但逻辑值不同，原地回归会测错输入。

对共轭或取负的转置切片克隆后逐值检查。

[ops-test-kit #493](https://gitcode.com/cann/ops-test-kit/issues/493) · [ops-test-kit !576](https://gitcode.com/cann/ops-test-kit/merge_requests/576)

## 测试盲区 · GEIR 以单算子 kernel 名单过滤纯图 IR 节点（2026-12-23）

#498 的 Histogram 等可能在图编译中被融合，旧逻辑按 ops-info 条目缺失直接跳过。!586 已回退检查 proto 注册。 可验证的图优化路径被排除在回归之外。

对比已注册 IR、存在 kernel 与真正不支持三类节点的准入结果。

[ops-test-kit #498](https://gitcode.com/cann/ops-test-kit/issues/498) · [ops-test-kit !586](https://gitcode.com/cann/ops-test-kit/merge_requests/586)

## 测试盲区 · 逐槽选择比较标准与整例 Promote 冲突（2026-12-23）

#515 的 FP8 与 FP32 混合输出由 !612 改为逐槽选择。#680 指出只要浮点槽触发 Promote，量化回落槽仍可能使用升档后的参考。 标准逐槽生效仍不能保证每个槽按相同计算精度生成参考。

固定量化输入，分别单测量化槽及加入 FP32 scale 的混合输出，核对逐槽参考和判据。

[ops-test-kit #515](https://gitcode.com/cann/ops-test-kit/issues/515) · [ops-test-kit #680](https://gitcode.com/cann/ops-test-kit/issues/680) · [ops-test-kit !612](https://gitcode.com/cann/ops-test-kit/merge_requests/612)

## 测试盲区 · E8M0 固定区间被随机采样覆盖（2026-12-23）

#518 在声明 [4,4] 时仍出现 32 和 64 等数，固定依赖版本复现，!606 已修复。 固定量化 scale 变成随机值，失去对照条件。

以多个可精确表示的幂为常量，检查全部实际解码值。

[ops-test-kit #518](https://gitcode.com/cann/ops-test-kit/issues/518) · [ops-test-kit !606](https://gitcode.com/cann/ops-test-kit/merge_requests/606)

## 测试盲区 · TF raw_ops 的标量属性被空张量覆盖（2026-12-23）

#524 中 tolerance 等被误识别为 tensor，三方输入 schema 中的 None 覆盖属性。!614 已修复。 三方计算收到的属性不同于设备。

指定明显偏离默认值的标量，核对远端和设备实际参数。

[ops-test-kit #524](https://gitcode.com/cann/ops-test-kit/issues/524) · [ops-test-kit !614](https://gitcode.com/cann/ops-test-kit/merge_requests/614)

**补充复核（2026-12-23）**　!275 已合入。补丁为超出已声明张量形状范围的 raw_ops 参数显式按名传递标量属性，同时将非零维值依赖常量以 Python 列表传入。 补充 #524 的不同传参环节，需同时核对本地与三方实际绑定值。 核对非默认 scalar 属性以及图中 Const 与 Placeholder 的区别。

[ops-test-kit !275](https://gitcode.com/cann/ops-test-kit/merge_requests/275)

## 测试盲区 · NZ 权重转换丢失转置视图或恢复错单例轴（2026-12-23）

#525 的 MX 权重与 scale 布局不一致，!756 支持非连续 NZ。#670 等步长单例轴顺序错误，由 !801 修正。 布局转换改变矩阵逻辑方向，可能误测或拒绝合法图。

保留大小为 1 的批维，对照基底转置、显式物化及真实图输入。

[ops-test-kit #525](https://gitcode.com/cann/ops-test-kit/issues/525) · [ops-test-kit #670](https://gitcode.com/cann/ops-test-kit/issues/670) · [ops-test-kit !634](https://gitcode.com/cann/ops-test-kit/merge_requests/634) · [ops-test-kit !733](https://gitcode.com/cann/ops-test-kit/merge_requests/733) · [ops-test-kit !740](https://gitcode.com/cann/ops-test-kit/merge_requests/740) · [ops-test-kit !756](https://gitcode.com/cann/ops-test-kit/merge_requests/756) · [ops-test-kit !801](https://gitcode.com/cann/ops-test-kit/merge_requests/801)

**补充复核（2026-12-23）**　!565 记录部分 Torch MXFP8 转置组合在 ScaleNZ 下通过，但转换后 B 已连续化。按 KN 构造的 20 条通过也不代表转置覆盖。 与 #525 同属 NZ 变换后转置视图丢失。 在转换前后记录 B 与 scale 的形状、步长和实际转置标志，分开统计转置覆盖。

[ops-test-kit !565](https://gitcode.com/cann/ops-test-kit/merge_requests/565)

## 测试盲区 · Kernel 用有效输出长度代替预留容量，比较插件拿不到实际 shape（2026-12-23）

#526 的 UniqueWithCountsAndSorting 在去重后按 golden 长度分配，维护者确认容量和 shape 元数据传递两处问题。 动态输出的可写容量和应检元素数被混为一谈。

用重复值改变有效长度，核验声明容量、实际 shape 和插件收到的有效部分。

[ops-test-kit #526](https://gitcode.com/cann/ops-test-kit/issues/526)

## 测试盲区 · ACLNN TensorList 采集粒度不一致，尾部成员漏检（2026-12-23）

#531 在 ForeachNonFiniteCheckAndUnscale 复现。!624 把设备读回、输出形状和比较统一为逐张量展开。 按槽采集和按成员比较会丢失或错配列表成员。

只改最后一个成员，覆盖多列表和原地输出，核对读回与比对数量。

[ops-test-kit #531](https://gitcode.com/cann/ops-test-kit/issues/531) · [ops-test-kit !595](https://gitcode.com/cann/ops-test-kit/merge_requests/595) · [ops-test-kit !624](https://gitcode.com/cann/ops-test-kit/merge_requests/624)

**补充复核（2026-12-23）**　!617 的变更涉及列表输出回读，方案已关闭，!624 已合入逐成员处理。 与 #531 相同的输出展开问题。 只修改最后一个成员的值，检查比较是否失败。

[ops-test-kit !617](https://gitcode.com/cann/ops-test-kit/merge_requests/617)

## 测试盲区 · 未声明输出槽时 E2E 错选 Golden 升档策略（2026-12-23）

#533 在默认策略下生成失败，!621 按 Spec 明确声明的判据决定是否 Promote。 未声明输出时的默认升精度会与插件要求不符。

同一显式 Spec 分别有无输出槽声明，核查实际 Golden 工作精度。

[ops-test-kit #533](https://gitcode.com/cann/ops-test-kit/issues/533) · [ops-test-kit !621](https://gitcode.com/cann/ops-test-kit/merge_requests/621)

## 测试盲区 · 解析 torch.ops 参数时丢失已注册图转换器（2026-12-23）

#534 在 MoeInitRoutingV4 上 eager 通过，静态及动态图错误匹配旧版 IR。!625 改用普通 getattr 复用缓存对象。 测试工具重建算子对象，使原注册转换器丢失，导致实际图走了其他版本。

对照解析前后的算子对象、转换器注册和图中实际 IR 名称。

[ops-test-kit #534](https://gitcode.com/cann/ops-test-kit/issues/534) · [ops-test-kit !625](https://gitcode.com/cann/ops-test-kit/merge_requests/625)

## 测试盲区 · 4 位 Golden 与宽类型封装输出未统一解包即比较（2026-12-23）

!538 报告逻辑上相同的 4 位数据以 uint8、int32 等载体返回时比对失败。合并改动按原始字节解包至参考的逻辑类型。 封装宽度不同会改变表面元素数和数值，不能直接比较底层载体。

将同一组逻辑值分别封装为字节和 32 位元素，逐项核对解包次序，并仅改一个 4 位值作反例。

[ops-test-kit !538](https://gitcode.com/cann/ops-test-kit/merge_requests/538)

## 测试盲区 · 统计复检合并比值时丢失逐轮特殊值失败（2026-12-23）

#540 的三轮 NaN/Inf 不一致均失败，汇总却通过。!631 保留单轮特殊值失败，!824 将复检终判纳入汇总。 只统计有限值区域的误差比值会掩盖持续失败。

固定全部有限位，单独注入一次或持续多轮特殊值错误，核对明细、汇总与退出状态。

[ops-test-kit #540](https://gitcode.com/cann/ops-test-kit/issues/540) · [ops-test-kit !631](https://gitcode.com/cann/ops-test-kit/merge_requests/631) · [ops-test-kit !824](https://gitcode.com/cann/ops-test-kit/merge_requests/824)

## 测试盲区 · 浮点输出归一化将特殊值写入整数参考数组（2026-12-23）

!550 的 23 个归一化回归中旧代码有 21 项失败。补丁以独立 FP64 工作数组处理整数或布尔参考，再应用浮点溢出语义。PR 仍开放。 参考工作数组类型不能表示无穷或 NaN，也可能污染与其他输出共享的输入。证据限于 CPU 归一化。

构造整型、布尔、只读和共享引用的参考数组，检查归一化结果以及原数组是否被修改。

[ops-test-kit !550](https://gitcode.com/cann/ops-test-kit/merge_requests/550)

## 测试盲区 · 手工回放再次执行输入插件，改写已保存样本（2026-12-23）

!562 指出 stored_inputs 分支合并后丢失提前返回，回放的输入被 customize_inputs 再次加工。修复已合并。 回放测的已不是首次失败输入。

用非幂等输入插件，对照落盘和回读后送入算子的字节。

[ops-test-kit !562](https://gitcode.com/cann/ops-test-kit/merge_requests/562)

## 测试盲区 · 手工数据准备未写入文件或标杆槽数不符仍可进入后续流程（2026-12-23）

!563 记录 ACLNN 多卡配合 --no-prof 未落盘仍报 MANUAL_DATA_PREPARED PASS。E2E 还缺少非空 Golden 的槽数检查，可能保存错位参考。修复已合并。 准备状态不能证明所有要求的数据真实存在并与输出对应。

比对前核对每个角色的实际文件、槽数和顺序。另测合法的首次仅准备输入场景。

[ops-test-kit !563](https://gitcode.com/cann/ops-test-kit/merge_requests/563)

## 测试盲区 · mix_tolerance 默认参数表与精度标准不一致（2026-12-23）

!567 按公开标准重校逐 dtype 的 rtol、atol 和绝对误差兜底值，原 FP32 两项阈值不对称。 不同默认参数会让同一偏差在框架与标准下得出不同结论。

直接比对标准表，在每种 dtype 的相对和绝对阈值两侧跑样例。

[ops-test-kit !567](https://gitcode.com/cann/ops-test-kit/merge_requests/567)

## 测试盲区 · E2E 未声明输出槽时漏派第三方参考任务（2026-12-23）

!569 报告 FakeQuantWithMinMaxVars 的 48 例 cross_check 均缺第三方输出并报 GOLDEN_FAILURE。合并修复按 Spec 声明的判据决定是否提前取数。 空输出类型表导致派发条件直接返回假，第三方根本没有参与数值比较。

在同一个 Spec 下分别声明和省略输出槽，检查第三方调用次数、回包及结果。

[ops-test-kit !569](https://gitcode.com/cann/ops-test-kit/merge_requests/569)

## 测试盲区 · Torch functional 标量从默认值误推为整数被截断（2026-12-23）

#573 复现 softplus 的 beta、threshold 被 int() 强转，!678 已保留调用方浮点值。 设备和参考可能一致地执行另一个参数配置。

分别传分数、极大浮点和整数，核对实参及输出。

[ops-test-kit #573](https://gitcode.com/cann/ops-test-kit/issues/573) · [ops-test-kit !678](https://gitcode.com/cann/ops-test-kit/merge_requests/678)

## 测试盲区 · 合法空输出槽使整组自定义比较失效（2026-12-23）

!262 放开空参考槽，!573 记录多输出场景中只要存在一个 None 就会禁用全部自定义比较。已允许双方均为空的豁免槽，并继续拦截实际缺失的输出。 其他有效输出未必使用指定的 pre_compare 和 compare，可能绕过定制判据。

将一组输出分别设为双方空、单侧空及有值，观察比较钩子执行次数，并注入仅由定制判据识别的差异。

[ops-test-kit !573](https://gitcode.com/cann/ops-test-kit/merge_requests/573) · [ops-test-kit !262](https://gitcode.com/cann/ops-test-kit/merge_requests/262)

## 测试盲区 · 图模式缓存到达上限后静默回退 eager（2026-12-23）

!578 在每次测试收尾由 Backend.reset 清理 Dynamo 和设备缓存，处理 TorchAir 触达 cache_size_limit 后的回退。 测试成功不能证明指定静态图或动态图真正执行。

连续执行足够多的不同图，核对后端编译、图调用计数及回退标记。

[ops-test-kit !578](https://gitcode.com/cann/ops-test-kit/merge_requests/578)

## 测试盲区 · 零维 complex64 随机输入组装后提升为 complex128（2026-12-23）

!587 说明 NumPy 1.x 中零维浮点分量遇到 Python 复数时提升精度，aclnnReal 收到错误声明类型。已按 CSV dtype 还原。 低精度用例实际测到了另一种类型或提前报错。

以零维与一维复数对照，检查生成器、设备接口和参考三端类型。

[ops-test-kit !587](https://gitcode.com/cann/ops-test-kit/merge_requests/587)

## 测试盲区 · 插件源版本检出失败后仍返回缓存目录（2026-12-23）

#620 用临时源和 Git 替身令检出返回 17，混合测试脚本仍返回 0 和缓存插件路径。!731 提议检查检出状态，尚未合并。 测试可能使用上次提交的标杆，当前证据为脚本级复现。

核对期望提交和实际插件版本，在隔离环境模拟检出失败并确认后续比对停止。

[ops-test-kit #620](https://gitcode.com/cann/ops-test-kit/issues/620) · [ops-test-kit !731](https://gitcode.com/cann/ops-test-kit/merge_requests/731)

## 测试盲区 · 手工回放按声明窄类型读取高精度标杆（2026-12-23）

!626 指出跨精度自动生成的文件按声明 dtype 读入，NPY 报类型不符，无头 BIN 则可能把一个宽元素拆成两个窄元素。 回放值可能已经不同于落盘值，文件名不足以保证计算域一致。

分别用 NPY、BIN 对 Promote 产物做字节数、形状、dtype 和逐值回环校验。

[ops-test-kit !626](https://gitcode.com/cann/ops-test-kit/merge_requests/626)

## 测试盲区 · QSLI 批一致性误将物理补齐长度当作有效上下文（2026-12-23）

#628 中两条用例的有效 Q 行和索引相同，物理 S 与 max_seqlen_q 不同即报错。!781 包含对该误报的处理。 额外的填充维度不应改变逻辑样本是否一致。

改变物理补齐长度但保持有效行不变，再修改一条有效行作反例。

[ops-test-kit #628](https://gitcode.com/cann/ops-test-kit/issues/628) · [ops-test-kit !741](https://gitcode.com/cann/ops-test-kit/merge_requests/741) · [ops-test-kit !781](https://gitcode.com/cann/ops-test-kit/merge_requests/781)

## 测试盲区 · TensorFlow CPU Golden 受上次设备执行影响转到 NPU（2026-12-23）

!630 记录 AccumulateNV2 单跑成功、批跑失败。设备默认上下文生效后 tf.function 走 GE，修复为 CPU 插件显式指定设备。 标杆设备随执行顺序变化，独立参考无法保证。

单独和批量执行同一用例，记录插件设备与输入 dtype。

[ops-test-kit !630](https://gitcode.com/cann/ops-test-kit/merge_requests/630)

## 测试盲区 · E8M0 在线传输后保留 uint8 存储码而未恢复数值类型（2026-12-23）

#635 维护者确认别名表不识别 torch.float8_e8m0fnu，错误保留 uint8 视图。 指数码被当作整数参与比较。

对已知幂值往返传输，核对协议名称、dtype、解码数值和原始字节。

[ops-test-kit #635](https://gitcode.com/cann/ops-test-kit/issues/635)

## 测试盲区 · MC2 索引未选到用例仍返回成功（2026-12-23）

#638 的越界 --ti 选出零条，dry-run 仍为 0。!786 已提前拒绝空选择。 空批次可能被自动化当成完整覆盖。

分别指定有效、部分有效和全无效索引，核对执行总数。

[ops-test-kit #638](https://gitcode.com/cann/ops-test-kit/issues/638) · [ops-test-kit !751](https://gitcode.com/cann/ops-test-kit/merge_requests/751) · [ops-test-kit !785](https://gitcode.com/cann/ops-test-kit/merge_requests/785) · [ops-test-kit !786](https://gitcode.com/cann/ops-test-kit/merge_requests/786)

## 测试盲区 · GEIR 硬编码训练图，无法覆盖仅推理图启用的融合路径（2026-12-23）

#641 指出 ge.graphRunMode 固定为 1，使依赖 Const 的融合规则未命中并报 E40021。!792 已增加图运行模式开关。 待测节点依赖推理图变换，执行前即被训练图语义改变，不能据此判断算子是否正确。

同一张图分别设置训练与推理模式，记录常量节点类型、融合通过情况和实际执行节点。

[ops-test-kit #641](https://gitcode.com/cann/ops-test-kit/issues/641) · [ops-test-kit !792](https://gitcode.com/cann/ops-test-kit/merge_requests/792)

## 测试盲区 · requant 在单侧 NaN 时漏报超差（2026-12-23）

#645 对 FP16、FP32 及 E4M3FN 复现，NaN 差值比较为假，E4M3FN 的 NaN 与 448 编码相邻。!762 提议单独识别特殊值。 FP8 编码距离无法替代非有限分类。普通浮点显式选择 requant 另有适用范围限制。

双向构造单侧 NaN、双方同位 NaN、最大有限值相邻编码，逐元素核对超差数。

[ops-test-kit #645](https://gitcode.com/cann/ops-test-kit/issues/645) · [ops-test-kit !762](https://gitcode.com/cann/ops-test-kit/merge_requests/762)

## 测试盲区 · 插件换序回写覆盖共享输入，设备和参考同算错用例（2026-12-23）

#654 在 torch.sub 中交换 2 和 9，维护者确认串行写回导致两路都计算 9−9 并通过。!776 提议先保留来源。 测试和参考共用已污染的输入，彼此一致也不能发现偏差。

对交换、循环换位与共享视图先保存独立副本，再核验每个槽的实际值。

[ops-test-kit #654](https://gitcode.com/cann/ops-test-kit/issues/654) · [ops-test-kit !776](https://gitcode.com/cann/ops-test-kit/merge_requests/776)

## 测试盲区 · 测试框架提前拦截缺失必选张量，负向用例未到达被测接口（2026-12-23）

#659 在 CPU 后端复现 TENSOR_COUNT_MISMATCH，!781 已保留中间空位并为缺失的必选参数传入 None。 异常测试实际检查了框架自身的参数数量逻辑，未验证算子的拒绝行为。

分别省略中间和末尾必选项，确认算子收到的参数及返回错误的实际来源。

[ops-test-kit #659](https://gitcode.com/cann/ops-test-kit/issues/659) · [ops-test-kit !781](https://gitcode.com/cann/ops-test-kit/merge_requests/781)

**补充复核（2026-12-23）**　#529 报告 compressor 省略 cmp_ratio 时触发 MISSING_REQUIRED_ATTR，维护者确认算子未执行。!781 只处理必选张量，仍校验必填属性。 与 #659 的异常用例覆盖缺口相关，不能将必选张量修复视为属性路径也已解决。 分别省略张量和非张量属性，核对报错阶段、实际执行记录及设备错误来源。

[ops-test-kit #529](https://gitcode.com/cann/ops-test-kit/issues/529)

## 测试盲区 · TensorFlow 的 Promote 转换将 FP32 次正规数冲为零（2026-12-23）

#669 给出 tf.cast 把非零次正规输入升到 FP64 时变成带符号零的链路。!799 对 Xdivy 分子次正规、分母为零的样本给出回归，仍待合并。 升精度改变了参考的运算输入，除法等路径因此出现非有限值。

以最小正负次正规值和正负零做除数，逐步核对转换前后数值和符号。

[ops-test-kit #669](https://gitcode.com/cann/ops-test-kit/issues/669) · [ops-test-kit !799](https://gitcode.com/cann/ops-test-kit/merge_requests/799)

## 测试盲区 · FP8 最大有限值的动态 ULP 上限失效（2026-12-23）

#675 给出 E4M3FN 的 448 与 416，spacing(448) 是 NaN，旧代码仅对 Inf 回退。!808 提出用前一可表示值求间隔。 边界处的一个合法 ULP 可能被固定兜底误拒。

覆盖 ±448 和相邻两个编码，核验实际间隔及逐点与全局阈值。

[ops-test-kit #675](https://gitcode.com/cann/ops-test-kit/issues/675) · [ops-test-kit !808](https://gitcode.com/cann/ops-test-kit/merge_requests/808) · [ops-test-kit !292](https://gitcode.com/cann/ops-test-kit/merge_requests/292)

## 测试盲区 · TF Const 绑定转 Python 值后丢失 int64 声明（2026-12-23）

#682 指出 RandomUniformInt 的常量经 item 或 tolist 后可能被推断成 int32。!811 提出保留声明 dtype，维护者要求补齐环境。 声明为 int64 的用例实际未覆盖该类型。

在图签名和执行入口复查常量 dtype，增加超出 int32 的有效边界。

[ops-test-kit #682](https://gitcode.com/cann/ops-test-kit/issues/682) · [ops-test-kit !811](https://gitcode.com/cann/ops-test-kit/merge_requests/811)

## 测试盲区 · stat_rel_err 先减后除导致可表示相对误差变为无穷（2026-12-23）

#685 在 −2¹²⁷ 与 2¹²⁷ 上得到无穷的 MARE、MERE，数学相对误差约为 2。!815 提出防止中间溢出。 定制容差允许相对误差为 2 时也可能错误失败。

在有限正负大值和自定义阈值附近对照 FP64 统计。

[ops-test-kit #685](https://gitcode.com/cann/ops-test-kit/issues/685) · [ops-test-kit !815](https://gitcode.com/cann/ops-test-kit/merge_requests/815)

## 测试盲区 · close 在 FP8 原精度求差时吞掉全部超差（2026-12-23）

#688 以 E5M2 输出复现，!816 已将两类 FP8 纳入比较前升精度分支。 FP8 减法误差足以改变容差判断。

固定绝对和相对容差，以 FP32 差值复算所有元素的匹配掩码。

[ops-test-kit #688](https://gitcode.com/cann/ops-test-kit/issues/688) · [ops-test-kit !816](https://gitcode.com/cann/ops-test-kit/merge_requests/816)

## 测试盲区 · 复数近似比较求模溢出，有限分量超差仍通过（2026-12-23）

#690 复现有限复数的误差与容差都变成无穷，!818 已在有限分量求模溢出时缩放重算。 两个无穷相互比较会把明显误差当作满足阈值。

用接近上限的复数输入，检查等值、方向相反及单分量错误。

[ops-test-kit #690](https://gitcode.com/cann/ops-test-kit/issues/690) · [ops-test-kit !818](https://gitcode.com/cann/ops-test-kit/merge_requests/818)

## 测试盲区 · PyTorch Golden 将 complex32 的实虚载体当成独立输入（2026-12-23）

#692 维护者在设备上核对四例，两个参考元素数翻倍，另两个生成失败。!820 已恢复逻辑复数形状。 参考计算消费了实虚分量而非原始复数。

对 real、imag、view_as_real、abs 核对逻辑输入形状和输出元素数。

[ops-test-kit #692](https://gitcode.com/cann/ops-test-kit/issues/692) · [ops-test-kit !820](https://gitcode.com/cann/ops-test-kit/merge_requests/820)

## 测试盲区 · 复数输入组装丢失虚部负零（2026-12-23）

#694 的 8 个固定负零样本虚部全部变为正零。维护者核验，!822 提出保留分量符号。 依赖有符号零的复数分支未被覆盖。

分别检查实部和虚部 signbit，覆盖四种零符号组合。

[ops-test-kit #694](https://gitcode.com/cann/ops-test-kit/issues/694) · [ops-test-kit !822](https://gitcode.com/cann/ops-test-kit/merge_requests/822)

## 测试盲区 · 混合通路 CSV 读取失败被误报为精度不匹配（2026-12-23）

#696 将已有结果改为无法解码的内容，检查脚本仍把空值作为精度结果。!768 提议区分读取失败与实际不一致，已提供主机对照，尚未合并。 下游在没有有效测量结果时仍输出精度异常，可能错误归因到算子。

对照真实超差、读取失败、未执行和正常结果，核对退出码及报告。

[ops-test-kit #696](https://gitcode.com/cann/ops-test-kit/issues/696) · [ops-test-kit !768](https://gitcode.com/cann/ops-test-kit/merge_requests/768)

**补充复核（2026-12-23）**　#617 报告 BOM 和 GB18030 清单无法读取，!726 指出结果读取路径也存在编码不一致。 作者与维护者确认，复现依赖手工另存文件，现有 CI 清单为普通 UTF-8，未证明常规流水线出现误判。 补充 #696 的读取失败边界，尚不能证明编码错误一定导致误判。 使用三种编码写入内容一致的清单与结果，核对列名、数值及错误分类。

[ops-test-kit #617](https://gitcode.com/cann/ops-test-kit/issues/617) · [ops-test-kit !726](https://gitcode.com/cann/ops-test-kit/merge_requests/726)

## 测试盲区 · binary 以整元素 NaN 豁免掩盖复数另一分量差异（2026-12-23）

!803 的回归样本中，实部同为 NaN 而虚部有限值不同。补丁对实部和虚部分别检查字节或同位 NaN。 整元素 isnan 会同时豁免另一个不相等的分量。

交替固定实部或虚部 NaN，只改另一分量，结果应失败。

[ops-test-kit !803](https://gitcode.com/cann/ops-test-kit/merge_requests/803)

## 测试盲区 · TensorList 原地输出仅首成员绑定原输入（2026-12-23）

!810 定位到顶层 output_inplace_indexes 被当成展平输入索引，后续成员重新分配，ScatterList 和 Foreach 原地用例被误判为部分原地。!810 已合并，!809 仍开放。 列表的原地语义在参数展开时丢失，无法实际验证全部成员。

设多个成员及前置普通输入，核对每个输出的原地别名和修改后的值。

[ops-test-kit !809](https://gitcode.com/cann/ops-test-kit/merge_requests/809) · [ops-test-kit !810](https://gitcode.com/cann/ops-test-kit/merge_requests/810)

## 测试盲区 · MC2 首轮特殊值归一化污染下一路 CPU 标杆（2026-12-23）

!827 的两路相同输出依次与同一标杆比较，第一轮原地改写 NaN 和正负无穷，第二轮出现三类差异。补丁分别克隆标杆和实测值。 参考被前一次比较修改，判决依赖调用顺序。

两路依次和逆序执行，比较前后保留同一份参考副本核验。

[ops-test-kit !827](https://gitcode.com/cann/ops-test-kit/merge_requests/827)

## 测试盲区 · GEIR 建图丢失声明格式，融合路径未覆盖（2026-12-23）

!830 报告输入格式固定为 ND，更新中间输入描述又阻断格式传播，Pad→Conv2D 出现 EZ0017、未命中融合。已按声明构图。 预期的多节点融合路径未获得验证。

显式声明 NCHW，检查 Data 及中间张量描述和最终融合记录。

[ops-test-kit !830](https://gitcode.com/cann/ops-test-kit/merge_requests/830)

**补充复核（2026-12-23）**　#538 的 conv3d 过滤器 DHWCN 未注册，!658 补齐枚举并纠正回退。#681、!812 追踪 Pad 至卷积之间的描述传播，后续由 !830 修正。 同属建图丢失格式，影响图推导和融合覆盖。 核对 Data 与中间层的格式，检视最终命中融合的图。

[ops-test-kit #538](https://gitcode.com/cann/ops-test-kit/issues/538) · [ops-test-kit !658](https://gitcode.com/cann/ops-test-kit/merge_requests/658) · [ops-test-kit #681](https://gitcode.com/cann/ops-test-kit/issues/681) · [ops-test-kit !812](https://gitcode.com/cann/ops-test-kit/merge_requests/812)

## 测试盲区 · CI 仅按手动验证状态跳过精度复测（2026-12-23）

同一提交手动验证成功但精度状态失败或缺失时，重复触发曾被跳过。 去重条件漏看精度检查，导致应执行的复测缺失。

分别构造精度失败、缺失及成功，只有两类检查都成功时才允许跳过。

[flash-linear-attention-npu #128](https://github.com/flashserve/flash-linear-attention-npu/issues/128) · [flash-linear-attention-npu PR #129](https://github.com/flashserve/flash-linear-attention-npu/pull/129) · [flash-linear-attention-npu PR #131](https://github.com/flashserve/flash-linear-attention-npu/pull/131)

## 测试盲区 · CI 可能验证过期合并版本且旧分支只跑一条用例（2026-12-23）

#134 指出过期合并引用和 v26.6.0 的 Example/ST 用例未同步，相关 PR 修改合并流程与用例清单。 运行成功也可能没有验证预期版本和矩阵。

核对实际源提交、合并基线和启用用例清单，再核对报告条数。

[flash-linear-attention-npu #134](https://github.com/flashserve/flash-linear-attention-npu/issues/134) · [flash-linear-attention-npu PR #135](https://github.com/flashserve/flash-linear-attention-npu/pull/135) · [flash-linear-attention-npu PR #136](https://github.com/flashserve/flash-linear-attention-npu/pull/136) · [flash-linear-attention-npu PR #137](https://github.com/flashserve/flash-linear-attention-npu/pull/137) · [flash-linear-attention-npu PR #138](https://github.com/flashserve/flash-linear-attention-npu/pull/138)

## 测试盲区 · 长序列 BF16 变长用例未进入默认回归（2026-12-23）

#175 和 #176 补充默认禁用的长序列用例。#186 在 v26.6.0 还将标量 cumsum 的 BT 设为 chunk_size，并补充 8 条禁用用例。 已有配置不表示日常执行，未提供单独归因给 BT 的失败对照。

显式启用用例，按序列边界和块长对照前缀和，记录实际执行数。

[flash-linear-attention-npu #175](https://github.com/flashserve/flash-linear-attention-npu/issues/175) · [flash-linear-attention-npu PR #176](https://github.com/flashserve/flash-linear-attention-npu/pull/176) · [flash-linear-attention-npu PR #186](https://github.com/flashserve/flash-linear-attention-npu/pull/186)

## 测试盲区 · 精度报告缺少可回溯到当次执行的标识（2026-12-23）

v26.6.0 示例运行后，因容器未收到本次提交和运行标识，精度状态无法回写。 报告关联丢失会造成错误判定。

逐轮核对提交、运行编号、重试次数和最终回写结果。

[flash-linear-attention-npu #210](https://github.com/flashserve/flash-linear-attention-npu/issues/210) · [flash-linear-attention-npu PR #211](https://github.com/flashserve/flash-linear-attention-npu/pull/211) · [flash-linear-attention-npu PR #212](https://github.com/flashserve/flash-linear-attention-npu/pull/212) · [flash-linear-attention-npu PR #213](https://github.com/flashserve/flash-linear-attention-npu/pull/213)

## 测试盲区 · 跨平台算子缺少统一回归门槛（2026-12-23）

原提案指出 A2、A3、A5 编译、主精度及泛化场景缺少统一覆盖。 测试覆盖提案，不能把编译成功当作设备精度通过。

按算子与平台分开核对已编译、已执行、精度通过数量。

[flash-linear-attention-npu #225](https://github.com/flashserve/flash-linear-attention-npu/issues/225) · [#225 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/225#issuecomment-5019042658)

## 测试盲区 · GDN 测试中同精度矩阵乘参考与设备算术不一致（2026-12-23）

前向 W/U 重算、FwdH 等改为同精度 CPU 与设备分别对照 FP64 参考，同精度乘法先量化操作数再以 FP32 累加。 影响测试判断，未证明具体算子退化。

在同一份量化输入上分别保留两种参考，核对乘加精度及各项误差。

[flash-linear-attention-npu PR #347](https://github.com/flashserve/flash-linear-attention-npu/pull/347)

## 测试盲区 · 递推 GDN 用例缺少原地状态和步长校验（2026-12-23）

#362 记录旧矩阵只有占位用例，缺少 FP32 状态、非连续步长和对原地更新值的比较。#363 合并 #314、#317 方案并同时检查 out、state。#389 后续将有效维度收为 Dk=Dv=128。 多个接口、描述符与内核调整合并验证，未提供可单独归因的旧版有效输出偏差。不能把早期非 128 维演示当作当前有效输入。

取 Dk=Dv=128，对连续与受支持的非连续状态各做副本，同时核对返回值、原地状态和未写入区。

[flash-linear-attention-npu #362](https://github.com/flashserve/flash-linear-attention-npu/issues/362) · [flash-linear-attention-npu PR #314](https://github.com/flashserve/flash-linear-attention-npu/pull/314) · [flash-linear-attention-npu PR #317](https://github.com/flashserve/flash-linear-attention-npu/pull/317) · [flash-linear-attention-npu PR #363](https://github.com/flashserve/flash-linear-attention-npu/pull/363) · [flash-linear-attention-npu PR #389](https://github.com/flashserve/flash-linear-attention-npu/pull/389)

## 测试盲区 · ATK 公共运行器可能将未完成验证判为通过（2026-12-23）

A2、A5 跨 ATK 版本时，进程退出码可为 0 而任务汇总或精度未通过，内存检查也可能未命中目标内核。#376 关联版本与汇总处理。 属于测试误判，影响精度、性能、确定性及内存检查结果的可信度。

注入空报告、失败汇总和未启动目标内核三种场景，要求每种场景均判失败。

[flash-linear-attention-npu #365](https://github.com/flashserve/flash-linear-attention-npu/issues/365) · [flash-linear-attention-npu PR #376](https://github.com/flashserve/flash-linear-attention-npu/pull/376)

**补充复核（2026-12-23）**　#701 记录 ATK 曾跳过缺失报告。#961 的 preprocess backward 在基线和修订版均有五次目标内核异常结束，但 ATK 表格显示 memory Pass，新门禁正确拒绝。 汇总结果未完整反映目标内核是否执行完毕，属于 #365 所述公共运行器判定问题。 将异常结束、目标缺失与报告缺失分别作为失败条件，逐项比对原始日志、汇总和退出码。

[flash-linear-attention-npu PR #701](https://github.com/flashserve/flash-linear-attention-npu/pull/701) · [flash-linear-attention-npu PR #961](https://github.com/flashserve/flash-linear-attention-npu/pull/961)

**补充复核（2026-12-23）**　A2、CANN 9.2.0、ATK 26.9.8。同一用例在普通包下跳过 racecheck，汇总仍显示通过。插桩包的同一检查能区分已知失败与修订版。另两项检查因连接中断未核实。 与公共运行器汇总掩盖未执行项的情况一致。提案仅统一日志和验收方法，未更改原退出码。 按目标内核逐一核实检测起止、跳过与告警记录。

[flash-linear-attention-npu PR #1576](https://github.com/flashserve/flash-linear-attention-npu/pull/1576)

## 测试盲区 · ATK 多种参考路径和结果校验口径并存（2026-12-23）

提案与 #387 统一混合容差测试的 CPU 高精参考、设备 DUT、配置和执行入口。 针对同一测试的比较角色与配置一致性，无独立错算证据。

校验每个用例实际选择的参考实现、角色和精度策略，并确认运行结果完整。

[flash-linear-attention-npu #385](https://github.com/flashserve/flash-linear-attention-npu/issues/385) · [flash-linear-attention-npu PR #387](https://github.com/flashserve/flash-linear-attention-npu/pull/387) · [#385 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/385#issuecomment-5415008016)

## 测试盲区 · Phase6 旧版本缺少完整角色报告却返回成功（2026-12-23）

上游称在 A5 旧基线 3baf8f64 的 case257，六算子参考路径的 KKT 报 507015，ATK 退出 0 但三角色不齐。此 PR 同时修改 A2/A5 的 Solve、写回和短尾计算。 可确定旧测试会漏判。多项代码调整缺少单项故障的前后数值对照，不能据此确认 #407。

校验角色、条数、设备错误及实际报告，对固定输入逐阶段核对 KKT、Solve、H 和终态。

[flash-linear-attention-npu PR #468](https://github.com/flashserve/flash-linear-attention-npu/pull/468)

## 测试盲区 · GDN 示例在融合输出后多做一次转置（2026-12-23）

PR 明确只删除示例在 o 后调用的 transpose(1,2).contiguous()。 示例消费的布局可能偏离实际接口，未涉及内核数学改动。

用头数和序列长不同的输入验证示例轴顺序及元素值。

[flash-linear-attention-npu PR #506](https://github.com/flashserve/flash-linear-attention-npu/pull/506)

## 测试盲区 · GDN Prepare 测试缺少关闭 beta sigmoid 的分支（2026-12-23）

PR 修正向底层传递的 beta_eff 输出，并增加关闭 sigmoid 时由 Python 回填 beta.float() 等组合。 接口适配与测试同时调整，缺少旧输出受损的原始对照。

对照三种开关组合下的 beta、sigmoid(beta)、2×sigmoid(beta)，逐项检查辅助输出。

[flash-linear-attention-npu PR #517](https://github.com/flashserve/flash-linear-attention-npu/pull/517)

## 测试盲区 · 融合 GDN 的标杆和设备输出布局未统一（2026-12-23）

A2 的分层 FP32 Solve 集成同时调整流水同步，#528 说明原融合 DUT 与 CPU、ACLNN 标杆的 o 布局不同，需在比较前统一。 能定位比较口径差异，但没有独立的旧融合路径数值对照。#511 的独立算子数据不可外推到此处。

先统一 o 的轴顺序，再对照 Solve、H、O 各阶段精度和最终结果。

[flash-linear-attention-npu #526](https://github.com/flashserve/flash-linear-attention-npu/issues/526) · [flash-linear-attention-npu PR #528](https://github.com/flashserve/flash-linear-attention-npu/pull/528)

## 测试盲区 · W/U 重算双标杆的乘加口径与输入配对影响小值统计（2026-12-23）

维护者复核同一输入后，将 GPU 标杆改为与 CPU 一致的操作数量化和 FP32 累加，复测小值误差计数比 1.0000 并通过。 原报告的 8 比 1 不能由同输入同口径复现。有关数据配对的说法仍是推断。

冻结量化输入并核对数据指纹，同时保留同精度模拟、FP64 参考和 DUT。

[flash-linear-attention-npu #534](https://github.com/flashserve/flash-linear-attention-npu/issues/534) · [#534 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/534#issuecomment-6146126267)

## 测试盲区 · FwdO 的 GPU 双标杆导致特定用例误报（2026-12-23）

CANN 9.2.0、910B、FLA 26.9.0。复跑未复现，后续评论确认标杆已修正。 没有公开具体标杆差异或内核变更。

保留修正前后参考结果，在相同输入上比对两套参考和设备输出。

[flash-linear-attention-npu #543](https://github.com/flashserve/flash-linear-attention-npu/issues/543) · [#543 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/543#issuecomment-5772673440) · [#543 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/543#issuecomment-5807038460)

## 测试盲区 · 局部前缀和更换标杆后通过（2026-12-23）

A2、A5 相关报告列出用例 7540，原复检失败，后续评论明确更换标杆后重跑通过。 未给出新旧标杆的具体差异，无法进一步断言是何种舍入或算法问题。

冻结原始输入，逐块保存两份参考前缀和，找到首个分歧位置。

[flash-linear-attention-npu #592](https://github.com/flashserve/flash-linear-attention-npu/issues/592) · [#592 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/592#issuecomment-5787740603)

## 测试盲区 · 递推 GDN 使用未归一化输入引发非有限值（2026-12-23）

A3、A5 的测试使用约 [−100,100] 的输入。维护者说明模型上游会做 L2 归一化，分量在 [−1,1] 内。 测试分布与目标模型路径不符，无证据表明在正常归一化条件下也会出现同样故障。

复用同一份输入实际执行 L2 归一化后复测，勿用逐元素裁剪替代。

[flash-linear-attention-npu #640](https://github.com/flashserve/flash-linear-attention-npu/issues/640) · [#640 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/640#issuecomment-5791472388)

## 测试盲区 · KKT 标杆沿错误轴广播 beta 且未映射分组头（2026-12-23）

PR 指出旧 ATK CPU 参考按列使用 beta。拟按行缩放，并按 Hv/Hk 映射 K 头、以 Hv 分配输出。作者报告独立标量及仓内参考 27 组对照通过，能检出按列广播。 改变系数广播轴会使严格下三角区域的标杆系统性偏离。PR 尚未合入，具体受影响版本有待核实。

用逐行变化的 beta 在严格下三角挑选非零点手算，覆盖 Hv≠Hk、尾块、多块，并对错误按列实现作反例。

[flash-linear-attention-npu PR #992](https://github.com/flashserve/flash-linear-attention-npu/pull/992)

## 测试盲区 · 连续矩阵累加的依赖被旧检测工具误报为读写竞争（2026-12-23）

维护者指出旧 MSS 对相邻 MMAD 的依赖判定有误，并引用工具修复 !440。A2 原内核通过 200/200 条 ATK 精度测试，T=1、17、31 未报警，T=32 报 RAW/WAW。 工具告警恰在指令形式切换处出现。维护者判断无需改动算子。

围绕矩阵形状切换点保留最小对照，固定内核并比较工具版本、指令依赖和数值输出。

[flash-linear-attention-npu #1014](https://github.com/flashserve/flash-linear-attention-npu/issues/1014) · [#1014 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1014#issuecomment-6674346952)

## 测试盲区 · 递推状态的逐步舍入与末次舍入需分平台建标杆（2026-12-23）

A5 BF16 状态初测 223 例中有 33 条超差。#1560 维护者用初态 0.5、每步乘 0.999、共 8 步复测，A5 按 token 舍入为 0.5，A2 保留 FP32 递推至末次再转换，结果为 0.49609375。两平台均符合相应参考。 维护者决定保留 A5 行为，公开 CPU 标杆和文档仍需按平台区分状态写回时机。

按架构和状态 dtype 分别构造逐步量化、末次量化参考，独立比较输出和末态。

[flash-linear-attention-npu #1278](https://github.com/flashserve/flash-linear-attention-npu/issues/1278) · [flash-linear-attention-npu #1560](https://github.com/flashserve/flash-linear-attention-npu/issues/1560) · [#1278 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1278#issuecomment-6971158976) · [#1560 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1560#issuecomment-7976809125)

## 测试盲区 · 跨两个 Vector 核的相同局部地址被误报为重叠写（2026-12-23）

原报告建议在两组 DataCopyL1ToUB 之间加屏障。后续保持同一份未加屏障的 ChunkKdaFwdFused 运行时与输入，旧版 mssanitizer 报 4 个 WAW，新版 5d224cb8 报 0 个，两次输出均有限。#1339 未合入。 相同的局部地址还需区分目标子核。工具修复已消除告警，不能据此确认内核数值错误。

冻结二进制与分段输入，先在新旧检测器之间对照，再单独验证输出数值和核间地址归属。

[flash-linear-attention-npu #1338](https://github.com/flashserve/flash-linear-attention-npu/issues/1338) · [flash-linear-attention-npu PR #1339](https://github.com/flashserve/flash-linear-attention-npu/pull/1339) · [#1338 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1338#issuecomment-7455834778)

## 测试盲区 · KDA 边界失败用例退出持续集成后容易被误判为已修复（2026-12-23）

作者列出 A5 边界组 143 条中 139 条通过，4 条超差。其中一条终态指标为 1.6424，另三条小值域比例为 2.75、24 和 6。该组先排除 4 条，随后独立融合套件退出 CI，父算子测试仍保留。 用例退出默认运行后，后续通过率不能说明这 4 条已修复。需核实父套件是否保留等价覆盖。

按测试输入、dtype、布局和输出槽比对迁移前后清单，为被移除的失败用例保留独立复测结果。

[flash-linear-attention-npu PR #1432](https://github.com/flashserve/flash-linear-attention-npu/pull/1432)

## 测试盲区 · KDA V2 冒烟测试的 FP64 标杆重复计算当前块贡献（2026-12-23）

state[seq] 与 weights 同为 FP64 时，to(weights.dtype) 可复用原存储。当前块更新状态后，输出读到更新后的值。单 token 手算为 0.08838834765，旧标杆多计 0.05361024281。改读 history[b, chunk] 后 1 和 65 token 用例通过。 测试标杆因存储别名失去了块前状态。直接采用该标杆可将正确输出误判为失败。原 PR 待合入，修改范围仅限 CPU 参考和单测。

用独立逐 token 递推校验块边界，覆盖输入同 dtype、异 dtype 及非零初态，确认快照与更新张量互相独立。

[flash-linear-attention-npu PR #1618](https://github.com/flashserve/flash-linear-attention-npu/pull/1618)

## 测试盲区 · 日常精度复测通过仍需保留首轮失败（2026-12-23）

PR 记录同一 wheel 的 5 组、11 条单轮超差在定向复测中全部通过。候选流程只对执行记录完整的数值失败重跑一次，并要求首轮结果可追溯。 若只保留末轮状态，偶发误差的发生频率会被低估。复测通过本身不能确定首轮失败的原因。

保留首轮样本、种子、环境和两轮指标，分别统计首次失败与复测仍失败的用例。

[flash-linear-attention-npu PR #1698](https://github.com/flashserve/flash-linear-attention-npu/pull/1698)

## 测试盲区 · 测试源码未加入构建，已有断言也未实际运行（2026-12-23）

#547 列出六个 Resize 算子的 950 tiling 单测源码引入被注释。!2358 合入了 #1501 的部分修复，补齐 ThreeInterpolateBackward 的空 CMakeList 并恢复工作区返回值断言。 !1018 对应 #547，恢复六个 Resize 算子的 Ascend 950 tiling 测试源码引入，给四个算子新增 14 条用例并报告通过。!2487 对应 #1501，恢复 Col2Im 被注释的断言。两项均已合入。 测试文件存在无法证明用例已链接进测试程序。即使程序执行成功，缺失的套件和禁用的断言也不会报错。

逐芯片核对预期用例和可执行文件列出的用例。注入工作区返回值异常，确认对应断言确实失败。

[ops-cv #547](https://gitcode.com/cann/ops-cv/issues/547) · [ops-cv #1501](https://gitcode.com/cann/ops-cv/issues/1501) · [ops-cv !2358](https://gitcode.com/cann/ops-cv/merge_requests/2358) · [ops-cv !1018](https://gitcode.com/cann/ops-cv/merge_requests/1018) · [ops-cv !2487](https://gitcode.com/cann/ops-cv/merge_requests/2487)

## 测试盲区 · 宽松的整体误差阈值掩盖旋转角通道超差（2026-12-23）

RotatedBoxDecode 原单测使用阈值 0.1 的 stat_rel_err，改为 cross_check L1 后暴露 FP32 角度通道超差。!1429 针对计算误差的修复已合入。 不同输出分量的误差量级和公式不同。仅按宽松的整体阈值判定，可能放过特定通道的明显精度偏差。

按坐标和角度分量分别计算误差，对同一组常规和极端样本比较旧判据与独立参考，记录新增失败的通道。

[ops-cv #841](https://gitcode.com/cann/ops-cv/issues/841) · [ops-cv !1429](https://gitcode.com/cann/ops-cv/merge_requests/1429)

## 测试盲区 · 混合精度提升改变取整前的位置，标杆选错采样点（2026-12-23）

GridUnnormal 的 #1376 和已合入的 !2167 说明标杆的 position 在整数边界受混合类型提升影响，修正为按算子约定用 FP32 计算再执行 floor。 微小的中间精度差异可把坐标分到整数边界两侧，导致离散下标相差一。只核对最终输出类型无法发现此偏差。

给相邻点赋不同值，在整数及其两侧取相邻可表示数。逐步核对 position 数据类型、floor 下标和最终值。

[ops-cv #1376](https://gitcode.com/cann/ops-cv/issues/1376) · [ops-cv !2167](https://gitcode.com/cann/ops-cv/merge_requests/2167)

## 测试盲区 · 内核单测用相对路径拷贝数据失败，未运行仿真仍结束成功（2026-12-23）

!1510 指出本地构建下四层相对路径越出仓库，拷贝及造数失败，部分用例快速结束。作者称修复路径后每例约需 22 秒仿真。提案缩减至 9 个文件并关闭，未合入。 准备阶段的失败未被消费，后续步骤没有验证输入存在和实际调用次数。快结束不能证明已跑过内核。

分别在源码目录和独立构建目录运行，记录内核调用数。让拷贝失败或缺失输入，确认测试在执行前明确失败。

[ops-cv !1510](https://gitcode.com/cann/ops-cv/merge_requests/1510)

## 测试盲区 · 标杆把零维标量当作一维数组读取，合法输入无法生成参考值（2026-12-23）

SortedNMS 支持 max_output_size 和两个阈值以零维或 [1] 传入。报告中，原 CPU 标杆在 320 组对照中出现 280 次 IndexError，修改工作版通过全部 320 组。未运行设备内核。 !2353 修订三处参数读取，已合入。320 组接口对照原有 280 次 IndexError，另 128 组造数到标杆的全流程有 112 次。修订后两组独立对照全部通过。 标杆直接使用下标 0 提取首元素。零维标量有值，但没有可按下标访问的轴。

对三项参数独立组合零维与 [1]，用数值完全相同的输入对照选框索引。另验证空数组和多元素数组仍被正确拒绝。

[ops-cv #1522](https://gitcode.com/cann/ops-cv/issues/1522) · [ops-cv !2353](https://gitcode.com/cann/ops-cv/merge_requests/2353)

## 测试盲区 · CSV 汇总未转义包含逗号的路径，状态字段错位（2026-12-23）

报告用 result,run.csv 汇总一条通过和一条失败记录。表头为 8 列，数据行被拆为 9 列，打印的统计把两条都算作失败。 写出端直接拼接分隔符，读取端按标准 CSV 规则解析。合法的字段内逗号被错误识别成列边界。

让路径和备注分别包含逗号、双引号及换行。用标准读取器核对每行恰有 8 列，再核对通过、失败和总例数。

[ops-cv #1523](https://gitcode.com/cann/ops-cv/issues/1523)

## 测试盲区 · 标杆仅检查全局行号，批内非法索引也能读到有效数据（2026-12-23）

StackGroupPoints 的 #1551 记录交付标杆的两处错误，!2396 已合入。负索引和超过本批长度的索引可能取到非零值，极端索引的 32 位乘法还会回绕成合法行号。 !2023 同步调整设备和标杆的批内边界校验。A3 实测第二批的非法局部索引 2 原来读出下一批的 30，修订后为 0。合法索引对照不变，A5 未实测。 加上批起点后，全局行号可能落入相邻批次。整数计算若在窄类型中回绕，仅在最后检查行号也不可靠。

为相邻批次填不同非零值。用 −1、本批长度和极端索引，先按宽类型独立验算，再逐项核对无效位置与合法边界。

[ops-cv #1551](https://gitcode.com/cann/ops-cv/issues/1551) · [ops-cv !2396](https://gitcode.com/cann/ops-cv/merge_requests/2396) · [ops-cv !2023](https://gitcode.com/cann/ops-cv/merge_requests/2023) · [ops-cv #1256](https://gitcode.com/cann/ops-cv/issues/1256)

## 测试盲区 · 示例把单精度缓冲直接声明为半精度掩码（2026-12-23）

BackgroundReplace 示例用 8 个 FP32 的 1 构造标记为 FP16 的掩码。报告在主机侧确认 32 字节与预期 16 字节不符，按半精度读到 0 和 1.875 交替，未做 NPU 运行。 !3389 和 #2524 指出，在小端主机选择 FP16 时，示例中的 FP32 常量 2.0 被写成半精度零。原默认 FP32 路径不受影响。仅改示例的提案关闭未合入。 示例只改变张量类型声明，原样复制的字节没有完成浮点类型转换。错误输入会使对照样例无法验证预期行为。

构造全一与交替掩码，核对主机缓冲类型、元素数及字节数。回读并逐元素核对数值，再运行算子。

[ops-cv #1559](https://gitcode.com/cann/ops-cv/issues/1559) · [ops-cv !3389](https://gitcode.com/cann/ops-cv/merge_requests/3389) · [ops-cv #2524](https://gitcode.com/cann/ops-cv/issues/2524)

## 测试盲区 · 无序检测框比较未强制一一对应，漏框和错类也能通过（2026-12-23）

BatchMultiClassNonMaxSuppression 的 !1646 已合入，将标杆改为严格的一对一无序匹配，指出旧比较会放过缺框、错类别和明显分数偏差。!1647 已合入，!1679 关闭。 输出顺序可变不代表结果可以少一项或重复使用同一候选。坐标相近也无法证明类别和分数正确。

仅打乱顺序应通过。依次删除一个框、复制一个框替换另一个、修改类别和分数，均应失败。

[ops-cv !1646](https://gitcode.com/cann/ops-cv/merge_requests/1646) · [ops-cv !1647](https://gitcode.com/cann/ops-cv/merge_requests/1647) · [ops-cv !1679](https://gitcode.com/cann/ops-cv/merge_requests/1679) · [ops-cv #973](https://gitcode.com/cann/ops-cv/issues/973)

## 测试盲区 · 缺少精度状态列的非空记录被跳过，其他记录通过便返回成功（2026-12-23）

#1875 与 !2733 用十组人工 CSV 调用实际检查命令。缺状态的短记录放在 PASS 前后均能触发问题，拟议改动后均返回失败。提案关闭，未报告真实设备 ST。 按列数直接跳过短记录会将未完成的用例排除出失败统计。该问题在非空报告中也能出现，与 #2640 仅有表头的情况区分。

分别构造 PASS 前后缺列、空状态、空行和合法带换行的引号字段。非空短行必须进入失败统计，并核对用例总数。

[ops-cv #1875](https://gitcode.com/cann/ops-cv/issues/1875) · [ops-cv !2733](https://gitcode.com/cann/ops-cv/merge_requests/2733) · [ops-cv #2640](https://gitcode.com/cann/ops-cv/issues/2640)

## 测试盲区 · ROIAlign 的 GPU 标杆因布尔字面量拼写错误中断（2026-12-23）

!1889 提案已关闭。!1919 合入后使用 False。作者替换 RoIAlign 为桩，核实 aligned 参数和调用返回，未报告实际 GPU 与 NPU 的精度对照。 Python 执行器用未定义的小写 false 构造 torchvision.ops.RoIAlign。进入 GPU 参考分支时会在得到标杆值之前触发 NameError。

分别强制走 GPU 和其他参考分支。要求成功生成参考张量并记录逐项比较次数，不能把未执行计作精度覆盖。

[ops-cv !1919](https://gitcode.com/cann/ops-cv/merge_requests/1919) · [ops-cv !1889](https://gitcode.com/cann/ops-cv/merge_requests/1889) · [ops-cv #1142](https://gitcode.com/cann/ops-cv/issues/1142)

## 测试盲区 · 旋转 ROI 造数未保存坐标缩放结果，且张量导出失败（2026-12-23）

ROIAlignRotated 及其反向的两个脚本都报告坐标除以 spatial_scale 后未写回，还直接调用了张量不提供的 tofile 方法，导致 AttributeError。 导出失败会使测试资产缺失。即使单独修复序列化，丢弃的比例变换仍会使实际坐标不符合用例设计。

使用非一比例和已知坐标，分别回读正反向造数文件，核对文件存在、字节数正确且坐标恰好缩放一次。

[ops-cv #2031](https://gitcode.com/cann/ops-cv/issues/2031) · [ops-cv #2033](https://gitcode.com/cann/ops-cv/issues/2033)

## 测试盲区 · 一维上采样测试将单元素元组遗漏在尺寸转换之外（2026-12-23）

五个 ST 执行器均报告传入 size=(8,) 时 outputSize_int 保持 [0]，原 size 参数也未移除。对应提案报告了本地前后对照，均已关闭。 !2924 对应 #2077，原输入 size=[8] 得到 [[8]]，本地修订后为 [8]，元组及标量控制不变。该提案已关闭未合入。 标量尺寸走了转换分支，单元素元组或列表却未写入调用参数，测试可能根本没有覆盖目标尺寸。

对 8、(8,) 和 [8] 分别记录传入接口的最终尺寸，断言均为 [8]。检查正反向执行器都移除了旧参数。

[ops-cv #2054](https://gitcode.com/cann/ops-cv/issues/2054) · [ops-cv #2055](https://gitcode.com/cann/ops-cv/issues/2055) · [ops-cv #2056](https://gitcode.com/cann/ops-cv/issues/2056) · [ops-cv #2057](https://gitcode.com/cann/ops-cv/issues/2057) · [ops-cv #2060](https://gitcode.com/cann/ops-cv/issues/2060) · [ops-cv !2901](https://gitcode.com/cann/ops-cv/merge_requests/2901) · [ops-cv !2902](https://gitcode.com/cann/ops-cv/merge_requests/2902) · [ops-cv !2903](https://gitcode.com/cann/ops-cv/merge_requests/2903) · [ops-cv !2904](https://gitcode.com/cann/ops-cv/merge_requests/2904) · [ops-cv !2907](https://gitcode.com/cann/ops-cv/merge_requests/2907) · [ops-cv !2924](https://gitcode.com/cann/ops-cv/merge_requests/2924) · [ops-cv #2077](https://gitcode.com/cann/ops-cv/issues/2077)

## 测试盲区 · 测试切分参数生成器把未知类型静默当作 FP16（2026-12-23）

StackGroupPoints 的 !2922 描述直接向生成函数传入未知 dtype 时得到 FP16 切分参数。提案记录本地改动后明确报错，已关闭未合入。 BackgroundReplace 的造数脚本接受无效类型与通道数并返回 0。ThreeInterpolateBackward 的核验脚本将未知类型编号 9 按 FP32 处理。两份报告均提供本地正常和异常对照。 生成器的默认类型会把错误的用例配置变成合法但非预期的另一组测试参数。

分别传入全部支持类型和拼错的类型，校验产物中的实际类型。未知类型应失败且不得产生可供下游读取的新文件。

[ops-cv #2075](https://gitcode.com/cann/ops-cv/issues/2075) · [ops-cv !2922](https://gitcode.com/cann/ops-cv/merge_requests/2922) · [ops-cv #2005](https://gitcode.com/cann/ops-cv/issues/2005) · [ops-cv #2026](https://gitcode.com/cann/ops-cv/issues/2026)

## 测试盲区 · 测试执行器直接改写调用方的缩放参数（2026-12-23）

Resize 的 #2076 记录执行器原地修改 kwargs 中的 scales 列表。!2923 报告本地修改后不再影响调用方，提案已关闭。 复用同一输入字典时，后面的参考或测试可能读取已改过的参数。原帖未报告因此造成的具体误判。

保存调用前的参数快照，分别按设备先行和参考先行的顺序复用同一份输入，确认调用后参数不变。

[ops-cv #2076](https://gitcode.com/cann/ops-cv/issues/2076) · [ops-cv !2923](https://gitcode.com/cann/ops-cv/merge_requests/2923)

## 测试盲区 · 增量单测漏掉仅改头文件或仅删除实现的算子（2026-12-23）

#2291 的维护者复核确认只改 .hpp 不会触发对应单测。#2293 指出，删除实现文件时即使算子目录仍在也可能停止选测。!3141 和 !3143 均关闭未合入。 Col2ImV2 的造数与比较脚本由 C++ 单测调用。报告用同一目录下的文件对照，仅修改 Python 文件得到空集合，修改 C++ 用例则选中 OP_KERNEL_UT。 !2319 已合入。原版只改 Col2ImV2 的造数或比较脚本时未选中单测。修订版通过四组命令行回归，包含普通与实验路径、原有 C++ 文件和无关文件对照。 识别变更时使用不全的扩展名白名单，或要求变更前的文件在当前目录仍存在，都会遗漏实际受影响的目标。

分别仅改 .hpp、仅删实现文件、修改普通 .cpp，核对同一算子的单测均入选并执行。

[ops-cv #2291](https://gitcode.com/cann/ops-cv/issues/2291) · [ops-cv !3141](https://gitcode.com/cann/ops-cv/merge_requests/3141) · [ops-cv #2293](https://gitcode.com/cann/ops-cv/issues/2293) · [ops-cv !3143](https://gitcode.com/cann/ops-cv/merge_requests/3143) · [ops-cv #1492](https://gitcode.com/cann/ops-cv/issues/1492) · [ops-cv !2319](https://gitcode.com/cann/ops-cv/merge_requests/2319)

## 测试盲区 · 未选中的实验算子变更缩小了标准单测的芯片范围（2026-12-23）

维护者确认标准 API 单测与实验目录 arch35 文件同列时，标准选测会被限制到 950。!3167 关闭未合入。 先根据整个清单推断芯片再过滤实验文件，会使无关变更影响标准用例覆盖范围。

给同一标准 API 变更增删一条无关实验目录路径，两次标准单测的芯片集合应一致。

[ops-cv #2309](https://gitcode.com/cann/ops-cv/issues/2309) · [ops-cv !3167](https://gitcode.com/cann/ops-cv/merge_requests/3167)

## 测试盲区 · 只读退出码会把告警模式下的失败当作精度通过（2026-12-23）

A5 冒烟策略明确要求 ST 执行失败和精度检查失败仅告警。!3633 已合入，保留告警和汇总，两类失败均返回 0。 这是允许流水线继续的显式策略。下游若只读退出码，会丢失实际执行或比较失败的信息。没有证据证明下游已误报。

分别模拟执行失败、精度失败和通过。流水线可继续，但报表应从结果汇总读取状态并区分三种结果。

[ops-cv #2673](https://gitcode.com/cann/ops-cv/issues/2673) · [ops-cv !3633](https://gitcode.com/cann/ops-cv/merge_requests/3633)

## 测试盲区 · 重放工具按八字节整块复制，遗漏算子切分参数末尾字段（2026-12-23）

!2722 报告 BackgroundReplace 的 4 字节全部缺失，ResizeLinear 的 44 字节丢失末 4 字节，IouV2 的 52 字节也不完整。按结构完整长度复制后三组主机逐字节对照通过，8 字节对照不变。提案尚未合入。 主机初始化代码只复制长度中完整的八字节块，导致重放输入与原始切分参数不同。

保留原始结构体字节序列，按 4、8、44、52 字节逐项核对重放初始化结果。另查生成头文件前后的对齐设置。

[ops-cv !2722](https://gitcode.com/cann/ops-cv/merge_requests/2722)

## 测试盲区 · 标杆与设备同用低精度中心相减，可能一起丢失边框偏移（2026-12-23）

Ascend 950PR 上，锚框和目标框共同平移 8388608 后，两个 FP32 中心偏移从 0.25 和 −0.25 变为 0。!3788 提议将 CPU 标杆改为双精度并报告独立对照，快照时尚未合入。 大坐标中心计算先舍去低位再相减，会丢失小位移。若参考也用相同中间精度，常规对比可能漏检。未据此认定旧测试曾误过。

对同一对框共同平移和反向平移，保持偏移不变。用双精度独立计算中心差并对照设备四个分量。

[ops-cv #2748](https://gitcode.com/cann/ops-cv/issues/2748) · [ops-cv !3788](https://gitcode.com/cann/ops-cv/merge_requests/3788)

## 测试盲区 · 形状检查提前拒绝负向用例，未触达预期的长度校验（2026-12-23）

!2786 的静态审查指出 ImgRawDecodePostHandle 测试在 ValidateImgSizeShape 已返回。提案改用声明长度 2、实际只有一个元素的缓冲区，仅验证了最小编译样本，完整单测未执行。提案关闭未合入。 测试工具只按声明形状推导张量大小。旧用例用长度 1 的形状触发更早的检查，返回失败就满足断言，即使后续大小校验缺失也无法发现。

为两处校验分别构造只违反一个条件的用例，核对错误来源或分支覆盖率。移除目标校验时，对应用例应当失败。

[ops-cv !2786](https://gitcode.com/cann/ops-cv/merge_requests/2786)

## 测试盲区 · 变更清单读取失败被当作无需执行测试（2026-12-23）

两份报告分别给出 pr_filelist.txt 缺失或不可读时，编译及 UT 脚本误走文档跳过分支，样例、内核 UT 和单算子检查也可能以 0 退出。!3924、!3926 均关闭未合入。 脚本未检查读取命令的状态，把读取失败造成的空列表当作有效空集合。

分别提供缺失、不可读、仅文档及含真实算子变更的清单。前两者应报错或明确启动全量验证。

[ops-cv #2836](https://gitcode.com/cann/ops-cv/issues/2836) · [ops-cv !3924](https://gitcode.com/cann/ops-cv/merge_requests/3924) · [ops-cv #2837](https://gitcode.com/cann/ops-cv/issues/2837) · [ops-cv !3926](https://gitcode.com/cann/ops-cv/merge_requests/3926)

## 测试盲区 · 比较脚本按 FP32 解读半精度二进制文件（2026-12-23）

UpsampleBicubic2dAA 的 FP16 和 BF16 内核用例给比较脚本传入 float32。#2912 和 !4028 还指出脚本及上层单测未传递失败状态。快照时提案仍开放。 裸二进制没有类型信息，按每元素四字节读取两字节数据会改变元素个数与值，比较结果不能反映原张量精度。

分别生成 FP16、BF16 和 FP32 的已知序列，核对字节数、元素数和解码值。令一个半精度元素变化并确认上层单测失败。

[ops-cv #2912](https://gitcode.com/cann/ops-cv/issues/2912) · [ops-cv !4028](https://gitcode.com/cann/ops-cv/merge_requests/4028)

## 测试盲区 · 构建目录含多个安装包时，实验样例检查被跳过（2026-12-23）

!3490 报告脚本用单文件条件测试匹配到的安装包。实验中两个文件使旧条件返回 2，检查块未执行。提案尚未合入，未做完整流水线回归。 单文件判断接收多个展开路径时发生参数错误。脚本将错误当作条件不成立，实际略过实验样例检查。

分别构造零个、一个和两个安装包，记录检查器调用数、所选包以及最终状态。多包时显式选择或报错。

[ops-cv !3490](https://gitcode.com/cann/ops-cv/merge_requests/3490)

## 测试盲区 · 半精度造数超出表示范围，导致第三方采样停滞（2026-12-23）

DeformableRoiPool 两份提案指出，声明范围超过 65504 时，FP16 造数可能变成无穷，第三方采样将上界换算为极大整数，远程计算无法及时结束。两份提案均已关闭。 生成前的范围校验不能替代转换后的有限性检查。若只对某一方替换非有限值，又可能改变多方输入的一致性。

测试 65504 附近有限值和转换后溢出的情形。核对三方收到的实际张量，并对非有限坐标明确拒绝或统一处理。

[ops-cv !3513](https://gitcode.com/cann/ops-cv/merge_requests/3513) · [ops-cv !3514](https://gitcode.com/cann/ops-cv/merge_requests/3514)

## 测试盲区 · 全量单测共享错误捕获状态，后续用例读不到预期错误（2026-12-23）

!3804 已合入。报告指出 GridUnnormal 与其他编译单元的同名辅助函数发生链接冲突，导致错误捕获模式持续开启。#2737 至 #2741 均报告原始错误队列为空，尚未逐例证明与该修复同因。 !3684 已合入。Ascend 950 全仓 Host 单测中，Dilation2DBackpropInput 的形状和切分负向用例虽返回失败，错误队列却为空。移除全局桩后，2572 条单测的失败数从 69 降至 5，剩余为基线其他问题。 测试侧拦截了后续算子的错误上报，依赖 ErrorManager 首错的负向断言可能在全量运行时失败。

对比单套件、全量和随机顺序运行。每个用例退出时还原捕获状态，分别检查队列条数和首个错误码。

[ops-cv !3804](https://gitcode.com/cann/ops-cv/merge_requests/3804) · [ops-cv #2737](https://gitcode.com/cann/ops-cv/issues/2737) · [ops-cv #2738](https://gitcode.com/cann/ops-cv/issues/2738) · [ops-cv #2739](https://gitcode.com/cann/ops-cv/issues/2739) · [ops-cv #2740](https://gitcode.com/cann/ops-cv/issues/2740) · [ops-cv #2741](https://gitcode.com/cann/ops-cv/issues/2741) · [ops-cv !3684](https://gitcode.com/cann/ops-cv/merge_requests/3684) · [ops-cv #2689](https://gitcode.com/cann/ops-cv/issues/2689) · [ops-cv #2690](https://gitcode.com/cann/ops-cv/issues/2690) · [ops-cv #2691](https://gitcode.com/cann/ops-cv/issues/2691)

## 测试盲区 · 清理程序与运行时不共享 ErrorManager，残留错误干扰后续 tiling（2026-12-23）

!6 引入错误清理，#29 仍报告并发时偶现 OPTILING_FAILURE。!212 定位为清理扩展与运行时各加载一份错误状态，已合入共享实例修复。 清理未作用于真实运行状态，后续用例可能继承上次错误。

同进程先失败后成功，单独运行第二例并对照清理日志与 tiling 状态。

[ops-test-kit !6](https://gitcode.com/cann/ops-test-kit/merge_requests/6) · [ops-test-kit #29](https://gitcode.com/cann/ops-test-kit/issues/29) · [ops-test-kit !212](https://gitcode.com/cann/ops-test-kit/merge_requests/212)

## 测试盲区 · 自定义算子包未生效，实际执行其他实现仍可能通过（2026-12-23）

#44 报告目标包未在加载优先级中时会使用内置实现，结果仍为 PASS，旧包优先也会改变执行结果。!142 支持自定义安装路径，!415 新增可选的 --expect-impl-source 来源校验，默认未启用。 数值比较通过只能证明被加载实现的结果，目标包可能没有接受验证。

让内置实现与两个同名包共存，逐个核对解析路径和预期来源，再确认不匹配时报告 IMPL_SOURCE_MISMATCH。

[ops-test-kit #44](https://gitcode.com/cann/ops-test-kit/issues/44) · [ops-test-kit !415](https://gitcode.com/cann/ops-test-kit/merge_requests/415) · [ops-test-kit !142](https://gitcode.com/cann/ops-test-kit/merge_requests/142)

## 测试盲区 · ACLNN 解引用视图存储时丢失四位类型，跳过打包（2026-12-23）

!71 已合入。as_strided 的 DummyArray 经 numpy.asarray 变成普通字节载体，后续无法识别 FP4 或 INT4，补丁按原张量 dtype 恢复视图。 按元素存储的主机输入未转换成设备要求的双元素字节布局。

用相邻编码不同的视图检查送入 ACLNN 的字节长度、半字节顺序和解包值。

[ops-test-kit !71](https://gitcode.com/cann/ops-test-kit/merge_requests/71)

## 测试盲区 · GEIR 建图缺少 dtype 映射，执行精度与回读类型不一致（2026-12-23）

#96 的 Mul 将 double 落成 DT_FLOAT，回读按 8 字节解释 3,668 字节，只得到 458 项，预期 917 项。!117 已补 DT_DOUBLE。#83 的复数 Add 只读出 2,048 项，预期 4,096 项，!140 已补复数映射和读回处理。 类型映射或字节长度失配可使验证框架报精度失败，原报告没有证明设备计算错误。

对照 double 和 float64 的图描述、实际输入输出字节数与元素数。复数另核对实部、虚部及对应形状。

[ops-test-kit #96](https://gitcode.com/cann/ops-test-kit/issues/96) · [ops-test-kit !117](https://gitcode.com/cann/ops-test-kit/merge_requests/117) · [ops-test-kit #83](https://gitcode.com/cann/ops-test-kit/issues/83) · [ops-test-kit !140](https://gitcode.com/cann/ops-test-kit/merge_requests/140) · [ops-test-kit !118](https://gitcode.com/cann/ops-test-kit/merge_requests/118)

## 测试盲区 · Torch 签名解析未识别可选类型参数，显式 BF16 设置回落 FP8（2026-12-23）

#112 报告 q_out_dtype 采用 Optional[torch.dtype] 注解时，CSV 指定 bfloat16 仍使用默认 float8_e4m3fn。!161 已合入，单测覆盖普通及可选 dtype 注解，未提供设备输出日志。 参数名称正确仍可能执行不同精度的测试，无法据此确认 BF16 路径。

分别用 torch.dtype 和 Optional[torch.dtype] 声明同名参数，对照默认值、CSV 解析值与接口实际收到的 dtype。

[ops-test-kit #112](https://gitcode.com/cann/ops-test-kit/issues/112) · [ops-test-kit !161](https://gitcode.com/cann/ops-test-kit/merge_requests/161) · [ops-test-kit !160](https://gitcode.com/cann/ops-test-kit/merge_requests/160)

## 测试盲区 · 逗号分隔的用例名保留空格，漏选后续条目（2026-12-23）

#196 复现输入 case_a, case_b 后第二个名称包含前导空格，精确匹配遗漏。!278 已合入去除空白的修复。 #295 复现在 --op 和 --no-op 中，逗号后带空格会漏选或漏排第二个算子。维护者确认 !393 已修复。#189、!270 涉及预览通路。 #195 和已合入的 !277 复现 --rerun 的第二项 timeout 带前导空白，未匹配应重跑的失败。 实际选中用例可能少于请求数量。

比较带空白、不带空白和尾逗号场景选出的用例标识。

[ops-test-kit #196](https://gitcode.com/cann/ops-test-kit/issues/196) · [ops-test-kit !278](https://gitcode.com/cann/ops-test-kit/merge_requests/278) · [ops-test-kit #295](https://gitcode.com/cann/ops-test-kit/issues/295) · [ops-test-kit !384](https://gitcode.com/cann/ops-test-kit/merge_requests/384) · [ops-test-kit #189](https://gitcode.com/cann/ops-test-kit/issues/189) · [ops-test-kit !270](https://gitcode.com/cann/ops-test-kit/merge_requests/270) · [ops-test-kit !393](https://gitcode.com/cann/ops-test-kit/merge_requests/393) · [ops-test-kit #195](https://gitcode.com/cann/ops-test-kit/issues/195) · [ops-test-kit !277](https://gitcode.com/cann/ops-test-kit/merge_requests/277)

## 测试盲区 · TensorList 二次折叠使第三方参考收到错位实参（2026-12-23）

!225 记录 ScatterList 的 var 额外收进 indice，后续参数依次错位，服务返回 500。binary_equal 仍能依据两方结果通过，该提案已关闭。 三方参考实际缺席，单看两方成功容易高估验证范围。

核对叶子展平后再分组的槽位，用不同值标识各输入，分别检查第三方调用记录和最终判据。

[ops-test-kit !225](https://gitcode.com/cann/ops-test-kit/merge_requests/225)

## 测试盲区 · CSV 属性命名与接口不符时自动沿用默认值（2026-12-23）

!239 记录 AddRmsNormDynamicMxQuantV2 的 dstType 未匹配 dst_type，指定的 35 退回默认 40，转入 FP4 路径并触发 EZ0009。告警提案已关闭。 实际测试的数据类型可能与用例要求不同，形状错误会掩盖绑定问题。

分别输入两种命名方式，核对未匹配属性和最终绑定的类型、舍入模式。

[ops-test-kit !239](https://gitcode.com/cann/ops-test-kit/merge_requests/239)

## 测试盲区 · 自定义 Golden 模块名被误认成框架命名空间（2026-12-23）

#250 复现 torchair、tf_helpers 等相似包名因裸前缀判断被归入框架，!423 已按根包名及点分隔边界修正。 参考函数可能收到被过滤的属性或强制转换后的输入，偏离原自定义标杆。

让同一参考函数分别注册到相似前缀与普通包，比较调度分支和收到的实参。

[ops-test-kit #250](https://gitcode.com/cann/ops-test-kit/issues/250) · [ops-test-kit !423](https://gitcode.com/cann/ops-test-kit/merge_requests/423)

## 测试盲区 · 插件扫描遗漏合法模块声明或误收局部同名字典（2026-12-23）

#255 的带注解或链式赋值返回空映射，#261 的函数或类内字典误注册 Add。!423、!431 已分别合入主机端修复。 插件选择可能偏离声明，实际使用默认或无关的标杆和输入函数。

对普通、带注解、链式和局部同名声明分别检查注册表与最终调用函数。

[ops-test-kit #255](https://gitcode.com/cann/ops-test-kit/issues/255) · [ops-test-kit !338](https://gitcode.com/cann/ops-test-kit/merge_requests/338) · [ops-test-kit #261](https://gitcode.com/cann/ops-test-kit/issues/261) · [ops-test-kit !342](https://gitcode.com/cann/ops-test-kit/merge_requests/342) · [ops-test-kit !423](https://gitcode.com/cann/ops-test-kit/merge_requests/423) · [ops-test-kit !431](https://gitcode.com/cann/ops-test-kit/merge_requests/431)

## 测试盲区 · 汇总仅按已载入用例统计，掩盖读入阶段漏测（2026-12-23）

!287 记录三批各丢弃 36、203 和 8 个用例，仅看通过率仍是满分。已合入变更增加投喂、载入和丢弃数量。 #350 在历史基线复现两份 CSV，一条禁用、一条运行通过，最终汇总只有 1 条通过。维护者确认 !287 曾增加的 FED 和 DROPPED 载入统计已随重构移除，当前汇总不再承诺该统计。!443 已关闭。 通过率的分母未反映计划覆盖量，部分用例在派发前已被排除。

加入一条无法载入的用例，逐项对照用例清单、已载入项、被丢弃项与最终结果。

[ops-test-kit !287](https://gitcode.com/cann/ops-test-kit/merge_requests/287) · [ops-test-kit #350](https://gitcode.com/cann/ops-test-kit/issues/350) · [ops-test-kit !443](https://gitcode.com/cann/ops-test-kit/merge_requests/443)

## 测试盲区 · 追加带 BOM 的结果表时覆盖历史行（2026-12-23）

#361、!453 复现 UTF-8 BOM 进入首列名后，追加逻辑把已有表头判为不匹配并重建文件。!468 已合入修复。 历史失败行可能消失。!468 的整数采样与退出状态已有 #265 和 #303 分别记录。

向带与不带 BOM 的同表头结果追加一条成功记录，检查原失败行及总行数保留。

[ops-test-kit !468](https://gitcode.com/cann/ops-test-kit/merge_requests/468) · [ops-test-kit #361](https://gitcode.com/cann/ops-test-kit/issues/361) · [ops-test-kit !453](https://gitcode.com/cann/ops-test-kit/merge_requests/453) · [ops-test-kit #265](https://gitcode.com/cann/ops-test-kit/issues/265) · [ops-test-kit #303](https://gitcode.com/cann/ops-test-kit/issues/303)

## 测试盲区 · GEIR 常驻进程未释放性能采集会话，掩盖下一例的真实错误（2026-12-23）

#473 的两条 AccumulateNV2 负向用例独立执行均报 E89999，在同一进程顺序执行时后一条报 EK9999。!551 已合入，另在 910B3 验证前例失败后可重新初始化采集。 报告中的后一例失败源自上次遗留的采集状态，无法据此验证算子的参数检查。

先各自执行两条异常用例，再同进程串行，分别核对运行时错误、算子错误和采集状态。

[ops-test-kit #473](https://gitcode.com/cann/ops-test-kit/issues/473) · [ops-test-kit !551](https://gitcode.com/cann/ops-test-kit/merge_requests/551)

## 测试盲区 · MC2 标杆将布尔掩码转成浮点后多算无效行（2026-12-23）

!572 报告 MoE 分发和合并测试中，插件按 dtype 识别掩码，转为浮点后把 mask=False 的行也算入参考，整体错位约 50%。基线在本卡转换和跨卡收集两个位置均转为浮点，修订版在本卡保留布尔类型、收集时保留原类型。提案已关闭，未核实发布。 标杆选择了错误的有效行，不能由此判断设备算错。数值来自提案者报告，未独立复现。

固定掩码为交替真假，检查各 rank 在分发前后收到的类型、有效行号及独立参考。

[ops-test-kit !572](https://gitcode.com/cann/ops-test-kit/merge_requests/572) · [代码 multi_device.py#L1005](https://gitcode.com/cann/ops-test-kit/blob/e7e0c92427133513942d334facce034456b82028/ttk/core_modules/framework_api/torch/multi_device.py#L1005) · [代码 multi_device.py#L1205](https://gitcode.com/cann/ops-test-kit/blob/e7e0c92427133513942d334facce034456b82028/ttk/core_modules/framework_api/torch/multi_device.py#L1205) · [代码 multi_device.py#L1842-L1849](https://gitcode.com/cann/ops-test-kit/blob/0344bff14943e111675ac9a94466c30dd65e2545/ttk/core_modules/framework_api/torch/multi_device.py#L1842-L1849) · [代码 multi_device.py#L2123-L2125](https://gitcode.com/cann/ops-test-kit/blob/0344bff14943e111675ac9a94466c30dd65e2545/ttk/core_modules/framework_api/torch/multi_device.py#L2123-L2125)

## 测试盲区 · ACLGraph 限核遗漏捕获前的 eager 伴随算子（2026-12-23）

#598 请求 28 个 AIC 和 56 个 AIV，metadata 执行仍读到整卡 64 和 64。维护者确认 !805 已将流限额扩展到 eager 和 metadata。 !241 处理 Kernel 的 tiling 限核，!268 引入 ACLGraph 设备级限核，!322 调整为流和图作用域。#598 后续仍报告部分版本的伴随算子获取了整卡资源，已由 !805 进一步处理。 测试声明的资源约束未覆盖整条执行路径，主算子可能按 28 和 56 的核数读取基于 64 和 64 编排的调度数据。

逐段记录捕获前、捕获内和 metadata 实际线程与流上的核数，对照整卡和限核两次运行。

[ops-test-kit #598](https://gitcode.com/cann/ops-test-kit/issues/598) · [ops-test-kit !805](https://gitcode.com/cann/ops-test-kit/merge_requests/805) · [ops-test-kit !241](https://gitcode.com/cann/ops-test-kit/merge_requests/241) · [ops-test-kit !268](https://gitcode.com/cann/ops-test-kit/merge_requests/268) · [ops-test-kit !322](https://gitcode.com/cann/ops-test-kit/merge_requests/322)

## 测试盲区 · 三方参考服务漏识别昇腾设备，实际使用 CPU 后端（2026-12-23）

#658 记录主机存在 davinci 设备节点，但探测仅配置 GPU 和 MLU，告警后回退 CPU。维护者确认 !784 已合入，八卡探测从 CPU 变为 NPU 0 至 7，未报告完整端到端回归。 预期验证的 NPU 参考路径可能没有执行，不能据此断定数值结果有误。

同时记录预期后端、探测结果和执行设备，在有卡与无卡环境各验证一次实际参考来源。

[ops-test-kit #658](https://gitcode.com/cann/ops-test-kit/issues/658) · [ops-test-kit !783](https://gitcode.com/cann/ops-test-kit/merge_requests/783) · [ops-test-kit !784](https://gitcode.com/cann/ops-test-kit/merge_requests/784)

## 测试盲区 · 混合通路同名用例的首条成功记录掩盖后续失败（2026-12-23）

!798 报告检查脚本读到 A 通过、B 通过、A 失败时退出 0，调换 A 的顺序后退出 1。提案提供主机对照，尚未合并。 同一组精度结果仅因写入顺序不同就改变批次结论。

交换同名通过和失败两行的顺序，另测全部相同的成功别名，检查冲突状态与退出码。

[ops-test-kit !798](https://gitcode.com/cann/ops-test-kit/merge_requests/798)

## 测试盲区 · 小输入值域使错误结果也可能满足绝对容差（2026-12-23）

#298 的评审及 #469 明确提出扫描输入值域、比较正确输出与代表性错误输出。修订范围限于验证方法，未指向具体算子的已知假通过样本。 测试指南原先缺少检出能力校准，CT 分析与混合容差还可能给出两套判定。

用相同的代表性错误输出检查不同输入幅度的检出率。保留已确定的混合容差为最终判据，另列 CT 误差形态。

[flash-linear-attention-npu #298](https://github.com/flashserve/flash-linear-attention-npu/issues/298) · [flash-linear-attention-npu PR #469](https://github.com/flashserve/flash-linear-attention-npu/pull/469) · [#298 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/298#issuecomment-5552303489)

## 测试盲区 · ATK 用例只换种子和类型，未覆盖不同形状（2026-12-23）

#336 评审指出，原 200 条配置中局部前缀和始终为 B=H=1、T=16、块长 8，KKT 始终为 B=HK=HV=1、K=T=块长=16。A5 两组各 50 条通过。后续多形状内存检查不能替代早期精度覆盖。 早期生成器为每个算子只定义一个 PROFILES 形状，按序号取模后维度始终相同。

分别统计不含种子、数据类型的唯一形状，核对实际运行的头数、序列长度、整块与短尾组合。

[flash-linear-attention-npu PR #336](https://github.com/flashserve/flash-linear-attention-npu/pull/336) · [#336 讨论](https://github.com/flashserve/flash-linear-attention-npu/pull/336#issuecomment-5338322679) · [#336 讨论](https://github.com/flashserve/flash-linear-attention-npu/pull/336#issuecomment-5449298766)

## 测试盲区 · GDN 前向测试在 FP16 可表达范围外要求输出有限（2026-12-23）

A5 变长 case90 连续三次出现非有限 O。FP64 递推绝对值最大约 351068.65，回转 FP16 有 192 个 Inf。另有 case78、112、94 的 A 输出 RMSE 比值 1.7408、4.9278、1.8922，均超过 1.5，原因未明。 #725 进一步说明，原 A5 验收在使用 g 和 beta 前分别执行缩放的负 sigmoid 和 sigmoid，仓内矩阵直接使用随机数。原验收的两套 500 例全部通过，不足以排除仓内失败。 B=1、Hk=2、Hv=4、T=191、BT=64。97792 个 FP64 输出均有限，最大绝对值 351068.645。转换为 FP16 出现 192 个 Inf。独立工程的输入值域不同，不能以全部通过替代此用例。 执行器要求全部有限，但原样本的 FP64 参考下转 FP16 也会出现非有限值。

先检查参考值回转目标类型后是否有限。保留全量原样本，单列非有限值、提前退出未执行项和三个独立 A 输出超差。

[flash-linear-attention-npu PR #726](https://github.com/flashserve/flash-linear-attention-npu/pull/726) · [flash-linear-attention-npu #725](https://github.com/flashserve/flash-linear-attention-npu/issues/725) · [flash-linear-attention-npu #904](https://github.com/flashserve/flash-linear-attention-npu/issues/904) · [flash-linear-attention-npu PR #906](https://github.com/flashserve/flash-linear-attention-npu/pull/906)

## 测试盲区 · GDN Prepare 测试配置被丢弃，开关用例走了默认分支（2026-12-23）

#990 撤销旧 18 例作为开关覆盖的证据，在测试侧把传参元数据改为 string。另有 90004 的 beta 输出类型与 CPU 参考契约未统一，#1004 发布分支记录也保留了该限制。 ATK 未保留 non_param 类型的 case_spec，实际执行退回默认配置。

在调用前逐条保存并核对五个开关的期望值与实参。配置缺失时标记未覆盖，独立检查 beta 输出类型。

[flash-linear-attention-npu PR #990](https://github.com/flashserve/flash-linear-attention-npu/pull/990) · [flash-linear-attention-npu PR #1004](https://github.com/flashserve/flash-linear-attention-npu/pull/1004)

## 测试盲区 · A2 SolveTri 的 26.11.0 双标杆回归仅保留块长 64（2026-12-23）

208 条减少至 58 条，块长 16、32、128 各移出 50 条，其中 142 条曾超差，8 条曾通过。保留的 58 条两轮通过。A5 和独立 ATK 扩展集未随之删减。 分支按 chunk_size 过滤，默认看护不再反映其余块长的历史结果。

按发布分支的支持矩阵分别统计保留、移出和历史失败，先复测明确支持的低精度 128。

[flash-linear-attention-npu PR #1651](https://github.com/flashserve/flash-linear-attention-npu/pull/1651) · [代码 gen_solve_tri.py](https://github.com/flashserve/flash-linear-attention-npu/blob/5419654776f36e26faef3b6665d37beabd2e649a/tests/atk/smoke/cases/solve_tri/gen_solve_tri.py) · [代码 README_A2.md](https://github.com/flashserve/flash-linear-attention-npu/blob/5419654776f36e26faef3b6665d37beabd2e649a/tests/atk/solve_tri/README_A2.md)

## 测试盲区 · MegaMhc Golden 的 FP32 乘加与 RMSNorm 舍入和内核不一致（2026-12-23）

[cann/ops-transformer #10296](https://gitcode.com/cann/ops-transformer/issues/10296)：摘要指出 MegaMhc 的 CPU/参考 Golden 在 FP32 乘加与 RMSNorm 舍入上与内核累加顺序不同，BF16 Streaming Post 及投影结果受影响。应固定 FP32 累加顺序并用独立高精参考复核，不能直接用旧 Golden 判定内核错算或通过。

## 测试盲区 · QuantBatchMatmulV3 CPU Golden 与 Ascend950/960 板上结果不一致（2026-12-23）

[cann/ops-nn #13718](https://gitcode.com/cann/ops-nn/issues/13718)：摘要指出 QuantBatchMatmulV3 的 CPU Golden 与板上结果在 Ascend950 HiFloat8、Ascend960 HiFloat4 场景不一致。应核对参考精度、舍入方式与测试 triad 配置，暂不把差异直接归为算子错算。


## 2026-12-27 每日扫描新增盲区候选

- **msprobe compare 多卡比对静默跳过非法 rank 数据（2026-12-27）：** [Ascend/msprobe #792](https://gitcode.com/Ascend/msprobe/issues/792)：某 rank dump 非法时退出码 0 仍打印 compare ends successfully；[#793](https://gitcode.com/Ascend/msprobe/issues/793) 无 dump.json 时 Pool(0) 崩溃或部分 rank 静默跳过。监测工具误报漏报，不代表模型计算损坏。
- **msprobe 0 维 tensor 跳过 nan/inf 与 dtype 校验（2026-12-27）：** [Ascend/msprobe #797](https://gitcode.com/Ascend/msprobe/issues/797)：指标显示 NaN 而非 N/A，也不提示 inf/nan 位置不匹配。
- **ops-test-kit 采集与比对盲区（2026-12-27）：** [#716](https://gitcode.com/cann/ops-test-kit/issues/716) GEIR 图模式非 ND 输入 infershape 失败/首例融合统计丢失；[#717](https://gitcode.com/cann/ops-test-kit/issues/717) ACLNN 远端 XPU 采集缺输出 dtype 与 golden 溢出归一化；[#720](https://gitcode.com/cann/ops-test-kit/issues/720) complex32 视图 XPU 派发越界切片与非连续转储。
- **ops-cv ST 精度检查空结果表明通过（2026-12-27）：** [cann/ops-cv #2961](https://gitcode.com/cann/ops-cv/issues/2961)：只有表头或用例行缺少状态的结果被判通过，属测试判定假绿。

## 2027-01-01 每日扫描新增盲区候选

- **ops-test-kit MC2 默认精度比对漏查长数组中间的 NaN（2027-01-01）：** [cann/ops-test-kit #739](https://gitcode.com/cann/ops-test-kit/issues/739)：`ttk/core_modules/mc2/reffunc/script/toolss.py` 的 `data_compare_np` 用数组字符串表示判断是否含 NaN/Inf，NumPy 打印长数组只显示首尾，位于中间的 NaN 被按普通数值比较（`abs(a-b)>0` 对 NaN 为 False 被排除在差异外）；11 元素中心 NaN 判 FAIL 90.9%，2001 元素中心 NaN 在零容错 `pct_thd=0` 下仍返回 `('PASS', 100.0)`。属测试判定假绿，不代表算子已损坏。
- **ops-test-kit 自定义比对插件把 NaN 计为精度 100%（2027-01-01）：** [cann/ops-test-kit #741](https://gitcode.com/cann/ops-test-kit/issues/741)：示例 `examples/plugin/05_pre_compare_customize_inputs.py` 的 `TopKReturnSpec.compare` 与 `UniqueSpec.compare` 用 `diff > 1e-6` 筛选差异，NaN 比较恒为 False 不进入 `diff_indices`，precision 被算成 100%、pass 为 True；与 #600 不同（本问题在差异掩码本身）。
- **msprobe overflow_check 多通信组首溢节点定位错误/漏报（2027-01-01）：** [Ascend/msprobe #778](https://gitcode.com/Ascend/msprobe/issues/778)：`python/msprobe/overflow_check/analyzer.py:278` 的 `if not groups or node.node_id in all_ids_in_groups` 条件写反（应为 `not in`），后续通信组不进入 `analyze_anomaly_in_group`，首溢节点被报成下游污染节点或直接输出 "Cannot find any anomaly node"（退出码 0）。监测工具定位缺陷，不代表训练/推理计算已损坏。
- **msprobe overflow_check 并列异常首溢 rank 随机（2027-01-01）：** [Ascend/msprobe #779](https://gitcode.com/Ascend/msprobe/issues/779)：tie-break 依赖 set 迭代序（受 `PYTHONHASHSEED` 影响），同一 dump 同一命令两次运行可能报不同 rank，并违背文档“有向通信 src 早于 dst”（broadcast src/dst 同 NaN 时随机报 dst）。
- **msprobe overflow_check 路径层级错误静默“无异常”（2027-01-01）：** [Ascend/msprobe #780](https://gitcode.com/Ascend/msprobe/issues/780)：`-i` 指向 dump 根目录或单个 rank 目录时 `_resolve_input_path` 找不到任何 rank 目录也不报错，rc=0 并打印 "Cannot find any anomaly node"，用户误以为无溢出。
- **mssanitizer cache 超限检测静默退出 0（2027-01-01）：** [Ascend/mssanitizer #322](https://gitcode.com/Ascend/mssanitizer/issues/322)：`-t racecheck --cache-size=2000`（2 PE 总 48000MB 超 24576MB 上限）每次 launch 刷 ERROR，但 0 条 `Sanitizer finished`、程序仍跑完 24 cases 且退出码 0；应启动阶段非 0 失败。
- **mssanitizer 误报类（2027-01-01）：** [Ascend/mssanitizer #317](https://gitcode.com/Ascend/mssanitizer/issues/317) 把 Mmad L0C 合法累加误报为 RAW/WAW；[#320](https://gitcode.com/Ascend/mssanitizer/issues/320) initcheck 把 CATLASS 样例中已初始化结构体成员拷贝后的读取误报为 PRIVATE uninitialized read。
