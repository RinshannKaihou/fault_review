# 推理编目被拒 / 退役候选记录（2026-10-13 结构化切换后）

本文件记录 2026-10-13 冻结 `FAULT_MASTER_REFERENCE.zh.md` 之后在每日扫描中被拒收、证伪撤回或因越界退役的候选（带完整规范 URL，供每日扫描查重与下游 `fault-rag` 作为负结果检索）。

## R.1 上游已证伪 / 报告者撤回的假阳性

- [cann/ops-transformer #6625](https://gitcode.com/cann/ops-transformer/issues/6625)（原 `INF-2167` / `TRN-0414`）：报告者复核确认 C++ 探针脚本未将 `suVal` 与 `su=1` 开关联动导致恒传 `nullptr`，算子 `sequsedQOptional` 分核与越界校验实际工作正常，标题已改 `[已撤回]`。
- [Ascend/msmodelslim !1164](https://gitcode.com/Ascend/msmodelslim/merge_requests/1164)（原 `INF-2491`）：纯 README 文档中 `transformers` 示例版本号笔误修复，无任何推理代码变更。

## R.2 纯性能退化 / 硬件能力回退（输出无损）

- 910B/910C 无原生 FP8 GEMM 时按文档将 FP8 权重反量化为 BF16 运行（[vllm-ascend #21157](https://github.com/vllm-project/vllm-ascend/issues/21157)，原 `INF-2438`）、`max_num_seqs` 非 8 对齐部分档位退回 eager（原 `INF-2018`）、异步 EPLB 负载重排停摆但计算无损（[vllm #66144](https://github.com/vllm-project/vllm/issues/66144)，原 `INF-2458`）等：输出分布与数值无损，不占静默正确性故障编号。（注：投机解码中因 draft 权重覆盖/未初始化/位置错配导致的底层计算错误，虽被 target 验证兜底外显为接受率暴跌，仍保留在主编目。）

## R.3 显式崩溃 / 超时退出（Fail-Loud）与纯训练反向缺陷

- 无静默错误输出、直接触发设备异常或集体通信超时退出的报告（如 [triton-ascend #3043](https://github.com/triton-lang/triton-ascend/issues/3043) `507035`、[cann/ops-nn #8642](https://gitcode.com/cann/ops-nn/issues/8642) UB 超限直崩、[cann/hcomm #1278](https://gitcode.com/cann/hcomm/issues/1278) `AllToAllV` 600s 超时）：不收进静默故障编目。
- 纯训练期反向梯度算子（`*Grad` / `*Backward`）、优化器更新及 RL rollout↔trainer 重要性采样偏差（TIM）：归属 `training_error_review`，不在推理编目重复占号（原 `INF` 误收的 27 条纯训练条目已于 2026-11-17 迁入或归并至训练库）。

## R.4 C++ `aclnn` 契约外负向测试（GIGO）与非大模型算子

- 绕过 PyTorch/推理引擎前端直接向 C++ 两段式 `aclnn*` 传入契约外非法参数（如 `eps < 0`、`RoPE mode=2^32`、`slotMapping=[-1]`）以及脱离大模型推理路径的传统 CV/3D/RNN 算子（如 `MaxPool3D`、`Winograd`、`Histc`、`LstmCell`）：不纳入 LLM 推理静默故障主编目。
- [cann/ops-math #5305](https://gitcode.com/cann/ops-math/issues/5305)（2026-11-26）：`col2_im` 在 910B2 上 48 个输出中 10 个正确、32 个错值、6 个 NaN，属 `conv_transpose` 类传统 CV 重建算子、与 LLM 推理路径无关，按本条范围规则不占 `INF-*` 编号。
- [cann/ops-transformer #8986](https://gitcode.com/cann/ops-transformer/issues/8986)（2026-11-28）：BlockSparseAttention 的 `CheckSparsePattern` 用 uint32 算 ceil-div，`blockShapeY=4294967280`（16 的倍数）时 17+4294967280-1 回绕为 0、所需 KV block 数被低估。属契约外极端参数下的形状校验失守（GIGO），正常配置不触发，不占 `INF-*` 编号；若后续出现合法范围内的溢出实证再重评。

## R.5 2026-12-01 每日扫描的拒收/留观候选

- **R.5.1 纯配置/性能语义（不占静默正确性编号）：** [cann/ops-nn #8809](https://gitcode.com/cann/ops-nn/issues/8809) 的 `aclnnLayerNormWithImplMode` 在 V4 分流形态丢弃 `implMode`，但 mode2 输出与 mode0 位级一致（精度反而更高），属配置语义/性能不生效；[triton-lang/triton #12966](https://github.com/triton-lang/triton/issues/12966) 的 `eviction_policy` 在 AMD lowering 被忽略，输出无损。
- **R.5.2 纯报错/崩溃（fail-loud，不占编号）：** [Ascend/op-plugin #592](https://gitcode.com/Ascend/op-plugin/issues/592) 的 `index_select` 越界索引触发设备 assert 507035 并毒化上下文；[cann/ops-nn #11013](https://gitcode.com/cann/ops-nn/issues/11013) 的 `gather_v2` tiling 对 OPTIONAL 属性空指针解引用；[vllm-project/vllm #70718](https://github.com/vllm-project/vllm/issues/70718) 的 SM120 sparse MLA 触发 illegal-address / memcheck。均在启动或执行时明确失败。
- **R.5.3 契约外非法输入（GIGO）：** [Ascend/op-plugin #777](https://gitcode.com/Ascend/op-plugin/issues/777) 的 `addbmm` 在 batch1/batch2 batch 数不一致（CPU 直接 RuntimeError）时 NPU 静默返回错值；[cann/ops-nn #10933](https://gitcode.com/cann/ops-nn/issues/10933) 的 `TfScatterAdd` 对越界索引在 FP32 下静默跳过；[vllm-project/vllm #70098](https://github.com/vllm-project/vllm/issues/70098) 的 Rust 前端在无 reasoning config 时接受 `thinking_token_budget`。均属调用方违反契约，不占 `INF-*`。
- **R.5.4 文档/测试资产缺陷：** [cann/ops-transformer #9191](https://gitcode.com/cann/ops-transformer/issues/9191) 的 RoPE interleave 公式只错在文档，同版本 golden 与 kernel 的通道顺序正确；[cann/ops-transformer #18039](https://gitcode.com/cann/ops-transformer/merge_requests/18039) 的 masked_causal_conv1d 样例按 8 位读取半精度输出，属测试资产假绿，记入 `blindspots.md`。
- **R.5.5 训练域归口（本库不新建 `INF-*`）：** [cann/ops-nn #10029](https://gitcode.com/cann/ops-nn/issues/10029)（ConvTbcBackward 空 Tensor 分支）、[#11047](https://gitcode.com/cann/ops-nn/issues/11047)（cross_entropy_loss_grad 全 ignored 时 NaN）、[#10992](https://gitcode.com/cann/ops-nn/issues/10992)（SoftplusBackward 溢出 NaN）、[#10877](https://gitcode.com/cann/ops-nn/issues/10877)（SwigluGroup 反向 weight 梯度多乘一次）、[Ascend/pytorch #6313](https://gitcode.com/Ascend/pytorch/issues/6313)（kl_div log_target=True 前向静默 0.0，蒸馏/RLHF 训练 loss）、[#6354](https://gitcode.com/Ascend/pytorch/issues/6354)（F.pad 反向）、[#6327](https://gitcode.com/Ascend/pytorch/issues/6327)（GroupNorm 反向）均归训练库/训练域。

## R.6 2026-12-02 每日扫描的拒收/留观候选

- **R.6.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-nn #11755](https://gitcode.com/cann/ops-nn/issues/11755)（EmbeddingDenseGradV2 `scale_grad_by_freq` 先求和后缩放致 fp32 溢出）、[#11687](https://gitcode.com/cann/ops-nn/issues/11687)（EmbeddingDenseGradV2 indices padding 写 255 致最大索引梯度丢失）、[#11754](https://gitcode.com/cann/ops-nn/issues/11754)（EmbeddingDenseGradV2 未写未索引/pad 行残留脏数据）、[#11804](https://gitcode.com/cann/ops-nn/issues/11804) / [#18365](https://gitcode.com/cann/ops-nn/merge_requests/18365)（sparse_softmax_cross_entropy_with_logits 静态检查 P1：尾块越界读、空 batch blockDim=0）、[#18195](https://gitcode.com/cann/ops-nn/merge_requests/18195) / [#11677](https://gitcode.com/cann/ops-nn/issues/11677)（situ_glu_group_grad 精度）、[cann/ops-math #8506](https://gitcode.com/cann/ops-math/merge_requests/8506)（tanh_grad AICPU 缺 dy 广播）均为纯训练反向/损失算子。
- **R.6.2 显式崩溃/资源错误（fail-loud，不占静默编号）：** [cann/ops-transformer #9217](https://gitcode.com/cann/ops-transformer/issues/9217)（MoeEpCombineEpilogue 大 shape AIV/UB 越界，vector core exception）、[cann/hcomm #1581](https://gitcode.com/cann/hcomm/issues/1581)（IsAllRankSamePlane 空列表 size()-1 下溢）、[cann/ge #1019](https://gitcode.com/cann/ge/issues/1019)（AclOp::Init 未清零 malloc 早退致析构野指针）、[cann/ge #6586](https://gitcode.com/cann/ge/merge_requests/6586)（dflow deployer 并发/越界）、[cann/ops-nn #11772](https://gitcode.com/cann/ops-nn/issues/11772)（conv2d_v2 FIX_MTE2 竞态/L1 越界）、[cann/ops-math #8504](https://gitcode.com/cann/ops-math/merge_requests/8504)（Bincount VEC 访问 UB 越界 err341）均在执行时明确失败。
- **R.6.3 契约外非法输入（GIGO）：** [cann/ops-math #5626](https://gitcode.com/cann/ops-math/issues/5626)（aclnnRange start/end=NaN 未拒绝，输出保持预填值；NaN 违反文档 start<end 契约）、[cann/ops-nn #11747](https://gitcode.com/cann/ops-nn/issues/11747)（QuantMatmulReduceSum dims 只支持 [0]，传 [1]/[0,1]/[] 属契约外）、[cann/ops-math #5617](https://gitcode.com/cann/ops-math/issues/5617)（aclnnSign rank>8 未拒绝）、[cann/ops-nn #11783](https://gitcode.com/cann/ops-nn/issues/11783)（量化矩阵乘 API 文档示例错误）。
- **R.6.4 构建/测试/文档资产：** [cann/ops-transformer #9207](https://gitcode.com/cann/ops-transformer/issues/9207)（build.sh --ops 缺算子名校验，拼写错误静默忽略）、[cann/runtime #2018](https://gitcode.com/cann/runtime/issues/2018)（UT 构建脚本截断含空格路径）、[cann/runtime #2020](https://gitcode.com/cann/runtime/issues/2020)（pyACL 英文提示语法/定位信息）、[cann/ops-math #5649](https://gitcode.com/cann/ops-math/issues/5649) / [#8473](https://gitcode.com/cann/ops-math/merge_requests/8473)（MaskedScale infershape 未知 shape 误报）属工具链/文档问题。
- **R.6.5 留观（证据不足或仅静态分析）：** [cann/ops-transformer #9213](https://gitcode.com/cann/ops-transformer/issues/9213)（flash_attention_score arch22 S1Bn2gs1 的 V/MTE2 竞争仅 racecheck 告警，未给错值实测）、[cann/ops-math #5634](https://gitcode.com/cann/ops-math/issues/5634)（sort_v2_tiling 把 sliceLen 当切片总数，仅白盒检视，未上板）、[Ascend/op-plugin #793](https://gitcode.com/Ascend/op-plugin/issues/793)（MoE Meta 校验与 eager 不一致、_v2 3D softmax shape 推导，属构图期）、[cann/ops-nn #18213](https://gitcode.com/cann/ops-nn/merge_requests/18213)（convert_weight_to_int4_pack host 大小溢出防护，未给静默错值）、[cann/ops-nn #11746](https://gitcode.com/cann/ops-nn/issues/11746) 的 dims 形态见 R.6.3（batch 舍入形态已收 INF-2686）。

## R.7 2026-12-03 每日扫描的拒收/留观候选

- **R.7.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-nn #11929](https://gitcode.com/cann/ops-nn/issues/11929)（broadcast_gradient_args rank3×rank5 VEC_ERROR/结果错误，纯反向形状推导）、[#11856](https://gitcode.com/cann/ops-nn/issues/11856)（RmsNormGrad BigM nFBA<64 全宽加载越界读、VECIN 9 块超 A5 上限 8）、[#11905](https://gitcode.com/cann/ops-nn/issues/11905)（ApplyAdamWQuant A2 DeQuant 尾块先清零致精度错）、[#11928](https://gitcode.com/cann/ops-nn/issues/11928)（FakeQuantWithMinMaxVarsPerChannelGradient 跨核合并丢 Kahan 补偿）均为纯训练反向/优化器算子。
- **R.7.2 纯性能/配置语义（不占静默编号）：** [vllm-project/vllm #71588](https://github.com/vllm-project/vllm/issues/71588)（HummingNVFP4Experts.bmm 把 tile-padded plan.rows 当 valid_shape_m，只影响 tuning bucket 选择与 evict_weights_first，未见数值错）、[cann/ops-nn #11850](https://gitcode.com/cann/ops-nn/issues/11850)（rotate_dual_level_quant 性能劣化）、[#11855](https://gitcode.com/cann/ops-nn/issues/11855)（expand_into_jagged_permute 单 case 性能不达标）、[#11888](https://gitcode.com/cann/ops-nn/issues/11888)（tqbmm 超时）。
- **R.7.3 显式崩溃/启动失败（fail-loud，不占编号）：** [vllm-ascend #24434](https://github.com/vllm-project/vllm-ascend/issues/24434)（weight_nz_mode=2 在 CANN 9.2.1 加载期 copy_ 失败）、[#24487](https://github.com/vllm-project/vllm-ascend/issues/24487)（QLI 36 核 950DT 生成非法 block id，QSLI VEC UB 341）、[cann/ops-transformer #9288](https://gitcode.com/cann/ops-transformer/issues/9288)（FIA GS 合轴 learnable sink MTE 未对齐异常）、[#9295](https://gitcode.com/cann/ops-transformer/issues/9295)（9.3.0 原地扩参致 9.2 预编译二进制 SIGSEGV）、[cann/hcomm #1592](https://gitcode.com/cann/hcomm/issues/1592)（ACL 图回放 PCP AllGather UB CQE，关 AICPU cache 恢复）、[Ascend/pytorch #6631](https://gitcode.com/Ascend/pytorch/issues/6631)（profiler.stop 507057）。
- **R.7.4 契约外非法输入（GIGO）：** [cann/ops-transformer #9292](https://gitcode.com/cann/ops-transformer/issues/9292)（eps 转 FLOAT32 后 0/inf）、[#9307](https://gitcode.com/cann/ops-transformer/issues/9307)（metadata 形状跨版本 1024/2048 差异）、[cann/ops-math #5720](https://gitcode.com/cann/ops-math/issues/5720)（BinaryOpTypePromote 0 维分支与 PyTorch result_type 不一致，征询中）。
- **R.7.5 留观（证据不足、根因未定位或仅静态分析）：** [cann/ops-transformer #9287](https://gitcode.com/cann/ops-transformer/issues/9287)（KvRmsNormRopeCache V2 未知 kv 秩把缓存首维当 cKvOut 末维，仅 InferShape 静态推演，无上板/UT）、[cann/ops-math #5680](https://gitcode.com/cann/ops-math/issues/5680)（DepthToSpace block_size=11、H=2166、W=1 只有约 1% 输出非零，根因未定位）、[vllm-project/vllm #71499](https://github.com/vllm-project/vllm/issues/71499)（greedy 输出随 batch 混入 repetition_penalty/n>1 漂移，根因未定位）、[sgl-project/sglang #54928](https://github.com/sgl-project/sglang/issues/54928)（NPU logprob 请求进入 CUDA-only 分支，结果从 correct-by-luck 到 scheduler 崩溃不等）、[cann/ops-nn #11873](https://gitcode.com/cann/ops-nn/issues/11873) / [#11874](https://gitcode.com/cann/ops-nn/issues/11874)（AddRmsNorm RFullLoad 行循环计数截断，未读正文/未上板）、[cann/ops-nn #11883](https://gitcode.com/cann/ops-nn/issues/11883)（nonzero -c 流水精度，正文为空，无法判定）。
- **R.7.6 已并入既有条目（不另占号）：** [cann/ops-nn #11861](https://gitcode.com/cann/ops-nn/issues/11861) 并入 `INF-2690`（softmax_v2 const 路径 VF 融合，同一机制）；[flashinfer-ai/flashinfer #10331](https://github.com/flashinfer-ai/flashinfer/issues/10331) 并入 `INF-2566`（FlashInfer 多后端静默丢弃 ALIBI/ROPE_LLAMA，扩大触发面）。

## R.8 2026-12-04 每日扫描的拒收/留观候选

- **R.8.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-nn #10235](https://gitcode.com/cann/ops-nn/issues/10235)（aclnnChunkLoss 在 Ascend950、V 非 8 倍数且 V≤256 时 sumOut 多算一列，V=247 触发 aicore exception 507015；纯训练 loss/反向算子，归训练库评估）。
- **R.8.2 纯性能/配置语义（输出无损，不占静默编号）：** [vllm-ascend #24659](https://github.com/vllm-project/vllm-ascend/issues/24659)（hybrid block size 由 1536 变 896，前缀缓存命中率 99.4%→58.0%、TTFT 回退；属性能与测试覆盖流程缺口）、[vllm-ascend #24699](https://github.com/vllm-project/vllm-ascend/issues/24699)（DFlash2 + prefix caching 草稿接受率塌到 0%，根因未定位，暂按投机/性能路径留观）、[cann/hccl #1109](https://gitcode.com/cann/hccl/issues/1109)（950 上旧版 HCCL_ALGO 语法仅 WARNING 后回退默认算法，属配置静默失效与性能问题，未见数值错误）。
- **R.8.3 契约外非法输入（GIGO）：** [cann/ops-transformer #9100](https://gitcode.com/cann/ops-transformer/issues/9100)（MoeComputeExpertTokens 输出长度短于 num_experts 时仅打 warning，kernel 按 num_experts 越界写；需调用方传非法出参，按 GIGO 不占号）。
- **R.8.4 留观（归属未定或待合并）：** [vllm-ascend #24607](https://github.com/vllm-project/vllm-ascend/issues/24607)（turboquant_4bit_nc 下每组请求多分配一个 bf16 attn KV 组却从未写入，dump 全零；当前推理输出正确，属冗余分配还是写路径错位未定）、[vllm #71781](https://github.com/vllm-project/vllm/issues/71781)（TRITON_ATTN 逐 token-head 量化 KV + 滑动窗口把 null block 的 V scale 乘进输出，NaN 传播；与 `INF-2715` 同属 masked KV 0×NaN 家族，待审计决定合并或独立）。
- **R.8.5 已并入既有条目（不另占号）：** [cann/ops-nn #11782](https://gitcode.com/cann/ops-nn/issues/11782) 并入 `INF-2681`（RmsNormDynamicMxQuant/Add 系列同一最小 E8M0 scale 误判机制，扩大触发面）；[Ascend/pytorch #6571](https://gitcode.com/Ascend/pytorch/issues/6571) 并入 `INF-2489`（triton_experimental codegen 无条件把 fp64 签名改写为 fp32，覆盖 allowlist 外节点）。

## R.9 2026-12-05 每日扫描的拒收/留观候选

- **R.9.1 训练域归口（不在本库新建 INF-*）：** [sglang #55635](https://github.com/sgl-project/sglang/issues/55635)（multimodal_gen 的 `WeightsUpdater` 未处理转置后的 FP8 线性权重：矩形投影触发 shape AssertionError，方形投影按错误布局原地写权重，属后训练/权重更新路径，归训练域评估）。
- **R.9.2 显式崩溃/启动失败（fail-loud，不占静默编号）：** [vllm-ascend #24771](https://github.com/vllm-project/vllm-ascend/pull/24771)（混合模型滑窗前缀命中短于全注意力命中时，PD decode EngineCore 在 `truncate_computed_blocks()` 断言 `num_blocks <= len(group_blocks)`）、[#24712](https://github.com/vllm-project/vllm-ascend/issues/24712)（`kv-cache-dtype int8` 在 DSV4.1-Flash draft/NoPE 层被 aclnnSparseFlashMla 以 EZ0020 拒绝）、[#24775](https://github.com/vllm-project/vllm-ascend/issues/24775)（W8A8 int8 KV + prefix caching 全前缀命中抛 NotImplementedError）、[vllm #72074](https://github.com/vllm-project/vllm/issues/72074)（Qwen4 NVFP4 TP2 在 sm_120 decode 触发 illegal memory access）。
- **R.9.3 契约外非法输入（GIGO）：** [cann/ge #1041](https://gitcode.com/cann/ge/issues/1041)（Python Session 对 -1 / 2**32 的 graph_id 直接构造 ctypes.c_uint32，桩收到 4294967295 / 0；调用方传越界 ID）、[cann/ops-nn #12044](https://gitcode.com/cann/ops-nn/issues/12044)（batch_norm_v3 推理路径 tiling 校验被 `is_training` 提前返回短路，int32 x 或 weight 长度失配时会越界读 HBM 相邻内存；输入违反算子契约）、[cann/ops-nn #12024](https://gitcode.com/cann/ops-nn/issues/12024)（InplaceAddRmsNorm/AddRmsNorm arch35 混合 dtype：维护者关闭为“非问题”，公开 aclnn 入口以 161002 拒绝，仅 TTK 内核直调路由可复现，故不收录）。
- **R.9.4 留观（证据不足、平台受限或非 LLM 路径）：** [vllm-ascend #24758](https://github.com/vllm-project/vllm-ascend/pull/24758)（Kimi DecodeBench 合成历史恢复会覆盖其他活跃请求、缓存池按 token 边界复用；主要是基准工具与规划路径，真实服务影响未证实）、[Ascend/torchair #1095](https://gitcode.com/Ascend/torchair/issues/1095)（CV 融合 epilogue 复用 MatMul 输入未校验 stride，FP32 最大误差 0.25；仅 CV 复现，LLM 路径未证）、[flashinfer #10429](https://github.com/flashinfer-ai/flashinfer/issues/10429)（`float_to_e8m0/e8m0_to_float` 的 CUDA<12.8 fallback 在 ±inf/次正规/0x00/0xFF 与 12.8+ 不一致；仅旧 CUDA 构建受影响，未见任务级错值）、[cann/ops-nn #18880](https://gitcode.com/cann/ops-nn/merge_requests/18880)（AddLayerNorm 广播 bias 的 DeQue 次数与 EnQue 不匹配，仅称“存在数据错误风险”，未给错值实测）、[triton-ascend #3599](https://github.com/triton-lang/triton-ascend/pull/3599)（libdevice sinh/cosh 在 fp16/bf16 大输入下溢出、|x|≤0.5 相消；非 LLM 主路径）、[cann/ops-math #8745](https://gitcode.com/cann/ops-math/merge_requests/8745)（lerp 的 ±0 符号与 `w=-1, end=+inf` 由 -inf 改为 NaN，属边界特殊值语义，无任务影响证据）。
- **R.9.5 沿用既有条目/已并入：** [cann/ops-nn #18469](https://gitcode.com/cann/ops-nn/merge_requests/18469) 并入 `INF-2694`（WQBMM 用 float epsilon 判等省略反量化）；[NVIDIA/TensorRT-LLM #23413](https://github.com/NVIDIA/TensorRT-LLM/issues/23413) 并入 `INF-0885`（服务侧丢弃 rope_scaling，扩大为 Qwen3.5 mRoPE+YaRN 变体）；[triton-ascend #3597](https://github.com/triton-lang/triton-ascend/pull/3597) 沿用 `INF-2685`（atan2 吞 NaN 与 ±inf 语义错，已是同一机制）。

## R.10 2026-12-06 每日扫描的拒收/留观候选

- **R.10.1 训练域归口（不在本库新建 INF-*）：** [triton-ascend #3716](https://github.com/triton-lang/triton-ascend/pull/3716)（ssbuffer 把 prologue token 的下沉 wait 用 consumer 块计数器守护，跨核跳过时首个 per-iteration wait 吃到陈旧 token，`simplicial_bwd_kv2q` 反向读到脏数据 dQ=3109；纯训练反向 kernel）、[cann/ops-nn #12061](https://gitcode.com/cann/ops-nn/issues/12061) / [#12062](https://gitcode.com/cann/ops-nn/issues/12062) / [#18914](https://gitcode.com/cann/ops-nn/merge_requests/18914) / [#18915](https://gitcode.com/cann/ops-nn/merge_requests/18915)（LayerNormBackward 的 bias/weight 与 gradInputOut dtype 不匹配未拒绝）、[#18909](https://gitcode.com/cann/ops-nn/merge_requests/18909)（elu_grad_v2 空指针）、[#18922](https://gitcode.com/cann/ops-nn/merge_requests/18922)（avg_pool3_d_grad 校验宏隐式转 true）、[cann/ops-transformer #18728](https://gitcode.com/cann/ops-transformer/merge_requests/18728)（fag_grad arch92 dy 未判空 SIGSEGV）、[mindspore #29844](https://atomgit.com/mindspore/mindspore/issues/29844)（MSAdapter 反向结束回调缺失致 Tensor hook 自移除崩溃）均为纯训练反向/梯度路径。
- **R.10.2 显式崩溃/启动失败（fail-loud，不占静默编号）：** [vllm-ascend #24785](https://github.com/vllm-project/vllm-ascend/issues/24785)（enable_static_kernel 在 NPUGraph.super_kernel_optimize 确定性死锁）、[#24812](https://github.com/vllm-project/vllm-ascend/issues/24812)（Hybrid GDN 自适应验证 FULL 图 padding 行数不匹配，直接 RuntimeError）、[#24783](https://github.com/vllm-project/vllm-ascend/pull/24783)（npugraph_ex 缓存 kernel 签名不匹配，EngineCore 初始化 `too many values to unpack`）、[Ascend/op-plugin #821](https://gitcode.com/Ascend/op-plugin/issues/821)（奇异矩阵 inverse 触发 aicpu 507018 并毒化设备上下文）、[#817](https://gitcode.com/Ascend/op-plugin/issues/817) / [#818](https://gitcode.com/Ascend/op-plugin/issues/818) / [#819](https://gitcode.com/Ascend/op-plugin/issues/819) / [#822](https://gitcode.com/Ascend/op-plugin/issues/822) / [#823](https://gitcode.com/Ascend/op-plugin/issues/823) / [#824](https://gitcode.com/Ascend/op-plugin/issues/824) 与 [PR #6445](https://gitcode.com/Ascend/op-plugin/merge_requests/6445)（aclnn 缺 DOUBLE/BF16/complex 内核统一返回 161002）、[vllm #72133](https://github.com/vllm-project/vllm/issues/72133) / [#72141](https://github.com/vllm-project/vllm/issues/72141) / [#72142](https://github.com/vllm-project/vllm/issues/72142)（图捕获断言、FP8 KV decode CP 启动崩溃、Whisper .en 500）、[sglang #55739](https://github.com/sgl-project/sglang/issues/55739)（nvfp4 KV 启动 KeyError）、[cann/ops-nn #18910](https://gitcode.com/cann/ops-nn/merge_requests/18910)（gather_elements_v2 把 int64 负 dim 按 uint64 读成 1.8e19，host 侧越界）、[#12064](https://gitcode.com/cann/ops-nn/issues/12064) / [#18906](https://gitcode.com/cann/ops-nn/merge_requests/18906)（gen_binary_info_config 动态 IO 别名冲突直接崩）、[tt-metal #68618](https://github.com/tenstorrent/tt-metal/issues/68618)（DFB kernel-exit top-up 在 n≥32768 时投递 65536-n 个假 credit，属非 LLM 的 grid_sample 路径）。
- **R.10.3 契约外非法输入（GIGO）：** [cann/ops-math #5787](https://gitcode.com/cann/ops-math/issues/5787) / [PR #8762](https://gitcode.com/cann/ops-math/merge_requests/8762)（aclnnInplaceDivs 实型 selfRef × 复数标量未按文档返回 161002，写回商的实部；复数标量与实型原地输出属文档禁止组合）、[vllm #72166](https://github.com/vllm-project/vllm/issues/72166)（把布尔 false 传给整型 logprobs/prompt_logprobs，HTTP 200 且静默当成 0 开启；参数类型违约）。
- **R.10.4 纯性能/配置语义（输出无损，不占静默编号）：** [vllm-ascend #24797](https://github.com/vllm-project/vllm-ascend/pull/24797)（Mamba/KDA 在 PCP+DCP 下 lookup 展开 cross product，幻影键使 prefix 命中结构性全 miss，只多算不报错）、[triton-ascend #3717](https://github.com/triton-lang/triton-ascend/pull/3717)（BlockAuto VV merge 选择成本模型，纯性能）、[cann/ops-nn #12065](https://gitcode.com/cann/ops-nn/issues/12065) / [#12066](https://gitcode.com/cann/ops-nn/issues/12066) / [#18908](https://gitcode.com/cann/ops-nn/merge_requests/18908)（BatchMatMulV3 arch35 32 核 tiling 慢于 28 核）、[cann/hcomm #1609](https://gitcode.com/cann/hcomm/issues/1609) / [PR #7437](https://gitcode.com/cann/hcomm/merge_requests/7437)（代码检视遗留，文档/告警级）。
- **R.10.5 留观（证据不足、根因未定位或影响未证）：** [Ascend/pytorch #6661](https://gitcode.com/Ascend/pytorch/issues/6661)（310P3 FP16 `torch.mm` 固定输入 100 次出现两种 1-ulp 输出，deterministic_level 1/2 均未消除；报告者明确未定位 atomic/split-K/tiling 根因）、[vllm-ascend #24810](https://github.com/vllm-project/vllm-ascend/pull/24810)（Qwen4Exp QSA 行偏移在 int32 下可能回绕，新增用例只验证大偏移可写对，未见线上错值）、[msmodelslim #1297](https://gitcode.com/Ascend/msmodelslim/merge_requests/1297)（HiF4 导出丢 Linear bias、单分组 scale 广播成 [32,32]，已有产物需重导出；无精度实测）、[vllm #72201](https://github.com/vllm-project/vllm/issues/72201)（Transformers 后端在 vLLM 外构造的模块跳过 forward hooks，取决于框架是否用 hook 实现行为，未给错值实测）、[sglang #55702](https://github.com/sgl-project/sglang/issues/55702)（--log-requests≥2 改写请求对象、obj.text 被 input_ids 重解码，属日志副作用）、[sglang #55819](https://github.com/sgl-project/sglang/issues/55819) / [#55820](https://github.com/sgl-project/sglang/issues/55820) / [#55821](https://github.com/sgl-project/sglang/issues/55821)（SM89 上 FP8/Marlin/FA3 的 batch invariance，属 kernel 选择与确定性覆盖）、[flashinfer #10447](https://github.com/flashinfer-ai/flashinfer/issues/10447)（CUTLASS fused MoE 改 tile 后 decode KL 1.9e-3 超 1e-3 门限，默认 tactic 同样超；FP8 重量化数值敏感，根因未定）、[vllm-ascend #24781](https://github.com/vllm-project/vllm-ascend/pull/24781)（spec_acceptance 检测器阈值可反转、accepted 未 clamp；属监控读数修正）、[sglang #55769](https://github.com/sgl-project/sglang/issues/55769)（--mamba-ssm-dtype bf16 在 SM90 静默切 GDN prefill 后端，纯性能/后端选择）。
- **R.10.6 沿用既有条目/已并入：** [Ascend/op-plugin !6443](https://gitcode.com/Ascend/op-plugin/merge_requests/6443) 并入 `INF-2648`（clamp/hardtanh int8 越界标量，按 torch 版本门控）；[flashinfer #10455](https://github.com/flashinfer-ai/flashinfer/issues/10455) 并入 `INF-2614`（merge_state_in_place 非 fp32 s 写临时副本，扩大为就地更新丢失 + strided mask）；[Ascend/pytorch #6663](https://gitcode.com/Ascend/pytorch/issues/6663) 并入 `INF-1690`（ToKernelNpu double→float 静默降级，扩大为 `.to()` dtype 迁移入口）；[vllm-ascend #24699](https://github.com/vllm-project/vllm-ascend/issues/24699) 与 [PR #24788](https://github.com/vllm-project/vllm-ascend/pull/24788) 因新增代码级根因与 A/B 接受率数据，由 2026-12-04 的“拒收/性能路径”改判并收录为 `INF-2730`。

## R.11 2026-12-07 每日扫描的拒收/留观候选

- **R.11.1 训练域归口（不在本库新建 INF-*）：** [Ascend/op-plugin #827](https://gitcode.com/Ascend/op-plugin/issues/827)（`upsample_nearest2d_backward` aclops 回退对 fp16/bf16 返回 float32，升精度后未降回）、[Ascend/pytorch #6684](https://gitcode.com/Ascend/pytorch/issues/6684)（`repeat_interleave_backward_int` Meta 保留转置 stride，Inductor 布局传播错写梯度）、[cann/ops-nn #12131](https://gitcode.com/cann/ops-nn/issues/12131)（ThnnFusedLstmCellGrad 饱和带精度缺陷/cross_check 假 FAIL）、[mindspore #29848](https://gitcode.com/mindspore/mindspore/issues/29848)（MSAdapter fused AdamW 漏更新后续参数）、[#29850](https://gitcode.com/mindspore/mindspore/issues/29850)、[#29852](https://gitcode.com/mindspore/mindspore/issues/29852)（MSAdapter Parameter/Linear 的 meta 与设备状态不一致）均为反向、优化器或训练权重路径。
- **R.11.2 显式崩溃/启动失败（fail-loud，不占静默编号）：** [cann/ops-nn #5817](https://gitcode.com/cann/ops-nn/issues/5817)（DropoutDoMask 非对齐 mask 搬运越界触发 OOM）、[vllm-ascend #24874](https://github.com/vllm-project/vllm-ascend/issues/24874)（npugraph_ex patch 在编译异常时未恢复，污染 py_code 缓存，下次启动 `too many values to unpack`）、[cann/ops-nn #12109](https://gitcode.com/cann/ops-nn/issues/12109)（索引越界错误上报行为待明确，属 fail-loud 契约）。
- **R.11.3 契约外非法输入（GIGO）/测试设施：** [cann/ops-nn #12117](https://gitcode.com/cann/ops-nn/issues/12117)（add_layer_norm_quant golden 未声明 int8 容差，ST 大面积失败，属测试资产 false red）、[cann/ops-nn #12104](https://gitcode.com/cann/ops-nn/issues/12104)（RmsNormHiF4Quant tiling 日志语法/取值错误）、[Ascend/pytorch #6691](https://gitcode.com/Ascend/pytorch/issues/6691)（watchdog 测试未触发预期算子错误）。
- **R.11.4 留观（根因未定位或证据不足）：** [cann/ops-transformer #9479](https://gitcode.com/cann/ops-transformer/issues/9479)（FIA PA+3D cache `num_key_value_heads=0` 除零：x86 SIGFPE 属 fail-loud，aarch64 部分 head/batch 输出错误但未给量化证据）、[cann/ops-nn #12101](https://gitcode.com/cann/ops-nn/issues/12101)（GRU fp16 递推反馈量化精度超差，未给任务指标影响）、[cann/ops-transformer #9435](https://gitcode.com/cann/ops-transformer/issues/9435)（A6 MQSMLA `cmpResidualKvGm` 未初始化，正文仅标题级描述）、[cann/ops-transformer #9429](https://gitcode.com/cann/ops-transformer/issues/9429)（GBSA GM 偏移 32 位溢出风险，无观察到的错值）、[cann/ops-nn #12129](https://gitcode.com/cann/ops-nn/issues/12129)（Median OOM 插桩读取 Tiling 偏移错误）、[vllm #71440](https://github.com/vllm-project/vllm/issues/71440)（sm_120 空闲后垃圾输出，根因未定位）、[vllm #71690](https://github.com/vllm-project/vllm/issues/71690)（FlashInfer all-reduce trtllm 回退在 B200 TP=8 产生 NaN，根因未定位）、[flashinfer #10436](https://github.com/flashinfer-ai/flashinfer/issues/10436)（CAKE mHC 共享 `split_barriers` 静默错误，模式归属待核对）、[tt-metal #68652](https://github.com/tenstorrent/tt-metal/issues/68652)（`untilize_with_unpadding` HEIGHT_SHARDED 静默错数据并越界写，下轮候选）、[sglang #54367](https://github.com/sgl-project/sglang/issues/54367)（CompressorPrefillPlan pinned buffer UAF，需 PP/overlap 复现确认）、[vllm #71392](https://github.com/vllm-project/vllm/issues/71392)（Gemma4 tool parser 畸形 key 丢参数，与 `INF-1038` 同家族）、[vllm #72375](https://github.com/vllm-project/vllm/issues/72375)（MoE 专家静默未加载，正文本轮未读，未评估）。

## R.12 2026-12-10 每日扫描的拒收/留观候选

- **R.12.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-nn #12277](https://gitcode.com/cann/ops-nn/issues/12277)（fused_sgd/fused_adam/fused_adamw 浮点标量 NaN 放行，属优化器）、[Ascend/pytorch #6741](https://gitcode.com/Ascend/pytorch/issues/6741)（FlexAttention backward 缺 `_NPU_EXPLICIT_SCORE_MOD` 致 dQ/dK/dV 错）、[mindspore #29872](https://gitcode.com/mindspore/mindspore/issues/29872)（双向 LSTM seq_length GRAPH O2 梯度异常）、[cann/ops-transformer #9533](https://gitcode.com/cann/ops-transformer/issues/9533)（BlockAttentionResiduals [H] 投影反向维度错）、[#9563](https://gitcode.com/cann/ops-transformer/issues/9563)（engram_fetch_train 收尾 507035）、[Ascend/op-plugin #832](https://gitcode.com/Ascend/op-plugin/issues/832)（bce_with_logits 反向低精度）、[cann/ops-nn #12325](https://gitcode.com/cann/ops-nn/issues/12325)（SwigluGroupGrad FP32 大数相消）、[cann/ops-transformer #9649](https://gitcode.com/cann/ops-transformer/issues/9649)（InplacePartialRotaryMul 自动微分不支持）。
- **R.12.2 契约外非法输入（GIGO）：** [cann/ops-math #5917](https://gitcode.com/cann/ops-math/issues/5917)（Pdist p=NaN 未拒绝）、[cann/ops-nn #12310](https://gitcode.com/cann/ops-nn/issues/12310)（Renorm p/maxNorm=NaN 未拒绝）、[cann/ops-nn #12278](https://gitcode.com/cann/ops-nn/issues/12278)（situ_*_quant beta=NaN/+Inf 放行）。
- **R.12.3 fail-loud / 纯性能（不占静默编号）：** [cann/ops-nn #12254](https://gitcode.com/cann/ops-nn/issues/12254)（RmsNorm epsilon<0 直接报错，契约差异）、[Ascend/op-plugin #844](https://gitcode.com/Ascend/op-plugin/issues/844)（slow_conv_transpose3d 静默回落 CPU，输出正确）、[Ascend/pytorch #6764](https://gitcode.com/Ascend/pytorch/issues/6764)（hccl broadcast 越界 src 延后到 synchronize 才报错）。
- **R.12.4 留观（证据已读、本轮未写）：** [cann/ops-nn #12195](https://gitcode.com/cann/ops-nn/issues/12195)（Celu FP32 exp−1 相消）、[cann/ops-math #5911](https://gitcode.com/cann/ops-math/issues/5911)（310P3 TopKV2 −inf 越界索引）、[cann/ops-transformer #9567](https://gitcode.com/cann/ops-transformer/issues/9567)（KvCompressEpilog INT8 RNE）、[#9623](https://gitcode.com/cann/ops-transformer/issues/9623)（SparseFlashMla int64 属性 int32 截断）、[#9579](https://gitcode.com/cann/ops-transformer/issues/9579)（moe_gating_top_k_softmax int32 越界，多为静态检视）、[#9583](https://gitcode.com/cann/ops-transformer/issues/9583)（BlockAttnResUpdateV2 次正规 eps 致 NaN）、[cann/ops-nn #12210](https://gitcode.com/cann/ops-nn/issues/12210)（conv2d_v2 5HD Cin 非对齐）、[#12319](https://gitcode.com/cann/ops-nn/issues/12319)（conv2dv2 分组卷积 NaN/Inf）、[#12233](https://gitcode.com/cann/ops-nn/issues/12233)（AvgPool3D NDHWC padW 读未初始化 UB）、[#12212](https://gitcode.com/cann/ops-nn/issues/12212)（ReluV2 mask 未知维折算成 0）、[#12257](https://gitcode.com/cann/ops-nn/issues/12257)（DynamicQuant MoE smooth 偏移 uint32）、[cann/ops-math #5920](https://gitcode.com/cann/ops-math/issues/5920)（MaskedSelect 高维广播 507018）。
- **R.12.5 留观（GitHub 候选，未写）：** [vllm #73074](https://github.com/vllm-project/vllm/issues/73074)（MXFP4 FTZ 清次正规/丢 NaN）、[#72477](https://github.com/vllm-project/vllm/issues/72477)（`_quantize_pad_fp8_kernel` int32 stride 溢出）、[#71494](https://github.com/vllm-project/vllm/issues/71494)（FlashInfer metadata staging buffer 竞争）、[#72571](https://github.com/vllm-project/vllm/issues/72571)（HF3FS int32 block offset）、[#73267](https://github.com/vllm-project/vllm/issues/73267)（DP+fp8 MoE 垃圾输出）、[sglang #56262](https://github.com/sgl-project/sglang/issues/56262)（scale_shift_triton stride 混用）、[#56469](https://github.com/sgl-project/sglang/issues/56469)（E8M0 255 clamp 到 247）、[#56109](https://github.com/sgl-project/sglang/issues/56109)（HiCache 旧 KV 重载）、[#56680](https://github.com/sgl-project/sglang/issues/56680)（page2d_cos_sin OOB）、[#56682](https://github.com/sgl-project/sglang/issues/56682)（qk rmsnorm 末维 stride）、[flashinfer #10622](https://github.com/flashinfer-ai/flashinfer/issues/10622)（cudnn page=1 静默错）、[#10486](https://github.com/flashinfer-ai/flashinfer/issues/10486)（merge_states −5e4 哨兵）、[#10419](https://github.com/flashinfer-ai/flashinfer/issues/10419)（xqa mask 未覆盖 batch 越界读）。
- **R.12.6 沿用既有条目 / 已并入：** [cann/ops-math #5834](https://gitcode.com/cann/ops-math/issues/5834) 沿用 `INF-2462`/`TRN-0673`（Remainder 整数倍邻域）；[cann/ops-nn #12185](https://gitcode.com/cann/ops-nn/issues/12185) 沿用 `INF-1400`（index_put 尾部 undefined）；[cann/ops-math #5836](https://gitcode.com/cann/ops-math/issues/5836) 并入 `INF-2732`（同一 ReduceVar two-pass）；[cann/ops-math #5918](https://gitcode.com/cann/ops-math/issues/5918) 并入 `INF-2217`（同一 promoteType=out dtype 路径）。

## R.13 2026-12-10 第二轮扫描（05:27Z–23:00Z）的拒收/留观候选

- **R.13.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-nn #12341](https://gitcode.com/cann/ops-nn/issues/12341)（PreluBackward 空输入 gradWeight 未写，返回 ACLNN_SUCCESS 但保留调用方脏数据）、[#12328](https://gitcode.com/cann/ops-nn/issues/12328)（FastGeluBackward fp16 |x|>38486 输出 NaN）、[#12366](https://gitcode.com/cann/ops-nn/issues/12366)（EmbeddingDenseGradV2 同索引跨核时尾列错）、[#12384](https://gitcode.com/cann/ops-nn/issues/12384)（GeGluV3Backward tanh 近似 dB NaN）、[#12361](https://gitcode.com/cann/ops-nn/issues/12361)（avg_pool3_d_grad 空间维小于 kernel 时错值/设备异常）、[#12352](https://gitcode.com/cann/ops-nn/issues/12352)（bn3d_training_update_grad rLoopCntTotal 有符号溢出）、[#12376](https://gitcode.com/cann/ops-nn/issues/12376)（ChunkLossBackward V=1/大 H 精度）、[#12334](https://gitcode.com/cann/ops-nn/issues/12334)（BatchNormGradV3 推理模式 dweight/dbias）；[cann/ops-math #5945](https://gitcode.com/cann/ops-math/issues/5945)（ExpSegsumGrad 分核边界 INT32 截断）、[#5957](https://gitcode.com/cann/ops-math/issues/5957)（StridedSliceGrad uint32 tiling 截断）；[cann/ops-transformer #9681](https://gitcode.com/cann/ops-transformer/issues/9681)（flash_attention_score_grad TND EOD）、[#9665](https://gitcode.com/cann/ops-transformer/issues/9665)（rotary_position_embedding_grad 错误码整改）、[#9697](https://gitcode.com/cann/ops-transformer/issues/9697)（MoeGatingTopKBackward SqrtSoftplus 反向）。
- **R.13.2 fail-loud / 纯性能（不占静默编号）：** [vllm-ascend #25554](https://github.com/vllm-project/vllm-ascend/issues/25554)（add_lora_logits 读未初始化 `_sampler_indices`，直接 507035）、[vllm #73347](https://github.com/vllm-project/vllm/issues/73347)（DP rank1 全词表 logit NaN，被 NaN checker 捕获报错）、[vllm #73436](https://github.com/vllm-project/vllm/issues/73436)（async scheduling 自抢占，只影响延迟）、[cann/ops-math #5951](https://gitcode.com/cann/ops-math/issues/5951)（TopKV2 临时空间超 UB 预算，精度影响未证）、[cann/ops-math #5939](https://gitcode.com/cann/ops-math/issues/5939)（aclnnSilentCheckV2 空指针 SIGSEGV）、[cann/ops-math #5931](https://gitcode.com/cann/ops-math/issues/5931)（cumsum 超大 lenN Host SIGFPE）。
- **R.13.3 留观（极端幅度或证据不足）：** [cann/ops-transformer #9688](https://gitcode.com/cann/ops-transformer/issues/9688)（KeyPool LayerNorm 先平方后除 D，2^64 输入 2^128 溢出致池化全零）、[#9671](https://gitcode.com/cann/ops-transformer/issues/9671)（BlockAttnResPrepare 未归一化点积 2^128 溢出）、[#9669](https://gitcode.com/cann/ops-transformer/issues/9669)（AttentionUpdate 两片 FP32 max 合并出 +Inf）、[#9694](https://gitcode.com/cann/ops-transformer/issues/9694)（SparseFlashMlaSoftmaxL1Norm 256 条 UB WAR，仅 sanitizer 告警）、[#9693](https://gitcode.com/cann/ops-transformer/issues/9693)（QFA metadata maskmode 默认值非 0，无影响证据）、[cann/ops-nn #12377](https://gitcode.com/cann/ops-nn/issues/12377)（unsorted_segment >2^32 元素错行）、[cann/ops-math #5935](https://gitcode.com/cann/ops-math/issues/5935)（TopK fp64 NaN 语义）、[cann/ops-math #5936](https://gitcode.com/cann/ops-math/issues/5936)（HansEncode 非连续出参与 `INF-2521` 同族）、[cann/ops-math #5940](https://gitcode.com/cann/ops-math/issues/5940)（HansDecode A2/A3 不校验 header）、[vllm-ascend #25494](https://github.com/vllm-project/vllm-ascend/issues/25494)（GLM-5.2 MLA DSpark 长上下文接受率下降，根因未定位）、[flashinfer #10677](https://github.com/flashinfer-ai/flashinfer/issues/10677)（custom allreduce 1/4096 超 1e-3 容差）、[flashinfer #10697](https://github.com/flashinfer-ai/flashinfer/issues/10697)（autotune 重置全局 CUDA RNG，benchmark 脚本）、[transformers #51988](https://github.com/huggingface/transformers/issues/51988)（router_logits 被丢弃，观测缺失）、[triton #13220](https://github.com/triton-lang/triton/issues/13220)（AxisInfo 未初始化可除性，未见错值实测）、[tt-metal #69256](https://github.com/tenstorrent/tt-metal/issues/69256)（test_topk 无法覆盖 K=64，测试盲区）。
- **R.13.4 沿用既有条目 / 已并入：** [vllm-ascend #25498](https://github.com/vllm-project/vllm-ascend/issues/25498) 并入 `INF-0532`（同一 device 侧 computed-token 未回卷机制，补 200 乱码实测）；[sglang #57022](https://github.com/sgl-project/sglang/issues/57022) 并入 `INF-0329`（确定性 flag 未覆盖 trtllm sparse decode 的 split-KV）；[transformers #51964](https://github.com/huggingface/transformers/issues/51964) 作为 `INF-2401` 的 `var`（压缩状态未随 batch 变换）；[vllm #73433](https://github.com/vllm-project/vllm/issues/73433) 作为 `INF-0850` 的 `var`（hybrid 页对齐漏算物理页尺寸）。

## R.14 2026-12-11 每日扫描的拒收/留观候选

- **R.14.1 拒收（非 LLM 核心路径/视觉/仿真/边缘语义）：** [cann/ops-nn #12446](https://gitcode.com/cann/ops-nn/issues/12446)（Hardswish x=-inf 输出 NaN，边缘元素算子）、[cann/ops-math #6032](https://gitcode.com/cann/ops-math/issues/6032)（`aclnnAll` 含 NaN 与 0 同组返回 True，归约语义边缘）、[cann/ops-math #6029](https://gitcode.com/cann/ops-math/issues/6029)（`aclnnAny` out=UINT8 截断）、[cann/ops-math #6011](https://gitcode.com/cann/ops-math/issues/6011)（AngleV2 尾块越界写 4–28B，非 LLM 数学算子）、[cann/ops-math #6028](https://gitcode.com/cann/ops-math/issues/6028)（SimThreadExponential rank>8 栈越界，仿真算子）、[cann/ops-nn #12462](https://gitcode.com/cann/ops-nn/issues/12462)（conv1d 带 bias 丢 bias，视觉通路）、[cann/ops-nn #19302](https://gitcode.com/cann/ops-nn/issues/19302)（pooling 3d 精度与 64 位索引，视觉通路）。
- **R.14.2 留观（根因未定位、证据不足或 fail-loud）：** [vllm #73014](https://github.com/vllm-project/vllm/issues/73014)（KV Offload P2P 复用 chunk 按 peer 自报成功计为已加载）、[vllm #72241](https://github.com/vllm-project/vllm/issues/72241)（HadamardTransform 权重 reload 漏 1/sqrt(N)）、[vllm #72637](https://github.com/vllm-project/vllm/issues/72637)（hy_v4_ihc_boundary 破坏 batch invariant）、[sglang #56201](https://github.com/sgl-project/sglang/issues/56201)（fused_add_rmsnorm 512 token 边界 BF16 输出变化）、[sglang #57310](https://github.com/sgl-project/sglang/issues/57310)（cache_move/mla_buffer KV kernel 偏移溢出）、[sglang #56266](https://github.com/sgl-project/sglang/issues/56266)（deterministic + fa3 滑窗结果随批变化）、[tt-metal #68813](https://github.com/tenstorrent/tt-metal/issues/68813)（silu/swish/swiglu 在 [-91.5,-87.5] 输出 0）、[transformers #51885](https://github.com/huggingface/transformers/issues/51885)（FP8 checkpoint 加载后未量化权重仍被合并）、[transformers #52020](https://github.com/huggingface/transformers/issues/52020)（GatedDeltaNet fallback 丢 FP32 精度）、[transformers #51993](https://github.com/huggingface/transformers/issues/51993)（Bark StaticCache mask 对齐致 logits 偏移）、[NVIDIA/TensorRT-LLM #23660](https://github.com/NVIDIA/TensorRT-LLM/issues/23660)（best_of=0 被静默改成 n）、[vllm-ascend #25597](https://github.com/vllm-project/vllm-ascend/issues/25597)（DeepSeek-V4.1-flash 偶现 `<DSML>` 标签泄露，0.5%，根因未定位）、[vllm-ascend #25499](https://github.com/vllm-project/vllm-ascend/issues/25499)（KVPool PoolKey 漏 tp_size，-600 fail-loud）、[Ascend/pytorch #6456](https://gitcode.com/Ascend/pytorch/issues/6456)（triton_experimental max/min warm cache 边界）、[cann/ops-nn #12435](https://gitcode.com/cann/ops-nn/issues/12435)（QuantMaxV2 次正规 amax 系数钳制）。
- **R.14.3 沿用既有留观：** [cann/ops-transformer #9623](https://gitcode.com/cann/ops-transformer/issues/9623)、[#9688](https://gitcode.com/cann/ops-transformer/issues/9688)、[vllm #73074](https://github.com/vllm-project/vllm/issues/73074)、[#72477](https://github.com/vllm-project/vllm/issues/72477)、[#71494](https://github.com/vllm-project/vllm/issues/71494)、[#72571](https://github.com/vllm-project/vllm/issues/72571)、[#73267](https://github.com/vllm-project/vllm/issues/73267)、[sglang #56682](https://github.com/sgl-project/sglang/issues/56682)、[#56109](https://github.com/sgl-project/sglang/issues/56109)、[#56262](https://github.com/sgl-project/sglang/issues/56262)、[#56469](https://github.com/sgl-project/sglang/issues/56469)、[flashinfer #10622](https://github.com/flashinfer-ai/flashinfer/issues/10622)、[#10486](https://github.com/flashinfer-ai/flashinfer/issues/10486)、[#10419](https://github.com/flashinfer-ai/flashinfer/issues/10419)、[tt-metal #68652](https://github.com/tenstorrent/tt-metal/issues/68652)、[cann/hccl #1084](https://gitcode.com/cann/hccl/issues/1084)。

## R.15 2026-12-13 每日扫描的拒收/留观候选

- **R.15.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-nn #12585](https://gitcode.com/cann/ops-nn/issues/12585)、[#12587](https://gitcode.com/cann/ops-nn/issues/12587)、[#12588](https://gitcode.com/cann/ops-nn/issues/12588)（SwiGluGrad 形状/空 Tensor/dim 截断）、[#12603](https://gitcode.com/cann/ops-nn/issues/12603)（LeakyReluBackward fp64 精度）、[#12398](https://gitcode.com/cann/ops-nn/issues/12398)（HardswishBackward NaN 输出常数 1）、[#12610](https://gitcode.com/cann/ops-nn/issues/12610)（EmbeddingDenseBackward 超 INT32_MAX 全 0）、[#12620](https://gitcode.com/cann/ops-nn/issues/12620)（SituGluGroupGrad 非连续出参）、[#12646](https://gitcode.com/cann/ops-nn/issues/12646)（LogSigmoidBackward A5 正输入返回零）、[#19263](https://gitcode.com/cann/ops-nn/pull/19263)（chunk_loss_grad）、[cann/ops-math #9334](https://gitcode.com/cann/ops-math/pull/9334)（atan_grad 平方溢出）、[cann/ops-transformer #9710](https://gitcode.com/cann/ops-transformer/issues/9710)（LightningIndexerKLLoss eps）、[Ascend/pytorch #6308](https://gitcode.com/Ascend/pytorch/issues/6308)（TP cross entropy 复用 collective buffer 致 loss/梯度错）：均为纯反向、优化器或训练 loss 路径，归 `training_error_review`。
- **R.15.2 并入既有条目（不占新号）：** [cann/ops-transformer #9812](https://gitcode.com/cann/ops-transformer/issues/9812) 并入 `INF-1247`（同为分页 KV 块偏移 32 位溢出，补 CANN FIA 跨栈证据）；[#9738](https://gitcode.com/cann/ops-transformer/issues/9738) → `INF-2779`；[#9565](https://gitcode.com/cann/ops-transformer/issues/9565) → `INF-2757`；[#9566](https://gitcode.com/cann/ops-transformer/issues/9566) → `INF-2758`；[#9787](https://gitcode.com/cann/ops-transformer/issues/9787) → `INF-2791`；[#9788](https://gitcode.com/cann/ops-transformer/issues/9788) → `INF-2792`；[#9822](https://gitcode.com/cann/ops-transformer/issues/9822) → `INF-2789`；[cann/ops-nn #12595](https://gitcode.com/cann/ops-nn/issues/12595)、[#12601](https://gitcode.com/cann/ops-nn/issues/12601)、[#12578](https://gitcode.com/cann/ops-nn/issues/12578) → `INF-2261`；[Ascend/pytorch #6634](https://gitcode.com/Ascend/pytorch/issues/6634) → `INF-2701`；[vllm #72945](https://github.com/vllm-project/vllm/issues/72945) → `INF-2753`；[Ascend/torchair !3823](https://gitcode.com/Ascend/torchair/merge_requests/3823) → 盲区 `IB.10`。
- **R.15.3 沿用既有留观（2026-12-12 判定，无新证据）：** [vllm #73074](https://github.com/vllm-project/vllm/issues/73074)（MXFP4 FTZ/NaN 编码）、[flashinfer #10622](https://github.com/flashinfer-ai/flashinfer/issues/10622)（cudnn page_size=1 sm_107 错值）、[#10486](https://github.com/flashinfer-ai/flashinfer/issues/10486)（merge_states −5e4 哨兵）、[sglang #56682](https://github.com/sgl-project/sglang/issues/56682)、[#56469](https://github.com/sgl-project/sglang/issues/56469)。
- **R.15.4 新增留观：** [cann/ops-transformer #9768](https://gitcode.com/cann/ops-transformer/issues/9768) 与 [PR !19559](https://gitcode.com/cann/ops-transformer/pull/19559)（norm_eps NaN 未拦截，属契约外 GIGO）、[#9814](https://gitcode.com/cann/ops-transformer/issues/9814)（KV NZ blockSize≠128 执行异常，fail-loud）、[#9839](https://gitcode.com/cann/ops-transformer/issues/9839)（空 M x1 视图 161002）、[#9756](https://gitcode.com/cann/ops-transformer/issues/9756)/[#9757](https://gitcode.com/cann/ops-transformer/issues/9757)（blockShape/TND 未拦截，fail-loud）、[cann/ops-nn #12647](https://gitcode.com/cann/ops-nn/issues/12647)（ClippedSwiglu NaN limit）、[cann/ops-math #6115](https://gitcode.com/cann/ops-math/issues/6115)/[#9335](https://gitcode.com/cann/ops-math/pull/9335)（SimThreadExponential NaN lambd）、[#6123](https://gitcode.com/cann/ops-math/issues/6123)（DropoutV3 golden 在 NumPy 2 溢出，测试侧）、[#6118](https://gitcode.com/cann/ops-math/issues/6118)（Tan 混合精度三方参考 dtype）、[#6125](https://gitcode.com/cann/ops-math/issues/6125)（Randperm offset≠0 时 seed 失效，仅影响可复现性）、[#6116](https://gitcode.com/cann/ops-math/issues/6116)（错误拦截 NHWC/NCHW，fail-loud）、[cann/ops-nn #12359](https://gitcode.com/cann/ops-nn/issues/12359)（BNTrainingUpdate 误拒合法图）、[vllm-ascend #25902](https://github.com/vllm-project/vllm-ascend/issues/25902)（TP rank 各自算 max_num_tokens 致 warmup 挂起）、[#25866](https://github.com/vllm-project/vllm-ascend/pull/25866)（310P MRV2 logprob 排序，未核验正文）。
- **R.15.5 拒收（文档口径/边界语义/fail-loud）：** [cann/ops-transformer #9847](https://gitcode.com/cann/ops-transformer/issues/9847)、[#9631](https://gitcode.com/cann/ops-transformer/issues/9631)、[#9649](https://gitcode.com/cann/ops-transformer/issues/9649)、[#9650](https://gitcode.com/cann/ops-transformer/issues/9650)、[#9755](https://gitcode.com/cann/ops-transformer/issues/9755) 与 [cann/ops-nn #12505](https://gitcode.com/cann/ops-nn/issues/12505)、[#10929](https://gitcode.com/cann/ops-nn/issues/10929)、[#10520](https://gitcode.com/cann/ops-nn/issues/10520)、[#12014](https://gitcode.com/cann/ops-nn/issues/12014)、[#12554](https://gitcode.com/cann/ops-nn/issues/12554)：资料/示例/错误码口径问题，无计算错误证据；[cann/ops-math #9171](https://gitcode.com/cann/ops-math/pull/9171)/[#5843](https://gitcode.com/cann/ops-math/issues/5843)（depth_to_space 有符号溢出直接 SIGABRT）与 [cann/ops-math #6119](https://gitcode.com/cann/ops-math/issues/6119)（超大 shape 精度）不占静默编号。


## R.16 2026-12-14 每日扫描的拒收/留观候选

- **R.16.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-nn #12784](https://gitcode.com/cann/ops-nn/issues/12784)（GRUBackward arch35 S1 WAR 竞争与 dgate L0A 偏移）、[#12774](https://gitcode.com/cann/ops-nn/issues/12774)（LstmBackward 舍入与 cuDNN 不一致）、[#12729](https://gitcode.com/cann/ops-nn/issues/12729)（BatchNormExt2 training 模式 R≥2^24 统计量失真）、[cann/ops-transformer #9853](https://gitcode.com/cann/ops-transformer/issues/9853)（mhc_post_backward 补偿求和 Inf−Inf NaN）、[#9886](https://gitcode.com/cann/ops-transformer/issues/9886)（generic_block_sparse_attention_grad 反向 dQ 非确定）、[#9894](https://gitcode.com/cann/ops-transformer/issues/9894)（compressor_grad bf16 Inf/NaN）、[Ascend/op-plugin #894](https://gitcode.com/Ascend/op-plugin/issues/894)（FP16 weighted cross entropy 梯度清零）、[#888](https://gitcode.com/Ascend/op-plugin/issues/888)（FP16 全局平均池化丢梯度）、[#886](https://gitcode.com/Ascend/op-plugin/issues/886)（matmul_backward Meta 与快路径不一致）、[#893](https://gitcode.com/Ascend/op-plugin/issues/893)（npu_gelu_mul 反向）、[Ascend/pytorch #6873](https://gitcode.com/Ascend/pytorch/issues/6873)（RoPE 反向共享系数）、[#6874](https://gitcode.com/Ascend/pytorch/issues/6874)（BCEWithLogits 梯度路径）、[#6871](https://gitcode.com/Ascend/pytorch/issues/6871)（融合 AdamW GradScaler 反缩放）、[#6878](https://gitcode.com/Ascend/pytorch/issues/6878)（scatter_nd_update_ 版本计数）、[#6851](https://gitcode.com/Ascend/pytorch/issues/6851)（HiFloat8 transpose 反向）、[#51671](https://gitcode.com/Ascend/pytorch/issues/51671)（nearest2d 反向）、[Ascend/torchair #1133](https://gitcode.com/Ascend/torchair/issues/1133)（动态图共享权重单侧求导）、[cann/ops-math #6149](https://gitcode.com/cann/ops-math/issues/6149)（AcosGrad |y|≈1 消减）、[#6145](https://gitcode.com/cann/ops-math/issues/6145)（ExpSegsumBackward 尾部未写）、[#6146](https://gitcode.com/cann/ops-math/issues/6146)（UnfoldGrad 507035）、[mindspore #29891](https://gitcode.com/mindspore/mindspore/issues/29891) / [#29892](https://gitcode.com/mindspore/mindspore/issues/29892) / [#29898](https://gitcode.com/mindspore/mindspore/issues/29898) / [#29899](https://gitcode.com/mindspore/mindspore/issues/29899)（sigmoid_backward、grad_and_value、rsqrt 反向、sigmoid_backward 适配）：均为纯反向、优化器或训练 loss 路径，归 `training_error_review`。
- **R.16.2 并入既有条目/同机制证据（不占新号）：** [cann/ops-transformer #9892](https://gitcode.com/cann/ops-transformer/issues/9892) 与 [PR !19768](https://gitcode.com/cann/ops-transformer/merge_requests/19768) → `INF-1401`（PoolKeyIndexer PA_BBND 跨 4GiB 分页地址 uint32 回绕，PR 复用 !13938 方案）；[Ascend/op-plugin #896](https://gitcode.com/Ascend/op-plugin/issues/896) → `INF-2190`（SDPA 单查询 S=1 全遮行变体）；[#892](https://gitcode.com/Ascend/op-plugin/issues/892) → `INF-1473`（cumsum fp16 累加）；[cann/ops-nn #12813](https://gitcode.com/cann/ops-nn/issues/12813) → `INF-2106`（ScaledMaskedSoftmax fp16 缩放）；[#12810](https://gitcode.com/cann/ops-nn/issues/12810) → `INF-2203`（GroupNorm 大均值小方差，另融合接口拒绝单侧 FP32 仿射为独立校验问题）；[#12662](https://gitcode.com/cann/ops-nn/issues/12662) / [#12661](https://gitcode.com/cann/ops-nn/issues/12661) → `INF-2808`（BMM 广播折叠）；[#12743](https://gitcode.com/cann/ops-nn/issues/12743) → `INF-2806`（single_layer_lstm Inf 与 fp16/bf16 溢出 NaN）；[vllm-ascend PR #26003](https://github.com/vllm-project/vllm-ascend/pull/26003) → `INF-2250`（310P MRV2 logprobs_mode）；[vllm-ascend PR #25996](https://github.com/vllm-project/vllm-ascend/pull/25996) → `INF-1931`（LoRA BGMV/SGMV slice/stride 丢更新）。
- **R.16.3 留观（根因/影响未闭合或超大 shape 族）：** [cann/ops-nn #12758](https://gitcode.com/cann/ops-nn/issues/12758)（LayerNormWithImplMode rstd 99.89%，根因断言已撤回、待核实）、[#12809](https://gitcode.com/cann/ops-nn/issues/12809)（LayerNorm 统计提前舍入/常量行非零，A3 未测）、[#12806](https://gitcode.com/cann/ops-nn/issues/12806)（SwiGluQuant host int32 shape 溢出，仅 host UT）、[#12804](https://gitcode.com/cann/ops-nn/issues/12804)（QuantBatchMatmulV4 tiling 失败被当成功，host UT 无设备错值）、[#12722](https://gitcode.com/cann/ops-nn/issues/12722) / [#12723](https://gitcode.com/cann/ops-nn/issues/12723) / [#12724](https://gitcode.com/cann/ops-nn/issues/12724) / [#12762](https://gitcode.com/cann/ops-nn/issues/12762) / [#12773](https://gitcode.com/cann/ops-nn/issues/12773)（2^31/2^32 超大 shape 未写/回绕族，代表条目已收 `INF-2821`）、[#12793](https://gitcode.com/cann/ops-nn/issues/12793)（Shrink FP16 lambd 阈值边界，待合并阈值语义评估）、[#12763](https://gitcode.com/cann/ops-nn/issues/12763)（InplaceAddmm 窄 selfRef，契约外 dtype）、[#12797](https://gitcode.com/cann/ops-nn/issues/12797) / [#12799](https://gitcode.com/cann/ops-nn/issues/12799) / [#12802](https://gitcode.com/cann/ops-nn/issues/12802)（FusedMatmul 返回码/可重复性）、[#12712](https://gitcode.com/cann/ops-nn/issues/12712)（aclnnIndex 空 self 返回成功未写 out，与 `INF-2805` 早退族待比对）；[cann/ops-math #6152](https://gitcode.com/cann/ops-math/issues/6152)（PadV2 负 padding E40021/crop 错位）、[#6150](https://gitcode.com/cann/ops-math/issues/6150)（FeedsRepeat >2^24 行偏移 fp32 舍入丢行）、[#6156](https://gitcode.com/cann/ops-math/issues/6156)（circular_pad 图模式轴序读反，仅退化对称场景静默）、[#6147](https://gitcode.com/cann/ops-math/issues/6147)（TransformBiasRescaleQkv 单头 2^32 字节第 2 头未写）、[#6144](https://gitcode.com/cann/ops-math/issues/6144) / [#6143](https://gitcode.com/cann/ops-math/issues/6143) / [#6142](https://gitcode.com/cann/ops-math/issues/6142)（MaskedSelect/ArgMax/MinDim 超大 shape）、[#6141](https://gitcode.com/cann/ops-math/issues/6141)（StackBallQuery CV）；[cann/ops-transformer #9873](https://gitcode.com/cann/ops-transformer/issues/9873)（MoeFusedTopk batch 2^32+16）、[#9882](https://gitcode.com/cann/ops-transformer/issues/9882)（SparseFlashMlaSoftmaxL1Norm Meta 输出形状）、[#9887](https://gitcode.com/cann/ops-transformer/issues/9887)（Arch22 QSAG 同步仅标题/现象描述）、[#9859](https://gitcode.com/cann/ops-transformer/issues/9859)（flash_gdn_grad schema 损坏，训练扩展）、[#9858](https://gitcode.com/cann/ops-transformer/issues/9858) / [#9861](https://gitcode.com/cann/ops-transformer/issues/9861) / [#9864](https://gitcode.com/cann/ops-transformer/issues/9864) / [#9878](https://gitcode.com/cann/ops-transformer/issues/9878) / [#9879](https://gitcode.com/cann/ops-transformer/issues/9879)（QuantGroupedMatmulInplaceAdd 支持面/示例/Golden 问题）；[cann/ge #1098](https://gitcode.com/cann/ge/issues/1098)（Autofuse AIV_ONLY 二次 tiling 单位，UT 级未证实际输出）、[#6905](https://gitcode.com/cann/ge/issues/6905) / [#6912](https://gitcode.com/cann/ge/issues/6912)（混合精度融合 FP16 舍入边界，无任务误差实测）；[Ascend/torchair #1132](https://gitcode.com/Ascend/torchair/issues/1132)（图模式 FP32 norm 溢出/半精度前缀和方差）、[Ascend/pytorch #6844](https://gitcode.com/Ascend/pytorch/issues/6844) / [#6843](https://gitcode.com/Ascend/pytorch/issues/6843)（Inductor elide_reduction_where/reduction-dim fixup 误编译，用例级 fail_accuracy）、[#6872](https://gitcode.com/Ascend/pytorch/issues/6872)（NpuCachedDropout eval 仍套训练掩码）、[#6869](https://gitcode.com/Ascend/pytorch/issues/6869)（get_part_combined_tensor 非零偏移分段，优化器路径）、[Ascend/op-plugin #890](https://gitcode.com/Ascend/op-plugin/issues/890)（INT32→INT8 低八位丢失）、[#891](https://gitcode.com/Ascend/op-plugin/issues/891)（FP32 expm1 近零丢有效位）；[vllm-ascend #25919](https://github.com/vllm-project/vllm-ascend/issues/25919)（KV wrapper 漏 drafter 完成等待，未复现数据损坏）、[#26080](https://github.com/vllm-project/vllm-ascend/pull/26080)（fp16 temperature UB 编译失败，latent）、[#25990](https://github.com/vllm-project/vllm-ascend/pull/25990)（draft KV layout/MXFP8 规划，端到端未证）、[#26056](https://github.com/vllm-project/vllm-ascend/pull/26056) / [#26110](https://github.com/vllm-project/vllm-ascend/pull/26110) / [#26116](https://github.com/vllm-project/vllm-ascend/pull/26116)（PD 传输可靠性/重试）、[#25937](https://github.com/vllm-project/vllm-ascend/pull/25937)（310P bad_words prompt 误匹配，未核验正文）；[vllm #74130](https://github.com/vllm-project/vllm/issues/74130) / [#74346](https://github.com/vllm-project/vllm/issues/74346) / [#74394](https://github.com/vllm-project/vllm/issues/74394) / [#74395](https://github.com/vllm-project/vllm/issues/74395) / [#74401](https://github.com/vllm-project/vllm/issues/74401) / [#74402](https://github.com/vllm-project/vllm/issues/74402)、[sglang #58163](https://github.com/sgl-project/sglang/issues/58163) / [#58139](https://github.com/sgl-project/sglang/issues/58139) / [#58140](https://github.com/sgl-project/sglang/issues/58140) / [#58142](https://github.com/sgl-project/sglang/issues/58142) / [#58157](https://github.com/sgl-project/sglang/issues/58157)、[NVIDIA/TensorRT-LLM #23959](https://github.com/NVIDIA/TensorRT-LLM/issues/23959) / [#23965](https://github.com/NVIDIA/TensorRT-LLM/issues/23965) / [#23976](https://github.com/NVIDIA/TensorRT-LLM/issues/23976) / [#23978](https://github.com/NVIDIA/TensorRT-LLM/issues/23978) / [#23979](https://github.com/NVIDIA/TensorRT-LLM/issues/23979) / [#23983](https://github.com/NVIDIA/TensorRT-LLM/issues/23983)、[triton #13266](https://github.com/triton-lang/triton/issues/13266)、[flashinfer #10811](https://github.com/flashinfer-ai/flashinfer/issues/10811)（signed int32 偏移溢出成批报告，多为 CUDA illegal address 或潜在静默，任务级静默影响未测）；[vllm #74400](https://github.com/vllm-project/vllm/issues/74400)（NIXL transfer_id 缺失导致 KV 被丢弃重算，可观测性/性能）、[#74352](https://github.com/vllm-project/vllm/issues/74352) / [#74373](https://github.com/vllm-project/vllm/issues/74373)（挂起/livelock）、[vllm-ascend PR #26003](https://github.com/vllm-project/vllm-ascend/pull/26003)、[sglang #57926](https://github.com/sgl-project/sglang/issues/57926) / [#57927](https://github.com/sgl-project/sglang/issues/57927) / [#58149](https://github.com/sgl-project/sglang/issues/58149) / [#58116](https://github.com/sgl-project/sglang/issues/58116) / [#58124](https://github.com/sgl-project/sglang/issues/58124) / [#58134](https://github.com/sgl-project/sglang/issues/58134)、[NVIDIA/TensorRT-LLM #23925](https://github.com/NVIDIA/TensorRT-LLM/pull/23925)（NVFP4 scale 融合仅 PR/UT）、[#23962](https://github.com/NVIDIA/TensorRT-LLM/issues/23962)、[flashinfer #10859](https://github.com/flashinfer-ai/flashinfer/issues/10859)（topk reset 缺 acquire，数据竞争未证输出错）、[transformers #52065](https://github.com/huggingface/transformers/pull/52065)（CLIP fp64 softmax，非 LLM）、[#52091](https://github.com/huggingface/transformers/pull/52091)（loss_utils 0/0 NaN，训练 loss）、[tt-metal #69603](https://github.com/tenstorrent/tt-metal/issues/69603) / [#69683](https://github.com/tenstorrent/tt-metal/pull/69683) / [#69676](https://github.com/tenstorrent/tt-metal/issues/69676)（lerp 次正规/topk tie/UniAD CV）。
- **R.16.4 拒收/契约外或 fail-loud（不占静默编号）：** [cann/ops-math #6166](https://gitcode.com/cann/ops-math/issues/6166)（FloorDivide FP64 6D 507018）、[cann/ops-nn #12695](https://gitcode.com/cann/ops-nn/issues/12695) / [#12708](https://gitcode.com/cann/ops-nn/issues/12708) / [#12717](https://gitcode.com/cann/ops-nn/issues/12717) / [#12710](https://gitcode.com/cann/ops-nn/issues/12710) / [#12711](https://gitcode.com/cann/ops-nn/issues/12711) / [#12705](https://gitcode.com/cann/ops-nn/issues/12705) / [#12698](https://gitcode.com/cann/ops-nn/issues/12698) / [#12686](https://gitcode.com/cann/ops-nn/issues/12686)（Index/IndexAdd/Gather 非法索引、越界写、设备异常或契约外 out shape）、[cann/ops-nn #12800](https://gitcode.com/cann/ops-nn/issues/12800) / [#12801](https://gitcode.com/cann/ops-nn/issues/12801) / [#12795](https://gitcode.com/cann/ops-nn/issues/12795) / [#12798](https://gitcode.com/cann/ops-nn/issues/12798) / [#12792](https://gitcode.com/cann/ops-nn/issues/12792) / [#12719](https://gitcode.com/cann/ops-nn/issues/12719) / [#12715](https://gitcode.com/cann/ops-nn/issues/12715) / [#12714](https://gitcode.com/cann/ops-nn/issues/12714) / [#12674](https://gitcode.com/cann/ops-nn/issues/12674)（返回码/fail-loud/错误校验/编译拒绝）、[cann/ops-nn #12701](https://gitcode.com/cann/ops-nn/issues/12701) / [#12732](https://gitcode.com/cann/ops-nn/issues/12732) / [#12818](https://gitcode.com/cann/ops-nn/issues/12818) / [#12739](https://gitcode.com/cann/ops-nn/issues/12739)（错误码整改/UT 构建失败）、[cann/ops-transformer #9868](https://gitcode.com/cann/ops-transformer/issues/9868) / [#9899](https://gitcode.com/cann/ops-transformer/issues/9899) / [#9855](https://gitcode.com/cann/ops-transformer/issues/9855) / [#9867](https://gitcode.com/cann/ops-transformer/issues/9867) / [#9863](https://gitcode.com/cann/ops-transformer/issues/9863)（构建/示例/性能/测试资产）、[cann/hcomm #1688](https://gitcode.com/cann/hcomm/issues/1688) / [#1689](https://gitcode.com/cann/hcomm/issues/1689) / [#7795](https://gitcode.com/cann/hcomm/pull/7795) / [#7780](https://gitcode.com/cann/hcomm/pull/7780) / [#7786](https://gitcode.com/cann/hcomm/pull/7786)、[cann/hccl #1168](https://gitcode.com/cann/hccl/issues/1168)、[vllm-ascend #25928](https://github.com/vllm-project/vllm-ascend/issues/25928) / [#25958](https://github.com/vllm-project/vllm-ascend/issues/25958) / [#26009](https://github.com/vllm-project/vllm-ascend/issues/26009) / [#26159](https://github.com/vllm-project/vllm-ascend/issues/26159) / [#26158](https://github.com/vllm-project/vllm-ascend/issues/26158) / [#25977](https://github.com/vllm-project/vllm-ascend/issues/25977)、[vllm #74153](https://github.com/vllm-project/vllm/issues/74153) / [#74377](https://github.com/vllm-project/vllm/issues/74377) / [#74403](https://github.com/vllm-project/vllm/issues/74403)、[sglang #57859](https://github.com/sgl-project/sglang/issues/57859) / [#58152](https://github.com/sgl-project/sglang/issues/58152)（参数校验/CI 失败）。
- 本轮 `catalog/blindspots.md` IB.12 追加测试/参考/构建假绿候选：`cann/ops-nn #12663`、`#12667`、`#12734`、`cann/ops-math #6137`、`#6131`、`cann/ops-transformer #9863`、`cann/ops-nn #12689`。

## R.17 2026-12-15 每日扫描的拒收/留观候选

- **R.17.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-transformer #9945](https://gitcode.com/cann/ops-transformer/issues/9945)（SparseLightningIndexerGradKLLoss VectorLoss 1e-8 概率截断致 FP32 KL loss 系统性低估最高 -97.69%、可负，纯训练 loss 算子）；[cann/ops-nn #12894](https://gitcode.com/cann/ops-nn/issues/12894) 的 RmsNormGrad 反向精度部分（对应 PR [#20447](https://gitcode.com/cann/ops-nn/pull/20447)，前向 RmsNorm 已收 `INF-2844`）；[cann/ops-nn #12828](https://gitcode.com/cann/ops-nn/issues/12828)（ApplyAdamV2 次正规中间量 NaN，优化器更新）、[#12829](https://gitcode.com/cann/ops-nn/issues/12829)（ChamferDistanceBackward）、[#12830](https://gitcode.com/cann/ops-nn/issues/12830)（FakeQuantPerTensorAffineCachemask 次正规 scale 符号翻转，训练量化）、[#12849](https://gitcode.com/cann/ops-nn/issues/12849)（ForeachAddcdivList）、[#12850](https://gitcode.com/cann/ops-nn/issues/12850)（ApplyAdamWQuant）、[#12886](https://gitcode.com/cann/ops-nn/issues/12886)（EmbeddingHashTableApplyAdamW bucket_size）、[#12820](https://gitcode.com/cann/ops-nn/issues/12820)（BNTrainingUpdateGrad）、[#12901](https://gitcode.com/cann/ops-nn/issues/12901) / [#12902](https://gitcode.com/cann/ops-nn/issues/12902)（RmsNormGrad golden）；[cann/ops-transformer #9926](https://gitcode.com/cann/ops-transformer/issues/9926)（SparseFlashAttentionGrad）、[#9953](https://gitcode.com/cann/ops-transformer/issues/9953) 的训练反向侧（NormRopeConcat 前向静态问题另见留观）；[mindspore #29901](https://gitcode.com/mindspore/mindspore/issues/29901) / [#29902](https://gitcode.com/mindspore/mindspore/issues/29902)（MSAdapter sqrt/mean 反向舍入）；[Ascend/op-plugin #6588](https://gitcode.com/Ascend/op-plugin/pull/6588)（lgamma 支持，feature）。
- **R.17.2 留观（根因/影响未闭合、静态或超大 shape 族）：** [cann/ops-math #6206](https://gitcode.com/cann/ops-math/issues/6206)（Dropout keep_prob 提前窄化：910B 实测 BF16 +1 ULP，arch35 小 p 绕过 mask/近 1 清零仅源码仿真，待上板）、[#6229](https://gitcode.com/cann/ops-math/issues/6229)（TopKV2 sorted=False N=6.5M/K=100k 特定分支全错，超大 shape）、[#6227](https://gitcode.com/cann/ops-math/issues/6227)（Rsubs 实型 self×复数 other 丢 other，复数特殊面）、[#6207](https://gitcode.com/cann/ops-math/issues/6207) / [#6208](https://gitcode.com/cann/ops-math/issues/6208)（Asin/Atan 2^-126 极小正规数相对误差 80~96%，极端输入面）；[cann/ops-nn #12833](https://gitcode.com/cann/ops-nn/issues/12833)（InplaceCelu 次正规 alpha 1e-39 零输入 NaN，极端参数）、[#12895](https://gitcode.com/cann/ops-nn/issues/12895)（clipped_swiglu 910B uint16 截断/缺同步/负余数，仅源码核查未上板）、[#12871](https://gitcode.com/cann/ops-nn/issues/12871)（fused_add_rms_norm epsilon 未拦截 NaN/+Inf，契约校验）；[cann/ops-transformer #9941](https://gitcode.com/cann/ops-transformer/issues/9941)（ffn_worker_batching 部分就绪 session 累加误判，未上板）、[#9953](https://gitcode.com/cann/ops-transformer/issues/9953)（NormRopeConcat 无 Norm 大 head UB 越界/未初始化 Cast，静态核查）、[#9912](https://gitcode.com/cann/ops-transformer/issues/9912)（keep_prob NaN 未拦截，契约外）、[#9887](https://gitcode.com/cann/ops-transformer/issues/9887)（QSAG 同步仅描述）；[triton-ascend #3898](https://github.com/triton-lang/triton-ascend/issues/3898)（2D reverse cumsum 编译挂起/VF stack overflow，fail-loud 编译期）、[#3925](https://github.com/triton-lang/triton-ascend/issues/3925)（j0/j1 1e8 返回 0，Bessel 非 LLM 主路径）、[#3914](https://github.com/triton-lang/triton-ascend/issues/3914) / [#3916](https://github.com/triton-lang/triton-ascend/issues/3916) / [#3917](https://github.com/triton-lang/triton-ascend/issues/3917)（DynamicCVPipeline 静态同步/flag 问题，仅标题正文未上板）；[Ascend/pytorch #6895](https://gitcode.com/Ascend/pytorch/issues/6895)（A5 randint 行为不对齐 CPU，正文空白）、[#6894](https://gitcode.com/Ascend/pytorch/issues/6894)（自定义 memory pool 死锁特性跟踪）、[#6888](https://gitcode.com/Ascend/pytorch/issues/6888)（autotune_pointwise=False 忽略，配置语义待核）；[vllm-ascend #26189](https://github.com/vllm-project/vllm-ascend/issues/26189)（Immediate Decode lookup 与最终 prefill save 竞态，导致少命中前缀/重算，未证错值）、[#26200](https://github.com/vllm-project/vllm-ascend/issues/26200)（DSpark/DFlash num_spec>7 接受率 0.0，信息不足）、[#26245](https://github.com/vllm-project/vllm-ascend/pull/26245)（MRV1 stale KV block table 重建）、[#26231](https://github.com/vllm-project/vllm-ascend/issues/26231) / [#26236](https://github.com/vllm-project/vllm-ascend/issues/26236) / [#26238](https://github.com/vllm-project/vllm-ascend/issues/26238)（GLM 视频输入预处理）、[#26289](https://github.com/vllm-project/vllm-ascend/pull/26289)（compressed-tensors selector 映射）；[sglang #58255](https://github.com/sgl-project/sglang/issues/58255)（Rust processor 超大整数精度丢失，边界输入）、[#58451](https://github.com/sgl-project/sglang/issues/58451)（replace_parameter 跳过 in-place 重载致 CUDA Graph stale 指针，源码核查）、[#58450](https://github.com/sgl-project/sglang/issues/58450)（UnifiedRadixCache 关闭未等 fenced write acks）、[#58443](https://github.com/sgl-project/sglang/issues/58443)（get_scheduler_metadata 接受负 cache_seqlens）、[#58452](https://github.com/sgl-project/sglang/pull/58452)（Qwen4 tool_call 标记按文本匹配误识别引用内容，已修复待审）、[#58463](https://github.com/sgl-project/sglang/issues/58463)（复用 RID 被旧 stream cleanup abort）；[transformers #52118](https://github.com/huggingface/transformers/pull/52118)（tool-call $ref 类型转换，输出解析边界）；[flashinfer #10876](https://github.com/flashinfer-ai/flashinfer/issues/10876)（mm_fp4 cuDNN 对 K 维 strided packed FP4 形状转换错，仅源码阅读未上板，PR [#10897](https://github.com/flashinfer-ai/flashinfer/pull/10897) 改为拒绝）、[#10907](https://github.com/flashinfer-ai/flashinfer/issues/10907)（reswizzle_sf fake 输出尺寸错，仅 FakeTensor）；[vllm #74612](https://github.com/vllm-project/vllm/issues/74612) / [#74605](https://github.com/vllm-project/vllm/issues/74605)（异步 MTP decode 漏 Mamba checkpoint，缺缓存重算，非错值）、[#74595](https://github.com/vllm-project/vllm/pull/74595)（beam search logprobs 输出数量/缺失，输出字段问题）；[NVIDIA/TensorRT-LLM #23959](https://github.com/NVIDIA/TensorRT-LLM/issues/23959) / [#23965](https://github.com/NVIDIA/TensorRT-LLM/issues/23965) / [#23976](https://github.com/NVIDIA/TensorRT-LLM/issues/23976) / [#23978](https://github.com/NVIDIA/TensorRT-LLM/issues/23978) / [#23979](https://github.com/NVIDIA/TensorRT-LLM/issues/23979) / [#23983](https://github.com/NVIDIA/TensorRT-LLM/issues/23983) / [#23985](https://github.com/NVIDIA/TensorRT-LLM/issues/23985) / [#23986](https://github.com/NVIDIA/TensorRT-LLM/issues/23986)（含新 #23985/#23986 的 signed int32 偏移溢出批，沿用 2026-12-14 留观；本轮新增修复 PR [#23977](https://github.com/NVIDIA/TensorRT-LLM/pull/23977) / [#23981](https://github.com/NVIDIA/TensorRT-LLM/pull/23981) / [#23982](https://github.com/NVIDIA/TensorRT-LLM/pull/23982) / [#23989](https://github.com/NVIDIA/TensorRT-LLM/pull/23989) / [#23997](https://github.com/NVIDIA/TensorRT-LLM/pull/23997) / [#23998](https://github.com/NVIDIA/TensorRT-LLM/pull/23998)）与 [vllm #74394](https://github.com/vllm-project/vllm/issues/74394) / [#74395](https://github.com/vllm-project/vllm/issues/74395) / [#74401](https://github.com/vllm-project/vllm/issues/74401) / [#74402](https://github.com/vllm-project/vllm/issues/74402)（修复 PR [#74404](https://github.com/vllm-project/vllm/pull/74404) / [#74465](https://github.com/vllm-project/vllm/pull/74465) / [#74480](https://github.com/vllm-project/vllm/pull/74480) / [#74485](https://github.com/vllm-project/vllm/pull/74485) / [#74490](https://github.com/vllm-project/vllm/pull/74490)，仍无任务级实测）沿用留观；[tt-metal #69716](https://github.com/tenstorrent/tt-metal/issues/69716)（binary_ng logaddexp 溢出/激活精度）、[#69790](https://github.com/tenstorrent/tt-metal/issues/69790)（Quasar pool2d 非 LLM）、[#69792](https://github.com/tenstorrent/tt-metal/issues/69792) / [#69831](https://github.com/tenstorrent/tt-metal/issues/69831) / [#69832](https://github.com/tenstorrent/tt-metal/issues/69832)（LLK unpack/pack 静态问题）、[#69842](https://github.com/tenstorrent/tt-metal/issues/69842) / [#69844](https://github.com/tenstorrent/tt-metal/issues/69844) / [#69851](https://github.com/tenstorrent/tt-metal/issues/69851) / [#69852](https://github.com/tenstorrent/tt-metal/issues/69852)（int32 -2^31、float→uint16 舍入、bf16 NaN 比较/min-max，成批审计待优先级评估；#69854/#69855 已收 `INF-2868`/`INF-2869`）。
- **R.17.3 拒收/契约外或 fail-loud（不占静默编号）：** [cann/ops-transformer #9940](https://gitcode.com/cann/ops-transformer/issues/9940)（QuantFlashAttn 清零用未绑定 UB 地址，设备异常 341/507015，fail-loud）、[cann/ops-nn #12906](https://gitcode.com/cann/ops-nn/issues/12906) / [#12907](https://gitcode.com/cann/ops-nn/issues/12907) / [#12908](https://gitcode.com/cann/ops-nn/issues/12908) / [#12885](https://gitcode.com/cann/ops-nn/issues/12885) / [#12824](https://gitcode.com/cann/ops-nn/issues/12824)（缺省 OPTIONAL 属性空指针，图失败）、[#12826](https://gitcode.com/cann/ops-nn/issues/12826)（Sort int64 超大 lastAxis 崩溃）、[#12861](https://gitcode.com/cann/ops-nn/issues/12861)（conv3dv2 AIC 挂死）、[#12864](https://gitcode.com/cann/ops-nn/issues/12864)（Index outputLength>INT32_MAX Vector exception）、[cann/ops-math #6184](https://gitcode.com/cann/ops-math/issues/6184)（CalculateMatmulWeightSize 2^63 SIGABRT）、[#6197](https://gitcode.com/cann/ops-math/issues/6197) / [#6198](https://gitcode.com/cann/ops-math/issues/6198) / [#6199](https://gitcode.com/cann/ops-math/issues/6199) / [#6200](https://gitcode.com/cann/ops-math/issues/6200) / [#6202](https://gitcode.com/cann/ops-math/issues/6202)（CoalesceSparse 非法 rank/越界 out/尾块越界读，契约外或设备异常）、[#6232](https://gitcode.com/cann/ops-math/issues/6232)（InplaceZero 非法步长 561103）、[#6240](https://gitcode.com/cann/ops-math/issues/6240)（FresnelSin 格式校验 EZ0017）、[cann/ops-nn #12868](https://gitcode.com/cann/ops-nn/issues/12868)（scatter_nd_update index==shape 契约外越界写，文档要求丢弃但输入非法）；[Ascend/pytorch #6885](https://gitcode.com/Ascend/pytorch/issues/6885)（flex_attention out_dtype 新签名导致 Inductor lowering 编译失败，fail-loud）、[#6884](https://gitcode.com/Ascend/pytorch/issues/6884)（HCCL_zero_copy 507899）、[#6896](https://gitcode.com/Ascend/pytorch/issues/6896)（FakeTensor 测试失败）；[Ascend/torchair #1138](https://gitcode.com/Ascend/torchair/issues/1138)（npugraph_ex 多流编译异常，fail-loud）；[vllm-ascend #26175](https://github.com/vllm-project/vllm-ascend/issues/26175)（Missing Core save block table AssertionError）、[#26330](https://github.com/vllm-project/vllm-ascend/issues/26330)（GatherV3 CheckIdxValue 越界崩溃）、[#26226](https://github.com/vllm-project/vllm-ascend/issues/26226)（GLM FP8 indexer 非本地层加载失败）；[mindspore #29900](https://gitcode.com/mindspore/mindspore/issues/29900)（MSAdapter torch.tensor 指定 NPU 仍返回 CPU，功能缺陷）；[vllm #74664](https://github.com/vllm-project/vllm/issues/74664)（TP2×PP4+DCP2+fp8 FlashMLA 启动 illegal memory access）、[#74659](https://github.com/vllm-project/vllm/issues/74659)（KV pool 外显存阶梯增长，性能/资源）；[sglang #58152](https://github.com/sgl-project/sglang/issues/58152) 等参数校验/CI 失败（沿用 R.16.4 分类）。
- 本轮 `catalog/blindspots.md` IB.13 追加监控/参考/测试盲区：`Ascend/msprobe #763`、`cann/ops-transformer #9905`、`cann/ops-transformer #9936`、`tenstorrent/tt-metal #69761`。

## R.18 2026-12-16 每日扫描的拒收/留观候选

- **R.18.1 训练域归口（不在本库新建 INF-*）：** [Ascend/op-plugin #888](https://gitcode.com/Ascend/op-plugin/issues/888)（FP16 全局平均池化 256×256 反向窗口除数 65536 溢出致梯度全 0，训练库 TRN-0962 已收）、[!6603](https://gitcode.com/Ascend/op-plugin/merge_requests/6603)（同类除法反向梯度清零修复）；[cann/ops-nn #12980](https://gitcode.com/cann/ops-nn/issues/12980)（CtcLossBackward targetLengths 全 0 时 out 未写入，纯训练损失反向）；[cann/ops-nn #12988](https://gitcode.com/cann/ops-nn/issues/12988)（MultilabelMarginLoss 重复标签时 isTarget 输出出现次数而非 0/1 掩码，训练损失算子）；[mindspore #29903](https://gitcode.com/mindspore/mindspore/issues/29903)（MSAdapter DTensor.clone 丢布局致分片动量存档丢片）、[#29907](https://gitcode.com/mindspore/mindspore/issues/29907)（梯度裁剪缺 foreach 分组致 FP32 系数偏差）、[#29908](https://gitcode.com/mindspore/mindspore/issues/29908)（缺 foreach 批量加法致 Muon 更新舍入偏差）：均为训练优化器/反向/损失路径，归 `training_error_review`。
- **R.18.2 并入既有条目/同机制证据（不占新号）：** [Ascend/pytorch #6900](https://gitcode.com/Ascend/pytorch/issues/6900)、[#6928](https://gitcode.com/Ascend/pytorch/issues/6928)、[!51840](https://gitcode.com/Ascend/pytorch/merge_requests/51840)、[!51887](https://gitcode.com/Ascend/pytorch/merge_requests/51887) → `INF-2553`（linearize 误改比较常量，index_select/row0 累加新实例）；[triton-ascend #3940](https://github.com/triton-lang/triton-ascend/issues/3940)、[PR #3946](https://github.com/triton-lang/triton-ascend/pull/3946) → `INF-2668`（libdevice.ldexp 上游根因）；[cann/ops-transformer #9961](https://gitcode.com/cann/ops-transformer/issues/9961) → `INF-2388`（ScatterPaKvCache Copy2Cache 偏移回绕）；[cann/ops-nn #13005](https://gitcode.com/cann/ops-nn/issues/13005) → `INF-2804`（ascend_quant_v2 310P 行切分对偶族）；[vllm-ascend #26431](https://github.com/vllm-project/vllm-ascend/issues/26431)、[PR #26432](https://github.com/vllm-project/vllm-ascend/pull/26432) → `INF-0520`（Mooncake 空 Mamba 状态块发布键）；[vllm-ascend #26576](https://github.com/vllm-project/vllm-ascend/issues/26576) → `INF-2200`（PP/DP rank 布局错排）；[tt-metal #69927](https://github.com/tenstorrent/tt-metal/issues/69927) → `INF-0244`（SDPA 带 mask 时 K tile padding 泄漏）；[tt-metal #69930](https://github.com/tenstorrent/tt-metal/issues/69930) → `INF-2238`（SDPA decode cur_pos 后 inf/NaN 残块）；[vllm #74844](https://github.com/vllm-project/vllm/issues/74844)、[PR #74855](https://github.com/vllm-project/vllm/pull/74855) → `INF-1006`（ParserEngine 非流式 deferred 正文丢失）；[op-plugin !6609](https://gitcode.com/Ascend/op-plugin/merge_requests/6609) → `INF-1473`（cumsum/前缀和 FP32 累加修复）；[op-plugin !6615](https://gitcode.com/Ascend/op-plugin/merge_requests/6615) → `INF-2190`（SDPA bool 全遮行修复）。
- **R.18.3 留观（根因/影响未闭合或本轮未写入）：** [vllm-ascend #26547](https://github.com/vllm-project/vllm-ascend/issues/26547)（Qwen4-35B-A3B eager 下乱码/重复输出，开 FULL_DECODE_ONLY cudagraph 正常；根因未定位）、[op-plugin !6619](https://gitcode.com/Ascend/op-plugin/merge_requests/6619)（ChunkGatedDeltaRule 参数 g/scale 顺序源码不符，修前行为未实测、原装库段错误）；[cann/ops-nn #13002](https://gitcode.com/cann/ops-nn/issues/13002)（IndexCopy 空 index 返回 0 但 outRef 未写，空 index 语义资料未明确）、[cann/ops-nn #12997](https://gitcode.com/cann/ops-nn/issues/12997)（aclnnLayerNorm 950 精度失败，缺机制/数值细节）、[cann/ops-nn #12994](https://gitcode.com/cann/ops-nn/issues/12994) / [#13011](https://gitcode.com/cann/ops-nn/issues/13011)（仅 mssanitizer 报 L1 越界读，输出正确性未证）；[cann/ops-transformer #9955](https://gitcode.com/cann/ops-transformer/issues/9955)（moe_gating_top_k sqrt-softplus 与组合算子 1 ULP 不逐 bit，无任务影响证据）、[#9973](https://gitcode.com/cann/ops-transformer/issues/9973)（MegaMhc 950 BF16 13/96 精度失败，缺数值幅度/根因细节，PR !19919 open）；[sglang #58649](https://github.com/sgl-project/sglang/issues/58649)（Hermes/Xing4 detector 非流式丢工具间/工具后文本）、[#58766](https://github.com/sgl-project/sglang/issues/58766)（stop_str 按配置顺序而非最早位置匹配，多 token 投机解码截断不一致）、[#58767](https://github.com/sgl-project/sglang/issues/58767)（encoding_dsv32 忽略 tool_call_id 按位置配对并行工具结果）、[#58769](https://github.com/sgl-project/sglang/issues/58769)（零参数工具调用省略 arguments 时流式解析永久卡住后续调用）；[huggingface/transformers #52171](https://github.com/huggingface/transformers/issues/52171)（revert_weight_conversion 只给拆分张量一部分时静默返回半张量）；[vllm #74837](https://github.com/vllm-project/vllm/issues/74837) / [#74858](https://github.com/vllm-project/vllm/issues/74858)（Native B12X NVFP4 重载替换 activation-scale/用 checkpoint-order W13）、[#74906](https://github.com/vllm-project/vllm/issues/74906)（compile_sizes 破坏 batch invariance）；[triton #13287](https://github.com/triton-lang/triton/issues/13287)（sm_89 float8 转换被捆绑 ptxas 12.9 误编译）、[tt-metal #69933](https://github.com/tenstorrent/tt-metal/issues/69933)（fast_reduce_nc bf16 累加 256 项高 14%）、[#69988](https://github.com/tenstorrent/tt-metal/issues/69988)（SFPI replay 重放被调用函数覆盖的槽位致 Asinh 零行）、[#69926](https://github.com/tenstorrent/tt-metal/issues/69926)（fp32+bf16 混合运算按 TF32 精度）：证据已读但本轮未写入，留待后续复核/专项。
- **R.18.4 拒收/契约外或 fail-loud（不占静默编号）：** [cann/ops-nn #12953](https://gitcode.com/cann/ops-nn/issues/12953)（RReluWithNoise training=false+空 noise 按资料应返回 161002，属参数校验缺失/契约外入参）、[cann/ops-nn #12987](https://gitcode.com/cann/ops-nn/issues/12987)（GatherV2 标量 self+index>1 违反文档「index 元素数必须为 1」，报告者自标 in-scope=no）、[#13015](https://gitcode.com/cann/ops-nn/issues/13015)（TopKTopPSampleV2 int64 属性按 int32 读 对合法小值低 32 位相同，主要是非法 ks_max 校验）、[#12933](https://gitcode.com/cann/ops-nn/issues/12933)（ConvDepthwise2d 非法 stride/padding 契约外入参）；[cann/ops-nn #12934](https://gitcode.com/cann/ops-nn/issues/12934) / [#13013](https://gitcode.com/cann/ops-nn/issues/13013)（2^32 平面数 tiling 返回 561103，fail-loud）、[cann/ops-transformer #9977](https://gitcode.com/cann/ops-transformer/issues/9977)（QLI v2 padding 行残值触发 QSLI 校验 507011，显式报错未证静默错值）、[#9975](https://gitcode.com/cann/ops-transformer/issues/9975)（A6 Combine 跨协议状态位冲突，NPU synchronize 507011 fail-loud）；[huggingface/transformers #52150](https://github.com/huggingface/transformers/issues/52150)（QuantoConfig 跳过 3D MoE 专家权重 81%~94%，权重保持未量化、输出正确性未证，属配置/资源语义）。
- 本轮 `catalog/blindspots.md` IB.14 追加测试/参考假绿盲区：`cann/ops-nn #12963`、`#12970`、`#12919`、`#12975`、`cann/ops-math #6260`。

## R.19 2026-12-17 每日扫描的拒收/留观候选

- **R.19.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-nn #13035](https://gitcode.com/cann/ops-nn/issues/13035)（aclnnThresholdBackward INT32 经 float32 比较 >2^24 错值，纯反向算子）、[#13044](https://gitcode.com/cann/ops-nn/issues/13044)（max_pool3d_grad_with_argmax 重复 argmax 坐标梯度未累加）、[#13073](https://gitcode.com/cann/ops-nn/issues/13073)（InplaceApplyAddSign 丢 NaN/相消精度，优化器更新核）、[#13177](https://gitcode.com/cann/ops-nn/issues/13177)（RepeatInterleaveGrad 大 shape int32 偏移截断）、[#13179](https://gitcode.com/cann/ops-nn/issues/13179)（FusedLinearCrossEntropyLossGrad 旧 tiling uint32 截断静默成功）；[Ascend/op-plugin !6632](https://gitcode.com/Ascend/op-plugin/merge_requests/6632)（embedding max_norm 缩放与 CPU 契约对齐，训练/加载路径待核），均归 `training_error_review`。
- **R.19.2 纯性能/配置语义（输出无损，不占静默编号）：** [vllm-ascend #26735](https://github.com/vllm-project/vllm-ascend/issues/26735)（PCP 输入 embedding 省略 prefix 时退化为 STANDARD，仅权重内存收益失效、输出正确）、[#26751](https://github.com/vllm-project/vllm-ascend/issues/26751)（routed expert capture 使 MoE rollout 延迟 +25%）、[vllm #75224](https://github.com/vllm-project/vllm/issues/75224)（KV offload drain 驱逐已复用前缀，丢缓存内容而非错输出）、[sglang #59144](https://github.com/sgl-project/sglang/issues/59144)（HiCache write_back 在 Mamba hybrid 下预取偏移错位致重算）。
- **R.19.3 留观（根因/影响未闭合或本轮未写）：** [vllm-ascend #26810](https://github.com/vllm-project/vllm-ascend/issues/26810)（共享前缀边界旧 draft KV 使选定样本 MTP 接受率降 18.89/17.78pp，但 64 prompt 总体仅 0.45pp，未证答案准确率损失）、[vllm #75335](https://github.com/vllm-project/vllm/issues/75335)（b12x+MTP 间歇错 token，已定位 hc_up_gate_mix_small_m 早触发与共享专家 aux stream 竞态并有规避，独立复现未闭合）、[cann/hcomm #1719](https://gitcode.com/cann/hcomm/issues/1719)（allgather 1B–16KiB RoCE 结果全错、2MiB 正常，根因未定位）、[cann/hcomm #1736](https://gitcode.com/cann/hcomm/issues/1736)（Python group 名内嵌 NUL 被截断，仅桩验证，非法入参路径）、[cann/ops-nn #13034](https://gitcode.com/cann/ops-nn/issues/13034)（QBMM 全量化大 K/非连续 group scale 错误，本轮未深读）、[#13066](https://gitcode.com/cann/ops-nn/issues/13066)（BNInferGrad 负方差应传播 NaN，边界语义）、[#13137](https://gitcode.com/cann/ops-nn/issues/13137)（AdaptiveAvgPool2d output_size≠(1,1) 精度不达标，缺机制细节）、[cann/ops-math #6275](https://gitcode.com/cann/ops-math/issues/6275)、[#6281](https://gitcode.com/cann/ops-math/issues/6281)（VarCorrection/VarMean 全等输入 correction>=N 返回 +inf 而非 NaN，极端边界）、[#6279](https://gitcode.com/cann/ops-math/issues/6279)（Dropout 概率 NaN 绕过校验，契约外）。
- **R.19.4 沿用既有判定/同机制：** [transformers #52171](https://github.com/huggingface/transformers/issues/52171) 沿用 2026-12-16 留观（本日无新证据）；[transformers #52175](https://github.com/huggingface/transformers/issues/52175)（TorchAoConfig 跳过 Mixtral 3D MoE 专家权重，显式 FqnToConfig 时 forward 抛 NotImplementedError）与 R.18.4 [transformers #52150](https://github.com/huggingface/transformers/issues/52150) 同属配置/资源语义 + fail-loud，不占静默编号。
- **R.19.5 并入既有条目（不占新号）：** [sglang #59142](https://github.com/sgl-project/sglang/issues/59142) → `INF-0810`（确定性模式 TP=4 8 通道仍非 batch-invariant，1 通道闭合的新证据）。
- **R.19.6 来源勘误：** `INF-0684` 来源 [TRT-LLM #16899](https://github.com/NVIDIA/TensorRT-LLM/issues/16899) 根因更正为 PCIe-only GPU 自定义 allreduce IPC 初始化失败（cudaErrorInvalidDevice 101），非 FP16/BF16 kernel 数值缺陷；报告者验证 PR #17034 回退 NCCL 有效，已记 note 并更新 fix，退役与否交审计。
- 本轮 `catalog/blindspots.md` IB.15 追加监控/诊断工具盲区：`Ascend/msprobe #766`、`#768`、`cann/ge #1124`、`#1125`。

## R.20 2026-12-18 每日扫描的拒收/留观候选

- **R.20.1 训练域归口（不在本库新建 INF-*）：** [Ascend/op-plugin #917](https://gitcode.com/Ascend/op-plugin/issues/917)（npu_fusion_attention pse 反向梯度全 0/未初始化/NaN，纯反向梯度）；[cann/ops-nn #13187](https://gitcode.com/cann/ops-nn/issues/13187)（AvgPool3DGrad 大张量索引溢出）、[#13196](https://gitcode.com/cann/ops-nn/issues/13196)（GRUBackward 长序列权重梯度累加舍入偏大）、[#13242](https://gitcode.com/cann/ops-nn/issues/13242)（clipped_swiglu_grad 入参校验）、[#13248](https://gitcode.com/cann/ops-nn/issues/13248)（aclnnChunkLoss 910B4 loss/maxOut/sumOut/dH 静默错，纯训练 loss 算子）、[#13263](https://gitcode.com/cann/ops-nn/issues/13263)（BCEWithLogitsBackward）、[#13264](https://gitcode.com/cann/ops-nn/issues/13264)（ConvolutionBackward）、[#13272](https://gitcode.com/cann/ops-nn/issues/13272)（L1LossBackward）、[#13276](https://gitcode.com/cann/ops-nn/issues/13276)（swiglu_group_quant_grad）、[#20832](https://gitcode.com/cann/ops-nn/issues/20832)（single_layer_lstm_grad BF16 packed）；[cann/ops-transformer #10112](https://gitcode.com/cann/ops-transformer/issues/10112)（NsaCompress 独立反向权重梯度）；[Ascend/op-plugin !6641](https://gitcode.com/Ascend/op-plugin/merge_requests/6641)（group_norm 仅 bias 反向后向分配）；均归 `training_error_review`。
- **R.20.2 并入既有条目/同机制证据（不占新号）：** [cann/ops-math #6354](https://gitcode.com/cann/ops-math/issues/6354) → `INF-2310`（IsClose 大整数转 fp32 判等，并新增 fp32 极值溢出 inf 判等）；[cann/ops-nn #13253](https://gitcode.com/cann/ops-nn/issues/13253) → `INF-2923`（InplaceThreshold INT32 >2^24 同机制）；[cann/ops-nn #13247](https://gitcode.com/cann/ops-nn/issues/13247) → `INF-2195`（FlatQuant fp16 中间精度，BF16 小值 scale=0/大值 +inf 整行归零）；[vllm-ascend #26885](https://github.com/vllm-project/vllm-ascend/pull/26885) / [#26886](https://github.com/vllm-project/vllm-ascend/pull/26886) → `INF-2831`（Kimi KDA FP32 record）；[cann/ops-nn !20813](https://gitcode.com/cann/ops-nn/merge_requests/20813) → `INF-2927`（group_norm/group_norm_silu Welford 尾块边界）；[flashinfer #11020](https://github.com/flashinfer-ai/flashinfer/pull/11020) → `INF-2908`；[transformers #52249](https://github.com/huggingface/transformers/pull/52249) → `INF-2909`；[transformers #52255](https://github.com/huggingface/transformers/pull/52255) → `INF-2904`；[vllm-ascend #26952](https://github.com/vllm-project/vllm-ascend/issues/26952) / [#26953](https://github.com/vllm-project/vllm-ascend/pull/26953) → `INF-2851`（get 结果校验）与 `INF-1393`（hybrid 多组加载失败不上报）。
- **R.20.3 纯性能/配置语义/预期精度/基准假象（输出无损或基准错，不占静默编号）：** [vllm-ascend #26735](https://github.com/vllm-project/vllm-ascend/issues/26735)（沿用 R.19.2；PR [#26915](https://github.com/vllm-project/vllm-ascend/pull/26915) 仅省 PCP 输入表显存）、[#27076](https://github.com/vllm-project/vllm-ascend/pull/27076)（DFlash capture cap 仅静默回退 eager）、[#27087](https://github.com/vllm-project/vllm-ascend/pull/27087)（仅 benchmark 接受率分母，推理路径不变，记 IB.16）、[Ascend/msprobe #1312](https://gitcode.com/Ascend/msprobe/merge_requests/1312)（ACLGraph NaN 采集性能）、[Ascend/pytorch #52050](https://gitcode.com/Ascend/pytorch/merge_requests/52050)（Event flag 位掩码使 elapsed_time 假 0，计时观测不影响输出）、[cann/hcomm #1746](https://gitcode.com/cann/hcomm/issues/1746)（socket 白名单累积性能劣化）、[Ascend/pytorch #7009](https://gitcode.com/Ascend/pytorch/issues/7009)（bf16 逐通道量化 1-LSB，CPU 同现）、[cann/ops-math #6350](https://gitcode.com/cann/ops-math/issues/6350)（Cumsum fp16 累加与 GPU 同精度一致）、[cann/ops-nn #13234](https://gitcode.com/cann/ops-nn/issues/13234)（AdaptiveAvgPool3d fp32 大值域溢出与 GPU 同态）、[#13236](https://gitcode.com/cann/ops-nn/issues/13236)（Addmm 基准把 HF32 重置为 fp32，记 IB.16）、[#13261](https://gitcode.com/cann/ops-nn/issues/13261)（Baddbmm HF32/fp16 累加精度基准）、[#13267](https://gitcode.com/cann/ops-nn/issues/13267)（GroupNorm 参照升 fp64 的 fp32 范围差）、[#13271](https://gitcode.com/cann/ops-nn/issues/13271) / [#13274](https://gitcode.com/cann/ops-nn/issues/13274)（fp16 累加停滞 GPU 同精度一致）、[#13273](https://gitcode.com/cann/ops-nn/issues/13273)（ScatterAdd fp16 满量程溢出位置符号，参考口径待核）。
- **R.20.4 显式崩溃/启动失败/挂起（fail-loud，不占静默编号）：** [cann/ops-math #6339](https://gitcode.com/cann/ops-math/issues/6339)（Diag SIMT UB 越界 507035）、[#6341](https://gitcode.com/cann/ops-math/issues/6341)（InplaceFillScalar UINT16/32/64 561103）、[#6347](https://gitcode.com/cann/ops-math/issues/6347)（Sinkhorn 窄列大行 507035）、[#6332](https://gitcode.com/cann/ops-math/issues/6332)（ConstantPadNd executor 不可重复 561000）、[#6334](https://gitcode.com/cann/ops-math/issues/6334)（Cat 静态链接缺符号）、[#6335](https://gitcode.com/cann/ops-math/issues/6335)（ReduceSum 561103）；[cann/ops-nn #13201](https://gitcode.com/cann/ops-nn/issues/13201)（IndexFillTensor 1048576 索引栈溢出崩溃）、[#13212](https://gitcode.com/cann/ops-nn/issues/13212)（IndexFillTensor executor 不可重复）、[#13224](https://gitcode.com/cann/ops-nn/issues/13224)（ConvolutionBackward 大 shape 561103）、[#13249](https://gitcode.com/cann/ops-nn/issues/13249)（AddRmsNormQuantV2 空输入 507057）、[#13254](https://gitcode.com/cann/ops-nn/issues/13254)（ForeachRoundOffNumber 非连续 roundMode ACLNN_FAILED）；[cann/ops-transformer #10092](https://gitcode.com/cann/ops-transformer/issues/10092)（非对称 SWA+learnable_sink L<=4 aivec 80）、[#10107](https://gitcode.com/cann/ops-transformer/issues/10107)（APACE barrierBuf 未初始化可能阻塞）、[#10111](https://gitcode.com/cann/ops-transformer/issues/10111)（BSASelectBlockMask 507015）、[#10113](https://gitcode.com/cann/ops-transformer/issues/10113)（MoeTokenPermuteWithEp 507057）、[#10103](https://gitcode.com/cann/ops-transformer/issues/10103)（flash_gdn_grad 入口缺 strategy 报错）、[#10104](https://gitcode.com/cann/ops-transformer/issues/10104)（负载均衡死循环）；[vllm-ascend #26948](https://github.com/vllm-project/vllm-ascend/issues/26948)（DP4×TP4+EP+dspark eager 首步确定性死锁，HCCL collective 数不一致）、[#26883](https://github.com/vllm-project/vllm-ascend/issues/26883) / [#26887](https://github.com/vllm-project/vllm-ascend/issues/26887)（RuntimeConfig 非法参数拒绝）、[#26920](https://github.com/vllm-project/vllm-ascend/issues/26920)（GLM-5.3 memcache 启动挂死）、[#26970](https://github.com/vllm-project/vllm-ascend/issues/26970)（1M token prefill DP 卡顿 480s）、[#27027](https://github.com/vllm-project/vllm-ascend/issues/27027)（Atlas 650 P 节点卡在 HIXL 注册）、[#26959](https://github.com/vllm-project/vllm-ascend/issues/26959)（MTP OOM）、[#27025](https://github.com/vllm-project/vllm-ascend/pull/27025)（Mamba block_size 启动断言）、[#26894](https://github.com/vllm-project/vllm-ascend/pull/26894)（FP16 GDN decode 被 BF16-only 算子 161002 拒绝）、[#26945](https://github.com/vllm-project/vllm-ascend/pull/26945)（PP 后段 Hash-MoE 启动失败）；[triton-lang/triton-ascend #3967](https://github.com/triton-lang/triton-ascend/issues/3967)（precompile 导出失败）、[#3972](https://github.com/triton-lang/triton-ascend/issues/3972)（A2 workspace abort）、[#3974](https://github.com/triton-lang/triton-ascend/issues/3974)（flip 编译失败）；[Ascend/torchair #1147](https://gitcode.com/Ascend/torchair/issues/1147) / [cann/ge #1134](https://gitcode.com/cann/ge/issues/1134)（A5 控核不足融合执行失败）；[cann/hccl #1194](https://gitcode.com/cann/hccl/issues/1194)（hccl4py 地址超指针宽度截断，GIGO/工具）；[Ascend/msmodelslim #823](https://gitcode.com/Ascend/msmodelslim/issues/823)（Step-5-Preview 量化 400 报错）。
- **R.20.5 契约外非法参数/文档/构建测试资产（GIGO 或非故障）：** [cann/ops-math #6325](https://gitcode.com/cann/ops-math/issues/6325)（Pow exponent 越界应返回 161002 却输出错值，非法入参）、[cann/ops-nn #13279](https://gitcode.com/cann/ops-nn/issues/13279) / [#13280](https://gitcode.com/cann/ops-nn/issues/13280) / [#13281](https://gitcode.com/cann/ops-nn/issues/13281) / [#13282](https://gitcode.com/cann/ops-nn/issues/13282) / [#13283](https://gitcode.com/cann/ops-nn/issues/13283) / [#13284](https://gitcode.com/cann/ops-nn/issues/13284) / [#13285](https://gitcode.com/cann/ops-nn/issues/13285)（NaN p/alpha/negativeSlope/maxNorm 等契约外参数校验缺失）、[#13200](https://gitcode.com/cann/ops-nn/issues/13200)（IndexFill 空 self 跳过校验）、[#13221](https://gitcode.com/cann/ops-nn/issues/13221)（DeformableConv2dBackward Hout=0 非法几何被接受）；文档/示例成批：[cann/ops-math #6323](https://gitcode.com/cann/ops-math/issues/6323)、[#6327](https://gitcode.com/cann/ops-math/issues/6327)、[#6329](https://gitcode.com/cann/ops-math/issues/6329)、[#6333](https://gitcode.com/cann/ops-math/issues/6333)、[#6340](https://gitcode.com/cann/ops-math/issues/6340)、[#6343](https://gitcode.com/cann/ops-math/issues/6343)、[#6348](https://gitcode.com/cann/ops-math/issues/6348)、[#6358](https://gitcode.com/cann/ops-math/issues/6358)；[cann/ops-nn #13194](https://gitcode.com/cann/ops-nn/issues/13194)、[#13202](https://gitcode.com/cann/ops-nn/issues/13202)、[#13213](https://gitcode.com/cann/ops-nn/issues/13213)、[#13219](https://gitcode.com/cann/ops-nn/issues/13219)、[#13240](https://gitcode.com/cann/ops-nn/issues/13240)、[#13251](https://gitcode.com/cann/ops-nn/issues/13251)、[#13252](https://gitcode.com/cann/ops-nn/issues/13252)、[#13259](https://gitcode.com/cann/ops-nn/issues/13259)；[cann/runtime #2117](https://gitcode.com/cann/runtime/issues/2117)、[#2116](https://gitcode.com/cann/runtime/issues/2116)（脚本 fail-open/假绿）；[cann/hcomm #1737](https://gitcode.com/cann/hcomm/issues/1737)（pre_smoke 假绿）、[#1742](https://gitcode.com/cann/hcomm/issues/1742)、[#1743](https://gitcode.com/cann/hcomm/issues/1743)、[#1738](https://gitcode.com/cann/hcomm/issues/1738)-[#1745](https://gitcode.com/cann/hcomm/issues/1745) 中需求/检视/性能项不占号。
- **R.20.6 留观（根因/影响未闭合、仅静态/仿真或未深读）：** [cann/ops-math #6336](https://gitcode.com/cann/ops-math/issues/6336) / [#6337](https://gitcode.com/cann/ops-math/issues/6337)（Log/Exp host tiling 属性误判，仅源码模拟未上板）、[#6338](https://gitcode.com/cann/ops-math/issues/6338)（Im2col 非连续 out 仅 mssanitizer 告警，384 输出值正确）、[#9667](https://gitcode.com/cann/ops-math/merge_requests/9667)（TopKV2 超大 shape UB 越界修复，沿用 R.17.2 #6229 留观）、[#9671](https://gitcode.com/cann/ops-math/pull/9671) / [#9675](https://gitcode.com/cann/ops-math/pull/9675)（旧 issue #6074 的 AICPU Round/Equal 修复，本轮未展开）；[cann/ops-nn #13206](https://gitcode.com/cann/ops-nn/issues/13206)（MaxPool3DWithArgmaxV2 偶现精度，正文仅标题）、[#13192](https://gitcode.com/cann/ops-nn/issues/13192)（ScatterNd SIMT 32 位快除，仅算术探针；修复 PR [#20802](https://gitcode.com/cann/ops-nn/merge_requests/20802)/[#20803](https://gitcode.com/cann/ops-nn/merge_requests/20803) merged）、[#13232](https://gitcode.com/cann/ops-nn/issues/13232)（scatterNdUpdate uintDiv 大被除数）、[#20833](https://gitcode.com/cann/ops-nn/merge_requests/20833)（MaxPoolWithArgmax SIMT 网格回绕/超大 shape）、[#20962](https://gitcode.com/cann/ops-nn/merge_requests/20962)（conv2d_v2 L1 越界读，仅 memcheck 输出正确）、[#20995](https://gitcode.com/cann/ops-nn/merge_requests/20995)（masked_softmax 超大 batch uint32 偏移回绕）、[#20837](https://gitcode.com/cann/ops-nn/merge_requests/20837)（foreach acos 近 +1，旧 issue #12831 修复）、[#20801](https://gitcode.com/cann/ops-nn/merge_requests/20801)（MaxPool grad/AvgPool 大 shape，旧 #13136）、[#20830](https://gitcode.com/cann/ops-nn/merge_requests/20830)（foreach/LSTM 整数溢出，源码静态核查）、[#20810](https://gitcode.com/cann/ops-nn/merge_requests/20810) / [#20811](https://gitcode.com/cann/ops-nn/merge_requests/20811)（RmsNorm 精确除法/MaxPoolV3 旧 issue 回移修复）；[cann/ops-transformer #10086](https://gitcode.com/cann/ops-transformer/issues/10086)（SMLA batch 一致性，正文仅标题）、[#10100](https://gitcode.com/cann/ops-transformer/issues/10100)（960DT HiF4 prefill LSE=0，正文仅标题；PR !20100 merged）、[#10098](https://gitcode.com/cann/ops-transformer/issues/10098)（三方精度超差，信息不足）；[cann/hccl #1205](https://gitcode.com/cann/hccl/issues/1205)（AllReduce OmniPipe 尾分片偏移，仅 CPU 仿真未上板）；[vllm-ascend #26944](https://github.com/vllm-project/vllm-ascend/pull/26944)（DSpark V2 capture/stale SWA index，仅 v0.27.1rc 单测）、[#27046](https://github.com/vllm-project/vllm-ascend/issues/27046)（DeepSeek-V4.1-Flash-1214 model-side 短提示乱码，社区分析未官方确认/Ascend 未复现）；[vllm #75667](https://github.com/vllm-project/vllm/pull/75667)（Mamba prefix-cache split 对齐）、[#75597](https://github.com/vllm-project/vllm/pull/75597)（spec decode 空 residual 丢 draft token）、[#75678](https://github.com/vllm-project/vllm/pull/75678)（KV offload in-flight hash 变化）；[sglang #59348](https://github.com/sgl-project/sglang/pull/59348)（per-expert static scale 索引 expert_id，当前生产调用方先归约成单值）、[mindspore #29936](https://atomgit.com/mindspore/mindspore/issues/29936)（digamma 1e-100 CPU extreme float64）。
- 本轮 `catalog/blindspots.md` IB.16 追加监控/参考/测试盲区：[Ascend/msprobe #769](https://gitcode.com/Ascend/msprobe/issues/769)、[Ascend/mssanitizer #561](https://gitcode.com/Ascend/mssanitizer/merge_requests/561)、[cann/ops-nn #13236](https://gitcode.com/cann/ops-nn/issues/13236)、[vllm-ascend #27087](https://github.com/vllm-project/vllm-ascend/pull/27087)。


## R.21 2026-12-19 每日扫描的拒收/留观候选

- **R.21.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-math #6363](https://gitcode.com/cann/ops-math/issues/6363)（aclnnCdistBackward arch22 极小次正规距离下 DivHighPrec 溢出 NaN、p=2 加 1e-38 致梯度衰减 87%~99.99%，纯反向梯度）；[cann/ops-nn #13288](https://gitcode.com/cann/ops-nn/issues/13288) 与 [PR !21042](https://gitcode.com/cann/ops-nn/merge_requests/21042)（ThresholdBackward arch22 FP16 threshold 窄化为 half 致边界梯度丢零）；[cann/ops-nn !21061](https://gitcode.com/cann/ops-nn/merge_requests/21061)（prelu_backward 空 batch 留脏 gradWeight）；[!21045](https://gitcode.com/cann/ops-nn/merge_requests/21045)（InplaceApplyAddSign float32 乘加相消精度）、[#13303](https://gitcode.com/cann/ops-nn/issues/13303)（同算子重测）；[!21065](https://gitcode.com/cann/ops-nn/merge_requests/21065)（InplaceApplyAdaMax 计算序）；[!21089](https://gitcode.com/cann/ops-nn/merge_requests/21089)（mse_loss_grad_v2 缺省 reduction 属性）、[!21092](https://gitcode.com/cann/ops-nn/merge_requests/21092)（avg_pool3d_grad 缺省属性）、[!21093](https://gitcode.com/cann/ops-nn/merge_requests/21093)（embedding_dense_grad_v2 缺省属性）、[!21033](https://gitcode.com/cann/ops-nn/merge_requests/21033)（RepeatInterleaveGrad 可选 axis 缺失崩溃）；[Ascend/op-plugin !6645](https://gitcode.com/Ascend/op-plugin/merge_requests/6645)（GroupNorm 反向未传 weight 的 grad_beta 分配）；均归 `training_error_review`。
- **R.21.2 并入既有条目/同机制证据（不占新号）：** [vllm-ascend #27222](https://github.com/vllm-project/vllm-ascend/issues/27222) 与 [PR #27224](https://github.com/vllm-project/vllm-ascend/pull/27224) → `INF-2683`（K-only LoRA eager/ACLGraph 分歧；非 2 次幂 scale 1.5 下差 0.065156，PR 对齐 BF16 舍入链）；[vllm #75854](https://github.com/vllm-project/vllm/pull/75854)（Fixes #62969）→ `INF-2150`（EVS 剪枝视频 chunk 内 M-RoPE 位置错位，补修复 PR）；[cann/ops-nn !21055](https://gitcode.com/cann/ops-nn/merge_requests/21055)（closed）之一的 RefreshCache 尾块地址修复对应 `INF-2763`，活跃替代 PR 为 [!21056](https://gitcode.com/cann/ops-nn/merge_requests/21056)（分拆收录 `INF-2984`）；[cann/hccl #1205](https://gitcode.com/cann/hccl/issues/1205) 原 R.20.6 留观，本轮随 [PR !5014](https://gitcode.com/cann/hccl/merge_requests/5014) 根因/修复证据收录 `INF-2982`。
- **R.21.3 纯性能/配置语义/预期精度（输出无损或仅性能/接受率，不占静默编号）：** [vllm-ascend !27183](https://github.com/vllm-project/vllm-ascend/pull/27183)（HY4 expanded-window prefill 仅放宽页大小门限，回退路径输出不变）、[!27215](https://github.com/vllm-project/vllm-ascend/pull/27215)（triton_rms_kernel 尾 tile 重复写相同值，无用户可见变化）、[!27248](https://github.com/vllm-project/vllm-ascend/pull/27248)（npugraph_ex 静态核编译冻结，仅 32~36s 生成停顿/性能）、[!27239](https://github.com/vllm-project/vllm-ascend/pull/27239)（slice_scatter 重内联减分配，性能）；[vllm #75717](https://github.com/vllm-project/vllm/issues/75717) 与 [PR #75718](https://github.com/vllm-project/vllm/pull/75718)（Mistral 5 MTP shortcut MoE 残差别名使接受率降，draft 经 verify，输出不变）；[vllm-ascend #27146](https://github.com/vllm-project/vllm-ascend/issues/27146) / [PR #27147](https://github.com/vllm-project/vllm-ascend/pull/27147)（GLM 视频 max_frame_count_dynamic 被忽略，输入配置语义、未测任务精度）、[#27148](https://github.com/vllm-project/vllm-ascend/issues/27148) / [PR #27149](https://github.com/vllm-project/vllm-ascend/pull/27149)（视频 profiling token 估小，容量/调度语义）；[sglang #59632](https://github.com/sgl-project/sglang/issues/59632) / [PR #59638](https://github.com/sgl-project/sglang/pull/59638)（batch_invariant Triton GEMM 未尊重 allow_tf32=False，精度策略）；[triton-ascend #3977](https://github.com/triton-lang/triton-ascend/issues/3977) / [PR #3976](https://github.com/triton-lang/triton-ascend/pull/3976)（block batching JIT 复用，性能）。
- **R.21.4 显式崩溃/启动失败/挂起/报错（fail-loud，不占静默编号）：** [vllm-ascend #27139](https://github.com/vllm-project/vllm-ascend/issues/27139) / [PR #27140](https://github.com/vllm-project/vllm-ascend/pull/27140)（native offload 在 interleaved K/V 启动报 ValueError）；[#27152](https://github.com/vllm-project/vllm-ascend/issues/27152) / [!27153](https://github.com/vllm-project/vllm-ascend/pull/27153)（MemCache 读租约 RuntimeError）；[#27154](https://github.com/vllm-project/vllm-ascend/issues/27154) / [!27155](https://github.com/vllm-project/vllm-ascend/pull/27155)（MemFabric unregister 清理失败）；[!27238](https://github.com/vllm-project/vllm-ascend/pull/27238)（Qwen4 MTP+ReplaySSM 启动 ValueError）；[!27225](https://github.com/vllm-project/vllm-ascend/pull/27225)（Qwen4 DFlash layout 启动 ValueError）；[!27197](https://github.com/vllm-project/vllm-ascend/pull/27197)（minimax_m3_index_topk 预分配 out 时 RuntimeError）；[!27206](https://github.com/vllm-project/vllm-ascend/pull/27206) / [!27207](https://github.com/vllm-project/vllm-ascend/pull/27207)（PP 池化 KV layout 变更后启动 OOM，是否因果未证）；[!27116](https://github.com/vllm-project/vllm-ascend/pull/27116) / [!27117](https://github.com/vllm-project/vllm-ascend/pull/27117)（V2 warmup OOM 后 KV connector 保持 disabled，首请求 RuntimeError）；[!27175](https://github.com/vllm-project/vllm-ascend/pull/27175)（MegaMoe KFC 资源冲突 HcclAllocComResourceByTiling 报错）；[#27144](https://github.com/vllm-project/vllm-ascend/issues/27144) / [!27145](https://github.com/vllm-project/vllm-ascend/pull/27145)（GLM processor 配置在 Hub snapshot 下 FileNotFoundError）；[#27223](https://github.com/vllm-project/vllm-ascend/pull/27223)（DeepEP 拓扑 probe SIGABRT，回退 UVA）；[cann/ops-math #6373](https://gitcode.com/cann/ops-math/issues/6373)（ViewCopy 非连续 FP4/E8M0/INT4 输出触发 AICPU 100000/507018）；[cann/ops-nn #13286](https://gitcode.com/cann/ops-nn/issues/13286)（aclnnIndex indices 数超 self 维数触发 507057/507035）；[cann/runtime #2119](https://gitcode.com/cann/runtime/issues/2119)（ASCEND_LOG_PRINT_TO_STDOUT 概率死锁）；[cann/hcomm #1749](https://gitcode.com/cann/hcomm/issues/1749)（512p 拉取偶发 getifaddrs 报错）；[sglang #59601](https://github.com/sgl-project/sglang/issues/59601)（arm64 无 NUMA 时 SIGSEGV）、[#59670](https://github.com/sgl-project/sglang/issues/59670)（Hybrid-SWA KV pool 未计 dcp-size 启动 OOM）、[#59733](https://github.com/sgl-project/sglang/issues/59733)（GPT-OSS Triton DCP 断言）；[vllm #75739](https://github.com/vllm-project/vllm/issues/75739) / [#75740](https://github.com/vllm-project/vllm/issues/75740) / [#75741](https://github.com/vllm-project/vllm/issues/75741)（空输入 CUDA kernel 污染 stream 报 cudaErrorInvalidValue）；[#75732](https://github.com/vllm-project/vllm/issues/75732) / [#75733](https://github.com/vllm-project/vllm/pull/75733)（weight cache 重启 `.item()` RuntimeError）；[#75860](https://github.com/vllm-project/vllm/issues/75860)（Gemma4 量化 q/k 加载报错）、[#75864](https://github.com/vllm-project/vllm/issues/75864)（adaptive verify 启动 crash）。
- **R.21.5 契约外非法参数/文档/构建测试资产（GIGO 或非故障）：** [cann/ops-math #6372](https://gitcode.com/cann/ops-math/issues/6372) / [PR !9705](https://gitcode.com/cann/ops-math/merge_requests/9705)（aclnnHistc RegBase 对 uint64>INT64_MAX、超 float 值域 double、复数标量校验缺失，属契约外标量入参）；[cann/ops-nn #13307](https://gitcode.com/cann/ops-nn/issues/13307) / [PR !21084](https://gitcode.com/cann/ops-nn/merge_requests/21084)（RmsNormQuantV2/V3 scales1 多行/过短非法形状被放行，属形状契约校验）；[#13298](https://gitcode.com/cann/ops-nn/issues/13298) / [!21064](https://gitcode.com/cann/ops-nn/merge_requests/21064)（apply_adamax 未拦 NaN/Inf 标量超参，GIGO 且优化器路径）；[#13300](https://gitcode.com/cann/ops-nn/issues/13300) / [!21069](https://gitcode.com/cann/ops-nn/merge_requests/21069)（QuantMatmul shape 超限校验不一致）；[cann/ops-transformer #10122](https://gitcode.com/cann/ops-transformer/issues/10122) / [PR !20206](https://gitcode.com/cann/ops-transformer/merge_requests/20206)（moe_distribute_combine_v2 空 expandXDesc/epsilon 校验，非法输入路径）；[cann/hccl #1207](https://gitcode.com/cann/hccl/issues/1207)（IsAllDigit/字符串转数尾部非法字符，配置解析 GIGO）；[cann/hcomm #1754](https://gitcode.com/cann/hcomm/issues/1754) / [!7942](https://gitcode.com/cann/hcomm/merge_requests/7942)（hcomm4py 句柄超指针位宽，GIGO）；[Ascend/pytorch !52097](https://gitcode.com/Ascend/pytorch/merge_requests/52097)（sub/add 非连续输入输出 stride 与 meta 不一致，值正确、元数据契约）；[cann/ops-transformer !20223](https://gitcode.com/cann/ops-transformer/merge_requests/20223)（flash_attention_score tiling bool/graphStatus 混淆，空输出/校验路径）；[cann/runtime #2120](https://gitcode.com/cann/runtime/issues/2120)（msprof 目录权限失败仍 exit 0 无 profile）、[#2118](https://gitcode.com/cann/runtime/issues/2118)（install_deps 退出码恒 0）、[#2127](https://gitcode.com/cann/runtime/issues/2127)（gcc16 静默链旧缓存）；[cann/hcomm #1747](https://gitcode.com/cann/hcomm/issues/1747) / [!7931](https://gitcode.com/cann/hcomm/merge_requests/7931)（--cb_test_verify 假绿）、[#1755](https://gitcode.com/cann/hcomm/issues/1755) / [!7943](https://gitcode.com/cann/hcomm/merge_requests/7943)（ver_check 缺失 version.info 仍返回 0）；[Ascend/pytorch #7035](https://gitcode.com/Ascend/pytorch/issues/7035)（版本装饰器整文件过滤漏跑用例）；[cann/ops-nn #13306](https://gitcode.com/cann/ops-nn/issues/13306)（竞测平台只派 1 核，评测环境问题）；docs/示例/构建类条目（cann/ge #1135-#1142、[#7047](https://gitcode.com/cann/ge/merge_requests/7047)、[#7048](https://gitcode.com/cann/ge/merge_requests/7048)，cann/ops-math #6367/#6369/#6371/#9694-#9712 中 docs 与示例，cann/ops-nn #13287/#13293/#13295-#13297/#13304/#21038/#21060/#21067/#21083/#21085，cann/ops-transformer #10115/#10116/#10117/#10118/#10124-#10126/#20184-#20192/#20197/#20203/#20217/#20222，cann/runtime #2118/#2126 等）无计算故障证据，不占编号。
- **R.21.6 留观（根因/影响未闭合、仅静态或本轮未深读）：** [Ascend/pytorch #7032](https://gitcode.com/Ascend/pytorch/issues/7032)（Ascend 950 Flex Attention 短序列解码双流并发偶发 NaN，SPLIT_KV=16，根因未定位）；[sglang #59561](https://github.com/sgl-project/sglang/issues/59561)（Phi-3-mini MI300X aiter 后端输出不连贯 GSM8K 0.004，triton 0.884，根因未定位）；[sglang #59546](https://github.com/sgl-project/sglang/issues/59546) / [PR #59552](https://github.com/sgl-project/sglang/pull/59552)（RMSNorm.forward_cuda 忽略 fp32_residual，契约失效但缺任务精度影响）；[sglang #59608](https://github.com/sgl-project/sglang/pull/59608)（compressed-tensors 块 scale 按全局 block size 加载，加载期形状/OOB 未证静默）；[vllm-ascend #27126](https://github.com/vllm-project/vllm-ascend/issues/27126) / [!27127](https://github.com/vllm-project/vllm-ascend/pull/27127)（draft 继承 target aux output 配置，未复现 NPU 启动失败）；[vllm #75786](https://github.com/vllm-project/vllm/issues/75786)（FP8 LoRA blockwise b_scale 在 N 非 BLOCK_N 倍数时越界读，本轮已收同文件另两条，留待合并评估）；[NVIDIA/TensorRT-LLM #24329](https://github.com/NVIDIA/TensorRT-LLM/pull/24329)（GVR V2 top-K 对抗分布加固，未给静默错值量化）；[#24344](https://github.com/NVIDIA/TensorRT-LLM/pull/24344) / [#24345](https://github.com/NVIDIA/TensorRT-LLM/pull/24345)（DeepGEMM MoE/NVFP4 int32 偏移改 int64，仅超 2^31 元素缓冲区）；[sglang #59511](https://github.com/sgl-project/sglang/issues/59511) / [#59512](https://github.com/sgl-project/sglang/pull/59512)（PD decode sampler KV 预留为 0，容量/启动估计）；[sglang #59652](https://github.com/sgl-project/sglang/issues/59652)（UNO 投机 per-request seed 失效，未深读）；[sglang #59637](https://github.com/sgl-project/sglang/pull/59637)（提示已闭合 thinking 时 grammar 未应用，输出解析未深读）；[tt-metal #70547](https://github.com/tenstorrent/tt-metal/issues/70547)（from_torch bfloat8_b/bfloat4_b 分片来源双重舍入，已闭）、[#70555](https://github.com/tenstorrent/tt-metal/issues/70555)（fill bf16 截断）、[#70556](https://github.com/tenstorrent/tt-metal/issues/70556)（clone bf16 截断）、[#70558](https://github.com/tenstorrent/tt-metal/issues/70558)（conv2d DRAM 高度切片错值，传统 CV 算子不进本库）留待后续评估；[vllm #75889](https://github.com/vllm-project/vllm/pull/75889)（granite tool parser 流式重复解析，未深读）；其余窗口内 1,735 条 delta / 493 条新建 NPU 候选与 623 条 GitHub 新建候选中标题级判为 docs/CI/perf/feature/视觉/重复者未逐条记录，见日报未覆盖范围。
- **R.21.7 沿用既有判定/负结果：** [cann/ops-nn #13301](https://gitcode.com/cann/ops-nn/issues/13301) / [#13302](https://gitcode.com/cann/ops-nn/issues/13302)（AddRmsNorm/rms_norm golden FP32 边界语义与 Promote 偏差，测试参考侧）、[cann/runtime #2124](https://gitcode.com/cann/runtime/issues/2124)（adump ≥4GB 截断）、[cann/hcomm #1748](https://gitcode.com/cann/hcomm/issues/1748)（日志级别不一致）等作为测试/观测/日志问题记入盲区或不占号；窗口内 `vllm-ascend` docs 批量 PR（#27129-#27162、#27176-#27218 中 doc 类）、`sglang` CI/refactor、`tt-metal` LLK perf infra 批（#70517-#70593 中 perf/LLK）均不占故障编号。

## R.22 2026-12-20 每日扫描的拒收/留观候选

- **R.22.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-nn #13346](https://gitcode.com/cann/ops-nn/issues/13346) / [!21140](https://gitcode.com/cann/ops-nn/merge_requests/21140)（huber_loss_grad 非 256B 对齐 UB 溢出/缺 PIPE_V 屏障/未校验 delta，纯训练 loss 梯度）；[#13345](https://gitcode.com/cann/ops-nn/issues/13345)（kl_div_loss_grad TQue 深度/屏障/32 位偏移）；[#13336](https://gitcode.com/cann/ops-nn/issues/13336)（DeepNormGrad 缺 6 类同步）；[#13338](https://gitcode.com/cann/ops-nn/issues/13338) / [!21130](https://gitcode.com/cann/ops-nn/merge_requests/21130)（ForeachNonFiniteCheckAndUnscale 冒险与 DCache 刷回，优化器/梯度缩放）；[#13310](https://gitcode.com/cann/ops-nn/issues/13310) / [!21094](https://gitcode.com/cann/ops-nn/merge_requests/21094)（GeGluGradV2 回归/UT 比对，纯反向）；[cann/ops-transformer #10128](https://gitcode.com/cann/ops-transformer/issues/10128) / [!20229](https://gitcode.com/cann/ops-transformer/merge_requests/20229) / [!20230](https://gitcode.com/cann/ops-transformer/merge_requests/20230)（LightningIndexerKLLoss 空 shape host 除零与秩校验，纯训练 loss 算子）；[mindspore #29968](https://atomgit.com/mindspore/mindspore/issues/29968)-[#29982](https://atomgit.com/mindspore/mindspore/issues/29982) 中 mint._foreach/梯度/优化器/稀疏 Tensor 等特征与反向批（[#29979](https://atomgit.com/mindspore/mindspore/issues/29979)、[#29977](https://atomgit.com/mindspore/mindspore/issues/29977)、[#29975](https://atomgit.com/mindspore/mindspore/issues/29975)、[#29976](https://atomgit.com/mindspore/mindspore/issues/29976)、[#29987](https://atomgit.com/mindspore/mindspore/issues/29987)、[#29989](https://atomgit.com/mindspore/mindspore/issues/29989)、[#29992](https://atomgit.com/mindspore/mindspore/issues/29992)、[#29993](https://atomgit.com/mindspore/mindspore/issues/29993) 等）；[tt-metal #70625](https://github.com/tenstorrent/tt-metal/pull/70625) / [#70626](https://github.com/tenstorrent/tt-metal/pull/70626)（GRPO）、[#70644](https://github.com/tenstorrent/tt-metal/pull/70644)（Qwen3 embedding 梯度）、[#70718](https://github.com/tenstorrent/tt-metal/pull/70718)（prod_bw 梯度）归 `training_error_review`。
- **R.22.2 并入既有条目/补证据（不占新号）：** [vllm #76045](https://github.com/vllm-project/vllm/pull/76045) → `INF-2752`（TRITON_ATTN 滑窗 V scale 掩码修复）；[vllm #76029](https://github.com/vllm-project/vllm/pull/76029) → `INF-3007`（E8M0 端点 0x00/0xFF 解码，vLLM 同机制）；[vllm #75938](https://github.com/vllm-project/vllm/pull/75938) → `INF-3001`（FP8 LoRA 1D a_scale 被当标量，修复 PR）。
- **R.22.3 纯性能/配置语义/基准假象（输出无损或基准错，不占静默编号）：** [vllm #75906](https://github.com/vllm-project/vllm/pull/75906)（Mamba prompt state LRU 仅减少重算）；[#76050](https://github.com/vllm-project/vllm/pull/76050)（非整除 padded page 显存浪费）；[#76060](https://github.com/vllm-project/vllm/issues/76060)（use-replayssm 串行，性能）；[#75939](https://github.com/vllm-project/vllm/issues/75939)（dummy load 种子 1234 影响 dummy/benchmark 权重）；[#75962](https://github.com/vllm-project/vllm/pull/75962)（测试参考 UE8M0 floor）；[sglang #59838](https://github.com/sgl-project/sglang/issues/59838)（stop_regex 窗口性能）、[#59842](https://github.com/sgl-project/sglang/pull/59842)（GDN beta 精度策略，留观）、[#59947](https://github.com/sgl-project/sglang/pull/59947)（fa3 默认后端）、[#59832](https://github.com/sgl-project/sglang/issues/59832)（fa3+fp8_e5m2 回退）；[vllm-ascend #27284](https://github.com/vllm-project/vllm-ascend/issues/27284)（MRV2/MRV1 种子输出对比，top-5 相同、logprob 差 2e-6，无故障证据）、[#27322](https://github.com/vllm-project/vllm-ascend/issues/27322)（W4A8 性能对比）、[#27288](https://github.com/vllm-project/vllm-ascend/issues/27288) / [#27296](https://github.com/vllm-project/vllm-ascend/pull/27296)（DP padding TTFT）、[#27303](https://github.com/vllm-project/vllm-ascend/pull/27303)（Mooncake DONE 阻塞）、[#27258](https://github.com/vllm-project/vllm-ascend/pull/27258)（AscendStore 启动）、[#27309](https://github.com/vllm-project/vllm-ascend/pull/27309)（未调度异步 load 跳过 save）、[#27256](https://github.com/vllm-project/vllm-ascend/pull/27256) / [#27255](https://github.com/vllm-project/vllm-ascend/pull/27255)（QoS 默认）、[#27287](https://github.com/vllm-project/vllm-ascend/pull/27287)（PD prefix affinity）、[#27290](https://github.com/vllm-project/vllm-ascend/pull/27290)（proxy active_tokens 计数）、[#27320](https://github.com/vllm-project/vllm-ascend/pull/27320)（warmup batch OOM）、[#27298](https://github.com/vllm-project/vllm-ascend/pull/27298)（A6 scaffold）、[#27295](https://github.com/vllm-project/vllm-ascend/pull/27295)（compressed-tensors 310P）、[#27306](https://github.com/vllm-project/vllm-ascend/pull/27306)（MXFP4 专家 GMM）；[Ascend/torchair #1148](https://gitcode.com/Ascend/torchair/issues/1148) / [!4342](https://gitcode.com/Ascend/torchair/merge_requests/4342)（static kernel cache hash 与路径，仅重编译/缓存命中）；[cann/ops-nn #13340](https://gitcode.com/cann/ops-nn/issues/13340) / [#13341](https://gitcode.com/cann/ops-nn/issues/13341) / [!21122](https://gitcode.com/cann/ops-nn/merge_requests/21122) / [!21123](https://gitcode.com/cann/ops-nn/merge_requests/21123)（TransQuantParamV2/CrossV2 性能优化）；[Ascend/msmodelslim !1359](https://gitcode.com/Ascend/msmodelslim/merge_requests/1359)（step5 示例/命名）。
- **R.22.4 显式崩溃/启动失败/挂起/报错（fail-loud，不占静默编号）：** [cann/ops-math #6385](https://gitcode.com/cann/ops-math/issues/6385)（cross 空张量 SIGFPE、TQue/屏障；崩溃为主，留观）；[#6375](https://gitcode.com/cann/ops-math/issues/6375) / [!9717](https://gitcode.com/cann/ops-math/merge_requests/9717)（ReduceSumV2 非法 axes 契约，GIGO）、[#6376](https://gitcode.com/cann/ops-math/issues/6376)（Dropout NaN prob 绕过校验，GIGO）、[#6377](https://gitcode.com/cann/ops-math/issues/6377) / [!9721](https://gitcode.com/cann/ops-math/merge_requests/9721)（ReduceMean/Prod infershape 合法输入失败）；[cann/ops-nn #13329](https://gitcode.com/cann/ops-nn/issues/13329)（Gather l0op::Slice 越界读 offsets 致间歇 SIGABRT）、[#13343](https://gitcode.com/cann/ops-nn/issues/13343) / [!21134](https://gitcode.com/cann/ops-nn/merge_requests/21134)（MaxPool InferShape 忽略 DivRtn，非法 strides 返回非法 shape）、[#13344](https://gitcode.com/cann/ops-nn/issues/13344)（SwiGluQuant platformInfo 空指针崩溃）、[#13339](https://gitcode.com/cann/ops-nn/issues/13339)（Scatter 丢弃失败返回值，仅错误路径，留观）、[#13328](https://gitcode.com/cann/ops-nn/issues/13328) / [!21115](https://gitcode.com/cann/ops-nn/merge_requests/21115) / [!21131](https://gitcode.com/cann/ops-nn/merge_requests/21131)（Embedding 25 维 indices 输出 rank 26，GIGO）、[#13320](https://gitcode.com/cann/ops-nn/issues/13320) / [!21096](https://gitcode.com/cann/ops-nn/merge_requests/21096) / [!21133](https://gitcode.com/cann/ops-nn/merge_requests/21133)（Embedding stride rank 校验失败被忽略，GIGO）；[cann/ops-transformer #10130](https://gitcode.com/cann/ops-transformer/issues/10130) / [!20234](https://gitcode.com/cann/ops-transformer/merge_requests/20234) / [!20241](https://gitcode.com/cann/ops-transformer/merge_requests/20241)（flash_attention_score CheckFormat 空指针崩溃）、[!20237](https://gitcode.com/cann/ops-transformer/merge_requests/20237)（HIFLOAT4_SCALE 回绕致 tiling SIGFPE）、[!20225](https://gitcode.com/cann/ops-transformer/merge_requests/20225)（MegaMoE 跨机 allgather 暂存区/UB 越界，留观）；[cann/hccl !5021](https://gitcode.com/cann/hccl/merge_requests/5021) / [!5023](https://gitcode.com/cann/hccl/merge_requests/5023)（环境变量/SAL 数值字符串校验，GIGO）；[cann/hcomm #1757](https://gitcode.com/cann/hcomm/issues/1757) / [!7945](https://gitcode.com/cann/hcomm/merge_requests/7945)（CCU TLV 定界读数，观测工具）、[#1762](https://gitcode.com/cann/hcomm/issues/1762)（cluster_link_diag 配置迁移静默丢主机/凭据，工具）；[cann/runtime #2132](https://gitcode.com/cann/runtime/issues/2132) / [!7982](https://gitcode.com/cann/runtime/merge_requests/7982)（prereq_check stdin EOF 死循环/缺工具仅 WARN）、[#2133](https://gitcode.com/cann/runtime/issues/2133) / [!7983](https://gitcode.com/cann/runtime/merge_requests/7983)（h2c.py stub 条件分支）、[#2128](https://gitcode.com/cann/runtime/issues/2128) / [!7980](https://gitcode.com/cann/runtime/merge_requests/7980)（CPU_SET 未 CPU_ZERO，绑核随机位）；[vllm-ascend #27285](https://github.com/vllm-project/vllm-ascend/issues/27285)（AscendStoreConnector 断言崩溃）、[#27310](https://github.com/vllm-project/vllm-ascend/pull/27310)（EP MC2/AllToAllV 死锁）、[#27319](https://github.com/vllm-project/vllm-ascend/issues/27319) / [#27321](https://github.com/vllm-project/vllm-ascend/issues/27321)（A5 版本不匹配挂起）、[#27299](https://github.com/vllm-project/vllm-ascend/pull/27299) / [#27301](https://github.com/vllm-project/vllm-ascend/pull/27301)（grouped wo_a NZ 161002 启动失败）、[#27267](https://github.com/vllm-project/vllm-ascend/issues/27267)（daily test OOM）；[sglang #59867](https://github.com/sgl-project/sglang/pull/59867)（KDA gate trim RuntimeError）、[#59891](https://github.com/sgl-project/sglang/pull/59891)（down_block_shape 断言）、[#59892](https://github.com/sgl-project/sglang/pull/59892)（NEXTN draft KV 启动 OOM）、[#59893](https://github.com/sgl-project/sglang/pull/59893)（TBO routing 行断言）、[#59851](https://github.com/sgl-project/sglang/pull/59851)（负 KV 索引转 uint64，描述子校验）、[#59908](https://github.com/sgl-project/sglang/issues/59908)（rotary SIGFPE）、[#59888](https://github.com/sgl-project/sglang/issues/59888)（adaptive steps=0 崩溃）、[#59843](https://github.com/sgl-project/sglang/issues/59843)（PID1 退出码）、[#59936](https://github.com/sgl-project/sglang/issues/59936) / [#59942](https://github.com/sgl-project/sglang/pull/59942)（rot_dim>head_size 越界，GIGO）、[#59940](https://github.com/sgl-project/sglang/pull/59940)（EVS batched prefill 断言）；[vllm #76009](https://github.com/vllm-project/vllm/issues/76009)（reshape_and_cache_flash 死循环）、[#76010](https://github.com/vllm-project/vllm/issues/76010)（merge_attn_states misaligned）、[#76024](https://github.com/vllm-project/vllm/issues/76024)（RMSNorm 量化 misaligned）、[#75969](https://github.com/vllm-project/vllm/issues/75969)（NIXL 阻塞 60s）、[#76023](https://github.com/vllm-project/vllm/issues/76023)（Responses 后台流死锁）、[#76061](https://github.com/vllm-project/vllm/issues/76061)（embed detokenizer 断言）、[#75984](https://github.com/vllm-project/vllm/issues/75984)（MuseGlimmer embedding_fields 400）、[#75911](https://github.com/vllm-project/vllm/pull/75911)（Gemma4 k_eq_v AttributeError）；[NVIDIA/TensorRT-LLM #24348](https://github.com/NVIDIA/TensorRT-LLM/pull/24348)（gridDim.z 溢出）、[#24349](https://github.com/NVIDIA/TensorRT-LLM/pull/24349) / [#24350](https://github.com/NVIDIA/TensorRT-LLM/pull/24350) / [#24374](https://github.com/NVIDIA/TensorRT-LLM/issues/24374) / [#24381](https://github.com/NVIDIA/TensorRT-LLM/pull/24381)（大缓冲 int32 偏移，留观）、[#24372](https://github.com/NVIDIA/TensorRT-LLM/issues/24372)（状态泄漏）、[#24368](https://github.com/NVIDIA/TensorRT-LLM/pull/24368)（teardown）、[#24371](https://github.com/NVIDIA/TensorRT-LLM/issues/24371)（None TypeError）、[#24377](https://github.com/NVIDIA/TensorRT-LLM/issues/24377)（Anthropic 400）；[flashinfer #11141](https://github.com/flashinfer-ai/flashinfer/issues/11141)（TMA 死锁）、[#11126](https://github.com/flashinfer-ai/flashinfer/issues/11126)（JIT symlink）、[#11128](https://github.com/flashinfer-ai/flashinfer/pull/11128)（转置 scale 拒绝）、[#11134](https://github.com/flashinfer-ai/flashinfer/issues/11134)（测试失败）；[triton #13348](https://github.com/triton-lang/triton/issues/13348)（Gluon padding）、[#13351](https://github.com/triton-lang/triton/issues/13351)（TMEM alloc 诊断缺失）、[#13352](https://github.com/triton-lang/triton/issues/13352) / [#13353](https://github.com/triton-lang/triton/issues/13353) / [#13357](https://github.com/triton-lang/triton/issues/13357) / [#13358](https://github.com/triton-lang/triton/issues/13358)（解释器/前端/TMA 校验，编译或输入路径）；[transformers #52277](https://github.com/huggingface/transformers/pull/52277)（WeatherNext2 loss NaN，训练/损失）、[#52287](https://github.com/huggingface/transformers/pull/52287)（config 整数 kda_lower_bound 被拒）、[#52288](https://github.com/huggingface/transformers/pull/52288)（SmolLM3 模板）、[#52282](https://github.com/huggingface/transformers/pull/52282)（flex attention graph breaks）；[tt-metal #70685](https://github.com/tenstorrent/tt-metal/pull/70685)（prefix-hit cursor 回卷致 chunk contiguity 报错）、[#70700](https://github.com/tenstorrent/tt-metal/pull/70700)（start_pos TypeError）、[#70701](https://github.com/tenstorrent/tt-metal/pull/70701)（强制 host sampling 被忽略，采样路径）、[#70708](https://github.com/tenstorrent/tt-metal/pull/70708) / [#70709](https://github.com/tenstorrent/tt-metal/pull/70709) / [#70710](https://github.com/tenstorrent/tt-metal/pull/70710)（runtime/tool）、[#70668](https://github.com/tenstorrent/tt-metal/pull/70668)（sparse MoE 跨机 completion，closed）、[#70690](https://github.com/tenstorrent/tt-metal/pull/70690)（tilized cache 不完整，留观）、[#70686](https://github.com/tenstorrent/tt-metal/pull/70686) / [#70688](https://github.com/tenstorrent/tt-metal/pull/70688) / [#70698](https://github.com/tenstorrent/tt-metal/pull/70698)（种子/位置，留观）、[#70599](https://github.com/tenstorrent/tt-metal/issues/70599)（repeat/expand 对齐，仅仿真器，留观）。
- **R.22.5 契约外非法参数/文档/构建测试资产（GIGO 或非故障）：** [cann/ops-nn #13332](https://gitcode.com/cann/ops-nn/issues/13332)（build.sh --pkg --static 发布不完整包）、[#13315](https://gitcode.com/cann/ops-nn/issues/13315)-[#13325](https://gitcode.com/cann/ops-nn/issues/13325) / [!21097](https://gitcode.com/cann/ops-nn/merge_requests/21097) / [!21098](https://gitcode.com/cann/ops-nn/merge_requests/21098) / [!21099](https://gitcode.com/cann/ops-nn/merge_requests/21099) / [!21101](https://gitcode.com/cann/ops-nn/merge_requests/21101)（build/format/CI 脚本路径、退出码、merge_ini_files）、[#13308](https://gitcode.com/cann/ops-nn/issues/13308) / [#13309](https://gitcode.com/cann/ops-nn/issues/13309)（UT 驱动/NaN 比对盲区，见 IB.18）；[cann/ops-math #6381](https://gitcode.com/cann/ops-math/issues/6381)（PdistForward 文档/错误码）、[#9714](https://gitcode.com/cann/ops-math/merge_requests/9714)（CI 精度列）、[#9729](https://gitcode.com/cann/ops-math/merge_requests/9729)（DiagFlat ATK 参考实现）；[cann/hccl #1214](https://gitcode.com/cann/hccl/issues/1214) / [!5022](https://gitcode.com/cann/hccl/merge_requests/5022)、[#1211](https://gitcode.com/cann/hccl/issues/1211)（review 文档/脚本）；[cann/hcomm #1761](https://gitcode.com/cann/hcomm/issues/1761) / [!7949](https://gitcode.com/cann/hcomm/merge_requests/7949) / [!7948](https://gitcode.com/cann/hcomm/merge_requests/7948) / [!7947](https://gitcode.com/cann/hcomm/merge_requests/7947)（文档/贡献指南）；[cann/runtime #2131](https://gitcode.com/cann/runtime/issues/2131)（错误码文档）、[!7979](https://gitcode.com/cann/runtime/merge_requests/7979)（错误码）；[Ascend/pytorch !52104](https://gitcode.com/Ascend/pytorch/merge_requests/52104) / [!52107](https://gitcode.com/Ascend/pytorch/merge_requests/52107)（Inductor 后端切换失败后注册状态，错误路径，留观）、[!52105](https://gitcode.com/Ascend/pytorch/merge_requests/52105) / [!52109](https://gitcode.com/Ascend/pytorch/merge_requests/52109)（硬件解耦 feature）、[!52106](https://gitcode.com/Ascend/pytorch/merge_requests/52106) / [!52108](https://gitcode.com/Ascend/pytorch/merge_requests/52108)（测试导入）；[cann/ops-nn #13337](https://gitcode.com/cann/ops-nn/issues/13337)（AddRmsNormCast 文档）、[cann/ops-nn #13330](https://gitcode.com/cann/ops-nn/issues/13330)（ICT 咨询）、[cann/ops-transformer !20228](https://gitcode.com/cann/ops-transformer/merge_requests/20228)（cleanup 脚本）、[cann/ops-math #9718](https://gitcode.com/cann/ops-math/merge_requests/9718)（Sort 错误透传）、[#9719](https://gitcode.com/cann/ops-math/merge_requests/9719) / [#9720](https://gitcode.com/cann/ops-math/merge_requests/9720) / [#9722](https://gitcode.com/cann/ops-math/merge_requests/9722)（memset_s/空指针防护）、[cann/ops-nn !21110](https://gitcode.com/cann/ops-nn/merge_requests/21110) / [!21111](https://gitcode.com/cann/ops-nn/merge_requests/21111) / [!21113](https://gitcode.com/cann/ops-nn/merge_requests/21113) / [!21115](https://gitcode.com/cann/ops-nn/merge_requests/21115) / [!21116](https://gitcode.com/cann/ops-nn/merge_requests/21116) / [!21117](https://gitcode.com/cann/ops-nn/merge_requests/21117) / [!21118](https://gitcode.com/cann/ops-nn/merge_requests/21118) / [!21129](https://gitcode.com/cann/ops-nn/merge_requests/21129) / [!21136](https://gitcode.com/cann/ops-nn/merge_requests/21136) / [!21138](https://gitcode.com/cann/ops-nn/merge_requests/21138)（空指针/缺省 OPTIONAL 防护与 UT）、[cann/ops-transformer !20235](https://gitcode.com/cann/ops-transformer/merge_requests/20235) / [!20238](https://gitcode.com/cann/ops-transformer/merge_requests/20238)（memset_s/memcpy_s 返回值）、[cann/ops-math #6384](https://gitcode.com/cann/ops-math/issues/6384) 已收 `INF-3015`；[mindspore #29978](https://atomgit.com/mindspore/mindspore/issues/29978)（AddN 降级/崩溃）、[#29986](https://atomgit.com/mindspore/mindspore/issues/29986)（layer_norm feature）、[#29994](https://atomgit.com/mindspore/mindspore/issues/29994) / [#29996](https://atomgit.com/mindspore/mindspore/issues/29996) / [#29998](https://atomgit.com/mindspore/mindspore/issues/29998)（MSAdapter 报错/feature）；[tt-metal](https://github.com/tenstorrent/tt-metal) 的 SDXL/SD3.5/Wan/FLUX/LTX/VibeVoice/conv2d 等 diffusion/CV demo 批（#70602、#70605、#70606、#70621-#70642、#70655、#70656、#70672、#70687、#70694、#70705、#70706、#70715、#70717 等）属传统 CV/扩散/音频，不入本库；[vllm-ascend](https://github.com/vllm-project/vllm-ascend) docs/perf 批（#27129-#27162、#27176-#27218、#27250、#27254、#27257、#27259、#27260、#27262、#27263、#27265、#27266、#27273、#27279、#27291-#27294、#27297、#27307、#27308、#27311-#27316、#27323-#27335 等）无计算故障证据。
- **R.22.6 留观（根因/影响未闭合、仅静态或本轮未深读）：** [cann/ops-math #6385](https://gitcode.com/cann/ops-math/issues/6385)（cross 空张量 SIGFPE/TQue/屏障，源码审计）；[cann/ops-nn #13339](https://gitcode.com/cann/ops-nn/issues/13339)（Scatter 丢弃失败返回值，仅错误路径）；[cann/ops-transformer !20225](https://gitcode.com/cann/ops-transformer/merge_requests/20225)（MegaMoE 跨机 allgather 暂存区）；[vllm-ascend #27286](https://github.com/vllm-project/vllm-ascend/pull/27286)（FA3 tiling storage 在 DSpark replay 陈旧，仅 CPU 合约测试）、[#27332](https://github.com/vllm-project/vllm-ascend/pull/27332)（QLI 本地分数 BF16 舍入，draft PR 未测）、[#27284](https://github.com/vllm-project/vllm-ascend/issues/27284)（MRV2/MRV1 对比）；[sglang #59779](https://github.com/sgl-project/sglang/pull/59779)（V4.1 W4A8 MegaMoE 操作数对 EPLB 可见性）、[#59842](https://github.com/sgl-project/sglang/pull/59842)（GDN beta 精度）、[#59933](https://github.com/sgl-project/sglang/pull/59933)（config cache key bool/int/float 碰撞）、[#59937](https://github.com/sgl-project/sglang/issues/59937) / [#59938](https://github.com/sgl-project/sglang/pull/59938)（CPython 3.14 采样 mask 视图）、[#59939](https://github.com/sgl-project/sglang/pull/59939)（DFlash selector 零概率 token，与 `INF-2718`/`INF-3038` 同族）、[#59940](https://github.com/sgl-project/sglang/pull/59940)（EVS batched prefill 断言/stale input_ids）；[vllm #75932](https://github.com/vllm-project/vllm/pull/75932)（R-SWA KV offload 陈旧块 id）、[#75972](https://github.com/vllm-project/vllm/pull/75972)（文件缓存 reset 后陈旧 async lookup）、[#75988](https://github.com/vllm-project/vllm/issues/75988) / [#76021](https://github.com/vllm-project/vllm/pull/76021) / [#76025](https://github.com/vllm-project/vllm/pull/76025)（RoutedExperts per-expert extra_config 被忽略）、[#75989](https://github.com/vllm-project/vllm/issues/75989) / [#76001](https://github.com/vllm-project/vllm/pull/76001)（reasoning summary 只取首条）、[#75968](https://github.com/vllm-project/vllm/pull/75968)（KV offload partial fetch）；[NVIDIA/TensorRT-LLM #24349](https://github.com/NVIDIA/TensorRT-LLM/pull/24349) / [#24350](https://github.com/NVIDIA/TensorRT-LLM/pull/24350) / [#24374](https://github.com/NVIDIA/TensorRT-LLM/issues/24374) / [#24381](https://github.com/NVIDIA/TensorRT-LLM/pull/24381)（仅超 2^31 元素缓冲区）、[#24359](https://github.com/NVIDIA/TensorRT-LLM/issues/24359) / [#24361](https://github.com/NVIDIA/TensorRT-LLM/pull/24361)（MMMU Pro 基准评分，见 IB.18）；[flashinfer #11121](https://github.com/flashinfer-ai/flashinfer/pull/11121) / [#11122](https://github.com/flashinfer-ai/flashinfer/pull/11122)（trace 参考实现，非生产 kernel）；[triton #13359](https://github.com/triton-lang/triton/pull/13359)（swizzle2d int32 溢出，仅超大 grid）；[tt-metal #70599](https://github.com/tenstorrent/tt-metal/issues/70599)（repeat/expand 对齐，仅仿真器）、[#70690](https://github.com/tenstorrent/tt-metal/pull/70690)（tilized cache 不完整）、[#70686](https://github.com/tenstorrent/tt-metal/pull/70686) / [#70688](https://github.com/tenstorrent/tt-metal/pull/70688) / [#70698](https://github.com/tenstorrent/tt-metal/pull/70698)（种子/位置）；[Ascend/pytorch #52104](https://gitcode.com/Ascend/pytorch/merge_requests/52104) / [#52107](https://gitcode.com/Ascend/pytorch/merge_requests/52107)（后端切换失败状态，错误路径）。
- **R.22.7 沿用既有判定/未覆盖：** 本轮 GitHub 七仓新增 602 条（created≥2026-12-19T23:00:22Z）与 NPU 窗口内新建 363 条候选，除深读约 80 条外，其余仅按标题/关键词筛选；vLLM/SGLang/tt-metal 中大量 docs/perf/CI/refactor/CV/diffusion 仅标题级判为不占号，未逐条记录。NPU 批次 `Ascend/torchair` pulls 第 2 页因分页总数在遍历中变化未取全（`fetched=101`，`total_count=101`，`total_page=2`，incomplete pulls page 2），该仓 101 条候选未完整评估；其余 21 源 `complete=true`。

## R.23 2026-12-21 每日扫描的拒收/留观候选

- **R.23.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-nn #13348](https://gitcode.com/cann/ops-nn/issues/13348)（average_pooling_grad 缺跨 pipe 屏障与 32 位偏移溢出）、[#13349](https://gitcode.com/cann/ops-nn/issues/13349)（lp_loss 缺 V→MTE3 屏障与零 tile 下溢）、[#13350](https://gitcode.com/cann/ops-nn/issues/13350)（hardtanh_grad TQue 深度/屏障/零 tile）、[#13351](https://gitcode.com/cann/ops-nn/issues/13351)（elu_grad 缺 PIPE_V 屏障/零 tile）、[#13355](https://gitcode.com/cann/ops-nn/issues/13355)（mse_loss_grad CopyOut 32 倍越界写/屏障）、[#13357](https://gitcode.com/cann/ops-nn/issues/13357)（l2_loss 原始 workspace 覆写 SyncAll/UB 溢出）；[cann/ops-math #6389](https://gitcode.com/cann/ops-math/issues/6389)（kl_div_v2 原始 workspace/DataCopyParams 截断/屏障）；[tt-metal #70979](https://github.com/tenstorrent/tt-metal/issues/70979)、[#70978](https://github.com/tenstorrent/tt-metal/issues/70978)、[#70977](https://github.com/tenstorrent/tt-metal/issues/70977)、[#70976](https://github.com/tenstorrent/tt-metal/issues/70976)、[#70975](https://github.com/tenstorrent/tt-metal/issues/70975)、[#70974](https://github.com/tenstorrent/tt-metal/issues/70974)、[#70973](https://github.com/tenstorrent/tt-metal/issues/70973)、[#70972](https://github.com/tenstorrent/tt-metal/issues/70972)、[#70971](https://github.com/tenstorrent/tt-metal/issues/70971)（tt-train SDPA 反向/softmax 前向低精度读取批）：以上均为纯反向、训练 loss 或优化器路径，归 `training_error_review`。
- **R.23.2 并入既有条目/补证据（不占新号）：** [vllm-ascend #27434](https://github.com/vllm-project/vllm-ascend/pull/27434) → `INF-2784`（融合 top-p 在并列边界只保留部分并列 token，与三套采样后端截断语义不一致同机制）；[NVIDIA/TensorRT-LLM #24445](https://github.com/NVIDIA/TensorRT-LLM/issues/24445) / [#24446](https://github.com/NVIDIA/TensorRT-LLM/pull/24446)、[#24447](https://github.com/NVIDIA/TensorRT-LLM/issues/24447) / [#24448](https://github.com/NVIDIA/TensorRT-LLM/pull/24448)、[#24449](https://github.com/NVIDIA/TensorRT-LLM/issues/24449) / [#24450](https://github.com/NVIDIA/TensorRT-LLM/pull/24450) → `INF-3051`（确定性开关在 GLM-5.2 8×B300、DeepSeek-V4.1、Rubin MegaMoE 路由/内核选择上仍被忽略）；[vllm #76474](https://github.com/vllm-project/vllm/pull/76474) → `INF-3007`（UE8M0 端点码 0x00/0xFF 解码）；[flashinfer #11173](https://github.com/flashinfer-ai/flashinfer/pull/11173) → `INF-2907`（SM90 CuTe-DSL per_token_group_quant 三类异常值 PTX 缺陷）；[NVIDIA/TensorRT-LLM #24388](https://github.com/NVIDIA/TensorRT-LLM/issues/24388) / [#24413](https://github.com/NVIDIA/TensorRT-LLM/pull/24413) → `INF-0887`（Unfused YaRN 对 HF 权重使用相邻通道配对而非 split-half，跨 RoPE 约定未置换）。
- **R.23.3 显式崩溃/启动失败/挂起/资源泄漏（fail-loud，不占静默编号）：** [vllm #76429](https://github.com/vllm-project/vllm/issues/76429) 及空张量 IMA 批 [vllm #76406](https://github.com/vllm-project/vllm/issues/76406) / [#76408](https://github.com/vllm-project/vllm/issues/76408) / [#76410](https://github.com/vllm-project/vllm/issues/76410) / [#76411](https://github.com/vllm-project/vllm/issues/76411) / [#76412](https://github.com/vllm-project/vllm/issues/76412) / [#76413](https://github.com/vllm-project/vllm/issues/76413) / [#76414](https://github.com/vllm-project/vllm/issues/76414) / [#76415](https://github.com/vllm-project/vllm/issues/76415) / [#76416](https://github.com/vllm-project/vllm/issues/76416) / [#76417](https://github.com/vllm-project/vllm/issues/76417) / [#76418](https://github.com/vllm-project/vllm/issues/76418) / [#76419](https://github.com/vllm-project/vllm/issues/76419) / [#76421](https://github.com/vllm-project/vllm/issues/76421) / [#76422](https://github.com/vllm-project/vllm/issues/76422) / [#76423](https://github.com/vllm-project/vllm/issues/76423) / [#76424](https://github.com/vllm-project/vllm/issues/76424) / [#76425](https://github.com/vllm-project/vllm/issues/76425)（numel=0 启动越界 IMA）；[vllm #76427](https://github.com/vllm-project/vllm/issues/76427)（zero_experts UnboundLocalError）、[#76426](https://github.com/vllm-project/vllm/issues/76426)（CPU offload 空闲循环）、[#76447](https://github.com/vllm-project/vllm/issues/76447)（nvcc 缺失崩溃）、[#76485](https://github.com/vllm-project/vllm/issues/76485)（NIXL NUMA 0）、[#76501](https://github.com/vllm-project/vllm/issues/76501)（DirectFS PP 找不到文件）；[vllm-ascend #27432](https://github.com/vllm-project/vllm-ascend/issues/27432)（proc_not_transfer_request 泄漏）、[#27550](https://github.com/vllm-project/vllm-ascend/issues/27550) / [#27551](https://github.com/vllm-project/vllm-ascend/pull/27551)（SfaRemoteD2H 重试/abort 槽泄漏/挂起）、[#27342](https://github.com/vllm-project/vllm-ascend/issues/27342)（950DT HIXL 启动挂起）；[sglang #60034](https://github.com/sgl-project/sglang/issues/60034)（空 batch SIGFPE）、[#60036](https://github.com/sgl-project/sglang/issues/60036)（concat_mla_k 空 batch launch 失败）、[#60037](https://github.com/sgl-project/sglang/issues/60037)（prepare_moe/shuffle_rows 空 batch 毒化 stream）、[#60039](https://github.com/sgl-project/sglang/issues/60039)（causal_conv1d 空 batch 毒化 stream）、[#60060](https://github.com/sgl-project/sglang/issues/60060)（strided conv 视图 misaligned crash）、[#60165](https://github.com/sgl-project/sglang/issues/60165)（Muse Glimmer TP2 捕获 hang）、[#60277](https://github.com/sgl-project/sglang/issues/60277) / [#60276](https://github.com/sgl-project/sglang/issues/60276)（ROCm HiCache 设备断言）；[triton-ascend #3995](https://github.com/triton-lang/triton-ascend/issues/3995)（CANN 9.2.5 缺宏编译失败）。
- **R.23.4 纯性能/基准/配置/文档/CI/构建/功能（输出无损或非故障，不占号）：** [vllm-ascend #27349](https://github.com/vllm-project/vllm-ascend/issues/27349)、[#27400](https://github.com/vllm-project/vllm-ascend/issues/27400)、[#27451](https://github.com/vllm-project/vllm-ascend/pull/27451)、[#27454](https://github.com/vllm-project/vllm-ascend/pull/27454)（A5 MegaMoE 填充均衡）、[#27456](https://github.com/vllm-project/vllm-ascend/pull/27456)、[#27513](https://github.com/vllm-project/vllm-ascend/pull/27513)（索引器路由/编译延迟）、[#27527](https://github.com/vllm-project/vllm-ascend/pull/27527)（文档）；[vllm #76495](https://github.com/vllm-project/vllm/pull/76495)（FLA 性能）、[#76546](https://github.com/vllm-project/vllm/pull/76546) / [#76560](https://github.com/vllm-project/vllm/pull/76560) / [#76565](https://github.com/vllm-project/vllm/pull/76565)（perf）；[sglang #60109](https://github.com/sgl-project/sglang/issues/60109)（CI）、[#60240](https://github.com/sgl-project/sglang/issues/60240)（SWA pool ratio 调度）；[triton-ascend #3981](https://github.com/triton-lang/triton-ascend/pull/3981) / [#3982](https://github.com/triton-lang/triton-ascend/pull/3982) / [#3984](https://github.com/triton-lang/triton-ascend/pull/3984) / [#3986](https://github.com/triton-lang/triton-ascend/pull/3986) / [#3987](https://github.com/triton-lang/triton-ascend/pull/3987) / [#3989](https://github.com/triton-lang/triton-ascend/pull/3989) / [#3990](https://github.com/triton-lang/triton-ascend/pull/3990) / [#3992](https://github.com/triton-lang/triton-ascend/pull/3992) / [#3994](https://github.com/triton-lang/triton-ascend/pull/3994) / [#3996](https://github.com/triton-lang/triton-ascend/pull/3996) / [#3997](https://github.com/triton-lang/triton-ascend/pull/3997)（costmodel/ssbuffer/Conv2d/padding 等编译器与 IR 工程）；[tt-metal #70964](https://github.com/tenstorrent/tt-metal/pull/70964) / [#70966](https://github.com/tenstorrent/tt-metal/pull/70966) / [#70968](https://github.com/tenstorrent/tt-metal/pull/70968) / [#70980](https://github.com/tenstorrent/tt-metal/pull/70980)（Quasar/LLK/测试）；其余 docs/perf/CI/feature 仅标题筛除，未逐条记录。
- **R.23.5 留观（根因/影响未闭合、未深读或仅单次自述）：** [vllm-ascend #27414](https://github.com/vllm-project/vllm-ascend/issues/27414)（static kernel 开 A3 TP2 贪心重复无 EOS，根因未定位）、[#27402](https://github.com/vllm-project/vllm-ascend/pull/27402)（动态 W8A8 2D 输入多插一维，路径未发布）、[#27498](https://github.com/vllm-project/vllm-ascend/pull/27498)（C4 MoE MXFP4 与 ModelSlim scale/舍入不一致，C4 路径未发布）、[#27565](https://github.com/vllm-project/vllm-ascend/pull/27565)（EPLB stacked BF16 NZ 布局冲突，仅 main 复现）、[#27575](https://github.com/vllm-project/vllm-ascend/pull/27575)（ACLGraph sleep/recovery 后 graph-pinned 元数据陈旧）、[#27493](https://github.com/vllm-project/vllm-ascend/pull/27493)（共享缓冲本地 APC 有静默 accuracy 场景但未实测）；[vllm #76501](https://github.com/vllm-project/vllm/issues/76501)（KV offload Direct FS 在 PP 下找不到 worker 文件）、[#76556](https://github.com/vllm-project/vllm/pull/76556)（滑窗 CPU placeholder token 数）、[#76428](https://github.com/vllm-project/vllm/issues/76428)（qk_norm_rope_cache 未校验 head 数）、[#76337](https://github.com/vllm-project/vllm/issues/76337)（trace_decode_token_ids 缺词表上界）、[#76564](https://github.com/vllm-project/vllm/pull/76564)（apply_min_p 零尺寸守卫）；[sglang #60130](https://github.com/sgl-project/sglang/issues/60130)（AMD DSA k-pool -0 编码被当 NaN 分数为 0）、[#60035](https://github.com/sgl-project/sglang/issues/60035)（reasoning parser 前导空白泄漏 think）、[#60042](https://github.com/sgl-project/sglang/issues/60042)（argmax 网格上限与 1D temperature 广播）、[#60065](https://github.com/sgl-project/sglang/pull/60065)（packed NVFP4 激活输出宽度）、[#60173](https://github.com/sgl-project/sglang/pull/60173)（mem_cache 前一份 checkpoint 重叠写）；[triton #13370](https://github.com/triton-lang/triton/issues/13370)（TMEM layout pass 不收敛）、[#13361](https://github.com/triton-lang/triton/issues/13361) / [#13362](https://github.com/triton-lang/triton/issues/13362) / [#13363](https://github.com/triton-lang/triton/issues/13363)（Blackwell TMEM pipeliner，未深读）、[#13366](https://github.com/triton-lang/triton/pull/13366)（interpreter NVFP4 block scale）；[flashinfer #11156](https://github.com/flashinfer-ai/flashinfer/issues/11156)（AirTopP 空 batch SIGFPE/32 位行偏移）、[#11162](https://github.com/flashinfer-ai/flashinfer/pull/11162)（tile_state 容量校验）、[#11151](https://github.com/flashinfer-ai/flashinfer/issues/11151)（CI）；[NVIDIA/TensorRT-LLM #24387](https://github.com/NVIDIA/TensorRT-LLM/pull/24387)（cancel-before-prefill KV cache poisoning）、[#24430](https://github.com/NVIDIA/TensorRT-LLM/pull/24430)（Wan FP32 conditioning）；[tt-metal #70749](https://github.com/tenstorrent/tt-metal/issues/70749)（bfloat16 NaN 转 float32 变 ±inf）、[#70817](https://github.com/tenstorrent/tt-metal/issues/70817)（matmul 传 program_config 静默降 HiFi2→LoFi）、[#70958](https://github.com/tenstorrent/tt-metal/issues/70958)（Quasar exp 极端输入 -inf）、[#70962](https://github.com/tenstorrent/tt-metal/issues/70962)（Welford GroupNorm 挂起）、[#70814](https://github.com/tenstorrent/tt-metal/issues/70814)（零高度 concat SIGFPE）、[#70965](https://github.com/tenstorrent/tt-metal/issues/70965)（Quasar GroupNorm 代码区溢出）；[cann/ops-math PR !9733](https://gitcode.com/cann/ops-math/merge_requests/9733)（atan2 补 PIPE_V 屏障/空张量守卫，关联 issue #6386 未在本轮索引）；[transformers #52308](https://github.com/huggingface/transformers/issues/52308)（SamHQModel 输出错误 mask，视觉非 LLM 留观）；[transformers #52298](https://github.com/huggingface/transformers/issues/52298) / [#52297](https://github.com/huggingface/transformers/issues/52297)（BitsAndBytesConfig 配置加载崩溃，fail-loud）。
- **R.23.6 沿用既有/未覆盖：** 本轮 NPU 批次 19 个 GitCode 源采集失败（429，`fetched=0`，`complete=false`），其 delta 中 179 条为共享缓存（截至 2026-12-21T00:30:22Z）既有快照，不宣称完整覆盖；GitHub 三源（vllm-ascend 881、sgl-kernel-npu 41、triton-ascend 48）完整采集，窗口内新建 311 条（vllm-ascend 240、ops-nn 22、sgl-kernel-npu 19、triton-ascend 17、ops-math 11、runtime 2）中深读约 60 条；GitHub 七仓 Search 各查询受前 200 条分页限制（vllm/sglang/TRT-LLM/tt-metal/flashinfer 多数查询未完，transformers/triton 完整），仅对窗口内新建标题/关键词高信号候选深读；其余大量 docs/perf/CI/feature/CV/diffusion 仅标题筛除，未逐条记录。其余新平台候选未全部评估。

## R.24 2026-12-22 每日扫描的拒收/留观候选

- **R.24.1 训练域归口（不在本库新建 INF-*）：** 纯反向/优化器/训练 loss 路径归 `training_error_review`：[cann/ops-nn #13537](https://gitcode.com/cann/ops-nn/issues/13537)（SoftplusBackward INT32/INT64 阈值分支）、[#13538](https://gitcode.com/cann/ops-nn/issues/13538)（FusedCrossEntropyLossWithMaxSum 次正规边界全 +Inf/0）、[#13559](https://gitcode.com/cann/ops-nn/issues/13559)（mse_loss_grad_v2 tiling 空指针/除零）、[#13560](https://gitcode.com/cann/ops-nn/issues/13560)（SoftmaxCrossEntropyWithLogits FP32 极值 loss 非有限）、[#13572](https://gitcode.com/cann/ops-nn/issues/13572)（HardshrinkBackward FP16 lambd 溢出）、[#13602](https://gitcode.com/cann/ops-nn/issues/13602)（ApplyAdamax NaN 标量校验）、[#13526](https://gitcode.com/cann/ops-nn/issues/13526)（LarsV2Update 大值域精度）、[#13535](https://gitcode.com/cann/ops-nn/issues/13535)（LRNGrad 新增需求）、[#13552](https://gitcode.com/cann/ops-nn/issues/13552)（SwigluBackwardMxQuant 需求）、[#13569](https://gitcode.com/cann/ops-nn/issues/13569) / [#13583](https://gitcode.com/cann/ops-nn/issues/13583)（Sigmoid/SiluBackward 资料与训练反向口径）、[cann/ops-transformer #10214](https://gitcode.com/cann/ops-transformer/issues/10214)（MhcPreBackward 缺 3 处同步）、[#10230](https://gitcode.com/cann/ops-transformer/issues/10230)（NSA 反向 dQ 被 AtomicMax 归零，修复 !20427）、[cann/ops-math #6503](https://gitcode.com/cann/ops-math/issues/6503)（ExpSegsumBackward 缺 PIPE_V 屏障）、[cann/ops-nn #13605](https://gitcode.com/cann/ops-nn/issues/13605)（KlDivLossGrad 文档/op_def 矛盾）：以上为纯反向、优化器或训练 loss 路径。
- **R.24.2 同机制并入既有/补证据（不占新号）：** [cann/ops-transformer #10182](https://gitcode.com/cann/ops-transformer/issues/10182) / [!20334](https://gitcode.com/cann/ops-transformer/merge_requests/20334) → `INF-2901`（GMM 转置 MX scale 末轴非连续 128→96/192）；[!20346](https://gitcode.com/cann/ops-transformer/merge_requests/20346) → `INF-2931`（DequantRopeQuantKvcache 3D 越界读修法）；[!20388](https://gitcode.com/cann/ops-transformer/merge_requests/20388) → `INF-2757`（RecurrentKda 稳定 softplus）；[vllm-ascend #27760](https://github.com/vllm-project/vllm-ascend/pull/27760) → `INF-1931`（LoRA bf16/fp16 dtype 契约）；[vllm #76804](https://github.com/vllm-project/vllm/pull/76804) → `INF-3054`（FlashInfer B12x MoE 重复乘路由权重）；[sglang #60567](https://github.com/sgl-project/sglang/issues/60567) → `INF-0980`（xgrammar 多分支 allOf 不强制）；[sglang #60579](https://github.com/sgl-project/sglang/issues/60579) → `INF-1004`（structural_tag 跳过 schema 特性校验）；[sglang #60364](https://github.com/sgl-project/sglang/issues/60364) / [#60541](https://github.com/sgl-project/sglang/pull/60541) → `INF-2674`（FusedRMSNormGated 非连续 stride）。
- **R.24.3 留观（根因/影响未闭合、仅单次自述、仅静态或本轮未深读）：** [vllm-ascend #27676](https://github.com/vllm-project/vllm-ascend/pull/27676)（selected logit=-inf 时 vocab padding lane 抬高 rank，仅 rank 变化）、[#27682](https://github.com/vllm-project/vllm-ascend/issues/27682) / [#27675](https://github.com/vllm-project/vllm-ascend/pull/27675)（MRV2 draft PCP capture 覆写，启动失败）、[#27718](https://github.com/vllm-project/vllm-ascend/issues/27718) / [#27749](https://github.com/vllm-project/vllm-ascend/pull/27749)（AscendStore 非整除 TP 键 rank 失配，修后初始化 ValueError）、[#27783](https://github.com/vllm-project/vllm-ascend/issues/27783) / [#27786](https://github.com/vllm-project/vllm-ascend/pull/27786)（layerwise pre-PUT 存在性检查 fail-open）、[#27636](https://github.com/vllm-project/vllm-ascend/issues/27636)（GDN 384 块整数倍 prefix cache 不命中，性能类）；[cann/ops-transformer #10217](https://gitcode.com/cann/ops-transformer/issues/10217) / [!20360](https://gitcode.com/cann/ops-transformer/merge_requests/20360)（HiF4 Decode 输出 NaN，正文无机制/复现细节）、[#10207](https://gitcode.com/cann/ops-transformer/issues/10207)（KvRmsNormRopeCache InferShape 误判 V1/V2 与 kv 尾轴校验）、[#10179](https://gitcode.com/cann/ops-transformer/issues/10179) / [!20327](https://gitcode.com/cann/ops-transformer/merge_requests/20327)（merge_proto REG_OP 静默漏注册）、[#10181](https://gitcode.com/cann/ops-transformer/issues/10181) / [!20330](https://gitcode.com/cann/ops-transformer/merge_requests/20330)（StemIndexer 同时 ERROR 与精度通过）、[#10184](https://gitcode.com/cann/ops-transformer/issues/10184)（部分 offset int32 溢出风险，仅泛述）；[cann/ops-nn #13544](https://gitcode.com/cann/ops-nn/issues/13544)（weight_quant_batch_matmul_v2 ASW B3!=1 仅 5201）、[#13574](https://gitcode.com/cann/ops-nn/issues/13574)（QBMM K>65536 pergroup 精度错，无机制细节）、[#13584](https://gitcode.com/cann/ops-nn/issues/13584)（Embedding SIMT 二维 uint32 索引 >INT32_MAX 回绕，超大 shape 族）、[#13589](https://gitcode.com/cann/ops-nn/issues/13589)（DeepNorm 手动同步缺 PIPE_V 屏障，racecheck 3 轮）、[#13590](https://gitcode.com/cann/ops-nn/issues/13590)（FlatQuant 缺 2 处 UB 同步，racecheck 5 次）、[#13606](https://gitcode.com/cann/ops-nn/issues/13606)（AddRmsNormDynamicQuant cut_d 缺同步 33 ERROR，均未证静默错值）；[Ascend/op-plugin #927](https://gitcode.com/Ascend/op-plugin/issues/927)（AddLayerNorm 多维 gamma 下 mean/rstd shape 少一维）；[cann/ge #1166](https://gitcode.com/cann/ge/issues/1166)（SerializeModelMetaDynamicInfo stoll 尾部非法字符静默截断/未捕获异常）；[cann/hccl #1217](https://gitcode.com/cann/hccl/issues/1217)（LaunchWarmupVOperator 丢弃同步返回并释放缓冲，UAF 风险）、[!5072](https://gitcode.com/cann/hccl/merge_requests/5072)（AllReduce OmniPipe 尾分片提前耗尽跨轮偏移，cherry-pick 未实机验证）；[cann/ops-transformer !20385](https://gitcode.com/cann/ops-transformer/merge_requests/20385)（arch35 FA 全量化 32 位偏移溢出批）；[triton-ascend #4008](https://github.com/triton-lang/triton-ascend/issues/4008)（al.conv2d padding 触发 507015，fail-loud）；[vllm #76692](https://github.com/vllm-project/vllm/pull/76692)（KVBlockZeroer 漏 speculator attn_groups）、[#76830](https://github.com/vllm-project/vllm/pull/76830)（gfx942 DSv4 indexer 0x80 FNUZ NaN 字节，AMD 平台）、[#76893](https://github.com/vllm-project/vllm/pull/76893)（width-one Hadacore 未初始化输出）、[#76940](https://github.com/vllm-project/vllm/pull/76940)（silu_mul_quant_sorted 溢出/NaN 传播）、[#76808](https://github.com/vllm-project/vllm/pull/76808)（Kimi K3 padded draft 负 context length）、[#76936](https://github.com/vllm-project/vllm/pull/76936)（结构化输出前未屏蔽 stop token）、[#76584](https://github.com/vllm-project/vllm/pull/76584)（NaN 计数按 row 误配到请求，指标类）；[sglang #60335](https://github.com/sgl-project/sglang/pull/60335)（MiniMaxM2 serial RMSNorm stride 未传，写越界）、[#60357](https://github.com/sgl-project/sglang/pull/60357)（SM120 nvfp4_moe_lowm 守卫）、[#60444](https://github.com/sgl-project/sglang/pull/60444)（dflash target hidden projection fp16 溢出）、[#60592](https://github.com/sgl-project/sglang/pull/60592)（prefill graph 尾部预填行未清零）、[#60548](https://github.com/sgl-project/sglang/pull/60548)（Mamba L3 storage gap，性能类）、[#60490](https://github.com/sgl-project/sglang/pull/60490)（LRU 部分命中时间戳，性能类）；[NVIDIA/TensorRT-LLM #24491](https://github.com/NVIDIA/TensorRT-LLM/issues/24491)（CacheSender 无界 wait 挂起）、[#24501](https://github.com/NVIDIA/TensorRT-LLM/pull/24501)（Blackwell/Rubin MoE TMEM fence）、[#24532](https://github.com/NVIDIA/TensorRT-LLM/pull/24532)（FP8 MLA decode softmax barrier race）、[#24520](https://github.com/NVIDIA/TensorRT-LLM/pull/24520)（CuTe DSL attention 共享内存复用同步）；[flashinfer #11184](https://github.com/flashinfer-ai/flashinfer/issues/11184)（PDL epilogue 未 griddepcontrol.wait，作者未见过错值）、[#11206](https://github.com/flashinfer-ai/flashinfer/pull/11206)（NVFP4 quantizer 未绑定变量编译失败）、[#11207](https://github.com/flashinfer-ai/flashinfer/issues/11207)（TorchDistBackend.Split 错子组）；[triton #13391](https://github.com/triton-lang/triton/issues/13391)（CompiledKernel.__del__ 在 CUDA graph capture 中卸载模块）。
- **R.24.4 拒收（fail-loud/崩溃/挂起/纯性能/文档/CI/构建/feature/非法入参/GIGO）：** [vllm-ascend #27763](https://github.com/vllm-project/vllm-ascend/issues/27763)（A3 PD recipe 文档）、[#27659](https://github.com/vllm-project/vllm-ascend/issues/27659) / [#27662](https://github.com/vllm-project/vllm-ascend/issues/27662) / [#27664](https://github.com/vllm-project/vllm-ascend/issues/27664) / [#27666](https://github.com/vllm-project/vllm-ascend/issues/27666)（上游 UT 失败）、[#27684](https://github.com/vllm-project/vllm-ascend/issues/27684) / [#27685](https://github.com/vllm-project/vllm-ascend/issues/27685)（HIXL/Engram 启动失败）、[#27688](https://github.com/vllm-project/vllm-ascend/issues/27688) / [#27699](https://github.com/vllm-project/vllm-ascend/issues/27699) / [#27704](https://github.com/vllm-project/vllm-ascend/issues/27704) / [#27707](https://github.com/vllm-project/vllm-ascend/issues/27707) / [#27712](https://github.com/vllm-project/vllm-ascend/issues/27712) / [#27721](https://github.com/vllm-project/vllm-ascend/issues/27721)（RFC/Roadmap）、[#27798](https://github.com/vllm-project/vllm-ascend/issues/27798) / [#27799](https://github.com/vllm-project/vllm-ascend/issues/27799)（社区适配任务追踪）、[#27751](https://github.com/vllm-project/vllm-ascend/issues/27751)（自检过严启动失败）；[cann/ops-transformer #10199](https://gitcode.com/cann/ops-transformer/issues/10199)（GMM K=0 host 除零崩溃）、[#10204](https://gitcode.com/cann/ops-transformer/issues/10204)（UndGen 属性校验 GIGO）、[#10219](https://gitcode.com/cann/ops-transformer/issues/10219) / [#10225](https://gitcode.com/cann/ops-transformer/issues/10225) / [#10226](https://gitcode.com/cann/ops-transformer/issues/10226) / [#10224](https://gitcode.com/cann/ops-transformer/issues/10224)（文档/参数名）、[#10227](https://gitcode.com/cann/ops-transformer/issues/10227)（三方精度比较需求）、[!20369](https://gitcode.com/cann/ops-transformer/merge_requests/20369)（HiF4 执行超时/L1 超限）、[!20401](https://gitcode.com/cann/ops-transformer/merge_requests/20401) / [!20426](https://gitcode.com/cann/ops-transformer/merge_requests/20426)（校验/断言）；[cann/ops-nn #13545](https://gitcode.com/cann/ops-nn/issues/13545)（conv 参数问题）、[#13548](https://gitcode.com/cann/ops-nn/issues/13548) / [#13555](https://gitcode.com/cann/ops-nn/issues/13555) / [#13542](https://gitcode.com/cann/ops-nn/issues/13542) / [#13534](https://gitcode.com/cann/ops-nn/issues/13534) / [#13562](https://gitcode.com/cann/ops-nn/issues/13562) / [#13577](https://gitcode.com/cann/ops-nn/issues/13577) / [#13581](https://gitcode.com/cann/ops-nn/issues/13581) / [#13582](https://gitcode.com/cann/ops-nn/issues/13582)（文档/Golden 口径）、[#13591](https://gitcode.com/cann/ops-nn/issues/13591) / [#13532](https://gitcode.com/cann/ops-nn/issues/13532) / [#13599](https://gitcode.com/cann/ops-nn/issues/13599)（平台支持/需求/调优）、[#13603](https://gitcode.com/cann/ops-nn/issues/13603)（RmsNormHiF4Quant 非法参数未拒，GIGO）、[#13604](https://gitcode.com/cann/ops-nn/issues/13604)（Topk 输出 shape 校验缺失）、[#13556](https://gitcode.com/cann/ops-nn/issues/13556)（HardShrink golden 二次舍入，测试）；[cann/ops-math #6497](https://gitcode.com/cann/ops-math/issues/6497) / [#6506](https://gitcode.com/cann/ops-math/issues/6506)（文档）、[#6502](https://gitcode.com/cann/ops-math/issues/6502)（DropOutV3 性能重构）、[#6507](https://gitcode.com/cann/ops-math/issues/6507)（erfc golden 需求）；[cann/ge #1161](https://gitcode.com/cann/ge/issues/1161) / [#1162](https://gitcode.com/cann/ge/issues/1162) / [#1164](https://gitcode.com/cann/ge/issues/1164)（覆盖率脚本）、[!7107](https://gitcode.com/cann/ge/merge_requests/7107)（UINT32_MAX 图 ID 仅日志重映射）、[!7101](https://gitcode.com/cann/ge/merge_requests/7101)（融合输入索引校验）；[cann/hcomm #1779](https://gitcode.com/cann/hcomm/issues/1779)（DevMulPorts 异常分支崩溃）、[#1780](https://gitcode.com/cann/hcomm/issues/1780)（目录归属）、[!7981](https://gitcode.com/cann/hcomm/merge_requests/7981)（监听重试）；[Ascend/pytorch #7074](https://gitcode.com/Ascend/pytorch/issues/7074)（bool clamp fail-loud）、[#7076](https://gitcode.com/Ascend/pytorch/issues/7076)（功能接口）、[#7086](https://gitcode.com/Ascend/pytorch/issues/7086)（elapsed_time 计时 0，观测/计时能力）、[#7088](https://gitcode.com/Ascend/pytorch/issues/7088)（规约选块）、[#7090](https://gitcode.com/Ascend/pytorch/issues/7090)（ACL_DEVICE_SYNC_TIMEOUT int32 换算溢出，配置参数）、[#7091](https://gitcode.com/Ascend/pytorch/issues/7091)（profiler tid）、[#7092](https://gitcode.com/Ascend/pytorch/issues/7092)（npu_change_data_ptr 单位混用，GIGO）、[#7096](https://gitcode.com/Ascend/pytorch/issues/7096) / [#7100](https://gitcode.com/Ascend/pytorch/issues/7100)（跨流/inductor 兼容失败）；[Ascend/op-plugin #930](https://gitcode.com/Ascend/op-plugin/issues/930)（文档）、[!6658](https://gitcode.com/Ascend/op-plugin/merge_requests/6658)（SparseAdam 训练优化器）、[!6664](https://gitcode.com/Ascend/op-plugin/merge_requests/6664)（MaxPool1d/2d 位置索引，CV）；[Ascend/msprobe #787](https://gitcode.com/Ascend/msprobe/issues/787)（文档）、[Ascend/mssanitizer #309](https://gitcode.com/Ascend/mssanitizer/issues/309)（指令桩 feature）、[mindspore #30007](https://gitcode.com/mindspore/mindspore/issues/30007)（feature）；[triton-ascend #4006](https://github.com/triton-lang/triton-ascend/issues/4006)（UB 容量查询 feature）、[#4003](https://github.com/triton-lang/triton-ascend/pull/4003) / [#4011](https://github.com/triton-lang/triton-ascend/pull/4011) / [#4012](https://github.com/triton-lang/triton-ascend/pull/4012) / [#4013](https://github.com/triton-lang/triton-ascend/pull/4013)（costmodel/GraphOptimize/TLA 工程）；[vllm #76643](https://github.com/vllm-project/vllm/issues/76643)（Responses 非 Harmony 接受）、[#76644](https://github.com/vllm-project/vllm/issues/76644)（MultiConnector 完成事件错分，资源释放类）、[#76724](https://github.com/vllm-project/vllm/issues/76724) / [#76737](https://github.com/vllm-project/vllm/pull/76737)（CPU MLA block_tables 越界崩溃）、[#76749](https://github.com/vllm-project/vllm/issues/76749) / [#76751](https://github.com/vllm-project/vllm/issues/76751) / [#76759](https://github.com/vllm-project/vllm/issues/76759)（CPU compressor 除零/越界）、[#76772](https://github.com/vllm-project/vllm/issues/76772) / [#76773](https://github.com/vllm-project/vllm/issues/76773) / [#76774](https://github.com/vllm-project/vllm/issues/76774) / [#76776](https://github.com/vllm-project/vllm/issues/76776)（CPU 输出容量未校验）、[#76831](https://github.com/vllm-project/vllm/issues/76831)（fp8 选 FLASHMLA 启动失败）、[#76843](https://github.com/vllm-project/vllm/issues/76843)（KV consumer mm budget 膨胀）、[#76846](https://github.com/vllm-project/vllm/issues/76846)（混合 KV 拷贝掩码程序性能/边界）、[#76868](https://github.com/vllm-project/vllm/issues/76868)（KV offload pinning 未开启，配置类）、[#76898](https://github.com/vllm-project/vllm/pull/76898)（KV lookup 重置性能）、[#76910](https://github.com/vllm-project/vllm/issues/76910) / [#76967](https://github.com/vllm-project/vllm/pull/76967)（Mooncake sleep 未 drain）、[#76920](https://github.com/vllm-project/vllm/issues/76920)（NVFP4 GC 泄漏）；[sglang #60570](https://github.com/sgl-project/sglang/issues/60570) / [#60572](https://github.com/sgl-project/sglang/pull/60572)（不支持的激活形状回退仍崩溃）、[#60374](https://github.com/sgl-project/sglang/pull/60374)（量化 qkv gate）、[#60530](https://github.com/sgl-project/sglang/pull/60530)（padded TP shard 裁剪）、[#60557](https://github.com/sgl-project/sglang/pull/60557)（causal_conv1d 填充行清零）、[#60581](https://github.com/sgl-project/sglang/issues/60581)（HiCache OOM 中止）、[#60628](https://github.com/sgl-project/sglang/pull/60628) / [#60641](https://github.com/sgl-project/sglang/pull/60641) / [#60657](https://github.com/sgl-project/sglang/pull/60657)（AMD/零 token 量化路径）；[NVIDIA/TensorRT-LLM #24469](https://github.com/NVIDIA/TensorRT-LLM/pull/24469) / [#24509](https://github.com/NVIDIA/TensorRT-LLM/pull/24509) / [#24541](https://github.com/NVIDIA/TensorRT-LLM/pull/24541)（错误刷新/workspace/准确率保护）；[flashinfer #11205](https://github.com/flashinfer-ai/flashinfer/pull/11205)（global_scale 校验）；[tenstorrent/tt-metal #71049](https://github.com/tenstorrent/tt-metal/pull/71049) / [#71068](https://github.com/tenstorrent/tt-metal/pull/71068) / [#71077](https://github.com/tenstorrent/tt-metal/pull/71077) / [#71182](https://github.com/tenstorrent/tt-metal/pull/71182) / [#71223](https://github.com/tenstorrent/tt-metal/issues/71223) / [#71253](https://github.com/tenstorrent/tt-metal/pull/71253)（测试/golden/断言）；[huggingface/transformers #52309](https://github.com/huggingface/transformers/pull/52309)（SAM-HQ 视觉 mask，非 LLM）。
- **R.24.5 沿用既有/未覆盖：** NPU 批次 `complete=false`：`Ascend/pytorch` pulls 第 2 页、`Ascend/torchair` pulls 第 2 页因分页总数在遍历中变化未取全（`fetched=172/111`，见第 2 节），这两仓窗口内 50/14 条新候选仅按索引/标题判定，未补页；其余 20 源 `complete=true`。窗口内新建 922 条（issue 286 / PR 636），深读约 70 条，其余 docs/perf/CI/feature/refactor 仅标题筛除，未逐条记录。GitHub 七仓 821 条新建（vllm 232、sglang 215、tt-metal 209、TRT-LLM 97、flashinfer 34、triton 18、transformers 16），多数查询受 200 条分页上限（见第 6 节），仅对标题/关键词高信号候选深读约 45 条，其余未逐条判定。

## 留观 · A5 GDN FwdH 在 V=256 尾块出现高列状态丢失和不确定性（2026-12-23）

[flashserve/flash-linear-attention-npu #1555](https://github.com/flashserve/flash-linear-attention-npu/issues/1555)。A5 复现同输入多次结果不同及高列增量异常。源码可见清零后复制 L1B，原作者将缺 PIPE_MTE2 屏障列为首要假设。 错误现象可信，具体时序因果未闭合。按未定位根因者留观规则优先跟进，不写成已确认漏屏障。

对清零和 DMA 顺序、屏障、输出同步分别做单开关试验，记录 V=256 尾列复跑差异。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1555#issuecomment-7976591700) · [源码 L395-L457](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/common/kernel_utils/block/block_mmad_pingpong_tla_multi.hpp#L395-L457) · [源码 L672-L701](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/common/kernel_utils/block/block_mmad_pingpong_tla_multi.hpp#L672-L701)

## 留观 · KDA Fwd C64 V2 的终态与 FP64 参考有偏差（2026-12-23）

[flashserve/flash-linear-attention-npu #1570](https://github.com/flashserve/flash-linear-attention-npu/issues/1570)。A5 上 T=15、g=0 的复测对 FP64 参考为 5470/16384（33.39%），对分阶段 BF16 写回及 FP32 累加参考为 100%，最大绝差约 1.49e-8。报告方另有 33 个长链或弱衰减用例离线对齐后仍未通过。 已复测的单例可由分阶段舍入解释，暂无额外算子异常证据。不能概括其余全部样本，也不能由 FP32 容器推定全程 FP32 计算。

多块弱衰减用例改用分阶段参考复测，并明确终态精度契约。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1570#issuecomment-7976812780) · [源码 L175-L198](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd_v2.cpp#L175-L198)

## 留观 · KDA Fwd V1 的输入形状及计分 dtype 需要分别核验（2026-12-23）

[flashserve/flash-linear-attention-npu #1571](https://github.com/flashserve/flash-linear-attention-npu/issues/1571)。维护者将 dt_bias 从 [65,128] 展平为接口要求的 [8320]，A5 对 FP16 两参考匹配率 99.9984% 与 99.9996%，BF16 为 84.30% 与 99.29%。源码明示 SCORE_T 选择 BF16 是出于指数跨度。 形状前提不一致，FP16 大面积失败未复现。BF16 差异尚不能定为非预期。

核对归档输入和调用前预处理，再对比同一入参的高精及分阶段参考。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1571#issuecomment-7976804819) · [源码 L846-L861](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_prepare.h#L846-L861)

## 不收录 · KdaGateCumsum 强相消用例与同序 FP32 参考一致（2026-12-23）

[flashserve/flash-linear-attention-npu #1574](https://github.com/flashserve/flash-linear-attention-npu/issues/1574)。Case 430 从独立接口迁移到融合接口后，gk 仍对 FP64 参考不达 99%，但两路径与同序 FP32 参考逐元素一致。基线为顺序 Add 累加。 现有证据支持有限精度顺序累加差异，未见精度契约冲突或模型最终输出损坏。仅作精度改进建议保留。

出现下游模型影响或精度契约新证据时再评估。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1574#issuecomment-7977956061) · [源码 L537-L567](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/kda/kda_gate_cumsum/op_kernel/kda_gate_cumsum_kernel.h#L537-L567)

## 不收录 · Ascend 950PR PixelDirect 重算闭边重心坐标时 FP32 顺序减法产生微负权重（2026-12-23）

[cann/ops-cv #2661](https://gitcode.com/cann/ops-cv/issues/2661)。Ascend 950PR arch35，全正 w 三角形闭边。Stage 1 覆盖正确，Stage 2 在除以 clipW 前以 FP32 计算 (1−β)−γ，导致 4 个前景 α 为微负，findicesOut 保持正确。维护方真机复现，!3820 记载定向 6/9 升至 9/9，另 300 例回归通过。 该问题有复现和修复证据，现有材料仅涉及传统光栅化。缺少大模型训练或推理调用证据，按当前范围不收录。issue 仍 open。!3688 closed 且 merged_at 为空。!3820 于 2026-12-17 合入 master，未核实包含该修复的正式发布版本。

有模型调用证据时再复评。核查包含 !3820 的发布版本。 [MR !3688](https://gitcode.com/cann/ops-cv/merge_requests/3688) · [MR !3820](https://gitcode.com/cann/ops-cv/merge_requests/3820) · [源码 L576-L585](https://gitcode.com/cann/ops-cv/blob/b0cf3a509ad7866d34e38a7f90bdf3efa0fde91a/image/rasterizer/op_kernel/arch35/rasterizer_kernel.h#L576-L585)

## 不收录 · Ascend 910B4 在闭边判定前先除后减，导致前景漏覆盖和重心权重归零（2026-12-23）

[cann/ops-cv #2671](https://gitcode.com/cann/ops-cv/issues/2671)。报告方给出 Ascend 910B4 arch22 正式轮 974/1000 通过、26 失败，其中 21 例归于内核漏边，另 5 例归于 golden 误报。c0070 在 (17,21) 的面号和重心权重同时为零。维护方仅要求补齐模板与证据，未见独立复现结论。 报告涉及传统图形光栅化，缺少大模型调用及影响证据。issue open。报告方补充说明当时无关联修复 PR，当前材料未提供合入或发布证据。

分别统计真实漏边和标杆误报。在出现大模型调用证据后复核影响。 [源码 L317-L355](https://gitcode.com/cann/ops-cv/blob/0cee39f40014924c587efacfd0f9845ed9bc0c8c/image/rasterizer/op_kernel/rasterizer.h#L317-L355)

## 留观 · Qwen3-VL 高分辨率输入出现 NaN 日志与错误回答（2026-12-23）

报告称昇腾 910B2、CANN 8.5.0 上处理 1920×1080 图片时，视觉编码器偶发 NaN，日志同时显示回退 CPU。同一问题重试回答改变。 跟进要求指明 ops-cv 算子，公开讨论未提供可定位调用栈、故障张量与最终输出之间的联系或修复。已关闭，不能据此归因给 patch embedding 或认定静默传播。

固定图片、解码种子与模型权重，跟踪视觉特征、CPU 回退后的实际输出及首个分歧算子。

[ops-cv #265](https://gitcode.com/cann/ops-cv/issues/265)

## 留观 · 仅含表头的精度报告在独立检查函数中被判通过（2026-12-23）

维护者确认用手工 CSV 直接调用精度检查函数会返回 0。!3562 已关闭。公开跟进指出缺乏真实 ST 全程零结果仍成功的证据。 测试条数与成功条数都为零会满足全量成功条件，但尚不能据此认定生产流程漏检。

核对实际执行退出状态、发现的测试数及结果行数，检查上游是否已阻断零样本。

[ops-cv #2640](https://gitcode.com/cann/ops-cv/issues/2640) · [ops-cv !3562](https://gitcode.com/cann/ops-cv/merge_requests/3562)

## 留观 · 普通比较器在数值运算之前异常中断（2026-12-23）

#153 的非连续输出经 !227 改为先连续化，#256 的 cosine 使用不存在的属性，维护者确认 !393 已修正。 属于无法验证，未证明错误数值已经通过。

比较相同的连续、非连续输入，确认真实计算并生成指标。

[ops-test-kit #153](https://gitcode.com/cann/ops-test-kit/issues/153) · [ops-test-kit #256](https://gitcode.com/cann/ops-test-kit/issues/256) · [ops-test-kit !227](https://gitcode.com/cann/ops-test-kit/merge_requests/227) · [ops-test-kit !339](https://gitcode.com/cann/ops-test-kit/merge_requests/339) · [ops-test-kit !393](https://gitcode.com/cann/ops-test-kit/merge_requests/393)

## 留观 · 高精度真值超出 FP32 表示范围时的仲裁待确认（2026-12-23）

#174 讨论真值超出 FP32 上限的输入，维护者要求对照新版精度标准的多轮复检口径。 尚缺明确应当放行的判例，不能直接认定工具错误。

用饱和与溢出策略分组复核。

[ops-test-kit #174](https://gitcode.com/cann/ops-test-kit/issues/174)

## 留观 · 扁平精度容差的负数曾仅告警放行（2026-12-23）

#199 的负值在扁平格式下继续解析，维护者称 !393 已统一报错。 非法声明可能影响旧结果，未证明合法用例受到影响。

用嵌套和扁平两种格式检查负值均被拒绝。

[ops-test-kit #199](https://gitcode.com/cann/ops-test-kit/issues/199) · [ops-test-kit !296](https://gitcode.com/cann/ops-test-kit/merge_requests/296) · [ops-test-kit !393](https://gitcode.com/cann/ops-test-kit/merge_requests/393)

## 留观 · 手工输入和标杆文件未装载或无法回读（2026-12-23）

#201、#266 的 ACLNN 装载分支未读取文件，!393 已补齐。#479 的 E5M2 文件写出 uint8 后读入失败，由 !554 修正。 已证实回放中断，尚无静默通过证据。

逐文件回环检查实际输入、参考的类型、形状和内容。

[ops-test-kit #201](https://gitcode.com/cann/ops-test-kit/issues/201) · [ops-test-kit #266](https://gitcode.com/cann/ops-test-kit/issues/266) · [ops-test-kit #479](https://gitcode.com/cann/ops-test-kit/issues/479) · [ops-test-kit !294](https://gitcode.com/cann/ops-test-kit/merge_requests/294) · [ops-test-kit !347](https://gitcode.com/cann/ops-test-kit/merge_requests/347) · [ops-test-kit !554](https://gitcode.com/cann/ops-test-kit/merge_requests/554) · [ops-test-kit !393](https://gitcode.com/cann/ops-test-kit/merge_requests/393)

## 留观 · 精度汇总未包含确定性或批一致性判断（2026-12-23）

#362、#404 维护者确认明细可失败而精度汇总和进程状态仍通过，后者属于已有文档约定。 精度和一致性分开报送，是否强制联合失败取决于流程要求。

消费汇总的任务必须分别读取确定性和批一致性结果。

[ops-test-kit #362](https://gitcode.com/cann/ops-test-kit/issues/362) · [ops-test-kit #404](https://gitcode.com/cann/ops-test-kit/issues/404) · [ops-test-kit !454](https://gitcode.com/cann/ops-test-kit/merge_requests/454)

## 留观 · 极端 float64 向量的余弦平方和上下溢（2026-12-23）

#421 维护者复现极小正交向量通过、极大相同向量失败，但指出样本为合成极值。 已知比较器边界，实际算子可达性尚无公开样本。

在能输出这些量级的正式用例中，用归一化余弦作对照。

[ops-test-kit #421](https://gitcode.com/cann/ops-test-kit/issues/421) · [ops-test-kit !513](https://gitcode.com/cann/ops-test-kit/merge_requests/513)

## 留观 · AscendQuantV2 示例参考没有计算非零 offset（2026-12-23）

#434 的 x=[0,1,−1]、scale=1、offset=3 应得 [3,4,2]。#438 是同一问题的需求单，维护者限定为示例。 只有复用示例并传非零 offset 才受影响，缺乏生产测试集复用证据。

检查实际标杆是否取第三个输入，对照非零偏移和饱和边界。

[ops-test-kit #434](https://gitcode.com/cann/ops-test-kit/issues/434) · [ops-test-kit #438](https://gitcode.com/cann/ops-test-kit/issues/438)

## 留观 · Conv2D 示例把非对称 padding 左右对调（2026-12-23）

#436 指出 GE 的上下左右传给 torch.pad 时被排列成右左上下。维护者限定为示例。 只在复制该示例且左右补齐不一致时适用。

用仅左侧非零的输入对照手算输出位置。

[ops-test-kit #436](https://gitcode.com/cann/ops-test-kit/issues/436)

## 留观 · DynamicQuantUpdateScatterV2 示例的第三方参考复用 CPU 计算（2026-12-23）

#440 指出所谓第三方路径把输入转为 NumPy，调用同一 CPU Golden 再送回设备。维护者仅将其视为框架示例。 与 INF-1760 同属参考独立性不足，尚未证实已被真实测试使用。

核对参与计算的实际设备和实现，注入单侧参考偏差验证独立性。

[ops-test-kit #440](https://gitcode.com/cann/ops-test-kit/issues/440)

## 留观 · 批一致性脚本未识别目录式输出文件（2026-12-23）

#469 的脚本只识别平铺文件，!541 已兼容 eager 子目录。 样本结果存在但无法读取，属证据链中断。

用相同结果分别按两种布局归档，验证配对数一致。

[ops-test-kit #469](https://gitcode.com/cann/ops-test-kit/issues/469) · [ops-test-kit !541](https://gitcode.com/cann/ops-test-kit/merge_requests/541)

## 留观 · MX 参考舍入先加半单位会把 0.5 的前驱提前进位（2026-12-23）

#480 和 !555 报告半单位两侧的 CPU 边界测试，尚无设备验证。 参考算法对恰好一半和前一个可表示值未作区分。

比较正负 0.5、两侧相邻值与有符号零，保持原输入精度。

[ops-test-kit #480](https://gitcode.com/cann/ops-test-kit/issues/480) · [ops-test-kit !555](https://gitcode.com/cann/ops-test-kit/merge_requests/555)

## 留观 · 转置低精度输入在搬运到设备或 NPU 标杆时失败（2026-12-23）

#486 涉及 FP4 转置权重，#671 的 NPU Golden 直接搬运 MXFP8 和 E8M0 转置视图触发 507018。!806 提议保留视图。 目前表现为显式搬运失败，不能判为内核精度错误。

分别对照连续基底和转置视图，先核验输入是否实际送达。

[ops-test-kit #486](https://gitcode.com/cann/ops-test-kit/issues/486) · [ops-test-kit #671](https://gitcode.com/cann/ops-test-kit/issues/671) · [ops-test-kit !623](https://gitcode.com/cann/ops-test-kit/merge_requests/623) · [ops-test-kit !627](https://gitcode.com/cann/ops-test-kit/merge_requests/627) · [ops-test-kit !806](https://gitcode.com/cann/ops-test-kit/merge_requests/806)

## 留观 · TND 和分页 KV 需要按逻辑样本映射做批一致性检查（2026-12-23）

#497、!583 说明按物理坐标切 token 或压缩输出可能错位，提出按序列长度、页表和压缩关系定位。 属于映射能力扩展，尚不足以确认线上漏检。

先用已知对应的样本对检查有效行，再交换物理页验证逻辑等价。

[ops-test-kit #497](https://gitcode.com/cann/ops-test-kit/issues/497) · [ops-test-kit !583](https://gitcode.com/cann/ops-test-kit/merge_requests/583)

## 留观 · 确定性检查覆盖未定义区域，可能引入无关差异（2026-12-23）

#514 描述 Compressor 实际只定义部分容量，精度插件使用 mask，确定性检查却处理整块输出。 尚无充足的真实误判日志。

只改未定义区域，观察有效样本判定能否保持稳定。

[ops-test-kit #514](https://gitcode.com/cann/ops-test-kit/issues/514)

## 留观 · cosine 未隔离特殊值，相同输入也得到 NaN 相似度（2026-12-23）

#552 的同位 NaN 或 Inf 直接污染点积和平方和，!652 提出复用特殊位规则。 维护者确认纯 CPU 合成样本，正式算子触发证据不足，已关闭。

覆盖双方同位、单侧和异号无穷，独立验证剩余有限位。

[ops-test-kit #552](https://gitcode.com/cann/ops-test-kit/issues/552) · [ops-test-kit !652](https://gitcode.com/cann/ops-test-kit/merge_requests/652)

## 留观 · 标杆文件不能区分同一存储类型下的不同计算精度（2026-12-23）

#563 维护者确认命名只有存储类型，普通计算与 Promote 计算可能同名。 有实际来源歧义，单凭命名不能证明已经误用某个标杆。

在同一目录分别生成普通和升精度文件，核查回放选择及元数据。

[ops-test-kit #563](https://gitcode.com/cann/ops-test-kit/issues/563)

## 留观 · uint1 将 uint8 所有非零值压成 1 导致偏置（2026-12-23）

#582、#583 为同一复现，维护者指出只有主机合成证据，!689 提出均衡抽样。 生成器层存在偏置，未见真实算子遗漏分支的证据。

在实际掩码用例上核对打包前和解包后的比特分布。

[ops-test-kit #582](https://gitcode.com/cann/ops-test-kit/issues/582) · [ops-test-kit #583](https://gitcode.com/cann/ops-test-kit/issues/583) · [ops-test-kit !689](https://gitcode.com/cann/ops-test-kit/merge_requests/689)

## 留观 · 按单维基底克隆转置权重可能使设备侧误认方向（2026-12-23）

!582 说明非连续视图恢复出的基底形状不匹配，A16W4 权重可能误判 K 维。已合并但提交说明未做设备验证。 主机结构证据充分，尚缺真实设备前后对照。

比较克隆前后基底描述、转置判定及相同权重的实际输出。

[ops-test-kit !582](https://gitcode.com/cann/ops-test-kit/merge_requests/582)

## 留观 · UniqueSpec 示例错误地将两路实测彼此配对（2026-12-23）

#600 中实际输出在前、参考在后，示例按相邻项比较，两个实际输出都错也可能通过。!695 提出改为前后半段对应配对。 维护者明确该示例不进入安装和执行链，保留复用风险。

令两个实测完全相同但均错误，确保与对应参考逐一比较。

[ops-test-kit #600](https://gitcode.com/cann/ops-test-kit/issues/600) · [ops-test-kit !695](https://gitcode.com/cann/ops-test-kit/merge_requests/695)

## 留观 · TF 图签名未还原 TensorList 层级（2026-12-23）

#621、#644 的 AccumulateNV2 等在图模式参数绑定失败，!782 已按嵌套签名恢复。 显式阻断用例，无假通过证据。

验证单成员、多成员列表在 eager、静态图和动态图的绑定一致。

[ops-test-kit #621](https://gitcode.com/cann/ops-test-kit/issues/621) · [ops-test-kit #644](https://gitcode.com/cann/ops-test-kit/issues/644) · [ops-test-kit !782](https://gitcode.com/cann/ops-test-kit/merge_requests/782)

## 留观 · 正态分布整数采样会越过小数边界（2026-12-23）

#695 的 256 个 INT32 样本中有 135 个越出唯一合法整数。维护者复现但建议使用有实际宽度的整数区间，不计划修复。 与均匀采样处理不同，限于这个备数配置，尚无支持契约。

先声明有采样宽度的整数范围，核对 normal 和 uniform 的区间外样本数。

[ops-test-kit #695](https://gitcode.com/cann/ops-test-kit/issues/695) · [ops-test-kit !823](https://gitcode.com/cann/ops-test-kit/merge_requests/823)

## 留观 · 三方特殊值互异时硬失败与待复核的标准差异（2026-12-23）

#702 提出标准和实现不一致，!835、!846 都提议转为待复核，尚未合并。 三方互异缺少可信多数，不能据此确认设备错误或认定通过。

区分同号无穷、异号无穷、NaN 与有限值，核验标准和最终状态。

[ops-test-kit #702](https://gitcode.com/cann/ops-test-kit/issues/702) · [ops-test-kit !835](https://gitcode.com/cann/ops-test-kit/merge_requests/835) · [ops-test-kit !846](https://gitcode.com/cann/ops-test-kit/merge_requests/846)

## 留观 · Host tiling 测试容量未按具体产物声明设置（2026-12-23）

#704 指出 Host 使用默认容量而非 opParaSize，!838、!839 提议传递实际容量。 可能漏测产物容量约束，未见真实算子错误通过的直接证据。

核对产物声明和测试上下文容量，记录约束检查是否触发。

[ops-test-kit #704](https://gitcode.com/cann/ops-test-kit/issues/704) · [ops-test-kit !838](https://gitcode.com/cann/ops-test-kit/merge_requests/838) · [ops-test-kit !839](https://gitcode.com/cann/ops-test-kit/merge_requests/839)

## 留观 · 相邻 FP64 端点生成正态样本时标准差归零（2026-12-23）

#706 给出中点贴到上界和次正规区间下溢两种触发，!844 提议修复。 当前可证备数中断，尚无错误结果被判通过的证据。

以相邻可表示值做上下界，检查退化分布和显式错误。

[ops-test-kit #706](https://gitcode.com/cann/ops-test-kit/issues/706) · [ops-test-kit !844](https://gitcode.com/cann/ops-test-kit/merge_requests/844)

## 留观 · MC2 参考工具中的类型字符串映射错误（2026-12-23）

!848 指出 getStrDtype 的重复键使 float32 映射为 fp16，int8 映射为 int16，缺失 float16。 目前只有映射层测试，暂无正式比较受影响的样例。

从实际参考调用核对输入类型、导出的字符串和消费端解释。

[ops-test-kit !848](https://gitcode.com/cann/ops-test-kit/merge_requests/848)

## 留观 · GDN FwdH 的 v_new 出现非有限值（2026-12-23）

910B、CANN 9.0.0、BF16，B=1、T=64、H=4，报告给出全零与省略初态两种调用，称 v_new 出现 NaN。 缺少两种调用的逐项实测、版本定位和修复，不能套用 A5 的 #236。

固定输入检查各阶段有限性，分别保存初态为空和为零的 h、v_new，与逐块参考对照。

[flash-linear-attention-npu #39](https://github.com/flashserve/flash-linear-attention-npu/issues/39)

## 留观 · 分段 KDA 的中间结果依赖未明确表达（2026-12-23）

开放 PR 为后续阶段新增 Aqk、Akk、w、u 等显式输入槽位，case16384_bnsd 修订方案报告 o 最大绝对误差约 2.15e−4。 缺少同一输入修改前的失败记录，不能把通过的单次结果视为依赖缺失已导致可复现错算。

比较原版和仅补显式输入版本，重复检查阶段间产物与最终输出。

[flash-linear-attention-npu PR #163](https://github.com/flashserve/flash-linear-attention-npu/pull/163)

## 留观 · KKT 开发版尾块与写回宽度不一致（2026-12-23）

#319 说明在 #283 的 Catlass 开发路径上，尾块有效列数小于 Fixpipe 处理宽度时出现 NaN 或错位。改为固定 BT 后由 AIV 屏蔽无效列。 旧版 #283 未合入，#319 连同修正一起合入，未证明有缺陷的版本曾出现在上游主线。

比较 #283 与 #319 的部分尾块及变长读回值，并与后续 #475 的有效长度搬运分开。

[flash-linear-attention-npu PR #283](https://github.com/flashserve/flash-linear-attention-npu/pull/283) · [flash-linear-attention-npu PR #319](https://github.com/flashserve/flash-linear-attention-npu/pull/319)

## 留观 · A2 多个混合尾长用例出现成片非有限值（2026-12-23）

测试 PR 报告 A2 的 mixed-tail 在 1K、1.5K、2K、4K、8K 两种重算模式共 10 例出现非有限值，1K 留存结果复核时两份 CPU 参考均有限。 缺少定位根因的独立修复。与 #440 等 KDA 尾块问题症状重叠，未建立一一映射。

在已合入尾块修复的版本复用原始矩阵，分析首个异常阶段及重算开关差异。

[flash-linear-attention-npu PR #297](https://github.com/flashserve/flash-linear-attention-npu/pull/297)

## 留观 · KKT 尾块读取超出有效列（2026-12-23）

#324 报告 Ascend 950 变长末块按 BT 搬运触发 507015。#475 和 #476 限制列数、清零 L1 补齐区并修正 GM 到 UB 行步长，上游给出内存检查 7/7 和 200/200。 内存检查通过不能证明此前已经发生数值错误。两条已合入 PR 明示精度和确定性未验证。

对尾长 1、15、16、BT−1 分别检查内存和每行结果，与 CPU 参考比较。

[flash-linear-attention-npu PR #324](https://github.com/flashserve/flash-linear-attention-npu/pull/324) · [flash-linear-attention-npu PR #475](https://github.com/flashserve/flash-linear-attention-npu/pull/475) · [flash-linear-attention-npu PR #476](https://github.com/flashserve/flash-linear-attention-npu/pull/476)

## 留观 · KDA 单尾块递推与多阶段同步争议（2026-12-23）

两个开放 PR 均关联 #325。维护者在后续主线对 T=63 的单尾块与同步边界复测，两个确定性用例各 50 轮通过。 原报告混合多个问题，后续主线未复现，未见单项修复前后隔离对照。

固定原始版本、初态与变长元数据，分别对照尾块的递推恒等式和同步状态。

[flash-linear-attention-npu #325](https://github.com/flashserve/flash-linear-attention-npu/issues/325) · [flash-linear-attention-npu PR #306](https://github.com/flashserve/flash-linear-attention-npu/pull/306) · [flash-linear-attention-npu PR #430](https://github.com/flashserve/flash-linear-attention-npu/pull/430) · [#325 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/325#issuecomment-5757551908)

## 留观 · A5 KDA 短尾块重复运行输出位模式变化（2026-12-23）

Ascend 950PR、CANN 9.2.0、主线 0d30f60e3，T=15、非零随机初态时 attn_out 偶发差异。开放 PR 同时调整 Finalize 事件和 Post-WU 别名处理，报告 A2、A5 各 52/52 通过。 Post-WU 与 #440 的工作区别名问题相关，系数事件未提供单独消融，尚不能单列独立根因。

在 #440 修复后基线上逐项切换 Finalize 事件修正，重复检查零和非零初态。

[flash-linear-attention-npu #349](https://github.com/flashserve/flash-linear-attention-npu/issues/349) · [flash-linear-attention-npu PR #350](https://github.com/flashserve/flash-linear-attention-npu/pull/350)

## 留观 · FwdO 空子块仍构造指针和执行搬运（2026-12-23）

仅余 1 个 token 时第二个 AIV 子块无有效行，修复后提前退出。作者报告 A2、A5 的 200 条 ATK 验证通过。 改动前描述的是卡住或访问异常风险，未给出有效输出行被污染的对照。

在尾长 1 与 2 下比较有效行输出并行做内存检查。

[flash-linear-attention-npu PR #359](https://github.com/flashserve/flash-linear-attention-npu/pull/359)

## 留观 · KKT 重复调用时事件可能重复初始化（2026-12-23）

#360 报告 A5 MMAD 硬事件复用风险。#361 关闭未合，#514、#546 仍开放，其 A5 精度矩阵修改前后都为 600/600。 事件风险存在，现有对照未呈现数值退化。

固定输入反复调用并交替不同形状，分别比对结果和事件检查。

[flash-linear-attention-npu #360](https://github.com/flashserve/flash-linear-attention-npu/issues/360) · [flash-linear-attention-npu PR #361](https://github.com/flashserve/flash-linear-attention-npu/pull/361) · [flash-linear-attention-npu PR #514](https://github.com/flashserve/flash-linear-attention-npu/pull/514) · [flash-linear-attention-npu PR #546](https://github.com/flashserve/flash-linear-attention-npu/pull/546) · [#360 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/360#issuecomment-5748236831)

## 留观 · GDN 变长短尾块仅终态误差明显升高（2026-12-23）

910B3、CANN 8.5.1，复现来自 yjmyl 的 chw 分支 e0fb894。尾长 1 至 15 的 final_state 最大绝对误差约 0.03 至 0.05，o 约为 3.05e−5。 增加子块屏障未改善，报告没有确定根因。未证明上游 #468 就是对此问题的修复。

在原分支与上游同输入扫尾长 1、15、16、17，分别检查 o 和终态，对照 BF16 与 FP32 初态。

[flash-linear-attention-npu #407](https://github.com/flashserve/flash-linear-attention-npu/issues/407)

## 留观 · A5 KDA 短尾与常规路径有 63 条终态未过精度（2026-12-23）

提案记录 200 个用例均执行，137 个通过，跨 key1 和 key2 仍有 63 个 final_state 失败。 解决 launch 卡住或通过确定性检查，均不足以说明已解决终态偏差。报告缺少逐例归因。

保留原 63 个用例并核对修复后结果，分别检查初态、分块更新和终态。

[flash-linear-attention-npu #428](https://github.com/flashserve/flash-linear-attention-npu/issues/428)

## 留观 · 递推 KDA 在 K=128 时调整片上状态缓冲（2026-12-23）

主线和 v26.9.0 补丁涉及 recurrent_kda 工作区和状态输出处理。 未给出调整前后同一输入的数值偏差或现场故障记录。

核对 K=128 下状态输入输出与非连续步长，并检查缓冲区使用。

[flash-linear-attention-npu PR #463](https://github.com/flashserve/flash-linear-attention-npu/pull/463) · [flash-linear-attention-npu PR #484](https://github.com/flashserve/flash-linear-attention-npu/pull/484)

## 留观 · GDN 省略可选 A 时路径选择及多阶段写回风险（2026-12-23）

旧实现将 A 为空视为 Prepare 条件，使自然指数推理进入要求 exp2 和归一化的路径。PR 还改动流水依赖和输出，完整双标杆两模式各 500/500。 多项修复共同验证，未显示旧路由返回了错误数值还是拒绝执行。

固定合法自然指数输入，仅切换可选 A 和 cumsum，比较路径选择、状态及主输出。

[flash-linear-attention-npu PR #518](https://github.com/flashserve/flash-linear-attention-npu/pull/518)

## 留观 · 融合 GDN 私有 tiling 与公开实现可能冲突（2026-12-23）

#542 隔离私有 WU、H、O tiling 与 FwdH 注册，作者明示特定 shape 的访问异常未复现。 不能把结构隔离改动认定为该形状的已证实修复。

固定安装包和加载顺序，核对实际 tiling 类型、形状与输出差异。

[flash-linear-attention-npu PR #542](https://github.com/flashserve/flash-linear-attention-npu/pull/542)

## 留观 · MindSpore 调用 SolveTri 后返回空结果（2026-12-23）

维护者用 910B 上的 BF16、TND、变长样例验证 aclnn 入口可执行，建议核对实际 dtype、块长和元数据。 未证实是内核计算问题，类型转换未生效仅为推测。

在入口记录真实 dtype、shape 和调用状态，检查返回张量与有效块元数据。

[flash-linear-attention-npu #550](https://github.com/flashserve/flash-linear-attention-npu/issues/550) · [#550 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/550#issuecomment-5691658384)

## 留观 · SolveTri 部分用例的确定性报告未能复现（2026-12-23）

A2、A3 原报告称部分用例确定性异常。评论给出 50 轮 accuracy_dc 通过记录。 没有同版本同种子的修复前后差异，不能归于 #554。

固定原失败 ID、输入和设备，逐轮保留输出位模式与形状信息。

[flash-linear-attention-npu #555](https://github.com/flashserve/flash-linear-attention-npu/issues/555) · [#555 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/555#issuecomment-5724557489)

## 留观 · A5 FwdO 的 Stage5 缩放顺序与 Triton 不同（2026-12-23）

旧路径先加后乘，开放 PR 改为各项先乘再加，称已在 T=348 的形状与 GPU 对照。 缺少前后误差、门限及通过结果。问题由管理规则关闭。

冻结两项中间值，比较两种浮点运算顺序的误差及最终输出。

[flash-linear-attention-npu #563](https://github.com/flashserve/flash-linear-attention-npu/issues/563) · [flash-linear-attention-npu PR #564](https://github.com/flashserve/flash-linear-attention-npu/pull/564) · [#563 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/563#issuecomment-7430939444)

## 留观 · KDA 门控暂存区缺少读完后再写的依赖（2026-12-23）

#575 的 racecheck 检出 UB 读后写风险。#700 为标量暂存复用补同步，原告警消失，#776 回移到 v26.9.1。 可证实的是竞争告警，未给出由此导致的有效输出偏差，不能据此确认 #325 的症状。

同时运行竞争检查及重复输入数值对照，逐项核对门控前缀和及尾块。

[flash-linear-attention-npu #575](https://github.com/flashserve/flash-linear-attention-npu/issues/575) · [flash-linear-attention-npu PR #700](https://github.com/flashserve/flash-linear-attention-npu/pull/700) · [flash-linear-attention-npu PR #776](https://github.com/flashserve/flash-linear-attention-npu/pull/776) · [#575 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/575#issuecomment-5776768748)

## 留观 · GDN 前向精度复检原始失败集未完整对齐（2026-12-23）

首次 CT 复检 10 例中 7 例失败。评论指定 #522、#650 的前缀和及测试改动，后续日志仅显示 5 例全部通过。 复测未列出与原失败用例逐一对应的证据，无法断言原 7 例全部修复或归因于单一算法。

按原 10 个用例 ID 和量化输入重跑，分开比较 cumsum、其他中间输出和主输出。

[flash-linear-attention-npu #731](https://github.com/flashserve/flash-linear-attention-npu/issues/731) · [flash-linear-attention-npu PR #522](https://github.com/flashserve/flash-linear-attention-npu/pull/522) · [flash-linear-attention-npu PR #650](https://github.com/flashserve/flash-linear-attention-npu/pull/650) · [#731 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/731#issuecomment-5806330872) · [#731 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/731#issuecomment-5809218499)

## 留观 · A5 KDA 多组精度异常的统计口径不一致（2026-12-23）

报告列出 286 条精度失败和 2150 条超时，但下文仅 h=4、t=1 一组便声称 577 条失败。分组数字与 #872 重合。 分组计数超过该报告精度失败总量。没有逐例记录证明与其他平台的调度、工作区或尾块问题同因。

按设备、布局、头数、序列长度重新导出失败样本，区分超时和数值异常后分别复现。

[flash-linear-attention-npu #875](https://github.com/flashserve/flash-linear-attention-npu/issues/875)

## 留观 · GDN 输出与掩码阶段复用局部缓冲区的竞争待分离（2026-12-23）

A2 V=256 变长 case 1162 在性能优化期间的探针复现 60/60。旧差异中 Muls 在 MTE3_V 等待前，新版本把等待提前，作者记录整组回归通过。 探针所属版本与上游基线的对照不足，且同一 PR 同时改写掩码分片和流水。尚不能确认已发布版本存在相同竞争。

在上游父提交、引入分片的中间提交、仅移动等待点的版本固定种子逐一回放。

[flash-linear-attention-npu PR #941](https://github.com/flashserve/flash-linear-attention-npu/pull/941) · [代码 block_epilogue_gdn_fwdo_output.hpp](https://github.com/flashserve/flash-linear-attention-npu/blob/d8fa4876b3013948dd3ebdeb5f278f699a099f02/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_o/op_kernel/epilogue/block/block_epilogue_gdn_fwdo_output.hpp)

## 留观 · Triton KKT 在不同进程中间歇返回有限错误值（2026-12-23）

Ascend 910C、26.9.1、CANN 9.2.1。报告给出的两组种子各 8/8 次出错，最大绝差分别为 7.73 和 8.51。AscendC 对照在其中一组为 0/1000。较早进程也曾连续通过。 多节点复现支持现象存在，尚无责任代码和单独修复对照。与 AscendC 的 CPU 标杆争议分开处理。

保存相同输入和中间张量，在新进程及同进程多轮复测，按后端独立比对。

[flash-linear-attention-npu #1165](https://github.com/flashserve/flash-linear-attention-npu/issues/1165)

## 留观 · KDA chunk32 单 token 用例重复运行时精度判定不稳定（2026-12-23）

A5 135 条中 134 条通过。第 112 例带初态，T=1，output_0 平均相对误差比例 1.740736，阈值 1.5，复跑三次依次失败、通过、失败。 PR 清理实现格式，作者未将超差归因于该变更。同输入和同环境的原版对照不足。

冻结输入、标杆和种子，保存每轮输出，对照原实现和清理后的实现。

[flash-linear-attention-npu PR #1203](https://github.com/flashserve/flash-linear-attention-npu/pull/1203)

## 留观 · GDN Preload 等待信号的环形队列索引变更待验证（2026-12-23）

两份已合入补丁均把 vec2Done 的下标从循环序号 i 改为基于 runningQ.head 取模的 streamId。标题称发生计算溢出，正文缺少触发输入与修复前后数值。 代码可确认修改了同步目标，但无法从标题推断是算术溢出、非有限值还是其他表现。

构造队头非零和回绕场景，逐流记录等待对象及状态输出，和串行版本对照。

[flash-linear-attention-npu PR #1204](https://github.com/flashserve/flash-linear-attention-npu/pull/1204) · [flash-linear-attention-npu PR #1205](https://github.com/flashserve/flash-linear-attention-npu/pull/1205) · [代码 gdn_fwd_h_kernel_preload.hpp](https://github.com/flashserve/flash-linear-attention-npu/blob/eae49eac38666ee8718f6c6606c4d71521555ac7/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/gemm/kernel/gdn_fwd_h_kernel_preload.hpp)

## 留观 · GDN 分块前向终态与中间态超差，调度归因缺乏版本对照（2026-12-23）

A5 35b8c19 的 ATK 失败槽按执行器顺序为 final_state 和 h。跟进称旧 packed 路径仅按序列分核，但 #1435 旧代码外层按 headBegin_ 和 aicNum_ 分头，内层循环序列。新代码展平两维，后续两个版本的 16 条均通过。 旧实现与评论中的根因描述矛盾。原例未展示 packed 元数据，缺少相同输入对旧版的回放。非零缩放与零缩放哨兵问题应分开。

固定执行器、样本和输入，比较 35b8c19 与 00e7284e 的定长和 packed 路径，逐头追踪 h、final_state。

[flash-linear-attention-npu #1207](https://github.com/flashserve/flash-linear-attention-npu/issues/1207) · [flash-linear-attention-npu PR #1435](https://github.com/flashserve/flash-linear-attention-npu/pull/1435) · [#1207 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1207#issuecomment-7642136431) · [代码 chunk_gated_delta_rule_fwd_32.h](https://github.com/flashserve/flash-linear-attention-npu/blob/a9f103db312b5a4a531228bc606726d0e25d16b3/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch35/chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32.h)

## 留观 · GDN Preload 的双重衰减描述缺少旧版本实现佐证（2026-12-23）

两个合入补丁的旧版更新路径均只看到一次 Muls。新代码的两处调用分属互斥的 FP32 递推分支。作者称双重衰减对应 140 条失败，又单独说明尾块广播范围问题对应 2 条失败。 不能确认所谓双重衰减存在于修复前的上游版本，可能来自开发中间态。广播分段和 FP32 递推属于不同变更，整组 5600 例通过不能拆分为各项独立证据。

保留旧版本、开发中间提交和最终提交，在固定门控下核对每步衰减次数，并独立开关尾块广播分段。

[flash-linear-attention-npu PR #1413](https://github.com/flashserve/flash-linear-attention-npu/pull/1413) · [flash-linear-attention-npu PR #1414](https://github.com/flashserve/flash-linear-attention-npu/pull/1414) · [代码 block_epilogue_gdn_fwdh_update_preload.hpp](https://github.com/flashserve/flash-linear-attention-npu/blob/0d1a919a0e0b49c588ecb8aa58002343cef97a59/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/epilogue/block/block_epilogue_gdn_fwdh_update_preload.hpp) · [代码 block_epilogue_gdn_fwdh_update_preload.hpp](https://github.com/flashserve/flash-linear-attention-npu/blob/ad1e2a9ab22ba9e6bb13dd5560ae871190a77002/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/epilogue/block/block_epilogue_gdn_fwdh_update_preload.hpp)

## 留观 · Kimi Linear 实际预填输入的逐 token 输出偏差仍待定位（2026-12-23）

Ascend950DT、vllm-ascend v0.32.0rc1 的 T=17 输入，报告称 chunk_kda 终态最大差约 0.00105，而逐 token 输出最大差约 0.074。维护者只核实 26.9.1 的 recurrent_kda 单段上限为 8，v26.11.0 重跑该递推路径正常。 两个入口的支持范围和输出问题不同。递推入口超规格可解释其自身失败，不能据此判断分块前向偏差已解决。

在各版本支持的输入范围内分开回放两条路径，分别比对逐 token 输出、终态及块内外贡献。

[flash-linear-attention-npu #1419](https://github.com/flashserve/flash-linear-attention-npu/issues/1419) · [#1419 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1419#issuecomment-7272842843)

## 留观 · KDA C64 的 K128 BF16 路径调整缺少单项故障对照（2026-12-23）

PR 同时扩展尺寸、输入 dtype、空序列及 BF16 数值路径，报告给出集成候选的精度与性能验证，关闭未合入。 缺少可独立复核的旧版失败样本与单一变更对应关系。

固定 K128 和原输入，逐项切换 gate 与中间状态精度，保留第一次差异的位置。

[flash-linear-attention-npu PR #1496](https://github.com/flashserve/flash-linear-attention-npu/pull/1496)

## 留观 · KDA C64 集成修复中的前向门控变化缺少独立故障对照（2026-12-23）

集成 PR 以补偿公式保留 softplus 负尾，另含状态导出、梯度和校验变更。作者注明测试取自集成候选，另有反向 dg 超差随参考侧 WY 写回改变。 缺少前向旧版、仅替换尾部公式后的同输入输出对照。反向参考差异无法证明前向内核出错。

独立固定负尾输入和 gate 放大倍率，分别记录激活值、状态与输出，再对照高精度参考。

[flash-linear-attention-npu PR #1599](https://github.com/flashserve/flash-linear-attention-npu/pull/1599)

## 留观 · KDA KV64 的 BF16 输出在门控输入适配前已超差（2026-12-23）

T=65、H=3、seed 101 时，KV64 的 20 条 BF16 样本误差比为 0.005005 至 0.005090，均超过 0.005。原基线手工转换输入也得到相同结果。 FP16 门控输入适配无法解释基线偏差。尚不能确认和非方形规格或其他门控舍入同因。

固定输入与初态分开比较 KV64、KV128 的首个误差位置和独立递推参考。

[flash-linear-attention-npu PR #1630](https://github.com/flashserve/flash-linear-attention-npu/pull/1630)

## 留观 · KDA BF16 非方形前向超差仍需区分参考误差与实现问题（2026-12-23）

64×32、seed 101、H=3、T=65 的 SAVE 和重算路径均报告误差比 0.0050066，稍高于 0.005。独立补零到 64×64 后再裁剪的基线与该结果逐位一致。 现有证据不能归因为新增规格处理。#1634 明确历史差异尚待对当前包复测。

保留阈值和种子，比较原生、补零裁剪、独立高精度递推三组结果。

[flash-linear-attention-npu PR #1632](https://github.com/flashserve/flash-linear-attention-npu/pull/1632) · [flash-linear-attention-npu PR #1634](https://github.com/flashserve/flash-linear-attention-npu/pull/1634)

## 留观 · 显式传入负一的卷积缓存更新异常缺少可复现输入（2026-12-23）

CANN 9.3.0、main 报告 causal_conv1d_update 传 null_block_id=-1 时异常。关联开放 PR 只描述调整适配层，对应报告未给出状态索引或误差。 与 #1036 中 None 被错误转为 0 的证据不同。直接传入负值时究竟哪些行发生异常仍未确认。

分别用省略参数、None、-1、0 及混合状态索引，保存更新前后逐行值并核对实参。

[flash-linear-attention-npu #1666](https://github.com/flashserve/flash-linear-attention-npu/issues/1666) · [flash-linear-attention-npu PR #1664](https://github.com/flashserve/flash-linear-attention-npu/pull/1664)

## 留观 · AscendC KKT 严格下三角比对集中失败（2026-12-23）

Ascend 950、26.9.1 的 ATK 共 55 例，3 条执行失败，52 条完成但均未通过比较，匹配率约 0.51 至 0.57。维护者回复迁移计划，未给出根因。 高占比零元素会影响全矩阵统计。其他版本测试代码存在 beta 广播方向争议，尚未核实本次执行器版本及其参考实现。

核对真实形状而非占位字段，用独立标量公式按行施加 beta，分别比较下三角非零区及其余零区。

[flash-linear-attention-npu #1693](https://github.com/flashserve/flash-linear-attention-npu/issues/1693) · [#1693 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1693#issuecomment-7829001455)

## 留观 · A2 ChunkFwdH 矩阵流水复用 L0C 的写序风险（2026-12-23）

#1726 在 C2 到下一轮 C1 之间补矩阵流水屏障。修复方报告 30 条 mssanitizer 测试通过，#1729 为 v26.12.0 回合提案。 跨核信号和矩阵流水的排序范围不同。旧版竞争告警未附带实际数值偏差。

沿相同几何重复执行，逐块比较状态并对照有无矩阵流水屏障的结果。

[flash-linear-attention-npu PR #1726](https://github.com/flashserve/flash-linear-attention-npu/pull/1726) · [flash-linear-attention-npu PR #1729](https://github.com/flashserve/flash-linear-attention-npu/pull/1729) · [代码 chunk_fwd_h_utils.h](https://github.com/flashserve/flash-linear-attention-npu/blob/1fbd299ef1ddcc54b552fc94bacdf63c76a3c0fd/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_utils.h)

## 留观 · A6 卷积原地更新跨窗口时可能重读上一窗口输出（2026-12-23）

#1737 指出显式 out=x 后若从全局内存重取历史行，第一窗口的输出可能被当成第二窗口的输入。#1697 跟进显示默认原地变更已移除，报告 24 条 update 与 4 条 ESL 跨窗回归通过。 尚缺修复前上游版本在显式别名条件下的逐项错误对照。报告另列 varlen-qsl 在两版完全相同的偏差，不能归于本问题。

在相同输入下比较 out=x 与独立输出缓冲，逐窗核对原始历史行、输出和 conv_state。

[flash-linear-attention-npu #1737](https://github.com/flashserve/flash-linear-attention-npu/issues/1737) · [flash-linear-attention-npu PR #1697](https://github.com/flashserve/flash-linear-attention-npu/pull/1697) · [#1697 讨论](https://github.com/flashserve/flash-linear-attention-npu/pull/1697#issuecomment-7859858804)

## 不收录 · 传统光栅化深度离散化导致近邻面排序丢失（2026-12-23）

两份报告描述 arch22 先对深度乘 262144 再截断，小于量化步长的差值可能被当作平局。!2195 已合入，另两份提案关闭。 几何绘制的面排序误差。现有材料没有把这一输入条件与大模型推理结果关联，不能只凭仓库支持混元 3D 纳入主库。

需要实际模型的可追踪调用和输出影响证据。

[ops-cv #1109](https://gitcode.com/cann/ops-cv/issues/1109) · [ops-cv #2132](https://gitcode.com/cann/ops-cv/issues/2132) · [ops-cv !1857](https://gitcode.com/cann/ops-cv/merge_requests/1857) · [ops-cv !2195](https://gitcode.com/cann/ops-cv/merge_requests/2195) · [ops-cv !3012](https://gitcode.com/cann/ops-cv/merge_requests/3012)

## 不收录 · 确定性选项咨询、性能采样和批比较能力需求（2026-12-23）

#18 后续指出已有命令行设置方式，#429 讨论性能重复次数，#462 要求增强用例表达和批比较。 这些记录本身不证明精度误判。

以实际运行记录为依据评估相关缺陷。

[ops-test-kit #18](https://gitcode.com/cann/ops-test-kit/issues/18) · [ops-test-kit #429](https://gitcode.com/cann/ops-test-kit/issues/429) · [ops-test-kit #462](https://gitcode.com/cann/ops-test-kit/issues/462)

## 不收录 · 报告展示、校验退出方式和空目录回退缺少精度错判证据（2026-12-23）

#39 是指标显示约定，#315 由校验表报告无效，#491 允许空目录时重新生成，#502 对比的日志与 CSV 算子名不同。 各项无法证明数值比较出错。

核对同一用例、同一执行通路的实际输出和判据。

[ops-test-kit #39](https://gitcode.com/cann/ops-test-kit/issues/39) · [ops-test-kit #315](https://gitcode.com/cann/ops-test-kit/issues/315) · [ops-test-kit #491](https://gitcode.com/cann/ops-test-kit/issues/491) · [ops-test-kit #502](https://gitcode.com/cann/ops-test-kit/issues/502)

## 不收录 · 静态审查提出的潜在异常仍缺复现路径（2026-12-23）

#53、#56 的回复要求补充日志或具体用例，#55 描述测试管理代码问题。 尚不足以证明目标算子的测试结论失真。

需要正式用例、输入及被错误判定的输出。

[ops-test-kit #53](https://gitcode.com/cann/ops-test-kit/issues/53) · [ops-test-kit #55](https://gitcode.com/cann/ops-test-kit/issues/55) · [ops-test-kit #56](https://gitcode.com/cann/ops-test-kit/issues/56)

## 不收录 · 同元素数的不同 shape 通过数值比较属于约定（2026-12-23）

#233、#439 维护者说明数值层比较元素数和数值，shape 校验由上游契约承担。 单独调用展平比较器不能证明真实执行漏检。输出数目不一致另行核查。

需在正式入口复现错误形状绕过契约，或单列 shape 断言。

[ops-test-kit #95](https://gitcode.com/cann/ops-test-kit/issues/95) · [ops-test-kit #233](https://gitcode.com/cann/ops-test-kit/issues/233) · [ops-test-kit #439](https://gitcode.com/cann/ops-test-kit/issues/439) · [ops-test-kit !112](https://gitcode.com/cann/ops-test-kit/merge_requests/112) · [ops-test-kit !321](https://gitcode.com/cann/ops-test-kit/merge_requests/321)

## 不收录 · 声明、支持范围或复现材料不足（2026-12-23）

#180 报告者认同需调整自定义 golden，#420 信息不足，#483 尚缺独立判据证据。#580 的复数判据缺标准，#630 的 TF 未支持 complex32。 不能据此推定正式路径存在数值错误。

补齐受支持的 dtype、精度标准、同一版本的原始比对记录。

[ops-test-kit #180](https://gitcode.com/cann/ops-test-kit/issues/180) · [ops-test-kit #420](https://gitcode.com/cann/ops-test-kit/issues/420) · [ops-test-kit #483](https://gitcode.com/cann/ops-test-kit/issues/483) · [ops-test-kit #580](https://gitcode.com/cann/ops-test-kit/issues/580) · [ops-test-kit #630](https://gitcode.com/cann/ops-test-kit/issues/630)

## 不收录 · 整数和布尔输出绕过正式路由直测浮点判据（2026-12-23）

#246 和 #338 维护者复核确认，整数或布尔输出被强制路由到 binary_equal。 直接调用 stat_rel_err 或 isclose 的极值反例未进入正式执行路径。

保留 CLI、Spec 与默认路由的断言，实际路由变化时再评估。

[ops-test-kit #246](https://gitcode.com/cann/ops-test-kit/issues/246) · [ops-test-kit #338](https://gitcode.com/cann/ops-test-kit/issues/338) · [ops-test-kit !330](https://gitcode.com/cann/ops-test-kit/merge_requests/330) · [ops-test-kit !425](https://gitcode.com/cann/ops-test-kit/merge_requests/425)

## 不收录 · 独立调用批一致性脚本时空结果和零字节样本可通过（2026-12-23）

#314、#365 维护者复现，但确认正式流水线只会对含有效行和输出字节的结果运行第二阶段。 脱离实际调用约束的合成样例暂不作为已发生漏检。

若独立使用脚本，额外断言非空记录和有效输出。

[ops-test-kit #314](https://gitcode.com/cann/ops-test-kit/issues/314) · [ops-test-kit #365](https://gitcode.com/cann/ops-test-kit/issues/365) · [ops-test-kit !403](https://gitcode.com/cann/ops-test-kit/merge_requests/403) · [ops-test-kit !457](https://gitcode.com/cann/ops-test-kit/merge_requests/457)

## 不收录 · 双侧同位 NaN 允许不同载荷（2026-12-23）

#323 的维护者确认 binary 目前有意豁免同位 NaN 的载荷差异。 只改变载荷不能证明数值语义错误。

需要逐位一致性时另行核验载荷，复数另一分量仍须单独比较。

[ops-test-kit #323](https://gitcode.com/cann/ops-test-kit/issues/323) · [ops-test-kit !411](https://gitcode.com/cann/ops-test-kit/merge_requests/411)

## 不收录 · 空 worker 或不合规 TensorList 直接调用反例缺正式入口（2026-12-23）

#343、#328、#471 维护者分别说明正常出口有回执、入口会查长度、实际槽位不会由空变为有值。 直接调用内部工具暴露的防御性空缺未证实在真实链路可达。

先提供正式用例和实际入口调用栈。

[ops-test-kit #343](https://gitcode.com/cann/ops-test-kit/issues/343) · [ops-test-kit #328](https://gitcode.com/cann/ops-test-kit/issues/328) · [ops-test-kit #471](https://gitcode.com/cann/ops-test-kit/issues/471) · [ops-test-kit !432](https://gitcode.com/cann/ops-test-kit/merge_requests/432) · [ops-test-kit !412](https://gitcode.com/cann/ops-test-kit/merge_requests/412) · [ops-test-kit !544](https://gitcode.com/cann/ops-test-kit/merge_requests/544)

## 不收录 · MatMulV3 的性能示例缺数值参考（2026-12-23）

#437 明确已有用例为仅测性能，诉求是增加数值 Golden。 没有将未比较报告为通过的证据。

按新增测试覆盖需求处理。

[ops-test-kit #437](https://gitcode.com/cann/ops-test-kit/issues/437)

## 不收录 · 随机抽取用例未承诺受输入生成种子控制（2026-12-23）

#442 维护者说明 --seed 约束备数，--tc 的抽样独立。 选择集合不同与同一条备数不可复现是两种问题。

用固定 ID 对照输入一致性。

[ops-test-kit #442](https://gitcode.com/cann/ops-test-kit/issues/442) · [ops-test-kit !527](https://gitcode.com/cann/ops-test-kit/merge_requests/527)

## 不收录 · 越界整数固定值在 NumPy 1.x 回绕（2026-12-23）

#517 中 int8 固定 300 变成 44，维护者说明固定值本身与类型冲突，NumPy 2.x 已显式报错。 错误用例声明无法作为合法输入的验证结论。

生成前校验固定整数是否属于目标 dtype。

[ops-test-kit #517](https://gitcode.com/cann/ops-test-kit/issues/517) · [ops-test-kit !605](https://gitcode.com/cann/ops-test-kit/merge_requests/605)

## 不收录 · 未支持的格式别名、假设分支和缺省属性需求（2026-12-23）

#560 按约定需用 FRACTAL_NZ 全名，#599 没有实际触发用例，#651 建议新增显式属性透传开关。 缺乏既有支持契约下的错误结论。

先用合法格式和显式属性核对正式入口。

[ops-test-kit #560](https://gitcode.com/cann/ops-test-kit/issues/560) · [ops-test-kit #599](https://gitcode.com/cann/ops-test-kit/issues/599) · [ops-test-kit #651](https://gitcode.com/cann/ops-test-kit/issues/651) · [ops-test-kit !663](https://gitcode.com/cann/ops-test-kit/merge_requests/663) · [ops-test-kit !772](https://gitcode.com/cann/ops-test-kit/merge_requests/772)

## 不收录 · 辅助输出按设计省略参考，原报告撤回（2026-12-23）

#569 作者复核 RandomUniformIntV2 的 offset 为可豁免辅助输出，主动撤回。#570 为重复，!675 未合并。 此复现不能证明正常数值槽漏检。

与 #597 的强制数值输出区分，按 TestSpec 确认槽位用途。

[ops-test-kit #569](https://gitcode.com/cann/ops-test-kit/issues/569) · [ops-test-kit #570](https://gitcode.com/cann/ops-test-kit/issues/570) · [ops-test-kit !675](https://gitcode.com/cann/ops-test-kit/merge_requests/675)

## 不收录 · 未自动将确定性等级传给参考插件属于契约范围（2026-12-23）

#577 维护者说明 --dl 目前只设置执行侧，参考插件可用显式 attributes 传值。 自动透传是功能建议，尚无实际错判。

对依赖等级的插件显式声明对应参数。

[ops-test-kit #577](https://gitcode.com/cann/ops-test-kit/issues/577)

## 不收录 · requant 低精度减法把略大于 1 的差值舍入到 1（2026-12-23）

#684 与 !814 给出边界两侧浮点数导致超差漏报的复现和修正方案。 维护者复现后说明普通浮点显式指定 requant 不属于当前支持场景，已关闭。

穷举差值等于 1 和刚刚大于 1 的双向样例，与加宽参考对照。

[ops-test-kit #684](https://gitcode.com/cann/ops-test-kit/issues/684) · [ops-test-kit !814](https://gitcode.com/cann/ops-test-kit/merge_requests/814)

## 不收录 · CausalConv1D 修正 head_num 参数透传（2026-12-23）

两个分支的接口与用例同步调整 head_num 传递方式。 缺少旧版在合法调用下的输出错误对照。

检查头数实参和设备端收到的属性是否一致。

[flash-linear-attention-npu PR #108](https://github.com/flashserve/flash-linear-attention-npu/pull/108) · [flash-linear-attention-npu PR #110](https://github.com/flashserve/flash-linear-attention-npu/pull/110)

## 不收录 · KDA 尾块计算性能优化（2026-12-23）

PR 针对随机变长尾块减少标量回退与 AIC 等待。 没有独立错算证据。

仅在同输入输出不等价时重审。

[flash-linear-attention-npu PR #152](https://github.com/flashserve/flash-linear-attention-npu/pull/152)

## 不收录 · KDA 前向补充导出项（2026-12-23）

增加 g 及初态预留输出以对齐 API。 接口扩展未给出错误计算样本。

核对输出项顺序、形状和数值。

[flash-linear-attention-npu PR #157](https://github.com/flashserve/flash-linear-attention-npu/pull/157)

## 不收录 · KDA 安全门控分支改为模板分派（2026-12-23）

按 dtype 和 safe_gate 分派，删除对 tiling key 的依赖。 本项记录的是执行方式调整，未证明独立的错误累加。

对照两种门控开关下相同输入的累加结果。

[flash-linear-attention-npu PR #178](https://github.com/flashserve/flash-linear-attention-npu/pull/178)

## 不收录 · 补充 KDA FP16 中间输出路径（2026-12-23）

PR 目标是未传初态且请求中间结果时接入 fwd_h，已关闭未合并。 说明对应能力补充，缺少合法执行后的错误值。

检查中间结果可用性及与参考的逐项差异。

[flash-linear-attention-npu PR #181](https://github.com/flashserve/flash-linear-attention-npu/pull/181)

## 不收录 · GDN 示例切换到 AscendC 的局部前缀和（2026-12-23）

PR 调整示例和前缀和路径，未给出旧版错误数据或明确失败用例。 实现切换本身不能证明历史数值错误。

在相同分块和变长边界下比较各实现。

[flash-linear-attention-npu PR #216](https://github.com/flashserve/flash-linear-attention-npu/pull/216)

## 不收录 · A3 算子验证进程异常退出（2026-12-23）

A3 与 CANN 9.0.0 的日志显示 std::bad_alloc 后终止。 没有产出可比较的数值。

复测安装版本、内存及进程状态后另作数值验证。

[flash-linear-attention-npu #234](https://github.com/flashserve/flash-linear-attention-npu/issues/234) · [#234 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/234#issuecomment-5056276371) · [#234 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/234#issuecomment-5568532206)

## 不收录 · GDN 输出阶段的矩阵乘优化（2026-12-23）

描述 L0C 到 UB、RegBase 和复用 Q 的优化。 未见具体数值故障或错误结果。

回归核对输出矩阵和性能即可。

[flash-linear-attention-npu PR #240](https://github.com/flashserve/flash-linear-attention-npu/pull/240)

## 不收录 · 异步 ctypes 调用未及时释放工作区（2026-12-23）

连续调用长期持有 aclnn 工作区，#259 修复释放时机。 属于资源生命周期问题，未证实错误结果。

同步完成后记录长循环的工作区占用。

[flash-linear-attention-npu #258](https://github.com/flashserve/flash-linear-attention-npu/issues/258) · [flash-linear-attention-npu PR #259](https://github.com/flashserve/flash-linear-attention-npu/pull/259) · [#258 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/258#issuecomment-5141899916)

## 不收录 · A5 KDA 多块执行超时（2026-12-23）

#337 报告多块执行可能超时，#338 合入同步修复。 日志证据指向执行中断，未见输出错误。

分开检查同步超时和已完成调用的正确性。

[flash-linear-attention-npu #337](https://github.com/flashserve/flash-linear-attention-npu/issues/337) · [flash-linear-attention-npu PR #338](https://github.com/flashserve/flash-linear-attention-npu/pull/338)

## 不收录 · 独立 FwdH 的模板与测试交付（2026-12-23）

对 V 维做编译期分派并补充 ATK 资产。 缺少错算记录。

确认各有效 V 分支的结果通过回归。

[flash-linear-attention-npu PR #422](https://github.com/flashserve/flash-linear-attention-npu/pull/422)

## 不收录 · GDN 前向未透传可选分块状态输出（2026-12-23）

Torch ctypes 原先总向 hOutOptional 传空，#495 补路径选择和请求分块状态的参数。 接口缺项，未给出已返回的 o 或 h 错算。

分别启用和关闭可选 h，检查返回项和状态布局。

[flash-linear-attention-npu PR #495](https://github.com/flashserve/flash-linear-attention-npu/pull/495) · [flash-linear-attention-npu #521](https://github.com/flashserve/flash-linear-attention-npu/issues/521)

## 不收录 · RecomputeWUFwd 对非法输入返回不同错误码（2026-12-23）

调用方构造空必选输入和不支持的形状，实际与期望的两类错误码相反。 属于非法参数反馈，未涉及有效输入的计算结果。

分别断言空指针和类型、形状错误码。

[flash-linear-attention-npu #515](https://github.com/flashserve/flash-linear-attention-npu/issues/515)

## 不收录 · A5 GDN 拼接路径扩展指数与归一化开关（2026-12-23）

#540 支持 use_exp2=False 和关闭 QK L2Norm，并引入 #522 的调整。 主要是支持范围扩展，没有证据表明原已支持配置返回错误结果。

核对各开关组合与独立阶段的输出和布局。

[flash-linear-attention-npu #539](https://github.com/flashserve/flash-linear-attention-npu/issues/539) · [flash-linear-attention-npu PR #540](https://github.com/flashserve/flash-linear-attention-npu/pull/540)

## 不收录 · KDA 的 K/V 支持范围曾与文档不符（2026-12-23）

报告指出文档写多个 16 倍数档位，实际调用范围更窄，随后维护者说明已更新。 版本间的参数范围不同，未给出合法成功调用后的数值错误。

按版本对齐公开范围、host 校验和实际支持档位。

[flash-linear-attention-npu #578](https://github.com/flashserve/flash-linear-attention-npu/issues/578) · [#578 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/578#issuecomment-5751937386)

## 不收录 · GDN 混合精度输入与六项输出接口不一致（2026-12-23）

原先拒绝部分混合 dtype 或关键字，调用方仍按四项解包。修正后 A5 自动与显式升精度的 48 组等价性测试通过。 已知现象是参数和解包异常，未证实有效输出存在误差。

分别检查六项返回值与自动、显式升精度的一致性。

[flash-linear-attention-npu #581](https://github.com/flashserve/flash-linear-attention-npu/issues/581) · [flash-linear-attention-npu PR #582](https://github.com/flashserve/flash-linear-attention-npu/pull/582)

## 不收录 · SolveTri 包装层移除布局防护（2026-12-23）

两条 PR 称底层已由 #481 修复，此次仅移除 Python 调用限制。 没有独立的求解故障。#554 的实证限于 A3 NTD，不以这两个标题扩大到其他布局。

对照各版本可达布局与实际 kernel 分派。

[flash-linear-attention-npu PR #748](https://github.com/flashserve/flash-linear-attention-npu/pull/748) · [flash-linear-attention-npu PR #749](https://github.com/flashserve/flash-linear-attention-npu/pull/749)

## 不收录 · KDA 性能优化方向协调（2026-12-23）

公开议题用于优化排期和避免重复开发。 没有实际错算报告。

若出现可复现偏差另行跟踪。

[flash-linear-attention-npu #768](https://github.com/flashserve/flash-linear-attention-npu/issues/768) · [#768 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/768#issuecomment-5905951652)

## 不收录 · GDN 融合前向的 BF16 门控组合在准备阶段报错（2026-12-23）

报告在 v26.9.1 的 910B 和 910_93 上，g 与 beta 同为 BF16 时，工作区查询抛出 169112。 调用显式失败，未返回错误数值。

把 dtype 支持矩阵和接口可执行性单独回归。

[flash-linear-attention-npu PR #887](https://github.com/flashserve/flash-linear-attention-npu/pull/887)

## 不收录 · GDN 跨核前缀表在异步变长执行中触发设备异常（2026-12-23）

#936 为长变长序列下的 507015 异常，关联补丁移除跨核标量前缀表。#1604 在 v26.10.0 的复用路径再次报告异步设备异常并引用 #936。 主要证据是设备执行中止。未取得执行成功却数值错误的独立对照。

按分支检查游标化改动是否覆盖复用内核，对成功运行另作数值回放。

[flash-linear-attention-npu #936](https://github.com/flashserve/flash-linear-attention-npu/issues/936) · [flash-linear-attention-npu PR #1144](https://github.com/flashserve/flash-linear-attention-npu/pull/1144) · [flash-linear-attention-npu PR #1184](https://github.com/flashserve/flash-linear-attention-npu/pull/1184) · [flash-linear-attention-npu PR #1185](https://github.com/flashserve/flash-linear-attention-npu/pull/1185) · [flash-linear-attention-npu #1604](https://github.com/flashserve/flash-linear-attention-npu/issues/1604)

## 不收录 · A5 Merge 的搬运竞争引发明确设备报错（2026-12-23）

PR 记录 tiling 大小调整及 M1 到 Fixpipe 之间增加等待，原报告为 AIC 271、507015 和内存检测告警。 可核实的影响是显式异常，未提供静默错误结果。

区分运行错误、内存告警和精度对比，逐项验收。

[flash-linear-attention-npu PR #937](https://github.com/flashserve/flash-linear-attention-npu/pull/937)

## 不收录 · 张量被直接用作条件导致入口异常（2026-12-23）

Python 包装层在生成分块索引前直接判断多元素 Tensor 的布尔值，报错发生在进入 C++ 或设备代码之前。#1154 修正元数据处理。 显式调用错误，没有错误结果被下游消费的证据。

分别测试列表、Tensor、缺省索引与预计算索引。

[flash-linear-attention-npu #942](https://github.com/flashserve/flash-linear-attention-npu/issues/942) · [flash-linear-attention-npu PR #1154](https://github.com/flashserve/flash-linear-attention-npu/pull/1154)

## 不收录 · GDN 前缀表回合未独立给出错误输出（2026-12-23）

PR 标题为移除 varlen 跨核标量前缀表，正文未补齐独立复现信息，关闭未合入。 没有可单独归因的数值失败证据。

结合实际合入分支和最小失败输入核对。

[flash-linear-attention-npu PR #947](https://github.com/flashserve/flash-linear-attention-npu/pull/947)

## 不收录 · GDN 尾段的空子块仍发起零计数搬运（2026-12-23）

变长末段长度模 64 为 1 时，204 例中 6 条出现内存检查告警，对应空子块。补丁为 vnew 阶段的四处搬运加守卫。 检测记录没有给出有效输出发生偏差的例子。

在长度 64、65、66 时分别检查空子块搬运和有效行输出。

[flash-linear-attention-npu PR #1087](https://github.com/flashserve/flash-linear-attention-npu/pull/1087)

## 不收录 · KDA 因果评分的统一要求源自同一缺陷（2026-12-23）

问题正文引用 #1051 与 #1052，要求固定前缀后改变未来 gate 时，前缀的因果评分和输出保持不变。 该需求把已有问题推广到更多入口，未独立确认其他实现出现同类错误。

在每个入口固定前缀并扰动后缀，独立检查前缀评分。

[flash-linear-attention-npu #1161](https://github.com/flashserve/flash-linear-attention-npu/issues/1161)

## 不收录 · KDA 分块精度套件合并本身未修改数值实现（2026-12-23）

PR 把 chunk32 与 chunk64 的 ATK 用例移到父套件。多任务超时问题另列 #1329。 本次变更范围为测试迁移，缺少可确认的错误输出。

逐项比对迁移前后形状、容差及输出槽。

[flash-linear-attention-npu PR #1209](https://github.com/flashserve/flash-linear-attention-npu/pull/1209)

## 不收录 · GDN 尾窗归一化会读到未填满的临时向量（2026-12-23）

补丁在 Q/K 归一化前初始化全部 8 个 FP32 槽。修复方报告 513 条矩阵、96 条 TilingKey 和 10 条尾窗用例通过。 未写槽位被整向量读取，尚无证据表明这些槽位改变了有效 token 的结果。

用非整窗长度和不同填充值回放，单独核对有效槽。

[flash-linear-attention-npu PR #1211](https://github.com/flashserve/flash-linear-attention-npu/pull/1211) · [代码 recurrent_gated_delta_rule.h](https://github.com/flashserve/flash-linear-attention-npu/blob/dd54e688e4d0a371822f7219656827984910fb43/fla/ops/ascendc/gdn/recurrent_gdn/recurrent_gated_delta_rule/op_kernel/arch22/recurrent_gated_delta_rule.h)

## 不收录 · 前处理内核的调试分支属于静态审查风险（2026-12-23）

代码规范审查提出调试逻辑若误启用可能改写输出或工作区，另有错误信息不充分的反馈。 未证实默认运行路径启用了调试逻辑，也无明确对照表明计算结果受到影响。

在发布构建中核查调试开关和输出对照。

[flash-linear-attention-npu #1240](https://github.com/flashserve/flash-linear-attention-npu/issues/1240)

## 不收录 · 分块累加的静态审查未给出数值异常（2026-12-23）

审查跟踪错误提示、工程结构、接口文档一致性等问题。维护者说明该入口计划移除。 没有标杆算错或有效输入出现错误数值的复现证据。

分别维护接口约束、负例断言和精度回归。

[flash-linear-attention-npu #1254](https://github.com/flashserve/flash-linear-attention-npu/issues/1254)

## 不收录 · KDA 分块融合入口补充一种变长布局（2026-12-23）

需求提出为 B=1 的 BNSD 布局增加变长输入支持，并列出后续验收要求。 属于规格扩展，未给出原有支持范围内的错误结果。

按布局覆盖首尾空段和不同头数，验证接口支持范围。

[flash-linear-attention-npu #1275](https://github.com/flashserve/flash-linear-attention-npu/issues/1275)

## 不收录 · A2 短首块提前舍入初态与已有递推机制重合（2026-12-23）

开放补丁指向 arch22 chunk_fwd_h_utils.h，FP32 初态在首块不足 64 个 token 时经 BF16 的 h 读回。修复提议直接加载初态，报告短段通过。 与 #1307 已归纳的同一路径首块读值、后续块状态传递重叠。没有独立新增机制。

用单 token 和多块样本分开检查初态读取及跨块携带精度。

[flash-linear-attention-npu PR #1276](https://github.com/flashserve/flash-linear-attention-npu/pull/1276) · [代码 chunk_fwd_h_utils.h](https://github.com/flashserve/flash-linear-attention-npu/blob/fb277cea0c1266d502bb9f95c191e8f51a35425b/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_utils.h)

## 不收录 · KDA 阶段算子按物理形状拒绝合法逻辑视图（2026-12-23）

相同 BNSD 逻辑视图因底层 storage 描述不同，在工作区查询阶段出现不同的接口判定。 执行尚未到达计算内核，未证实成功返回错误值。

保留相同逻辑张量、不同物理形状的输入对照。

[flash-linear-attention-npu #1308](https://github.com/flashserve/flash-linear-attention-npu/issues/1308)

## 不收录 · GDN chunk32 长序列 L1 写后写告警经确认为工具问题（2026-12-23）

报告明确记录 T≥8192 时出现的 L1 WAW 告警，未观察到数值错误。关闭评论确认是工具问题。 已有具体工具误报案例，此处没有给出新的误判机制或修复前后数值差异。

用同一二进制比较检测器版本，独立保存输出。

[flash-linear-attention-npu #1320](https://github.com/flashserve/flash-linear-attention-npu/issues/1320) · [#1320 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1320#issuecomment-7612650430)

## 不收录 · KDA 非连续输入适配方案仍在评审（2026-12-23）

草稿提出支持尾轴非连续的 QKV 输入，说明基线落后且需在当前主线重测。 未证实原有合法输入存在静默数值错误。

统一基线后用相同逻辑内容的连续张量和视图互为对照。

[flash-linear-attention-npu PR #1348](https://github.com/flashserve/flash-linear-attention-npu/pull/1348)

## 不收录 · 分块累加的缺省索引及输出类型在包装层被拒绝（2026-12-23）

变长调用缺省索引在工作区查询时出现 161001。其他被拒绝的是文档允许的 output_dtype 拼写，关联方案调整参数归一化。 目前只证实接口拒绝，未提供返回错误数值的样本。

覆盖缺省和显式索引，对照输出 dtype 及实际结果。

[flash-linear-attention-npu #1353](https://github.com/flashserve/flash-linear-attention-npu/issues/1353) · [flash-linear-attention-npu PR #1354](https://github.com/flashserve/flash-linear-attention-npu/pull/1354) · [flash-linear-attention-npu PR #1368](https://github.com/flashserve/flash-linear-attention-npu/pull/1368)

## 不收录 · A2 Prepare 临时描述区复用出现检测告警（2026-12-23）

补丁把 PIPE_V 移到每个头的 Select 之后，应对 KKT 后处理的 WAR 告警。另有空元数据拒绝路径的日志修正。 没有报告成功调用的有效结果发生偏差。

固定多头输入比较同步调整前后输出，分开核查无效输入的报错路径。

[flash-linear-attention-npu PR #1372](https://github.com/flashserve/flash-linear-attention-npu/pull/1372)

## 不收录 · KDA 变长寻址优化的两条单轮超差经重复检查通过（2026-12-23）

游标方案主要减少重复扫描变长前缀。A2 的 Fwd 48 条、Finalize 200 条均通过，Prepare 198 条直接通过，另 2 条经 50 轮双标杆复检通过。 没有确认游标寻址改变有效结果，单轮差异缺少稳定失败证据。

保留首次差异记录和重复检验分布，对照完整索引表与游标寻址。

[flash-linear-attention-npu PR #1380](https://github.com/flashserve/flash-linear-attention-npu/pull/1380)

## 不收录 · GDN ABI 静态自检脚本与实现不同步（2026-12-23）

复现只需 Python，无需 NPU，关联修复删除静态脚本和说明中的过期命令。 现有证据指向静态检查失效，未涉及 CPU 数值标杆或实际输出。

保持接口检查与公开入口一致，单独验证数值测试是否正常运行。

[flash-linear-attention-npu #1406](https://github.com/flashserve/flash-linear-attention-npu/issues/1406) · [flash-linear-attention-npu PR #1407](https://github.com/flashserve/flash-linear-attention-npu/pull/1407)

## 不收录 · CI 分阶段失败报告漏列一个跳过阶段（2026-12-23）

首阶段注入失败后，预期结果漏列最后一个 skipped 阶段。修复只补齐断言。 属于测试调度器的报告结构问题，没有算子精度证据。

用实际阶段清单核对失败和跳过状态。

[flash-linear-attention-npu PR #1427](https://github.com/flashserve/flash-linear-attention-npu/pull/1427)

## 不收录 · GDN packed 调度调整缺少可单独归因的数值样本（2026-12-23）

PR 标题为跨核分配 packed NTD 的 chunk32 序列。背景、关联问题和复现信息未填写。 未给出独立精度证据，不据此推断其他状态超差源于分核错误。

需取得实际布局、提交和逐头结果后再判断。

[flash-linear-attention-npu PR #1434](https://github.com/flashserve/flash-linear-attention-npu/pull/1434)

## 不收录 · GDN 分块前向缩放已有同因记录（2026-12-23）

该方案同时优化分核和修正零缩放，公开说明在 #1435 上继续调整。提案已关闭未合入。 零缩放哨兵问题已在首阶段核查。性能变更不能解释其他输出槽的数值异常。

按原记录分别验证正零、负零和非零缩放下的输出。

[flash-linear-attention-npu PR #1442](https://github.com/flashserve/flash-linear-attention-npu/pull/1442)

## 不收录 · GDN 混合批非法元数据导致设备中止（2026-12-23）

报告出现 507057，作者后来撤回最初关于 host 和 device 长度契约的判断。#1509 的讨论指出非官方重建版本出现的 NaN 在原厂版本未复现。 可确认的是设备异常。重建环境差异不足以支持合法输入下静默数值错误。

在相同官方构建上分别回放合法和非法元数据，明确区分设备异常与结果偏差。

[flash-linear-attention-npu #1508](https://github.com/flashserve/flash-linear-attention-npu/issues/1508) · [flash-linear-attention-npu PR #1509](https://github.com/flashserve/flash-linear-attention-npu/pull/1509)

## 不收录 · A5 守护报告拟允许缺少曾发生超时的 FP16 用例（2026-12-23）

原记录为 A5 的 AI Core 507014 超时，A2 同轮通过。PR 拟允许 A5 报告省略该条，已关闭未合入。 属于覆盖策略提案，未证实错误数值或已生效的漏检。

单独报告必测、豁免与未执行的数量，超时用例保留复跑入口。

[flash-linear-attention-npu PR #1520](https://github.com/flashserve/flash-linear-attention-npu/pull/1520)

## 不收录 · KDA 和 GDN 的直接启动适配未证实输出差异（2026-12-23）

草案以 BF16、K=V=128、C64 实例对照 ACLNN，两平台各 89 个原接口可执行例均精确相等，其余为执行或未支持场景。 提案聚焦启动方式和接口覆盖，未提供成功执行却输出异常的独立样本。

区分未支持、启动失败和两侧执行成功后的结果差异。

[flash-linear-attention-npu PR #1539](https://github.com/flashserve/flash-linear-attention-npu/pull/1539)

## 不收录 · ChunkFwdO 单行尾块的空子块搬运已有历史修复（2026-12-23）

历史补录说明 QK mask 和输出阶段都要跳过空子块。维护者回指 #359 及修复后的 A2、A5 检查。 未给出修复前有效行错误输出的对照。该记录与 GDN vnew 阶段属于不同实现。

对于只有一行的尾块，分别验证两段尾处理均不向空子块分配任务。

[flash-linear-attention-npu #1612](https://github.com/flashserve/flash-linear-attention-npu/issues/1612)

## 不收录 · KDA 空序列逐字节对照拟退出默认检查（2026-12-23）

两个开放 PR 只更改测试清单。作者报告本地运行器单测和命令生成验证，未运行设备侧示例。 未合入的覆盖变更尚无证据表明导致漏检。

核对其余套件是否覆盖首部、内部、连续空段和保留初态。

[flash-linear-attention-npu PR #1672](https://github.com/flashserve/flash-linear-attention-npu/pull/1672) · [flash-linear-attention-npu PR #1673](https://github.com/flashserve/flash-linear-attention-npu/pull/1673)

## 不收录 · KDA 原入口名变更导致 Python 显式失败（2026-12-23）

A2/A3 的多个调用点仍引用原函数名，在进入底层调度前抛出 NameError。恢复入口名称后另有设备回归通过。 可复核的影响是调用无法执行。

覆盖扩展规格与小维度回调，分别检查函数解析和输出。

[flash-linear-attention-npu PR #1675](https://github.com/flashserve/flash-linear-attention-npu/pull/1675)

## 不收录 · KDA V2 遇重复序列边界时回退旧入口（2026-12-23）

Ascend950PR，cu_seqlens=[0,0,19,102,249]，V2 入口要求严格递增，适配层回退至 V1。两个关联 PR 提议允许空段。 报告证明路由限制，未证明 V2 悄然吞掉后续请求。与空段调度流被提前终止的机制不同。

逐段核对初态与终态，并记录实际路由，防止回退路径掩盖覆盖范围。

[flash-linear-attention-npu #1677](https://github.com/flashserve/flash-linear-attention-npu/issues/1677) · [flash-linear-attention-npu PR #1600](https://github.com/flashserve/flash-linear-attention-npu/pull/1600) · [flash-linear-attention-npu PR #1670](https://github.com/flashserve/flash-linear-attention-npu/pull/1670)

## 不收录 · KDA 状态提交的双槽流水属于性能改造（2026-12-23）

提案调整状态池、终态和边界快照的流水并行方式，另有测试构造及参数检查。 没有已支持样本在旧版返回错误值的直接对照。

对同一批请求用独立串行提交比对状态及边界快照。

[flash-linear-attention-npu PR #1733](https://github.com/flashserve/flash-linear-attention-npu/pull/1733)

## 留观 · UpsampleNearest3D 内核单测改换形状后精度对比通过（2026-12-23）

!453 的差异将 FP32 输入从 [1,16,1,1,4] 改为 [1,64,1,1,1]，同时调整输出、核数和 tiling。 用例变更未隔离旧输入失败的原因，无法判断是原始计算、标杆还是手填 tiling 问题。

保留原输入，使用从 Host 导出的 tiling 对照手填值并复测。

[ops-cv #175](https://gitcode.com/cann/ops-cv/issues/175) · [ops-cv !453](https://gitcode.com/cann/ops-cv/merge_requests/453)

## 留观 · 执行计数为零仍有覆盖率（2026-12-23）

原帖列出 Acosh 等算子，讨论另涉及 CropAndResize 的 host 单测未执行。 统计粒度、运行目标和累计覆盖率来源不明，无法证明某次精度验证实际跳过。

清空历史覆盖率后，逐目标核对已注册、执行和通过的用例数。

[ops-cv #203](https://gitcode.com/cann/ops-cv/issues/203)

## 留观 · ROIAlign 两个 ST 执行器重用类名（2026-12-23）

两个不同注册项使用同一 Python 类名，!1896 合入重命名。 后一次定义覆盖模块名称，先注册的对象仍可能保存在注册表内。没有证据证明任一入口错绑。

用不同输入分别调用两个注册名，记录实际执行器、参数和返回类型。

[ops-cv #1146](https://gitcode.com/cann/ops-cv/issues/1146) · [ops-cv !1896](https://gitcode.com/cann/ops-cv/merge_requests/1896)

## 留观 · 最近邻上采样比例取倒数的舍入改变整数边界取点（2026-12-23）

!2260 明确回退 1D 和 2D V2 接口的比例简化。报告中 scale 为 1.7 时，位置 17 可能取第 9 点而非第 10 点。 单精度输入舍入带入倒数并被 floor 放大。不同参考的比例语义须先统一，缺少大模型实例。

比较显式比例与按形状推导的比例，重点核对整数边界前后各一点。

[ops-cv #1403](https://gitcode.com/cann/ops-cv/issues/1403) · [ops-cv !2260](https://gitcode.com/cann/ops-cv/merge_requests/2260)

## 留观 · 光栅化重复运行时偶发漏写重心坐标（2026-12-23）

#1419 在示例输入重复 30 次中有一次漏写命中像素。!2317 与 !2478 均合入，后者报告恢复同步修复并新增 112 个 ST 用例。 多个核共享掩码的读写缺少必要同步。现有材料止于传统光栅化，未证实大模型调用。

固定输入重复运行，逐像素核对面索引和重心坐标，单独标记已命中却未写全的像素。

[ops-cv #1419](https://gitcode.com/cann/ops-cv/issues/1419) · [ops-cv !2317](https://gitcode.com/cann/ops-cv/merge_requests/2317) · [ops-cv #1623](https://gitcode.com/cann/ops-cv/issues/1623) · [ops-cv !2478](https://gitcode.com/cann/ops-cv/merge_requests/2478)

## 留观 · 上采样空空间输入短路，非空输出保留旧内容（2026-12-23）

Bilinear2d、Nearest2dV2 和 NearestExact2d 报告空空间输入与非空输出组合。Nearest2dV2 的 !2360 合入清零修复，其他所列提案关闭。 接口对非法空维的预期可能是拒绝或返回零，不能把单个接口的修复类推到其余接口。未给出大模型路径。

逐接口确认约定，预填非零输出后验证明确报错或完整写零。

[ops-cv #1431](https://gitcode.com/cann/ops-cv/issues/1431) · [ops-cv !2218](https://gitcode.com/cann/ops-cv/merge_requests/2218) · [ops-cv #1432](https://gitcode.com/cann/ops-cv/issues/1432) · [ops-cv !2219](https://gitcode.com/cann/ops-cv/merge_requests/2219) · [ops-cv !2256](https://gitcode.com/cann/ops-cv/merge_requests/2256) · [ops-cv !2360](https://gitcode.com/cann/ops-cv/merge_requests/2360) · [ops-cv #1441](https://gitcode.com/cann/ops-cv/issues/1441) · [ops-cv !2233](https://gitcode.com/cann/ops-cv/merge_requests/2233) · [ops-cv !2246](https://gitcode.com/cann/ops-cv/merge_requests/2246)

## 留观 · GridSampler2D 滑窗字节上限截断，输出变为常量（2026-12-23）

910B 上的 FP32 对照中，C 为 16 时，H 和 W 同为 5792 的结果接近参考，同为 5793 的输出恒为 45。维护者确认整数上限问题，两项提案均已关闭。 4×C×(H×W−1) 超过有符号 32 位范围，窗口上限变负，后续钳位将偏移压为零。未确认大模型使用此尺寸和分支。

对照两档尺寸的坐标和输出分布，确认超过支持范围时明确报错。

[ops-cv #1437](https://gitcode.com/cann/ops-cv/issues/1437) · [ops-cv !2226](https://gitcode.com/cann/ops-cv/merge_requests/2226) · [ops-cv !2232](https://gitcode.com/cann/ops-cv/merge_requests/2232)

## 留观 · GridSample 导入时用输入接口获取输出描述符（2026-12-23）

!2336 合入。旧 ONNX 插件从输入端读取 y 后写回输出，有机会把 FP16 改为默认 FLOAT 并丢失形状。 有描述符错误证据，缺少模型实际导入后静默改变计算结果的验证。

比较导入前后 y 的形状和 dtype，核对设备精度与额外转换节点。

[ops-cv #1510](https://gitcode.com/cann/ops-cv/issues/1510) · [ops-cv !2336](https://gitcode.com/cann/ops-cv/merge_requests/2336)

## 留观 · ResizeD 融合后没有还原 HWNC 输出布局（2026-12-23）

!2453 描述 cubic 分支将输入转成 NCHW，调用 ResizeBicubicV2 后未按 HWNC 还原。该提案已关闭。 图级路径明确，尚无大模型采用该布局与融合分支的证据。

让四个轴长度各异，对照关闭融合和开启融合时的轴顺序及逐元素值。

[ops-cv #1602](https://gitcode.com/cann/ops-cv/issues/1602) · [ops-cv !2453](https://gitcode.com/cann/ops-cv/merge_requests/2453)

## 留观 · 三线性缩放仅改变高或宽时沿用错误通道地址（2026-12-23）

!2634 修正 H-only 和 W-only 的跨通道输入地址计算，已合入。 输入输出通道跨度因缩放而改变，未刷新通道基址会串读。尚无真实大模型触发。

每个通道使用不同常量，分别只缩放高度或宽度，对照通道边界。

[ops-cv #1711](https://gitcode.com/cann/ops-cv/issues/1711) · [ops-cv !2634](https://gitcode.com/cann/ops-cv/merge_requests/2634)

## 留观 · Box 核在支撑边界使用近似相等，混入相邻采样值（2026-12-23）

ScaleAndTranslate 的 !2596 已合入。对输入 [0,100]，平移量 −0.499999 与 −0.500001 时报告约 33.33 和 66.67，应分别得到 0 和 100。 不连续边界两侧的权重不同，近似相等会扩大边界区域。未给出大模型实际预处理路径。

同时检查恰好位于半整数处和左右相邻值，核对权重与参与采样的点。

[ops-cv #1768](https://gitcode.com/cann/ops-cv/issues/1768) · [ops-cv !2596](https://gitcode.com/cann/ops-cv/merge_requests/2596)

## 留观 · AIPP 测试构造与导出像素时可能先按 32 位计算偏移（2026-12-23）

报告指出测试文件的下标变量虽为 size_t，右侧维度链乘仍可能在 32 位完成。 属于测试资产的边界风险，尚未给出发生回绕的实测用例与误判结果。

使用不分配大张量的下标测试，对照宽类型计算首项、最后一项和一过末尾的位置。

[ops-cv #1932](https://gitcode.com/cann/ops-cv/issues/1932)

## 留观 · 多个测试入口从单参考容差改为三方交叉校验（2026-12-23）

DecodeBBoxV2、RotatedFeatureAlignGrad 及 DeformableRoiPool 有切换 cross_check 的已合入提案，后者还调整第三方注册名。 切换判据或注册方式本身尚未证明旧流程已放过具体错误或误拒正常输出。

保存同一批样本在两种判据下的逐项结果，核实第三方服务是否确实参与。

[ops-cv #2084](https://gitcode.com/cann/ops-cv/issues/2084) · [ops-cv !2937](https://gitcode.com/cann/ops-cv/merge_requests/2937) · [ops-cv #2641](https://gitcode.com/cann/ops-cv/issues/2641) · [ops-cv !3563](https://gitcode.com/cann/ops-cv/merge_requests/3563) · [ops-cv !3566](https://gitcode.com/cann/ops-cv/merge_requests/3566) · [ops-cv !3146](https://gitcode.com/cann/ops-cv/merge_requests/3146) · [ops-cv !3148](https://gitcode.com/cann/ops-cv/merge_requests/3148) · [ops-cv !3149](https://gitcode.com/cann/ops-cv/merge_requests/3149)

## 留观 · 构建流程间歇跳过内核编译，生成包缺少内核（2026-12-23）

!3765 已合入，描述目标列表通过管道查找时，读端提前结束导致写端返回非零，脚本据此跳过内核编译。 构建目标探测结果不稳定。未证明下游仍执行了错误包或输出错误精度结论。

对同一平台重复构建，检查每次的目标列表和包内内核清单。

[ops-cv #2731](https://gitcode.com/cann/ops-cv/issues/2731) · [ops-cv !3765](https://gitcode.com/cann/ops-cv/merge_requests/3765)

## 留观 · 投影变换标杆区分浮点容差和整数逐位比较（2026-12-23）

!4023 将浮点比较改为 cross_check 的 L1 标准，整数保留 binary_equal，已合入。 没有原判据导致的具体误过或误拒样本。

保留近阈值浮点样本和单个位不同的整数样本，对照修订前后判定。

[ops-cv !4023](https://gitcode.com/cann/ops-cv/merge_requests/4023)

## 留观 · E2E 只采集显式返回值时可能漏读原地更新的缓存（2026-12-23）

!33 报告 Compressor 的 state_cache 通过入参原地更新，在 eager 通路新增 inplace_input_indexes 逐槽回读。!702 也讨论过 MLA 缓存的回读。 有明确的采集缺口，原始用例是否把错误的缓存状态判作通过尚无对照。

令接口返回值保持相同，只改变缓存内容，检查加入原地回读槽前后的结果明细。

[ops-test-kit !33](https://gitcode.com/cann/ops-test-kit/merge_requests/33) · [ops-test-kit !702](https://gitcode.com/cann/ops-test-kit/merge_requests/702)

## 留观 · 仅填 CSV 容差时默认比较器的选择待核（2026-12-23）

!49 指出未指定 compare_method 或 Spec 标准时可能仍使用 stat_rel_err，提议切换为 isclose。 变更已关闭，未落实默认比较器契约与明确的误判实例。

用同一对数值切换显式判据，对照解析后的 rtol 和 atol。

[ops-test-kit !49](https://gitcode.com/cann/ops-test-kit/merge_requests/49)

## 留观 · 延迟注解的 dataclass 测试规范导入失败（2026-12-23）

#92、!108 的主机最小实例中，动态模块未在执行期间注册，dataclass 解析延迟注解时异常并返回 None。!108 已关闭。 有导入失败证据，缺少真实批跑中比较判据被错误替换的对照。

在同一份规范中切换延迟注解，核查注册、加载返回值和实际的比较函数。

[ops-test-kit #92](https://gitcode.com/cann/ops-test-kit/issues/92) · [ops-test-kit !108](https://gitcode.com/cann/ops-test-kit/merge_requests/108) · [ops-test-kit #363](https://gitcode.com/cann/ops-test-kit/issues/363)

## 留观 · ACLNN 直接按 NZ 物理形状造数的语义待核（2026-12-23）

!99 提议先生成 ND 逻辑矩阵再分块，涉及非对齐、转置与指定 C0。 仅按物理布局随机填充不足以证明参考和设备输入不同，提案未合入。

用有序矩阵核对原始逻辑视图、补齐区和设备解包结果。

[ops-test-kit !99](https://gitcode.com/cann/ops-test-kit/merge_requests/99) · [ops-test-kit #525](https://gitcode.com/cann/ops-test-kit/issues/525)

## 留观 · TBE 平台资源参数中的设备号固定为零（2026-12-23）

#54 与 !119 补丁显示 set_platform_info_res 忽略传入 device_id，提案改为透传。 尚无非零设备实际读取错误平台参数的运行对照。

对两个设备分别设定可区分资源参数，读取 tiling 生效值。

[ops-test-kit !119](https://gitcode.com/cann/ops-test-kit/merge_requests/119) · [ops-test-kit #54](https://gitcode.com/cann/ops-test-kit/issues/54)

## 留观 · AllGather 矩阵乘参考遗漏可选偏置输入（2026-12-23）

!208 报告 npu_all_gather_base_mm 的 E2E Golden 漏加第 2 号槽的 bias，is_bias=1 的用例参考偏低 25%。提案尚未合入，公开接口未返回文件差异。 固定版本仅显示调用外部标杆插件，未能验证插件如何处理 bias 或复核提案中的差异。

用同一输入切换零偏置和可辨认的非零偏置，按 rank 检查参考增量与 bias 是否一致。

[ops-test-kit !208](https://gitcode.com/cann/ops-test-kit/merge_requests/208) · [代码 multi_device.py#L167](https://gitcode.com/cann/ops-test-kit/blob/32e6197ed57f629171604b26d0cbd884a5d18518/ttk/core_modules/framework_api/torch/multi_device.py#L167)

## 留观 · Sequence 注解的 TensorList 被降为单张量（2026-12-23）

#251 说明 typing.Sequence 的运行时 origin 未命中，!423 修复。!335 追加 Optional 等回归。 已验证解析层错误，缺少实际按单张量成功派发的实例。

选取参数名不含列表提示的接口，对照注解、解析布局与实际槽位。

[ops-test-kit !335](https://gitcode.com/cann/ops-test-kit/merge_requests/335) · [ops-test-kit #251](https://gitcode.com/cann/ops-test-kit/issues/251) · [ops-test-kit !423](https://gitcode.com/cann/ops-test-kit/merge_requests/423)

## 留观 · 轴属性别名和输入后缀组合后被遗漏（2026-12-23）

#262 与 !343 展示 axis 对应 axes_in__ 时筛选结果为空，而适配函数可以映射，反向同样发生。 主机函数可复现，缺少完整用例中实参被替换的证据。

设置非默认轴，核对输入分类、名称映射和最终调用值。

[ops-test-kit !343](https://gitcode.com/cann/ops-test-kit/merge_requests/343) · [ops-test-kit #262](https://gitcode.com/cann/ops-test-kit/issues/262)

## 留观 · 向无末尾换行的 CSV 追加结果会粘连记录（2026-12-23）

#346 给出合法的无换行文件，追加后两条记录拼成一行。 可损坏结果，尚缺实际下游报告误判的证据。

验证带和不带末尾换行的多行追加及重读。

[ops-test-kit #346](https://gitcode.com/cann/ops-test-kit/issues/346)

## 留观 · 框架阶段异常和算子拒绝的失败来源难以区分（2026-12-23）

#476 以 AccumulateNV2 对照，启用 Golden 时框架在转换无穷值时异常，禁用时才得到 GE 拒绝，结果均显示失败。!553 提议区分阶段。 错误类别影响负向用例分析，未证实有自动化把两者当成相同的有效拒绝。

核对实际执行阶段、设备错误码和框架错误来源。

[ops-test-kit #476](https://gitcode.com/cann/ops-test-kit/issues/476) · [ops-test-kit !553](https://gitcode.com/cann/ops-test-kit/merge_requests/553)

## 留观 · 三方参考不可用时 cross_check 失败的归因待核（2026-12-23）

#612 报告未取得第三方数据仍记 GOLDEN_FAILURE 和 FAIL。!713 已关闭，!723 提议只将非空输出和标杆缺三方的场景改为 SKIP。 维护者因用例、配置和原始日志不足关闭，尚不能断定精度误报。

保留命令、CSV、插件和结果明细，分别验证三方正常、不可用及空输出的状态。

[ops-test-kit #612](https://gitcode.com/cann/ops-test-kit/issues/612) · [ops-test-kit !713](https://gitcode.com/cann/ops-test-kit/merge_requests/713) · [ops-test-kit !723](https://gitcode.com/cann/ops-test-kit/merge_requests/723)

## 留观 · GEIR 未分开传递 NZ 逻辑和存储形状（2026-12-23）

#678 报告 QuantBatchMatmulV3 的 NZ 场景在静态、动态模式均出现 K 轴不一致，ND 对照正常。!813 提议分开传递逻辑与存储描述。 已有对照指向测试框架，维护者仍待补证，未见运行成功后精度误判。

分别记录 ND、NZ 的逻辑和物理形状，对照图编译与执行描述。

[ops-test-kit #678](https://gitcode.com/cann/ops-test-kit/issues/678) · [ops-test-kit !813](https://gitcode.com/cann/ops-test-kit/merge_requests/813)

## 留观 · TF 自带 BF16 与 ml_dtypes 同名载体导致比较中断（2026-12-23）

维护者确认 #564 属工具问题。!679 记录旧版 TF 返回的 BF16 不能直接 astype 到同名载体，ULP 统计时抛 TypeError 并记为 COMPARE_FAILURE，已合入归一修复。 属于观测指标计算失败，未证明真实的精度失败或误通过。

用同位模式的两种载体验证比较和指标输出。

[ops-test-kit !679](https://gitcode.com/cann/ops-test-kit/merge_requests/679) · [ops-test-kit #564](https://gitcode.com/cann/ops-test-kit/issues/564)

## 留观 · GDN 重算 W/U 在 V=256 时的布局顺序调整（2026-12-23）

此前的 V=128 未暴露该问题，未看到已支持调用的错误结果。 新增 V=256 支持时，U 与 W 的行距不再相同，旧构造参数顺序被修正。

给 U、W 两种不同宽度的样本，按实际行距分别核对输出。

[flash-linear-attention-npu PR #44](https://github.com/flashserve/flash-linear-attention-npu/pull/44)

## 留观 · A5 SolveTril 开发版的 MBH 调试用例未通过（2026-12-23）

未合入的 #54 调试记录中，块长 32、64、128 的样本出现偏差，末次汇总为 4/11 通过。 独立调试输出显示对角块与预期不一致，未定位到已支持算子版本和单一修复。

保留对角输入及求逆参考，分块检查写回结果，确认后续正式实现是否沿用同一逻辑。

[flash-linear-attention-npu PR #54](https://github.com/flashserve/flash-linear-attention-npu/pull/54) · [#54 讨论](https://github.com/flashserve/flash-linear-attention-npu/pull/54#issuecomment-4800260126)

## 留观 · KDA 前向短尾的 beta 向量填充与跨序列写入保护（2026-12-23）

原文列出新路径的通过结果，但没有固定旧版本错误样本或前后数值对照。 尾块优化包含先清零 UB 再写有效 beta、限制 GM 有效行等防护。

用尾长 1、15、63 拼接相邻序列，分别核对尾行和下一序列首行。

[flash-linear-attention-npu PR #150](https://github.com/flashserve/flash-linear-attention-npu/pull/150) · [flash-linear-attention-npu PR #151](https://github.com/flashserve/flash-linear-attention-npu/pull/151)

## 留观 · KDA 前向准备流水的早期长序列非有限值（2026-12-23）

910B 的 BF16、T=16384 长序列做了有限性检查，完整双标杆精度仍待验证。 性能开发过程提及修订后不再出现 NaN 或 Inf，但缺少可追溯的原路径错误输出和单一原因。

固定长序列，用原先顺序执行版和滚动流水版逐块检查 raw 及求解结果。

[flash-linear-attention-npu PR #167](https://github.com/flashserve/flash-linear-attention-npu/pull/167)

## 留观 · A2 的 GDN FwdO 在安装覆盖包前后均有精度失败（2026-12-23）

chunk_fwd_o 完成并写出结果，精度未通过，退出阶段出现 allocator abort。 同提交的完整 wheel 基线也复现，尚未确定输出差异与退出时内存异常的关系。

固定 wheel 和用例，分别保存退出前输出和退出码，核对是否在调用中已出现差异。

[flash-linear-attention-npu PR #388](https://github.com/flashserve/flash-linear-attention-npu/pull/388)

## 留观 · A5 GDN 输出流水在并行负载下出现偶发异常行（2026-12-23）

chunk_fwd_o 性能改动提及跨设备负载下的偶发脏行，未附失败输入、首个差值或基线复现数据。 改动重算同步信用并调整输出缓冲握手，尚不确定哪一项单独解决了问题。

固定输入，交替单设备与多设备负载并逐行核对输出。

[flash-linear-attention-npu PR #492](https://github.com/flashserve/flash-linear-attention-npu/pull/492)

## 留观 · A2 KKT 尾块补零与输入搬运之间的覆盖风险（2026-12-23）

原 A2 分支使用 Matmul API，缺少原有受支持路径上的超差证据。 新启用的 CATLASS 路径在 L1 补零与 GM 搬入之间增加 MTE2 屏障。

在固定输入下重复比较完整块与短尾块的 score，检查补零对有效部分的影响。

[flash-linear-attention-npu PR #630](https://github.com/flashserve/flash-linear-attention-npu/pull/630)

## 留观 · 未执行因果卷积前上游混合投影已含 NaN（2026-12-23）

报告将检查放在调用前，维护者也指出没有涉及算子实际运行。缺少逐层复现和导入副作用的对照。 异常出现在上下文中，未证实算子执行造成数值变化。

固定上游输入与随机种子，依次对比未导入、仅导入、实际调用三种执行。

[flash-linear-attention-npu #636](https://github.com/flashserve/flash-linear-attention-npu/issues/636)

## 留观 · 910B 上 GDN 上下文并行预处理的固定版本偶发差异（2026-12-23）

报告仍在进行长时重复测试，缺少输入、失败输出槽和首次偏差。 开发报告提到 gdn-hy30 在同一二进制自比时也能复现，未给出定位证据。

固定输入与二进制分进程重复比较 h、m，保存第一个差异位置。

[flash-linear-attention-npu PR #824](https://github.com/flashserve/flash-linear-attention-npu/pull/824)

## 留观 · 910B 的 KDA 前向打包 H96 基线出现非有限值（2026-12-23）

48 条前向用例中 42 条通过，254、255、262、263、270、271 出现 NaN 或 Inf。 反向优化的附加检查中原前向基线有 6 条非有限结果，未定位首个偏差。

复用原输入，对照逐序列和打包两种执行，先确认参考能在目标精度表示。

[flash-linear-attention-npu PR #890](https://github.com/flashserve/flash-linear-attention-npu/pull/890)

## 留观 · A2 KDA Prepare 的低精度中转方案出现六组求逆偏差（2026-12-23）

开发方在 key0/1 改用局部 FP32 完成 64 阶求逆，再转 BF16 中转。现有材料不足以确认六例属于修订前主线或已归档的幂链失稳。 上游四个中间量与对照逐位一致，误差定位到 Akk 求逆。

重放六例，记录逐级逆矩阵残差及首个超差位置，按实际精度路径区分已知问题。

[flash-linear-attention-npu PR #994](https://github.com/flashserve/flash-linear-attention-npu/pull/994)

## 留观 · A3 KDA BF16 短尾基线的终态元素通过率不足（2026-12-23）

两侧 final_state 均为 0/21 通过。门限为 rtol=9.77e−4、atol=1.53e−5，要求至少 99% 元素通过。 同一历史 ATK 矩阵上基线和优化版均未通过终态检查，尚不能确定是计算、参考还是容差问题。

逐块保存状态，固定 FP64 递推与分阶段舍入参考，找出首次偏离。

[flash-linear-attention-npu PR #1067](https://github.com/flashserve/flash-linear-attention-npu/pull/1067)

## 留观 · A2 KDA 前向 Prepare 有两条原始数值失败（2026-12-23）

A2 执行 200 条，通过 198 条，失败 ID 为 123、195。A5 对照为 200/200。 修正测试调用关键字后，已有的 A2 精度差异仍未定位。

保留原输入与阈值，分别核对适配层的实际参数、参考和内核中间量。

[flash-linear-attention-npu PR #1069](https://github.com/flashserve/flash-linear-attention-npu/pull/1069) · [#1069 讨论](https://github.com/flashserve/flash-linear-attention-npu/pull/1069#issuecomment-6624680740)

## 留观 · 连续安装增量包后较早的算子实现可能回退到基础版本（2026-12-23）

主线和 v26.11.0 均合入新规则。A2 通过 18 组顺序组合的数值调用，验证包用不同缩放系数辨认实际生效的实现。 旧版仅保留最新的适配层或算子包，安装不同组件后可能丢失先前修改。未见历史生产模型输出偏差的独立对照。

固定输入，分别检查两个安装顺序下的运行版本、入口和输出。将特制的版本识别倍率与真实算子误差分开。

[flash-linear-attention-npu #1277](https://github.com/flashserve/flash-linear-attention-npu/issues/1277) · [flash-linear-attention-npu PR #1279](https://github.com/flashserve/flash-linear-attention-npu/pull/1279) · [flash-linear-attention-npu PR #1280](https://github.com/flashserve/flash-linear-attention-npu/pull/1280)

## 留观 · GDN FP32 状态读取尚未结束时同址搬入新值的风险（2026-12-23）

A2/A3、标量门控、FP32 状态、至少两块且输出终态为评审假设条件，尚无设备错算复现。 评审指出 Muls 后的 Vector 屏障无法保证后续 MTE2 写入等待本次读取完成。

固定两块输入，比较首块写回和次块状态，核对每个缓冲槽的事件配对。

[flash-linear-attention-npu PR #1451](https://github.com/flashserve/flash-linear-attention-npu/pull/1451) · [#1451 讨论](https://github.com/flashserve/flash-linear-attention-npu/pull/1451#issuecomment-7331353064)

## 留观 · MegaKDA 开发版跨块回放衰减量超差（2026-12-23）

历史 A5 MXFP8 随机权重跨块样本记录过首层 BF16 投影差一个 ULP 后 replay_decay 超差，尚无部署版同输入归因。 边界样本的 replay_decay 对上游投影及累加舍入敏感，影响范围仍不清楚。

固定输入和权重，逐块记录首层投影、状态槽和衰减量，同时比较分阶段舍入与高精度参考。

[flash-linear-attention-npu PR #1515](https://github.com/flashserve/flash-linear-attention-npu/pull/1515)

## 留观 · A2 GDN 时间轴并行计算的首块状态写回风险（2026-12-23）

报告列出 200 条验证通过，没有修订前首块状态的错误样本。 新分段调度的提交中提及首块 H 读写竞争和 L0C 事件初始化。

比较串行和分段路径的第一个 H 以及后续各段边界状态，记录首次差异。

[flash-linear-attention-npu PR #1734](https://github.com/flashserve/flash-linear-attention-npu/pull/1734)

## 不收录 · 光栅化固定输入重复运行产生差异（2026-12-23）

报告在 910B 使用同一输入多次运行输出不一致。 没有证明同步是根因，也未提供大模型路径。

若有模型证据，再核对确定性选项及首次差异位置。

[ops-cv #233](https://gitcode.com/cann/ops-cv/issues/233)

## 不收录 · 用例路径和 API 命名规则导致覆盖清单偏差（2026-12-23）

自动扫描提示部分 UT 或样例缺失，#967 说明八个样例已存在，文件名与接口名不对应。 文件清点无法直接说明数值用例是否执行或正确判分。

按实际构建目标和调用的接口复核。

[ops-cv #311](https://gitcode.com/cann/ops-cv/issues/311) · [ops-cv #967](https://gitcode.com/cann/ops-cv/issues/967)

## 不收录 · aclnn ST 占位执行器返回成功（2026-12-23）

维护者确认执行器仅警告后返回 0，但当时仓内 26 个算子使用 atk JSON 加 Python 执行器，发现逻辑匹配的是 TTK CSV。 正常发现流程不会进入该分支，缺少真实误报通过的记录。

分别验证发现零例、占位跳过和实际执行三种结果。

[ops-cv #528](https://gitcode.com/cann/ops-cv/issues/528)

## 不收录 · 未提供内核实现的目录跳过内核单测（2026-12-23）

报告将 CMake 提前返回视为漏测，维护者说明相关算子的内核尚未开源。 无法据此断言已有内核用例未执行。

核对已发布的内核和对应单测目标。

[ops-cv #535](https://gitcode.com/cann/ops-cv/issues/535) · [ops-cv #594](https://gitcode.com/cann/ops-cv/issues/594)

## 不收录 · 单测和样例构建未按目标芯片隔离（2026-12-23）

报告涉及 Resize 子目录递归、AddOpTestCase、RotatedOverlaps 与 build_example.sh。 未过滤的目标可能引起编译或平台适配错误，未证明产生错误精度结论。

按 SoC 对照应选和实选目标。

[ops-cv #562](https://gitcode.com/cann/ops-cv/issues/562) · [ops-cv #807](https://gitcode.com/cann/ops-cv/issues/807) · [ops-cv #832](https://gitcode.com/cann/ops-cv/issues/832) · [ops-cv #969](https://gitcode.com/cann/ops-cv/issues/969)

## 不收录 · Resize ST 同名导入被本地类定义遮蔽（2026-12-23）

两份报告描述同一个未生效的 FunctionApi 导入，!1897 已关闭。 删除未使用导入没有证实任何数值或执行路径变化。

检查最终绑定的类型和调用记录。

[ops-cv #1147](https://gitcode.com/cann/ops-cv/issues/1147) · [ops-cv #1148](https://gitcode.com/cann/ops-cv/issues/1148) · [ops-cv !1897](https://gitcode.com/cann/ops-cv/merge_requests/1897)

## 不收录 · AnchorResponseFlags 步长轴顺序误解来自文档（2026-12-23）

原报告按高、宽顺序理解属性。!1932 关闭，!2019 合入文档修订，并核对上游 mmdet 约定、内核和参考均按宽、高排列。 实际 x 与 y 取值分别除以第一个和第二个步长，符合上游定义。没有证据支持设备和参考共同算错。

非方形特征图使用不同宽高步长，分别核实两个坐标。

[ops-cv #1171](https://gitcode.com/cann/ops-cv/issues/1171) · [ops-cv !1932](https://gitcode.com/cann/ops-cv/merge_requests/1932) · [ops-cv !2019](https://gitcode.com/cann/ops-cv/merge_requests/2019)

## 不收录 · 空输入的接口约束修订（2026-12-23）

!2220 修复 GridSampler3D 未拦截深度为零，!2242 处理 UpsampleNearest2D 批量为零及文档问题。 两条均更新入参约束，没有对应大模型调用和错误传播证据。

分别检查空深度与空批次是否属于允许范围。

[ops-cv #1434](https://gitcode.com/cann/ops-cv/issues/1434) · [ops-cv !2220](https://gitcode.com/cann/ops-cv/merge_requests/2220) · [ops-cv #1401](https://gitcode.com/cann/ops-cv/issues/1401) · [ops-cv !2242](https://gitcode.com/cann/ops-cv/merge_requests/2242)

## 不收录 · ONNX 按错误接口统计节点输入输出数量（2026-12-23）

!2268 修改 ParseParamsByOperatorFn 的输入输出计数来源。 属于构图兼容问题，未给出大模型静默数值错误。

导入含可选输入的模型并核对节点实际端口。

[ops-cv #1486](https://gitcode.com/cann/ops-cv/issues/1486) · [ops-cv !2268](https://gitcode.com/cann/ops-cv/merge_requests/2268)

## 不收录 · BatchNMS 合并与收集结果之间缺少同步（2026-12-23）

!2455 已合入，作者说明只完成静态检查，未在 950 上对照输出。 连续发起两个 VF 调用可能读到旧值，未证明实际错误及大模型触发。

如有模型调用，固定输入多次运行并比较类别、得分和索引。

[ops-cv #1604](https://gitcode.com/cann/ops-cv/issues/1604) · [ops-cv !2455](https://gitcode.com/cann/ops-cv/merge_requests/2455)

## 不收录 · 三线性上采样插值邻点说明补充（2026-12-23）

!2468 修改邻点的文档描述。 没有实际计算错误证据。

文档按现行边界定义核对。

[ops-cv #1614](https://gitcode.com/cann/ops-cv/issues/1614) · [ops-cv !2468](https://gitcode.com/cann/ops-cv/merge_requests/2468)

## 不收录 · Host 编译工具链运行时依赖（2026-12-23）

该需求涉及 opbuild 生成工具的运行库支持。 未描述精度判定或静默错误。

按工具链兼容性问题处理。

[ops-cv #2301](https://gitcode.com/cann/ops-cv/issues/2301)

## 不收录 · 本地显式变更清单未启用全部图和内核单测（2026-12-23）

提交者发现传入 -f 时不初始化目标分支。维护者解释当前图单测未启用强制拦截。 不能把未开启的门禁当成数值比较误判。

核实分支默认值和该分支要求执行的测试范围。

[ops-cv #2706](https://gitcode.com/cann/ops-cv/issues/2706)

## 不收录 · 常量标量输入支持（2026-12-23）

!45 提出 const 输入支持空元组形状。 缺少原始执行结果和错误裁决记录。

复核常量标量传入形状。

[ops-test-kit !45](https://gitcode.com/cann/ops-test-kit/merge_requests/45)

## 不收录 · GEIR 列表属性和无符号类型映射导致编译失败（2026-12-23）

#61、!62 描述 ListInt 单元素 {0} 的重载歧义和缺失的无符号类型映射。 编译中断，缺少已执行的错误数值对照。

核对生成代码重载和类型表。

[ops-test-kit #61](https://gitcode.com/cann/ops-test-kit/issues/61) · [ops-test-kit !62](https://gitcode.com/cann/ops-test-kit/merge_requests/62)

## 不收录 · 非连续视图与分块格式支持需求（2026-12-23）

#68 讨论零步长、偏移等能力，维护者列出 ACLNN 和 E2E 已支持的存储形状与视图字段。 未提供指定视图被实际误测的用例。

按通路核对传入的 shape、stride 与 offset。

[ops-test-kit #68](https://gitcode.com/cann/ops-test-kit/issues/68)

## 不收录 · CSV 顺序在集合去重后改变（2026-12-23）

!78 用列表保留原顺序。 未证明结果绑定了其他用例。

按用例标识比对输入输出。

[ops-test-kit !78](https://gitcode.com/cann/ops-test-kit/merge_requests/78)

## 不收录 · 卷积权重逆格式转换缺少支持（2026-12-23）

#91、!101 为 conv3dv2 新增 FRACTAL_Z_3D 到 NCDHW、NDHWC 和 DHWCN 的转换。 缺少已有转换悄然产生错误张量的证据。

验证各目标格式正反转换。

[ops-test-kit !101](https://gitcode.com/cann/ops-test-kit/merge_requests/101) · [ops-test-kit #91](https://gitcode.com/cann/ops-test-kit/issues/91)

## 不收录 · 签名加载和重载解析阻断参数构建（2026-12-23）

#90 的多行声明与再导出漏读，#93 的 union 无条件兼容导致选错重载，!106、!109 均已关闭。 已知影响为签名缺失和参数构建失败。

对照注册表逐项检查签名和匹配重载。

[ops-test-kit !106](https://gitcode.com/cann/ops-test-kit/merge_requests/106) · [ops-test-kit #90](https://gitcode.com/cann/ops-test-kit/issues/90) · [ops-test-kit !109](https://gitcode.com/cann/ops-test-kit/merge_requests/109) · [ops-test-kit #93](https://gitcode.com/cann/ops-test-kit/issues/93)

## 不收录 · 类型名称与插件预加载问题中断校验（2026-12-23）

!182 修复 GEIR FP4 处理的 NameError、ACLNN E8M0 别名缺失以及插件注册晚于校验引起的 INPUT_COUNT_EXCEEDED。 明确报告流程中断，无接受错误结果的记录。

先检查插件加载时序和 dtype 映射，再确认是否真实进入比较。

[ops-test-kit !182](https://gitcode.com/cann/ops-test-kit/merge_requests/182)

## 不收录 · E2E 广播视图的零步长解析限制（2026-12-23）

#134 的 stride=0 在 E2E 解析时被拒，!195 已合入支持。 输入阶段显式拒绝，未见错误替换步长后继续执行。

对照 ACLNN 与 E2E 的广播视图。

[ops-test-kit !195](https://gitcode.com/cann/ops-test-kit/merge_requests/195) · [ops-test-kit #134](https://gitcode.com/cann/ops-test-kit/issues/134)

## 不收录 · 用例序号从零开始（2026-12-23）

#231 中 --ti=1 选中第二条，维护者确认从零编号。 符合索引约定。

用 0 和 1 对照所选 CSV 行。

[ops-test-kit #231](https://gitcode.com/cann/ops-test-kit/issues/231)

## 不收录 · TF 量化类型与字符串属性无法适配（2026-12-23）

!297 在 Dequantize 复现 quint8 无法作 NumPy dtype、SCALED 无法转换为 Number，并已合入修复。 输入构建或调用直接失败。

检查量化存储和声明类型，核对 mode 原值。

[ops-test-kit !297](https://gitcode.com/cann/ops-test-kit/merge_requests/297)

## 不收录 · GE 属性类型与特殊类型映射阻断执行（2026-12-23）

#229 和 !318 记录 Type 属性的 E29999 编译错误以及 int4、uint1 映射缺口。 无错误结果进入精度汇总的证据。

检查图属性和输入设备类型。

[ops-test-kit !318](https://gitcode.com/cann/ops-test-kit/merge_requests/318) · [ops-test-kit #229](https://gitcode.com/cann/ops-test-kit/issues/229)

## 不收录 · 最长匹配前缀的附加回归（2026-12-23）

!328 声明主线实现已存在，仅保留测试。 缺少影响算子精度验证的实际用例。

验证空候选、无匹配和多前缀。

[ops-test-kit !328](https://gitcode.com/cann/ops-test-kit/merge_requests/328)

## 不收录 · 签名解析误识别必填性和字符串参数界限（2026-12-23）

#258 至 #260 与 !341 涵盖无默认值的关键字参数、字符串内分隔符和可变参数后的传参方式。!431 修正 #258。 原始实例落在参数检查和调用失败。

对照真实函数签名核对必填项、默认值和可按位置传入的边界。

[ops-test-kit !341](https://gitcode.com/cann/ops-test-kit/merge_requests/341) · [ops-test-kit #258](https://gitcode.com/cann/ops-test-kit/issues/258) · [ops-test-kit #259](https://gitcode.com/cann/ops-test-kit/issues/259) · [ops-test-kit #260](https://gitcode.com/cann/ops-test-kit/issues/260) · [ops-test-kit !431](https://gitcode.com/cann/ops-test-kit/merge_requests/431)

## 不收录 · 量化模式 CPU 参考覆盖扩展（2026-12-23）

!365 提议补齐 arch35 用例及标杆。 未提供原标杆判错的输入输出。

用独立参考对齐量化模式。

[ops-test-kit !365](https://gitcode.com/cann/ops-test-kit/merge_requests/365)

## 不收录 · GEIR 非 ASCII 属性转义失真（2026-12-23）

#368、!460 展示非 ASCII 字符经内部配置解析后失真，维护者说明常见枚举为 ASCII，非法值会触发报错。 无受支持属性被替换后继续成功执行的实例。

用有效非 ASCII 枚举核对建图实参。

[ops-test-kit #368](https://gitcode.com/cann/ops-test-kit/issues/368) · [ops-test-kit !460](https://gitcode.com/cann/ops-test-kit/merge_requests/460)

## 不收录 · 内存诊断失败与精度退出状态独立（2026-12-23）

#370、!462 讨论 memory_oob_status=FAIL 时的退出行为。维护者确认以诊断表及错误日志提示，不参与精度裁决。 单独的诊断失败不能证明数值判据误放行。

分别检查诊断行、精度和退出码。

[ops-test-kit #370](https://gitcode.com/cann/ops-test-kit/issues/370) · [ops-test-kit !462](https://gitcode.com/cann/ops-test-kit/merge_requests/462)

## 不收录 · 未执行模式的内存诊断按约定聚合（2026-12-23）

#377 中仅 Dyn 执行且正常，维护者确认汇总为通过。!535 合入后 ACLNN 的 UNKNOWN 显示与 Kernel 一致。 缺少必测模式实际失败被覆盖的证据。

分别验证仅 Dyn、显式 FAIL 与 UNKNOWN 的展示。

[ops-test-kit #377](https://gitcode.com/cann/ops-test-kit/issues/377) · [ops-test-kit #412](https://gitcode.com/cann/ops-test-kit/issues/412) · [ops-test-kit !514](https://gitcode.com/cann/ops-test-kit/merge_requests/514) · [ops-test-kit !535](https://gitcode.com/cann/ops-test-kit/merge_requests/535)

## 不收录 · 融合后的原地更新需要用例声明（2026-12-23）

#379 报告 npu_add_rms_norm 编图预执行改变输入，维护者定位到融合为 InplaceAddRmsNorm，要求在用例声明原地位。 缺少已正确声明仍污染的证据，框架复位问题另见 #47。

明确原地位后逐次核对输入快照。

[ops-test-kit #379](https://gitcode.com/cann/ops-test-kit/issues/379) · [ops-test-kit #47](https://gitcode.com/cann/ops-test-kit/issues/47)

## 不收录 · uint1 纯输出的主机分配失败（2026-12-23）

#329、!413 在 numpy.full 直接传入 uint1 时触发 TypeError，!468 合入打包处理。 错误发生于设备调用前。

核对 0、1、7、8 和 9 个逻辑元素的分配长度与位序。

[ops-test-kit !413](https://gitcode.com/cann/ops-test-kit/merge_requests/413) · [ops-test-kit #329](https://gitcode.com/cann/ops-test-kit/issues/329) · [ops-test-kit !468](https://gitcode.com/cann/ops-test-kit/merge_requests/468)

## 不收录 · 可选输出为空时逐轮确定性摘要构造中断（2026-12-23）

!430 处理 ACLNN 空槽拼接及 Kernel 缓冲区转换问题，--dl=1 在校验前报错。 无完成比较后确定性误放行的记录。

分配部分可选输出并检查逐轮摘要生成。

[ops-test-kit !430](https://gitcode.com/cann/ops-test-kit/merge_requests/430)

## 不收录 · 已登记规范导入异常时按约定回退（2026-12-23）

#363 和 !455 讨论在 SpecLoader 已命中索引、模块导入异常时返回 None。维护者确认记录日志并允许该用例回退是既定容错策略。 退出语义和回退策略符合约定，具体合法规范为何无法导入需单独核查。

检查 spec file load failed 日志和最终调用的标杆函数。

[ops-test-kit !455](https://gitcode.com/cann/ops-test-kit/merge_requests/455) · [ops-test-kit #363](https://gitcode.com/cann/ops-test-kit/issues/363)

## 不收录 · 手工数据回放无法识别保存的类型名称（2026-12-23）

#458、!502 涉及 ml_dtypes 类名和 torch.dtype 的序列化与还原。 类型解析阶段中断，未发现继续按错误精度回放。

分别回放 BF16 的类型对象、规范名称与存储码。

[ops-test-kit #458](https://gitcode.com/cann/ops-test-kit/issues/458) · [ops-test-kit !502](https://gitcode.com/cann/ops-test-kit/merge_requests/502)

## 不收录 · 三级批一致性的退出码变更提案（2026-12-23）

!498 关联 #404，主机回归尝试让哈希不一致传入失败状态，尚未合并。 #362 与 #404 已留观，维护者说明批一致性与精度退出码的现有约定，未见变更落地。

在单例精度全通过时制造跨批哈希差异，分别核对日志、报告与返回值。

[ops-test-kit !498](https://gitcode.com/cann/ops-test-kit/merge_requests/498) · [ops-test-kit #362](https://gitcode.com/cann/ops-test-kit/issues/362) · [ops-test-kit #404](https://gitcode.com/cann/ops-test-kit/issues/404)

## 不收录 · 自定义比较通过时缺少指标（2026-12-23）

#417、!511 涉及通过状态的 precision_metrics 保存。 尚无通过与失败判定改变的证据。

对照同一指标的成功与失败明细。

[ops-test-kit !511](https://gitcode.com/cann/ops-test-kit/merge_requests/511) · [ops-test-kit #417](https://gitcode.com/cann/ops-test-kit/issues/417)

## 不收录 · 未选中的重载误触发必填输出校验（2026-12-23）

!629 说明 npu_stride_copy 因其他 out 重载而报 MISSING_REQUIRED_OUTPUT，变更已合入。 前置校验拒绝，缺少错误精度结论。

分别调用有和无必填输出的重载。

[ops-test-kit !629](https://gitcode.com/cann/ops-test-kit/merge_requests/629)

## 不收录 · MC2 默认列表共享的静态疑点（2026-12-23）

#656 维护者确认三处默认列表和一处追加，缺少调用者省略参数的实际触发记录。 尚无跨用例数据污染证据。

用同进程连续两次真实调用比对列表内容。

[ops-test-kit #656](https://gitcode.com/cann/ops-test-kit/issues/656) · [ops-test-kit !779](https://gitcode.com/cann/ops-test-kit/merge_requests/779)

## 不收录 · TensorList 探针误传裸张量导致图调用冲突（2026-12-23）

!661 描述 foreach 签名的位置边界降为零，图调用因 self 重复绑定中断，已合入修复。 图模式显式 TypeError，未见误判通过。

以列表探针核对可按位置传参的个数。

[ops-test-kit !661](https://gitcode.com/cann/ops-test-kit/merge_requests/661)

## 不收录 · 低比特默认逐位相等判据的放宽建议（2026-12-23）

#679 请求为 FP4 和 E8M0 开放非零容差，维护者核实当前策略使用 binary_equal。 属于标准调整需求。

核对各类型的生效比较器与规范。

[ops-test-kit #679](https://gitcode.com/cann/ops-test-kit/issues/679)

## 不收录 · TF 图模式的 TensorList 层级恢复提案（2026-12-23）

!732 提议按原参数恢复列表，已由 #621 留观。 反映图执行失败，未补充实际算错或比较错误证据。

对照 eager 与图模式的每个列表成员和执行状态。

[ops-test-kit !732](https://gitcode.com/cann/ops-test-kit/merge_requests/732) · [ops-test-kit #621](https://gitcode.com/cann/ops-test-kit/issues/621)

## 不收录 · TF 复数载体扩维导致高秩输入超限（2026-12-23）

!748 报告 complex32 的八维输入经实虚分量扩成九维，触发 AssignVariableOp 编译限制。!753 亦提出折叠末轴。 受控用例能复现编译中断，缺少成功执行后数值错判证据。

分别复测七维、八维和原地操作的逐轮结果。

[ops-test-kit !748](https://gitcode.com/cann/ops-test-kit/merge_requests/748) · [ops-test-kit !753](https://gitcode.com/cann/ops-test-kit/merge_requests/753) · [ops-test-kit #630](https://gitcode.com/cann/ops-test-kit/issues/630)

## 不收录 · LSTM 嵌套状态回读失败（2026-12-23）

#653、!775 的四组实测在同步后直接把嵌套设备张量传给 NumPy，修复已合入。 未能生成有效比较结果。

逐个转回 h_n 与 c_n，检查槽位顺序。

[ops-test-kit !775](https://gitcode.com/cann/ops-test-kit/merge_requests/775) · [ops-test-kit #653](https://gitcode.com/cann/ops-test-kit/issues/653)

## 不收录 · FP4 图模式缺少打包载体适配（2026-12-23）

#530 中 npu_moe_init_routing_v2 的 scale 维度校验失败，!793 已合入按 uint8 载体传入的支持。 接口拒绝输入，无错误数值被接受的证据。

分别核对逻辑 FP4 维度、物理字节维度和 API 类型。

[ops-test-kit !790](https://gitcode.com/cann/ops-test-kit/merge_requests/790) · [ops-test-kit !793](https://gitcode.com/cann/ops-test-kit/merge_requests/793) · [ops-test-kit #530](https://gitcode.com/cann/ops-test-kit/issues/530)

## 不收录 · PyTorch complex32 非连续与零维输出转换失败（2026-12-23）

#691 的转置视图在设备复制或末维步长检查失败，#650 的标量也无法导出。!819 和 !770 已合入修复。 读取结果时显式中止。

验证标量、转置和单例轴的实虚分量顺序。

[ops-test-kit !819](https://gitcode.com/cann/ops-test-kit/merge_requests/819) · [ops-test-kit #691](https://gitcode.com/cann/ops-test-kit/issues/691) · [ops-test-kit #650](https://gitcode.com/cann/ops-test-kit/issues/650) · [ops-test-kit !770](https://gitcode.com/cann/ops-test-kit/merge_requests/770)

## 不收录 · 共轭或取负视图未展开即转为 NumPy（2026-12-23）

#693 的取负参考触发 GOLDEN_FAILURE，#285 的共轭输出存在类似限制。!821、!468 分别处理。 与输入克隆丢标记不同，已知表现为转换中断。

核对导出前的逻辑取负、共轭和负零标记。

[ops-test-kit !821](https://gitcode.com/cann/ops-test-kit/merge_requests/821) · [ops-test-kit #693](https://gitcode.com/cann/ops-test-kit/issues/693) · [ops-test-kit #285](https://gitcode.com/cann/ops-test-kit/issues/285) · [ops-test-kit !369](https://gitcode.com/cann/ops-test-kit/merge_requests/369) · [ops-test-kit !468](https://gitcode.com/cann/ops-test-kit/merge_requests/468)

## 不收录 · 递推 KDA 对未覆盖全长的序列边界校验不足（2026-12-23）

两处评审都基于违反输入约定的边界，缺少合法调用的错算。 输入 [0,T−1] 与实际 token 总数不符，未覆盖的末位置可能未写入。

在 Host 校验末端等于 T，并单测合法多段边界。

[flash-linear-attention-npu PR #265](https://github.com/flashserve/flash-linear-attention-npu/pull/265) · [flash-linear-attention-npu PR #266](https://github.com/flashserve/flash-linear-attention-npu/pull/266)

## 不收录 · A5 KDA 变长前向跨任务复用 MMAD 游标引发自等待（2026-12-23）

报告是设备挂死和超时，未证明已有返回值错误。相关 #875 还涉及其他数值问题。 任务切换后 L1/L0 游标和同步状态没有复位，后续任务等待无法完成。

构造任务数超过核数的单块变长场景，分开检查执行完成率和完成后的值。

[flash-linear-attention-npu PR #986](https://github.com/flashserve/flash-linear-attention-npu/pull/986) · [flash-linear-attention-npu #875](https://github.com/flashserve/flash-linear-attention-npu/issues/875)

## 不收录 · 因果卷积文档的权重时间方向与实现相反（2026-12-23）

#1357 调整文档，未证明部署算子实际计算方向有误。 旧 README 把 weight[0] 标为当前 token，而内核和 Triton 参考都用 weight[W−1]。

用不对称卷积核和单脉冲输入确认各权重的时间方向。

[flash-linear-attention-npu #1355](https://github.com/flashserve/flash-linear-attention-npu/issues/1355) · [flash-linear-attention-npu PR #1357](https://github.com/flashserve/flash-linear-attention-npu/pull/1357)

## R.25 2026-12-23 每日扫描的拒收/留观候选

- **R.25.1 训练域归口（不在本库新建 INF-*）：** [cann/ops-math #6548](https://gitcode.com/cann/ops-math/issues/6548)（aclnnExpSegsumBackward 在 MODE0 大 tailDim、单核多 batch 时未逐 batch 清零 lastTensorsGM，纯训练反向路径）。
- **R.25.2 同机制并入既有/补证据（不占新号）：** [cann/ops-transformer #10306](https://gitcode.com/cann/ops-transformer/issues/10306) → `INF-2933`（MoeFusedTopk 950PR 哨兵/FTZ）；[vllm-ascend #28152](https://github.com/vllm-project/vllm-ascend/issues/28152) → `INF-2178`（MooncakeConnectorV2 lease 过期）；[vllm-ascend #27979](https://github.com/vllm-project/vllm-ascend/issues/27979) → `INF-2964`（TQ4 SFA padded query NaN）；[cann/ops-nn #13682](https://gitcode.com/cann/ops-nn/issues/13682) → `INF-2461`（ScatterNd 原地篡改只读输入）；[cann/ops-nn !21438](https://gitcode.com/cann/ops-nn/merge_requests/21438) → `INF-3106`（FusedLinearOnlineMaxSum）；[cann/ops-nn #13637](https://gitcode.com/cann/ops-nn/issues/13637) → `INF-2814`（MatmulV3 sliceM/sliceK）；[cann/ops-transformer !20475](https://gitcode.com/cann/ops-transformer/merge_requests/20475) → `INF-2898`（FFNV2 GLU outOffset 截断）；[cann/ops-transformer !20519](https://gitcode.com/cann/ops-transformer/merge_requests/20519) → `INF-2793`（RopeWithSinCosCache MRoPE 越界）；[sgl-kernel-npu #1290](https://github.com/sgl-project/sgl-kernel-npu/pull/1290) → `INF-3062`（alloc_extend UB 溢出）；[cann/ops-math !9871](https://gitcode.com/cann/ops-math/merge_requests/9871) → `INF-2951`（PowTensorScalar 整型提升）。
- **R.25.3 留观（根因/影响未闭合或未深读）：** [cann/ops-math #6551](https://gitcode.com/cann/ops-math/issues/6551)（aclnnReciprocal fp16 8,388,608 元素输出含 nan/inf，疑似 uint16 loopNum 回绕但未源码确认，issue closed）；[cann/ops-transformer #10290](https://gitcode.com/cann/ops-transformer/issues/10290)（MoeInitRoutingV2 scatterMode=1 跨核 GM WAW 与逻辑越界读，仅 racecheck/memcheck 告警，未证实任务输出错误）；[vllm-ascend #28145](https://github.com/vllm-project/vllm-ascend/pull/28145)（Qwen3.5 MRoPE QK norm FP32 offset，PR open，未深读）；[vllm-ascend #28153](https://github.com/vllm-project/vllm-ascend/pull/28153)（LoRA BGMV/SGMV batch invariance，PR open，未深读）；[vllm #77397](https://github.com/vllm-project/vllm/issues/77397)（ResponseParser._coerce 跳过 union 中 string，字符串参数静默损坏，仅标题筛出未深读）。
- **R.25.4 拒收（GIGO/重复/文档/性能/测试）：** [cann/ops-transformer #10244](https://gitcode.com/cann/ops-transformer/issues/10244) 与 [#10267](https://gitcode.com/cann/ops-transformer/issues/10267)（FFN GLU 漏检 K1==N2，依赖权重 shape 不匹配的非法输入，按 GIGO 且重复候选拒收）、[#10263](https://gitcode.com/cann/ops-transformer/issues/10263)（experimental flash_attention_score_grad 未校验 keepProb，NaN/Inf 非法入参绕过，GIGO）；其余 docs/feature/perf/CI/测试 golden 候选按标题与关键词筛除或转入 blindspots，未逐条深读。


## R.26 2026-12-27 推理每日扫描的拒收/留观候选

- **R.26.1 沿用既有判定（不新建）：** [cann/ops-math #6575](https://gitcode.com/cann/ops-math/issues/6575) 已于 2026-12-26 在训练库/RAG 记 NEG-REJECTED-117（TTS BigVGAN 声码器复现，未证实 LLM 训推路径，范围外拒收），本轮沿用。
- **R.26.2 同机制并入既有条目（不占新号）：** [vllm-ascend #28458](https://github.com/vllm-project/vllm-ascend/issues/28458) → `INF-2542`（FP8 QuantLightningIndexer TopK 随 Q 长度变化，补证据）。
- **R.26.3 训练域归口（不在本库新建 INF-*）：** [cann/ops-nn #13853](https://gitcode.com/cann/ops-nn/issues/13853)（CTCLossV3 V→MTE3 同步缺失）、[#13792](https://gitcode.com/cann/ops-nn/issues/13792)（RmsNormGrad UB 重叠写）、[#13823](https://gitcode.com/cann/ops-nn/issues/13823)（MultilabelMarginLoss 溢出）、[cann/ops-transformer #10401](https://gitcode.com/cann/ops-transformer/issues/10401)（FlashAttentionGrad 事件位耗尽）、[#13760](https://gitcode.com/cann/ops-nn/issues/13760)（ChunkLossBackward）、[#13890](https://gitcode.com/cann/ops-nn/issues/13890)（ApplyAdamWV2 次正规分母坍塌）等纯反向/优化器/loss 类。
- **R.26.4 留观（高信号未深读，完整清单见扫描缓存 watch_candidates_2026-12-27.md）：** [Ascend/op-plugin #949](https://gitcode.com/Ascend/op-plugin/issues/949)（npu_mla_prolog_v3 可变全局 is_hifloat8_dtype）、[vllm-ascend #28805](https://github.com/vllm-project/vllm-ascend/issues/28805)（MiniMax-M3 W8A8 输出损坏）、[#28865](https://github.com/vllm-project/vllm-ascend/issues/28865)/[#28867](https://github.com/vllm-project/vllm-ascend/issues/28867)（hybrid+spec 状态槽）、[cann/ops-nn #13913](https://gitcode.com/cann/ops-nn/issues/13913)（fused_add_rms_norm uint32 下溢）等 369 条。
- **R.26.5 其余按标题/关键词筛查：** 8,710 条为文档/需求/CI/性能/fail-loud/非静默数值或既有重复候选，未逐条深读正文，完整 URL 保留在扫描进度 rows 与 triage_decisions_2026-12-27.jsonl。

## R.27 2027-01-01 推理每日扫描的拒收/留观候选

- **R.27.1 沿用既有判定（不新建）：** 候选规范 URL 已在 `catalog/rejected.md`、`catalog/blindspots.md` 或近 14 天日报中判定的沿用原判定（如 [cann/ops-math #6575](https://gitcode.com/cann/ops-math/issues/6575) 沿用训练库/RAG 拒收、既有测试盲区 URL 沿用 blindspots）；本轮无新证据。完整逐条清单与理由见扫描缓存 `rejected_candidates_2027-01-01.md` 及 `triage_decisions_2027-01-01.jsonl`。
- **R.27.2 训练域归口（不在本库新建 INF-*）：** [cann/ops-nn #14175](https://gitcode.com/cann/ops-nn/issues/14175)（SoftMarginLossGrad 越界写/溢出）、[#14177](https://gitcode.com/cann/ops-nn/issues/14177)（FusedLinearCrossEntropyLossGrad 重算 logits 与前向不一致致目标梯度反号）、[#14099](https://gitcode.com/cann/ops-nn/issues/14099)（GeluGradV2 fp16/bf16 负尾 5.3%–19.5% 相对误差）、[#14136](https://gitcode.com/cann/ops-nn/issues/14136)（SituGluGrad 精度超差）、[#14173](https://gitcode.com/cann/ops-nn/issues/14173)（RmsNormGrad 舍入微偏）、[cann/ops-transformer #10634](https://gitcode.com/cann/ops-transformer/issues/10634)（FlashAttentionScoreGrad D=257 RMS）、[#10644](https://gitcode.com/cann/ops-transformer/issues/10644)（MoeFinalizeRoutingV2Grad NaN/偏置）、[flash-linear-attention-npu #1792](https://github.com/flashserve/flash-linear-attention-npu/issues/1792) / [#1798](https://github.com/flashserve/flash-linear-attention-npu/issues/1798) / [#1817](https://github.com/flashserve/flash-linear-attention-npu/issues/1817) / [#1818](https://github.com/flashserve/flash-linear-attention-npu/issues/1818)（ChunkGatedDeltaRuleBwd 反向 NaN/超差）等纯反向/梯度/优化器/loss 类，归训练库或训练域，不在本库新建 `INF-*`。
- **R.27.3 范围外（传统 CV/图像算子，缺 LLM 训推影响）：** [cann/ops-cv #3068](https://gitcode.com/cann/ops-cv/issues/3068)（视频 NDHWC GridSampler3D/ResizeTrilinear 静默算错+越界读）、[#3043](https://gitcode.com/cann/ops-cv/issues/3043) / [#3044](https://gitcode.com/cann/ops-cv/issues/3044)（ResizeBilinearV2Grad 精度退化）、[#3057](https://gitcode.com/cann/ops-cv/issues/3057)（ResizeNearestNeighborV2 align_corners 静默清零）、[#3063](https://gitcode.com/cann/ops-cv/issues/3063)（roi_align_rotated 越界/脏写）等，按范围规则不占 `INF-*`。
- **R.27.4 同机制并入新建条目（不另占新号）：** [cann/ops-nn #13949](https://gitcode.com/cann/ops-nn/issues/13949) / [#14159](https://gitcode.com/cann/ops-nn/issues/14159) / [#14102](https://gitcode.com/cann/ops-nn/issues/14102) 并入 arch35 rstd 牛顿迭代新条目 INF-3221；[cann/ops-nn #14181](https://gitcode.com/cann/ops-nn/issues/14181) 并入量化矩阵乘 32 位偏移新条目 INF-3222；[cann/ops-transformer #10638](https://gitcode.com/cann/ops-transformer/issues/10638) 作为 `INF-1567` 同族变体新建（var）；[cann/ops-nn #14164](https://gitcode.com/cann/ops-nn/issues/14164) 作为 `INF-3204` 同族变体新建（var）。
- **R.27.5 留观（高信号未深读）：** [vllm-ascend #29708](https://github.com/vllm-project/vllm-ascend/issues/29708)（Kimi K2.5 W4A8 SpecDecode 22k 上下文贪心输出与非 spec 分叉，根因未定、报告者自述未做判别实验）、[#29126](https://github.com/vllm-project/vllm-ascend/issues/29126)（DeepSeek-V4.1 raw uint8 patches 疑进 ViT，未证实）、[#29096](https://github.com/vllm-project/vllm-ascend/issues/29096)（310P MRV2 top_k=1 丢失）、[#29480](https://github.com/vllm-project/vllm-ascend/issues/29480)（DeepSeek-V4.1 推理循环/空回复）、[#29360](https://github.com/vllm-project/vllm-ascend/issues/29360)（DP1 加载 DP0 编译缓存）、[cann/ops-nn #13941](https://gitcode.com/cann/ops-nn/issues/13941)（MatMulV3 EMU_BF16X9 极端输入全 NaN）、[cann/ops-transformer #10492](https://gitcode.com/cann/ops-transformer/issues/10492)（BlockAttentionResiduals 哨兵/Kahan 溢出）、[cann/ops-transformer #10630](https://gitcode.com/cann/ops-transformer/issues/10630)（KeyPool dSplitSize=170 非 2 幂）等 796 条，完整 URL 见 `D/watch_candidates_2027-01-01.md`。
- **R.27.6 其余按标题/关键词筛查：** 约 1.1 万条为文档/需求/CI/性能/fail-loud/非静默数值或既有重复候选，未逐条深读正文，完整 URL 保留在扫描进度 `rows`、`triage_decisions_2027-01-01.jsonl` 与 `rejected_candidates_2027-01-01.md`。
- **R.27.7 工具查重误报记录：** [cann/ge #1209](https://gitcode.com/cann/ge/issues/1209) 在 `new --dry-run` 中被 `mentions()` 的短别名“ge”匹配到 `INF-2855` 的 “#1209”（sgl-kernel-npu PR #1209）而报来源重复；实际为不同仓库/机制，按 `--allow-duplicate-source` 口径另建，并将 issue URL 补回证据。
