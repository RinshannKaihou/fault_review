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
