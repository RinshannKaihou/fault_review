# 被拒 / 降级的候选

负结果。每日扫描和后续调研先查这里，避免再走一遍。

| 候选 | 拒绝理由 |
|---|---|
| 把 OOM 当故障模式 | 显存耗尽是容量/配置，不是静默正确性。记「已扫描未编目」。 |
| 把 NCCL timeout 当故障模式 | 活性失败，有明确信号。除非 timeout 之后 ckpt 已带毒且被当成成功 resume。 |
| 把「学习率太大」当独立故障 | 没有机制级出处时只是超参。有出处的尖峰机制见 `LOSS.01` / `LOSS.02`。 |
| 把 Apex+RMSNorm 崩当作静默故障 | 本实验室已核实：装 Apex 会让 mcore 强制 `FusedLayerNorm` 并对 RMSNorm **assert**。这是 fail-fast，写在 `foundation/notes/local_megatron.md`，不进主编目。 |
| 把 CE logits OOM 当静默故障 | `vocab_parallel_cross_entropy` 的 `.float()` 一次性分配，TP=1 时硬 OOM。容量问题。 |
| 推理 572 条整库搬迁 | 训练目录只收训练期机制。交叉条目写指针。 |
| `finite_value_sdc_dominance` 当可注入故障 | 这是统计 META（~99% SDC 是有限值）。写在 `NUM.04` 的来源里，不单独占检测目标编号。 |
| ms-swift #10078（2026-09-16）：GKD `--beta` 广义 JSD 在端点跳变、β 近端点退化为「信号强度旋钮」 | 维护者反证 + 文献反证：实现严格匹配 GKD 论文（arXiv:2306.13649）Eq.(1) 与 TRL 参考实现，论文本身注明 JSD 梯度只在**方向**上随 β→0/1 逼近 FKL/RKL、幅度按 ~β 缩放；β=0/1 端点是补充定义。「文档说插值」与「内公式极限为 0」的张力是文档表述问题，非静默错值故障。报告者的 27B β=0.9 实测（loss ~1/13）与该文档化语义一致。 |
| [DeepSpeed #8586](https://github.com/deepspeedai/DeepSpeed/issues/8586)（远程回填曾误列 OPT.16：重复清梯度导致静默漏更新） | 原 issue 明写 **“Numerics are unchanged”**：ZeRO-3 每个 sub-group 重复遍历全部参数并清理梯度引用，实测差异是优化器 step 耗时（GLM-4.5-Air 约 400→202 ms），不是已证实的梯度错值或漏更新；不得据远程速记推断静默训练错误。2026-09-24 跨分支合并时拒绝入主编目。 |
| [DeepSpeed #8608](https://github.com/deepspeedai/DeepSpeed/issues/8608)（universal ckpt 转换只认 Adam state 键，Muon `momentum_buffer` 转换即 `KeyError: 'exp_avg'` 崩） | fail-fast：转换在写出任何文件**之前**抛 KeyError（`ds_to_universal.py:149`/`:191`），无静默错状态产出；即使担心错缩放，报告者的实现选择是「拒绝转换」而非静默 carry。功能缺口（其他优化器 ckpt 无法转 universal）真实但不属静默正确性故障。2026-09-26 每日扫描拒收。 |
| [TRL #8352](https://github.com/huggingface/trl/issues/8352)（SDPO `--scale_rewards false` 字符串落入 group scaling）与 [#8344](https://github.com/huggingface/trl/issues/8344)（SDPO IterableDataset 不重复 `num_generations`） | 维护者 2026-11-14 明确以「批量代码扫描、没有真实运行命中」关闭（not_planned）并拒绝该类报告；#8344 的默认路径还是 TypeError fail-loud，只有 `dispatch_batches=False` 才静默不分组。2026-11-16 扫描拒收，不新建条目。 |
| [TRL #8356](https://github.com/huggingface/trl/issues/8356)（DPO/KTO `ref_model=None` 时按 config `_name_or_path` 重新加载参考模型，丢掉内存中对模型实例的改动）与 [#8359](https://github.com/huggingface/trl/issues/8359)（GRPO 带 `tools` 时 completion 被拆出 `reasoning_content`，`think_format_reward`/`reasoning_accuracy_reward` 恒返回 0） | 同一维护者 2026-11-14 以同一条理由关闭（not_planned）：「批量代码扫描开 issue、不是真实运行命中」，与 #8352/#8344 同批。沿用 2026-11-16 判定口径，不新建条目；若将来出现真实 run 复现或维护者自认，再按新证据重评。 |

| [cann/ops-transformer #6625](https://gitcode.com/cann/ops-transformer/issues/6625)（原 `TRN-0414` / `INF-2167`：SparseFlashMlaMetadata 丢弃 sequsedQ） | 上游报告者 2026-11-15 改标 `[已撤回]`：自建 C++ 探针脚本未将 `suVal` 与 `su=1` 开关联动，全部传入 `nullptr`；修正探针后分核与越界校验均正常。已将 `TRN-0414` 与 `INF-2167` 同步退役。 |
| 纯编译融合未命中或回退慢速备用核（如 [cann/ops-nn #8308](https://gitcode.com/cann/ops-nn/issues/8308)、[Ascend/pytorch #5855](https://gitcode.com/Ascend/pytorch/issues/5855)） | 计算精度与梯度完全无损，仅耗时或融合覆盖率退化，按纯性能问题退役（`TRN-0647`、`TRN-0627`），不占静默正确性故障编号。 |
| C++ `aclnn` 两段式直调契约外负向用例（如 `eps=-1`、`groupList` 负数、非大模型传统 CV/ML 算子） | 正常 PyTorch / LLM 训练路径在前端或契约层不可达的 GIGO 负向输入及脱离大模型训练路径的传统算子，2026-11-17 批量退役并不再收录。 |
| [cann/ops-nn #12024](https://gitcode.com/cann/ops-nn/issues/12024)（InplaceAddRmsNorm/AddRmsNorm arch35 混合 dtype 静默错值） | 上游 2026-12-05 以「非问题」关闭：公开 aclnn 路径的 executor 组合匹配对 x1=fp16+x2=fp32 直接以 161002 拒绝，ascend950 binary.json 注册组合全为同 dtype；静默错值只在 TTK 内核直调的内部测试路径复现，正常训练调用的公开路径不可达。 |
| [cann/ops-math #6325](https://gitcode.com/cann/ops-math/issues/6325)（aclnnPowTensorScalar A2 未校验 exponent 取值范围/整型负指数） | 契约外非法入参（负指数、超范围 exponent）未被拒绝的 GIGO 负向用例，正常 PyTorch/训练路径不接受这类 exponent，按 2026-11-17 GIGO 口径拒收。 |
| [cann/ops-transformer #10099](https://gitcode.com/cann/ops-transformer/issues/10099)（FlashAttentionScoreGrad keepProb=NaN 绕过 host 范围校验） | 非法入参校验缺口：keepProb 传 NaN 才触发，合法 dropout 概率路径不可达；修复 PR !20181 也只是拒绝 NaN，无静默错值，按 GIGO/校验口径拒收。 |
| [cann/ops-nn #13242](https://gitcode.com/cann/ops-nn/issues/13242)（clipped_swiglu_grad 未拦截 NaN/+Inf 及超 float 上界 limit） | 非法入参校验缺口：NaN/+Inf/超出 float 上界的 limit 属契约外输入，正常训练不会传入，无合法配置下的静默正确性证据，拒收。 |

| [cann/ops-math #6372](https://gitcode.com/cann/ops-math/issues/6372)（aclnnHistc RegBase min/max 标量校验缺口，修复 !9705 open） | RegBase 路径对 uint64>INT64_MAX、超出 float 值域的有限 double、complex 标量等契约外非法入参未返回 161002；正常合法标量路径无静默错误，按 GIGO 口径拒收。 |
| [cann/ops-nn #13298](https://gitcode.com/cann/ops-nn/issues/13298)（aclnnApplyAdamax CheckScalarValues 未拦截 NaN/Inf 标量，修复 !21064 open） | 非法入参校验缺口：epsilon/beta1Power/beta1/beta2/lr 传 NaN/Inf 才绕过范围校验，正常训练不会传入，按 GIGO 口径拒收。 |
| [cann/ops-math #6368](https://gitcode.com/cann/ops-math/issues/6368)（aclnnSilentCheckV2 CheckAttrParams NaN/Inf 阈值/beta1 绕过，修复 !9700 open） | 非法配置入参校验缺口：cThreshL1/cThreshL2/beta1 传 NaN/Inf 才绕过，合法配置下无静默失效证据，按 GIGO 口径拒收。 |
| [cann/ops-nn #13303](https://gitcode.com/cann/ops-nn/issues/13303)（InplaceApplyAddSign float32 精度比对，修复 !21045 open） | 单次乘加融合与两步舍入的结构差异，相消点相对误差被放大、多数元素为 ULP 级；属舍入差异/精度容差，未证实训练任务影响，不入编目。 |
| [cann/ops-nn #13284](https://gitcode.com/cann/ops-nn/issues/13284)（aclnnAddRelu alpha=NaN 被 `!(alpha>1||alpha<1)` 误判为 alpha==1，跳过缩放，2026-12-20 closed） | 契约外非法标量：alpha=NaN 不在合法取值域，正常训练不会传入，按 GIGO 口径拒收。 |
| [cann/ops-math #6376](https://gitcode.com/cann/ops-math/issues/6376)（aclnnDropoutDoMask CheckProbability 仅判 prob>1 或 prob<0，NaN 绕过） | 契约外非法入参：prob=NaN 才绕过校验，合法 dropout 概率路径不可达，按 GIGO 口径拒收。 |
| [cann/ops-math #6375](https://gitcode.com/cann/ops-math/issues/6375)（ReduceSumV2 axes=2 未拦截、返回成功并产出 [rows,0]） | 契约外非法 axes 输入；合法 axes 路径无静默错误证据，按 GIGO 口径拒收。 |
| [cann/ops-math #6399](https://gitcode.com/cann/ops-math/issues/6399)（DropOutDoMaskV3 arch35 keep_prob 区间校验漏过 NaN） | 契约外非法入参：keep_prob=NaN 才绕过校验，合法 dropout 概率路径不可达，按 GIGO 口径拒收。 |
| [cann/ops-nn #13476](https://gitcode.com/cann/ops-nn/issues/13476)（aclnnEluBackward 原地 alpha=NaN 绕过负值校验） | 契约外非法标量：alpha=NaN 不在合法取值域，正常训练不会传入，按 GIGO 口径拒收。 |
| [cann/ops-nn #13378](https://gitcode.com/cann/ops-nn/issues/13378)（CrossEntropyLoss host tiling label_smoothing 区间校验漏过 NaN） | 契约外非法配置：label_smoothing=NaN 才绕过校验，合法配置路径不可达，按 GIGO 口径拒收。 |
| [cann/ops-nn #13518](https://gitcode.com/cann/ops-nn/issues/13518)（DynamicQuant V4 dstTypeMax 为 NaN 时绕过校验） | 契约外非法配置：dstTypeMax=NaN 才绕过，合法量化配置不可达，按 GIGO 口径拒收。 |
| [cann/ops-nn #13470](https://gitcode.com/cann/ops-nn/issues/13470)（aclnnLogSigmoidBackward buffer dtype/shape 不一致时返回 0 继续计算） | 调用方自建不一致 buffer dtype/shape 的契约外非法入参校验缺口（资料要求 161002），合法路径不触发，按 GIGO 口径拒收。 |

| [cann/ops-nn #13602](https://gitcode.com/cann/ops-nn/issues/13602)（aclnnApplyAdamax 标量校验不拦截 NaN，closed，修复 !21407 merged） | 契约外非法标量：epsilon/beta1Power/beta1/beta2/lr 传 NaN 才绕过范围校验，正常训练不会传入，按 GIGO/校验缺口口径拒收。 |
| [cann/ops-nn #13603](https://gitcode.com/cann/ops-nn/issues/13603)（aclnnRmsNormHiF4Quant/AddRmsNormHiF4Quant 缺 gamma 长度、dtype 与 epsilon 校验，closed） | 非法入参校验缺口：gamma 长度/dtype/epsilon 非法时才触发，合法量化配置路径不可达，按 GIGO 口径拒收。 |
| [cann/ops-transformer #10204](https://gitcode.com/cann/ops-transformer/issues/10204)（UndGenQkvRmsNormRopeCache norm_eps 放行 NaN/Inf、mrope_section 求和溢出绕过校验，open） | 契约外非法配置：只有 norm_eps 为 NaN/Inf 或 mrope_section 求和溢出才绕过校验，合法配置无静默错值证据，拒收。 |
| [cann/ops-nn #13543](https://gitcode.com/cann/ops-nn/issues/13543)（aclnnForeachMaximumScalarV2 257 块 TensorList 应 161002 实测 561103，open） | 契约外超限输入校验缺口：257 块超过 256 上限才返回错误码不符，合法列表路径正常，按 GIGO/校验口径拒收。 |
| [cann/ops-nn #13570](https://gitcode.com/cann/ops-nn/issues/13570)（aclnnSigmoidBackward 非 ND 格式未返回 161002、部分格式静默按 ND 算，open） | 非 ND 格式属受支持范围之外的契约输入（文档/错误码约定应拒绝），合法 ND 路径无静默错值证据，拒收。 |
| [Ascend/pytorch #7074](https://gitcode.com/Ascend/pytorch/issues/7074)（clamp_max/min bool 输入 eager/编译均拒、div floor fp32 编译 NaN 边界失配，open） | 契约/极值边界用例：bool 输入本身被 aclnn 拒绝（fail-fast），div NaN 边界属极值契约测试，无训练合法路径静默错值，拒收。 |

种子期没有「引用被证伪后又恢复」的条目。出现时按日期追加（须附完整规范 URL）。

## 留观 · PrepareWyReprBwdFull 低精度尾块的 dg 出现 NaN（2026-12-23）

[flashserve/flash-linear-attention-npu #1554](https://github.com/flashserve/flash-linear-attention-npu/issues/1554)。报告方在 C=64 且低精度尾块未填满时观察到 26/164 例失败。维护者在 A2 和 A5 均未复现，A5 追加的 170 组测试也未复现。 缓冲宽读与脏位污染属于待证假设，关单原因是独立算子弃用。不能据此认定越界因果成立或已修复。

需板端 UB 取样或清零、掩码的单变量回归。检查替代融合算子是否存在问题。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1554#issuecomment-7976600881) · [源码 L453-L468](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/gdn/chunk_gdn_bwd/prepare_wy_repr_bwd_full/op_kernel/arch35/prepare_wy_repr_bwd_full_vector.h#L453-L468)

## 留观 · GDN BwdFinalize 的 dk 与 dg 超差须拆开归因（2026-12-23）

[flashserve/flash-linear-attention-npu #1556](https://github.com/flashserve/flash-linear-attention-npu/issues/1556)。维护者复测 Case684 dk 对高精及分阶段参考分别为 96.88%、98.86%，Case805 dg 为 65.57%、91.52%。两例的分阶段参考与公开标杆在五项输出上均一致。 分阶段参考仍有偏差。dk 的 CAST_ROUND 与 dg 的 Stage8VF 写回位置需要分别验证。

分别跟进 G≤4 下的 dk 舍入模式与 dg 的 Stage8VF 写回位置，单独验收。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1556#issuecomment-7976800597) · [源码 L22-L33](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch35/chunk_gated_delta_rule_bwd_finalize_vector.h#L22-L33) · [源码 L693-L724](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch35/chunk_gated_delta_rule_bwd_finalize_vector.h#L693-L724)

## 留观 · KDA BwdV2 的前向缓存差异与反向截断需隔离（2026-12-23）

[flashserve/flash-linear-attention-npu #1569](https://github.com/flashserve/flash-linear-attention-npu/issues/1569)。A5 在相同前向中间量下反向误差明显缩小，dA_log 仍有越限点。beta 改为 FP32 后 dbeta 仍有部分超差。基线显示 dvLocal、dh、dvScan 用 BF16。 需先扣除前向差异，再核实剩余偏差是否超出精度契约。六处反向降精的因果贡献尚待隔离。

固定完全相同的前向缓存，分层隔离 dA_log 与 dbeta 路径和数据类型。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1569#issuecomment-7976595632) · [源码 L537-L554](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/kda/chunk_kda_bwd/op_host/op_api/aclnn_chunk_kda_bwd_v2.cpp#L537-L554)

## 留观 · ChunkBwdDqkwg 的中间写回与相消放大（2026-12-23）

[flashserve/flash-linear-attention-npu #1572](https://github.com/flashserve/flash-linear-attention-npu/issues/1572)。维护者在零均值随机输入的部分相消场景观察到 dg 偏差。源码存在向 GType 的 CAST_RINT。独立接口被弃用。 确认与高精参考有差异，尚未核清设计舍入与真实梯度错误的边界。关闭不代表已修复。

在推荐的融合反向路径复测，固定输入分布和中间写回口径。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1572#issuecomment-7976611679) · [源码 L597-L625](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_bwd_dqkwg/op_kernel/chunk_bwd_dqkwg_vector.h#L597-L625)

## 留观 · PrepareWyReprBwdFull 低精 KKT 写回与相消（2026-12-23）

[flashserve/flash-linear-attention-npu #1573](https://github.com/flashserve/flash-linear-attention-npu/issues/1573)。A5 在 BF16 且行列相消时观察到 dg 相对高精参考的偏差。源码 TileCopyKKT 使用 kType。独立接口因弃用关闭。 尚未证实额外舍入违反契约，也未证实融合替代算子存在相同故障。

对融合反向接口做 KKT 写回精度单变量试验，比较分阶段参考与梯度影响。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1573#issuecomment-7976617252) · [源码 L390-L426](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/gdn/chunk_gdn_bwd/prepare_wy_repr_bwd_full/op_kernel/arch35/prepare_wy_repr_bwd_full_cube.h#L390-L426) · [源码 L617-L625](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/gdn/chunk_gdn_bwd/prepare_wy_repr_bwd_full/op_kernel/arch35/prepare_wy_repr_bwd_full_cube.h#L617-L625)

## 留观 · PrepareWyReprBwd 的 Gate 差值语义与中间舍入混杂（2026-12-23）

[flashserve/flash-linear-attention-npu #1575](https://github.com/flashserve/flash-linear-attention-npu/issues/1575)。部分非单调 g 出现偏差。维护者对齐 Gate 差值后 dg 最大绝差从约 0.5506 降到 0.0073。源码 workspace 按 kType 字宽分配。独立接口因弃用关闭。 对齐后仍有残差，尚不能确定 BF16 workspace 的贡献。

先对齐 Gate 差值与输入约束，再在融合实现复核 dA/KKT 中间精度。 [维护者回复](https://github.com/flashserve/flash-linear-attention-npu/issues/1575#issuecomment-7976622483) · [源码 L382-L432](https://github.com/flashserve/flash-linear-attention-npu/blob/f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf/fla/ops/ascendc/gdn/chunk_gdn_bwd/prepare_wy_repr_bwd/op_host/prepare_wy_repr_bwd_tiling_processor.h#L382-L432)

## 留观 · SmoothL1Loss 示例标杆先平方溢出（2026-12-23）

#435 的有限差值 1e20 和 sigma=Inf 触发 FP32 中间值上溢，参考结果由预期 0 变为 NaN。维护者限定为示例。 未证实实际算子测试集复用这段参考。

用高精度参考覆盖有限大差值和无限 sigma。

[ops-test-kit #435](https://gitcode.com/cann/ops-test-kit/issues/435)

## 留观 · 稀疏反向梯度回读中断（2026-12-23）

#701 中 torch.gather.backward 仅开启 sparse_grad 便在 COO 梯度回读时报错。 尚无丢梯度仍通过证据，与 #646 等分别处理。

在相同输入下核对稠密和稀疏梯度的逻辑值与产出数量。

[ops-test-kit #701](https://gitcode.com/cann/ops-test-kit/issues/701)

## 留观 · Qwen3.5 训练精度随 torch_npu 包变化（2026-12-23）

维护者建议改用相应测试版，报告者确认精度恢复。 尚未给出具体算子和缺陷提交。

固定输入与 FLA 版本，仅替换 torch_npu 核对首个偏差。

[flash-linear-attention-npu #21](https://github.com/flashserve/flash-linear-attention-npu/issues/21) · [#21 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/21#issuecomment-4644822791)

## 留观 · 旧版 GDN 训练梯度爆炸（2026-12-23）

用户反馈训练梯度异常，维护者怀疑 torch_npu 包缺少既有修复。 无实际升级对照和首个非有限算子记录，不合并到 #21。

核对版本、前向和反向第一个非有限值。

[flash-linear-attention-npu #105](https://github.com/flashserve/flash-linear-attention-npu/issues/105) · [#105 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/105#issuecomment-4888685802)

## 留观 · GVA 的 dq 与 dk 头数沿用了 value 头（2026-12-23）

PR 纠正 dq、dk 形状并修改接口、测试参考和适配层。 旧调用方是否自行规约、是否静默进入错误训练计算未确认。

比较旧适配层和新实现按 key 头归约后的梯度。

[flash-linear-attention-npu PR #106](https://github.com/flashserve/flash-linear-attention-npu/pull/106)

## 留观 · GVA 的 PrepareWyReprBwdFull 按 key 头而非 value 头读取 dw（2026-12-23）

主线 #111 与 v26.6.0 的 #117 均已合并。两条补丁把 dw 头维校验、Cube 读取偏移和 CPU 标杆同步从 KH 改为 VH。 新旧入口接受的 dw 形状不同。旧版可能直接拒绝 VH，旧调用方能否在合法约定下静默收到错误梯度缺少实例，不能单凭改动认定错算。

令 KH=1、VH=2，给两个 value 头不同的 dw，核验主机校验、每头实际读取和独立参考梯度，另以 KH=VH 对照。

[flash-linear-attention-npu PR #111](https://github.com/flashserve/flash-linear-attention-npu/pull/111) · [flash-linear-attention-npu PR #117](https://github.com/flashserve/flash-linear-attention-npu/pull/117) · [代码 prepare_wy_repr_bwd_full_cube.h#L402-L409](https://github.com/flashserve/flash-linear-attention-npu/blob/854d638b0957c81fbdc4df2c710cd8f1c5060937/fla/ops/ascendc/gdn/chunk_gdn_bwd/prepare_wy_repr_bwd_full/op_kernel/prepare_wy_repr_bwd_full_cube.h#L402-L409) · [代码 prepare_wy_repr_bwd_full_cube.h#L295-L309](https://github.com/flashserve/flash-linear-attention-npu/blob/b12c19102d309a05099f988fd5a22298714fda0a/fla/ops/ascendc/gdn/chunk_gdn_bwd/prepare_wy_repr_bwd_full/op_kernel/arch35/prepare_wy_repr_bwd_full_cube.h#L295-L309)

## 留观 · DQKWG 的 GVA 分组累加精度与 A5 流水时序（2026-12-23）

两条 PR 均开放。#177 报告 A3 固定种子和端到端测试通过，A5 仅构建。#402 在 A5 的 38 个用例中仍列有稀疏超阈元素，同时更改流水排空和 FP32 累加。 多个 value 头向同一 key 头累加 dq、dk 时反复写回 BF16 可能造成舍入误差。没有给出同一合法输入下仅切换该步骤的失败与恢复对照，无法切分时序影响。

固定各头贡献及种子，分开切换 FP32 累加和同步补丁，对照逐头高精度求和及重复执行稳定性。

[flash-linear-attention-npu PR #177](https://github.com/flashserve/flash-linear-attention-npu/pull/177) · [flash-linear-attention-npu PR #402](https://github.com/flashserve/flash-linear-attention-npu/pull/402)

## 留观 · A5 GDN 定长多批反向出现非有限梯度（2026-12-23）

BF16 BSND，B=4、H=32、T=8192。#191 同时调整 SolveTri 和 FwdH，报告联合回归恢复有限。#194、#195 仅合入 FwdH 部分。 原 #191 已关未合。#486 的直接 FwdH 重建测试通过，但缺少原始中间量，无法锁定独立原因。

回放原始保存量，分别替换 SolveTri、FwdH 和反向入口，记录最先失真的槽位。

[flash-linear-attention-npu #188](https://github.com/flashserve/flash-linear-attention-npu/issues/188) · [flash-linear-attention-npu PR #191](https://github.com/flashserve/flash-linear-attention-npu/pull/191) · [flash-linear-attention-npu PR #192](https://github.com/flashserve/flash-linear-attention-npu/pull/192) · [flash-linear-attention-npu PR #193](https://github.com/flashserve/flash-linear-attention-npu/pull/193) · [flash-linear-attention-npu PR #194](https://github.com/flashserve/flash-linear-attention-npu/pull/194) · [flash-linear-attention-npu PR #195](https://github.com/flashserve/flash-linear-attention-npu/pull/195) · [flash-linear-attention-npu #486](https://github.com/flashserve/flash-linear-attention-npu/issues/486) · [#188 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/188#issuecomment-4942080784)

## 留观 · A2 GDN 长序列 TND 反向非有限（2026-12-23）

v26.6.0、BF16、T=32768、H=8。#233 更换 WY intra 计算链后两种损失下前向和五路梯度均有限。 提案未合入，一起替换多步计算且包括求逆，尚不能排除与 #242 同源。

保留原 cu_seqlens，分别应用 #284 尾块补丁和 WY 公式改动。

[flash-linear-attention-npu #232](https://github.com/flashserve/flash-linear-attention-npu/issues/232) · [flash-linear-attention-npu PR #233](https://github.com/flashserve/flash-linear-attention-npu/pull/233) · [#232 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/232#issuecomment-5028460861)

## 留观 · 多块 DHU 的 FP16 小值误差计数失败（2026-12-23）

原报告 dv2 小值计数异常。维护者在 A2 910B3 同规格未复现。 需统一输入与二进制。

取得原种子、输入和双标杆缓存后分段复检。

[flash-linear-attention-npu #307](https://github.com/flashserve/flash-linear-attention-npu/issues/307) · [#307 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/307#issuecomment-5740094132)

## 留观 · DV Local 精度通过率偏低（2026-12-23）

报告整体通过率约九成，回复建议采用双标杆。 缺少固定失效样本和标杆交叉复核。

对照相同输入下的设备输出与高低精参考。

[flash-linear-attention-npu #308](https://github.com/flashserve/flash-linear-attention-npu/issues/308) · [#308 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/308#issuecomment-5664243163)

## 留观 · DV Local 在 A2 和 A5 的精度复检失败（2026-12-23）

报告提供两架构的精度统计。 未核实头映射、累计门控契约及单点失效机制。

先排除 #305、#456 涉及的测试问题，保留原始样本复测。

[flash-linear-attention-npu #529](https://github.com/flashserve/flash-linear-attention-npu/issues/529)

## 留观 · KDA 反向重算非对齐尾块可能读到前块遗留行（2026-12-23）

#735 的 arch35 改动为不足 64 行的尾块按 16 行对齐补零，同时保存并重算部分 q、k 数据。原始描述仅为模板，未给出复现输入或原错误值，PR 仍开放。 补丁支持尾块数据污染的假设，但不足以独立证明现场错算。与 #873 已有的累加门控读写时序问题不能直接等同。

固定末尾有效行，仅改变前一个完整块的数据，比较尾长 1、15、16、17 时 w、qg、kg 的独立参考。

[flash-linear-attention-npu PR #735](https://github.com/flashserve/flash-linear-attention-npu/pull/735) · [flash-linear-attention-npu #873](https://github.com/flashserve/flash-linear-attention-npu/issues/873)

## 留观 · 融合 GDN 反向少量泛化用例超差（2026-12-23）

原问题关单回复为验证通过。 没有能够锁定算子或参考修正的材料。

补原始种子、设备二进制和失败槽位。

[flash-linear-attention-npu #736](https://github.com/flashserve/flash-linear-attention-npu/issues/736) · [#736 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/736#issuecomment-6077805379)

## 留观 · KDA 融合反向尾块精度及确定性投诉（2026-12-23）

#791 和 #798 已分别合入 main 和 v26.9.1。维护者补充 A2 原 200 例双标杆通过，A5 另有复测请求。 多个独立修改同时生效，现有材料未把特定错误梯度归到某一处改动。

保留 A3、A5 原样本做分步替换，分别核对误差和重复性。

[flash-linear-attention-npu #760](https://github.com/flashserve/flash-linear-attention-npu/issues/760) · [flash-linear-attention-npu PR #791](https://github.com/flashserve/flash-linear-attention-npu/pull/791) · [flash-linear-attention-npu PR #798](https://github.com/flashserve/flash-linear-attention-npu/pull/798) · [flash-linear-attention-npu #820](https://github.com/flashserve/flash-linear-attention-npu/issues/820) · [#760 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/760#issuecomment-6093449343)

## 留观 · GDN Finalize 过早降精使门控残差非零（2026-12-23）

单 token 的 dg 预期为零，A5 报告最大残差 8.60e-5。维护者认可舍入差异，未观察到实际训练影响，#1295 暂按同类处理。 #923 仍开放，当前精度契约及模型影响待定。

按 FP32 点积、BF16 点积进行单变量对照，记录训练影响。

[flash-linear-attention-npu #921](https://github.com/flashserve/flash-linear-attention-npu/issues/921) · [flash-linear-attention-npu PR #923](https://github.com/flashserve/flash-linear-attention-npu/pull/923) · [flash-linear-attention-npu #1295](https://github.com/flashserve/flash-linear-attention-npu/issues/1295) · [#921 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/921#issuecomment-7365276649)

## 留观 · A5 KDA Finalize 的 dq 小值计数超限（2026-12-23）

case192、199 的小值误差计数比为 11 和 15。 维护者指出 #1390 使用另一组判据，不能当作这两个 CT 用例已修复。

复用原始双标杆和两种布局核验。

[flash-linear-attention-npu #963](https://github.com/flashserve/flash-linear-attention-npu/issues/963) · [#963 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/963#issuecomment-7665430132)

## 留观 · A5 重算门控的指数截断与单位不一致（2026-12-23）

#1523 去除 qg/kg 的指数裁剪与 FP16 窄化，修正 exp2 回退路径门控单位。报告修改后 A5 回归通过。 #1523 已关未合，包含多个不同修正。需核对主线原始输入上的独立误差。

分别固定门控打开和关闭场景，按 FP64 指数核实各处误差。

[flash-linear-attention-npu PR #1324](https://github.com/flashserve/flash-linear-attention-npu/pull/1324) · [flash-linear-attention-npu PR #1523](https://github.com/flashserve/flash-linear-attention-npu/pull/1523)

## 留观 · 融合短卷积的 SiLU 梯度中间舍入口径不同（2026-12-23）

拟增加一个保留 BF16 舍入的模式以对齐分开执行的 PyTorch 路径，作者称两项回归原先不通过。 原有模式使用 FP32 中间值。仅凭拆分实现与融合实现不逐位一致无法判定原梯度错误。与极负输入产生 NaN 的 #1550 分开。

在同一输入上比较两种中间类型以及高精度导数，独立检查极值是否有限。

[flash-linear-attention-npu PR #1335](https://github.com/flashserve/flash-linear-attention-npu/pull/1335)

## 留观 · A5 GDN GVA3 梯度统计偏差（2026-12-23）

100 个不同输入的单轮测试通过 95 个，五个失败来自 dg。报告中 dq、dk 也有统计疑点。 缺少需求前基线的同输入结果。

在 2fb57c34 用同一批数据重放，分开核对单轮和置信区间。

[flash-linear-attention-npu #1385](https://github.com/flashserve/flash-linear-attention-npu/issues/1385)

## 留观 · GDN 五路梯度对中间 BF16 舍入敏感（2026-12-23）

A2 的两组长序列中，延后 15 处转换可降低相对 CPU FP64 的五路误差。例如 T=46048 时 d_g 从 0.6333% 降至 0.4701%。 误差下降有 A/B 数据，未见原先超过验收线或训练出现异常的证据。提案尚未合入。

固定正向保存值及精度合同，比较训练曲线与控制变量下的五路误差。

[flash-linear-attention-npu PR #1412](https://github.com/flashserve/flash-linear-attention-npu/pull/1412)

## 留观 · A5 GDN 前向对齐但反向幅值偏大（2026-12-23）

报告者称 Ascend950DT 上前向接近参考，反向多路梯度幅值高出约三到四个数量级。 未核实前向缓存、缩放与反向参数是否逐一对应，未见独立复现。

固定缩放、归一化和保存值，按反向阶段同时对照解析导数与实现。

[flash-linear-attention-npu #1494](https://github.com/flashserve/flash-linear-attention-npu/issues/1494)

## 留观 · A5 GDN Intra 尾块清零和搬入顺序待验证（2026-12-23）

多个方案补充搬入前的同步。#1730 的修复后定向测试默认精度仅 13/24 通过。 未有单一操作前后的数值差异证据，不能从同步检查直接认定实测错算。

同一输入逐块对比修改前后输出，单独核对 dg 的精度判据。

[flash-linear-attention-npu #1601](https://github.com/flashserve/flash-linear-attention-npu/issues/1601) · [flash-linear-attention-npu #1731](https://github.com/flashserve/flash-linear-attention-npu/issues/1731) · [flash-linear-attention-npu PR #1730](https://github.com/flashserve/flash-linear-attention-npu/pull/1730) · [flash-linear-attention-npu PR #1740](https://github.com/flashserve/flash-linear-attention-npu/pull/1740) · [flash-linear-attention-npu PR #1741](https://github.com/flashserve/flash-linear-attention-npu/pull/1741) · [flash-linear-attention-npu PR #1742](https://github.com/flashserve/flash-linear-attention-npu/pull/1742)

## 留观 · A5 反向准备阶段的 dq_raw 累加精度（2026-12-23）

提案将长度 128 的点积分成四段，以 FP32 补偿求和。 提案未附原始失败样本和复测数据，无法确认原路径超过精度约定。

用固定输入比较拆分前后的绝对误差和相对误差，并核对阈值。

[flash-linear-attention-npu PR #1619](https://github.com/flashserve/flash-linear-attention-npu/pull/1619)

**复核更新（2026-12-23）**　从 [flash-linear-attention-npu PR #1399](https://github.com/flashserve/flash-linear-attention-npu/pull/1399) 和 [flash-linear-attention-npu PR #1592](https://github.com/flashserve/flash-linear-attention-npu/pull/1592) 补得原用例、种子与同阈值对照。小值误差计数由 3 降为 0，已转入 [TRN-1150](entries/TRN-1150.yaml) 待审。保留首次留观理由供追溯。

## 留观 · GDN 反向 Finalize 的 WY 临时区存在复用次序风险（2026-12-23）

维护补丁在输出转换后补向量屏障。 原文为潜在冲突，未给出可归因的真实梯度错误。

相同输入分别检验屏障前后数值和重复性。

[flash-linear-attention-npu #1674](https://github.com/flashserve/flash-linear-attention-npu/issues/1674) · [flash-linear-attention-npu PR #1631](https://github.com/flashserve/flash-linear-attention-npu/pull/1631) · [flash-linear-attention-npu PR #1671](https://github.com/flashserve/flash-linear-attention-npu/pull/1671) · [#1674 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1674#issuecomment-7829370241)

## 留观 · A3 长序列 KDA 保存路径的 dA 单个种子超差（2026-12-23）

用户报告平均误差比 2.18，阈值 1.5。A2 百种子复测仅原种子超限，汇总 CT 全通过。 #1681 已关闭未合。尚未证实 A3 的系统性偏差。

回到 A3 固定单头输入复核原种子与多种子统计。

[flash-linear-attention-npu #1680](https://github.com/flashserve/flash-linear-attention-npu/issues/1680) · [flash-linear-attention-npu PR #1681](https://github.com/flashserve/flash-linear-attention-npu/pull/1681) · [#1680 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1680#issuecomment-7808468259)

## 留观 · Bailing 微调时 KDA 的 WY 乘法顺序与舍入次数不同（2026-12-23）

A3 的 26.10.0.post1 在 RhsK 上先将 K 与指数因子的乘积降成 BF16，再乘 beta。#1682 提议把两次乘法放在 FP32 中，只在末尾转换一次。 作者称逐层误差有改善，没有给出独立的精度阈值、损失或同一输入的误差表，提案尚未合入。

固定权重与输入，分别只改运算顺序和只去掉中间舍入，测量前向、反向及损失。

[flash-linear-attention-npu #1683](https://github.com/flashserve/flash-linear-attention-npu/issues/1683) · [flash-linear-attention-npu PR #1682](https://github.com/flashserve/flash-linear-attention-npu/pull/1682)

## 留观 · DQKWG 多组组合的四路梯度系统性超差（2026-12-23）

131 条用例都有偏差，维护者答复按日落计划处理。 未给出计算链与标杆差异的独立定位。

优先排除 #1558 造数问题，核验门控和累计尺度。

[flash-linear-attention-npu #1692](https://github.com/flashserve/flash-linear-attention-npu/issues/1692) · [#1692 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1692#issuecomment-7829100041)

## 留观 · PrepareWyReprBwd 的 BF16 dbeta 临界超差（2026-12-23）

报告仅 BF16 的 dbeta 超差，其他槽通过。 未确认是否使用 #1557 指出的存在额外窄化的参考。

在同一组输入上比较修正参考前后的逐槽误差。

[flash-linear-attention-npu #1694](https://github.com/flashserve/flash-linear-attention-npu/issues/1694) · [#1694 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1694#issuecomment-7829097420)

## 留观 · PrepareWyReprBwdFull 的两路梯度批量超差（2026-12-23）

报告 125 条 dbeta、dg 失败，维护者按日落计划处理。 尚未隔离输入分布与参考实现差异。

使用实际训练保存量复查，分离归约相消与参考偏差。

[flash-linear-attention-npu #1695](https://github.com/flashserve/flash-linear-attention-npu/issues/1695) · [#1695 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1695#issuecomment-7829091965)

## 留观 · A5 GDN 反向 Finalize 两个用例精度失败（2026-12-23）

维护者确认现有日志仅显示 case 9、19 整体失败。 缺少逐项指标，不能确认和 #921 同源。

补各输出误差、种子和高低精参考。

[flash-linear-attention-npu #1711](https://github.com/flashserve/flash-linear-attention-npu/issues/1711) · [#1711 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/1711#issuecomment-7935408229)

## 留观 · A5 重算从片上缓冲区过早读取 A_log（2026-12-23）

检测工具报告先写后读的时序风险。修复说明指出 gate 开、exp2 关时会失败。#1717、#1716、#1715 分别合入 main、v26.11.0 和 v26.12.0。 代码已补标量读取前的 MTE2_S 等待，现有报告未给出可核实的错误梯度或运行输出。

用非零 A_log 重放慢路径，同时检查梯度和时序报告。

[flash-linear-attention-npu #1713](https://github.com/flashserve/flash-linear-attention-npu/issues/1713) · [flash-linear-attention-npu PR #1717](https://github.com/flashserve/flash-linear-attention-npu/pull/1717) · [flash-linear-attention-npu PR #1716](https://github.com/flashserve/flash-linear-attention-npu/pull/1716) · [flash-linear-attention-npu PR #1715](https://github.com/flashserve/flash-linear-attention-npu/pull/1715)

## 留观 · 因果卷积反向 FP32 线性累加在相消时放大 db 误差（2026-12-23）

两条 activation=0 的用例中 db 误差比是 6.65 和 6.18，换树形归约后降至 1.00 和 0.40。 与 TRN-1123 的导数 NaN 不同。当前仍可能属于合法归约顺序误差，缺少独立复核。

复查误差阈值、原始输入及更大样本的双标杆统计。

[flash-linear-attention-npu PR #1735](https://github.com/flashserve/flash-linear-attention-npu/pull/1735) · [flash-linear-attention-npu PR #1736](https://github.com/flashserve/flash-linear-attention-npu/pull/1736)

## 留观 · A5 因果卷积反向两条 CT 复检失败（2026-12-23）

两条用例在 200 次复检后仍失败。 没有明确的 PR 引用，不按同名算子直接归入 #1736。

核对失败输出、激活模式、用例编号与输入指纹。

[flash-linear-attention-npu #1739](https://github.com/flashserve/flash-linear-attention-npu/issues/1739)

## 不收录 · 三维网格采样反向空输入可能保留旧输出（2026-12-23）

!2009 已合入针对空张量时非空梯度输出的修订。#1252 提供算子级触发条件。 与二维反向的 Host 早退机制相近。未找到三维调用进入大模型训练的实例，二维 SAM3 报告不足以证明三维路径。

如补到实际大模型调用栈和合法空网格回归，再复核关联。

[ops-cv #1252](https://gitcode.com/cann/ops-cv/issues/1252) · [ops-cv !2009](https://gitcode.com/cann/ops-cv/merge_requests/2009)

## 不收录 · 强化学习训练在 FwdH 工作区查询阶段失败（2026-12-23）

#272 跟进记录显示属性索引超出运行时可用数量，A2 对照未复现原场景。未见计算完成后的错误梯度。 调用在前向工作区查询阶段中止。维护者建议核对实际加载的 tiling 和 OPP 版本，尚不能确定同一环境下的唯一原因。

核对实际加载的接口、属性数量和分支，先确认能运行到反向。

[flash-linear-attention-npu #272](https://github.com/flashserve/flash-linear-attention-npu/issues/272) · [#272 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/272#issuecomment-5190212934)

## 不收录 · CausalConv1dBwd 的 ctypes 参数表缺少可选输出（2026-12-23）

#289 及合并补丁 #292 显示 GetWorkspaceSize 漏掉 dh0OutOptional，后续参数错位，抛出 ctypes.ArgumentError。 错误在内核启动前显式触发，不能据此认定反向计算发生静默数值偏差。

按声明顺序校验 ctypes 参数表并覆盖有无 dh0 两种调用。

[flash-linear-attention-npu #289](https://github.com/flashserve/flash-linear-attention-npu/issues/289) · [flash-linear-attention-npu PR #292](https://github.com/flashserve/flash-linear-attention-npu/pull/292)

## 不收录 · 原始 DHU 状态形状报告包含超出支持范围的维度（2026-12-23）

#312 的原始复现包含 V=20。#393 同时提出状态形状和非空 dht 初始化的修改。 该形状超出提案说明的支持范围。非空末态梯度的独立证据归入 #924。

在 K=V=128 下固定其他输入，分别传空、零和非零 dht，核对 dh、dh0、dv2 以及 CPU 标杆是否参与该输入。

[flash-linear-attention-npu #312](https://github.com/flashserve/flash-linear-attention-npu/issues/312) · [flash-linear-attention-npu PR #393](https://github.com/flashserve/flash-linear-attention-npu/pull/393)

## 不收录 · A5 DQKWG 性能优化未提供独立精度退化样例（2026-12-23）

#409 和 #420 标题提及精度，正文引用 #408 的性能提升目标。补丁涉及大量流水与测试调整，未给出能定位的原错值。 仅凭标题和改动规模无法确认独立梯度错误或认定解决了 #177、#402 的问题。

若补充固定输入的实测失败和对应修复，可回查 DQKWG 分组累加。

[flash-linear-attention-npu #408](https://github.com/flashserve/flash-linear-attention-npu/issues/408) · [flash-linear-attention-npu PR #409](https://github.com/flashserve/flash-linear-attention-npu/pull/409) · [flash-linear-attention-npu PR #420](https://github.com/flashserve/flash-linear-attention-npu/pull/420)

## 不收录 · DFX 列表参数和顺序不一致（2026-12-23）

PR 补齐四个接口的参数并纠正其他接口顺序，原单没有计算复现。 没有同键异值调用错算的证据，不能据同类宏遗漏并入 TRN-1124。

保留记录，出现真实计算结果异常时复核。

[flash-linear-attention-npu #445](https://github.com/flashserve/flash-linear-attention-npu/issues/445) · [flash-linear-attention-npu PR #464](https://github.com/flashserve/flash-linear-attention-npu/pull/464) · [#445 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/445#issuecomment-5538891838)

## 不收录 · KDA 反向长序列容量限制与短尾策略验证（2026-12-23）

#508 反映 packed 超过 1024 块时工作区查询返回 561103。#849 跟踪分支修复后的短尾性能和超长工作区边界验证。 两条都不构成运行成功后的梯度超差证据。#569 的状态更新精度问题已另列。

区分 1024 和 1025 个完整块，先验证工作区分配能否成功，再统计真实执行的数值结果。

[flash-linear-attention-npu #508](https://github.com/flashserve/flash-linear-attention-npu/issues/508) · [flash-linear-attention-npu #849](https://github.com/flashserve/flash-linear-attention-npu/issues/849) · [flash-linear-attention-npu PR #699](https://github.com/flashserve/flash-linear-attention-npu/pull/699) · [flash-linear-attention-npu PR #843](https://github.com/flashserve/flash-linear-attention-npu/pull/843)

## 不收录 · A6 的 GDN 反向扩充 BSND 和 TND 布局（2026-12-23）

旧入口在 Host 拒绝这两类布局。补丁同时调整跨 token 的地址和行距，随后放开入口。 原入口提前拒绝了请求，未证实可运行的既有路径返回错误数值。

对新布局用逐头参考核对跨步读写。

[flash-linear-attention-npu PR #1529](https://github.com/flashserve/flash-linear-attention-npu/pull/1529)

## 留观 · 抗锯齿与精确最近邻反向在空梯度下未写非空结果（2026-12-23）

#1124 所述抗锯齿双线性反向已由 !1878 及 !1882 处理。#1581 报告精确最近邻二维反向中 9 个元素保留预填值。 两个接口均涉及空输入和非空输出。两项提案不代表最近邻分支也已修复，缺少大模型路径。

分别核对上游为空和下游为空时的不同要求，对非空梯度逐项验证。

[ops-cv #1124](https://gitcode.com/cann/ops-cv/issues/1124) · [ops-cv !1878](https://gitcode.com/cann/ops-cv/merge_requests/1878) · [ops-cv !1882](https://gitcode.com/cann/ops-cv/merge_requests/1882) · [ops-cv #1581](https://gitcode.com/cann/ops-cv/issues/1581)

## 留观 · 空上游梯度提前返回，非空下游梯度未写入（2026-12-23）

RoiPoolingGradWithArgMax、ThreeInterpolateBackward 和 Im2colBackward 的相关修复已合入。UpsampleNearestExact2dBackward 的 !2067 关闭，报告举例由 [1,1,0,5] 回传至 [1,1,3,3]。 空梯度不能推出所有待写张量均为空。与空网格反向机制相似，但没有这些接口在大模型中实际触发的证据。

先核实形状契约和真实调用，再分别预填零与非零值，检查每个非空梯度完整清零。

[ops-cv #1230](https://gitcode.com/cann/ops-cv/issues/1230) · [ops-cv !1996](https://gitcode.com/cann/ops-cv/merge_requests/1996) · [ops-cv #1243](https://gitcode.com/cann/ops-cv/issues/1243) · [ops-cv !1997](https://gitcode.com/cann/ops-cv/merge_requests/1997) · [ops-cv #1247](https://gitcode.com/cann/ops-cv/issues/1247) · [ops-cv !2007](https://gitcode.com/cann/ops-cv/merge_requests/2007) · [ops-cv #1296](https://gitcode.com/cann/ops-cv/issues/1296) · [ops-cv !2067](https://gitcode.com/cann/ops-cv/merge_requests/2067)

## 留观 · ResizeBilinearV2Grad 的大索引派发键拼错，内核可能不写输出（2026-12-23）

#1480 给出 950、确定性、alignCorners=false 和超过 32 位索引范围的条件。!2305 的合入差异把 NCHW 和 NHWC 的 100016、100017 改为 10016、10017，作者核对了 15 个键。 仅在实际命中 SIMT DETERMINE_SCALES_IDX64 时，旧 Host 下发的键与内核分支不一致。未给出命中该分支的大模型路径和设备前后数值对照。

记录真实模型的 tilingKey，分别对两种布局、32 位和 64 位索引预填不同哨兵，核对反向输出被完整写入。

[ops-cv #1480](https://gitcode.com/cann/ops-cv/issues/1480) · [ops-cv !2305](https://gitcode.com/cann/ops-cv/merge_requests/2305)

## 留观 · 线性上采样反向等价改写将无穷梯度变成 NaN（2026-12-23）

报告使用正无穷上游梯度，本应得到正无穷的偶数位置出现 NaN。!2365 关闭，!2388 已合入，恢复原计算式。 涉及无穷相减的不定结果。未说明模型路径，不能将已有非有限输入归为有限输入首次产生异常。

固定非零分摊权重，对照有限值和正负无穷，逐项核对分类和符号。

[ops-cv #1535](https://gitcode.com/cann/ops-cv/issues/1535) · [ops-cv !2365](https://gitcode.com/cann/ops-cv/merge_requests/2365) · [ops-cv !2388](https://gitcode.com/cann/ops-cv/merge_requests/2388)

## 留观 · GridSampler3DBackward 低精度梯度与双参考偏离（2026-12-23）

950PR 报告的确定性反向中，250 条 FP16 或 BF16 用例有 242 条超容差，其中 123 条的自动微分和公式参考相符。FP32 对照 250 例均通过。 与 #1412 的 A2 尾部读取不同。尚不能确认与 #1543 已修故障的关系，未提供实际大模型样本。

在包含 !2426 修复的版本重跑原样本，按填充模式分别检查 dx、dgrid 和 FP32 参考。

[ops-cv #1541](https://gitcode.com/cann/ops-cv/issues/1541)

## 留观 · 双线性和双三次缩放的多行拷贝未按实际行距分配队列（2026-12-23）

!2536 报告 950PR、BF16、NHWC、C 为 4001 时，双线性反向多轮有 5606 至 6060 处错位，正向也有同类差异。!2509、!2536 合入，另两项关闭。 PointCopy 队列按紧密行长计容量，实际按 32 字节对齐搬运。跨多行时尾部通道易发生错位。未给出大模型使用该形状的证据。

保持整点拷贝条件，对照通道对齐与非对齐、单行与多行，重复检查末行尾通道。

[ops-cv #1640](https://gitcode.com/cann/ops-cv/issues/1640) · [ops-cv !2509](https://gitcode.com/cann/ops-cv/merge_requests/2509) · [ops-cv !2507](https://gitcode.com/cann/ops-cv/merge_requests/2507) · [ops-cv !2510](https://gitcode.com/cann/ops-cv/merge_requests/2510) · [ops-cv !2536](https://gitcode.com/cann/ops-cv/merge_requests/2536)

## 留观 · 最近邻精确上采样反向的比例精度改变窗口边界（2026-12-23）

#1712 与 !2530 讨论 950 从 2 放大到 12 时按 FP32 推导比例使 ceil 窗口变化。提案已关闭，作者声明改动未做设备对照。 计算式边界有差异，仍需核实设备实现和比例约定。尚无大模型证据。

用单点梯度检查每个输出位置对应的输入索引，并与正向取点交叉核对。

[ops-cv #1712](https://gitcode.com/cann/ops-cv/issues/1712) · [ops-cv !2530](https://gitcode.com/cann/ops-cv/merge_requests/2530)

## 留观 · 稠密矩阵乘中的零权重使局部非有限梯度扩散（2026-12-23）

Linear1dBackward 与 NearestExact1dBackward 的 A2 或 A3 路径被报告出现局部 NaN 或无穷污染整行的现象。#2197 中 8 个位置均变为 NaN，局部插值参考仅覆盖 2 个。 窗口外梯度与零相乘也会引入 NaN，区别于 #1535 的无穷相减。现有输入已有非有限值，缺少真实模型路径。

对照单个异常值在插值窗口内外的传播范围，分别检查 NaN 和正负无穷。

[ops-cv #2197](https://gitcode.com/cann/ops-cv/issues/2197) · [ops-cv #2225](https://gitcode.com/cann/ops-cv/issues/2225)

## 留观 · 反向上采样在尺寸不变时忽略显式比例（2026-12-23）

!3694 对 #2231 的 Bicubic2dBackward 在相关平台补充文档，说明等尺寸走恒等拷贝，未修改实现。#2195 对 Bilinear2dAABackward 提出类似现象。 需要逐接口核对等尺寸与显式比例的优先级。不能将文档已确认的恒等拷贝直接记为静默错误。

分别对照恒等、略大于一但尺寸不变的比例和尺寸变化三组输入。

[ops-cv #2231](https://gitcode.com/cann/ops-cv/issues/2231) · [ops-cv !3694](https://gitcode.com/cann/ops-cv/merge_requests/3694) · [ops-cv #2195](https://gitcode.com/cann/ops-cv/issues/2195)

## 留观 · GridSampler2DGrad 在 950 将通道优先输入派发给通道最后的内核（2026-12-23）

!2331 已合入，差异将 regbase SIMD 限于 NHWC 且通道数不超过 2048，并拒绝无法走 SIMD 的 NHWC。#1285 原文仅涉及文档。作者给出的 205 例精度回归在 910B。 作者限定受影响的 aclnn 路径为 950、FP32、border 或 reflection、非确定性、通道数大于 2048。此时接口未转置，旧键 19 至 21 会按 NHWC 寻址。未见 950 大模型实际命中，和 TRN-1147 的确定性路径不同。

在 950 记录存储格式与派发键。对照通道 2048 和 2049、确定性开关及不同填充方式，用可辨别通道和位置的输入检查 dx 与 dgrid。

[ops-cv !2331](https://gitcode.com/cann/ops-cv/merge_requests/2331) · [ops-cv #1285](https://gitcode.com/cann/ops-cv/issues/1285)

## 留观 · 比例接近一时双线性反向误入恒等拷贝（2026-12-23）

#2216 曾以未复现关闭，#2802 另附主线自检、PyTorch 参考和接近一的显式比例。 近似相等并不保证输入和输出尺寸一致。仍需核对真实模型路径和版本差异。

令比例略小于一且空间尺寸相差一个像素，逐行比较参考反向和设备输出。

[ops-cv #2802](https://gitcode.com/cann/ops-cv/issues/2802) · [ops-cv #2216](https://gitcode.com/cann/ops-cv/issues/2216)

## 留观 · 最近邻二维反向仅第二批梯度归零（2026-12-23）

910B 上 NCHW FP32、双轴比例均为 0.5 的对照中，作者报告第二批梯度和由应有的 1835008 变为 0。!3952 尚未合入。 提案指出对齐分支的批偏移计算错误。尚未明确大模型实际调用。

给每个批次设置不同常量，核对整批与逐批反向的逐元素结果及各批梯度和。

[ops-cv #2844](https://gitcode.com/cann/ops-cv/issues/2844) · [ops-cv !3952](https://gitcode.com/cann/ops-cv/merge_requests/3952)

## 留观 · A5 WY 反向初始化时局部变量遮蔽 dk 工作区指针（2026-12-23）

补丁只删除局部类型声明，未给出实际异常、输出差异及触发条件。 Init 中声明同名局部变量，成员 workspaceDk 未随之更新。

用不同头数逐项对照 dk 的写入目标与 FP64 参考，确认公开调用是否进入该分支。

[flash-linear-attention-npu PR #74](https://github.com/flashserve/flash-linear-attention-npu/pull/74) · [代码 prepare_wy_repr_bwd_full_cube.h](https://github.com/flashserve/flash-linear-attention-npu/blob/d4265e10eae42fb5c18ae43da9c2534c2bfeee28/fla/ops/ascendc/gdn/chunk_gdn_bwd/prepare_wy_repr_bwd_full/op_kernel/arch35/prepare_wy_repr_bwd_full_cube.h)

## 留观 · DQKWG 分组头反向的梯度形状和规约接口调整（2026-12-23）

#121 在 v26.6.0 同时修改 Host、内核和 CPU 标杆，与已留观的 #106 关联。缺少旧版端到端同输入错算。 早期评审指出输出梯度可能仍按 value 头组织，调用方如何规约尚待核实。

令 HV 为 HK 的两倍，逐头核对 Python 适配层规约前后的 dq、dk 与独立参考。

[flash-linear-attention-npu PR #121](https://github.com/flashserve/flash-linear-attention-npu/pull/121) · [flash-linear-attention-npu PR #18](https://github.com/flashserve/flash-linear-attention-npu/pull/18) · [flash-linear-attention-npu PR #106](https://github.com/flashserve/flash-linear-attention-npu/pull/106) · [代码 aclnn_chunk_bwd_dqkwg.cpp](https://github.com/flashserve/flash-linear-attention-npu/blob/e53ab87710f3f5f1725b2949fb1807bedafa4e63/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_bwd_dqkwg/op_host/op_api/aclnn_chunk_bwd_dqkwg.cpp)

## 留观 · KDA 反向开发版单核处理多个任务时出现 NaN（2026-12-23）

草稿给出多任务条件，尚无稳定版本同形状对照，不能把现象归给 Gate 融合。 在未完成的 Kernel C 中 H=96 时出现非有限值，关闭 Gate 后仍可复现。

固定 H=96，对照单任务和多任务，分别关闭或开启 Gate，确认首个出现非有限值的中间量。

[flash-linear-attention-npu PR #334](https://github.com/flashserve/flash-linear-attention-npu/pull/334)

## 留观 · GDN DHU 输入连续化分支变更（2026-12-23）

早期两项关闭，后续 #551、#552 合入。未给出触发输入、错误输出或修复前后差值。 DataContiguous 删除 IsContiguous 时的提前返回，统一调用 l0op::Contiguous。

分别使用连续、带存储偏移和非连续视图，对比梯度与显式拷贝结果。

[flash-linear-attention-npu PR #537](https://github.com/flashserve/flash-linear-attention-npu/pull/537) · [flash-linear-attention-npu PR #538](https://github.com/flashserve/flash-linear-attention-npu/pull/538) · [flash-linear-attention-npu PR #551](https://github.com/flashserve/flash-linear-attention-npu/pull/551) · [flash-linear-attention-npu PR #552](https://github.com/flashserve/flash-linear-attention-npu/pull/552) · [代码 aclnn_chunk_gated_delta_rule_bwd_dhu.cpp](https://github.com/flashserve/flash-linear-attention-npu/blob/68f4a063d099b386a5eac8a01921102ddbb46487/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_host/op_api/aclnn_chunk_gated_delta_rule_bwd_dhu.cpp)

## 留观 · A5 KDA 反向完整矩阵的部分参数梯度超差（2026-12-23）

ATK 26.9.8 的 200 条均执行，精度通过 83 条。dA、db、dbias 分别有 83、71、18 条失败，输出可重叠；dq、dk、dv、dg 通过。 检测兼容性修订只解决工具问题，未确定数值差异的成因。

拆分保存和重算，按用例与输出槽重放，核对独立参考，避免把重叠计数累加为缺陷数。

[flash-linear-attention-npu PR #644](https://github.com/flashserve/flash-linear-attention-npu/pull/644)

## 留观 · KDA 反向尾块的首轮失败未稳定复现（2026-12-23）

双标杆首轮通过 1051/1076，除 T=1 的 ID 0 外，24 个尾块用例中 22 个复测通过，另两个在单跑及同窗基线下通过。 结果随运行轮次变化，现有证据不能把全部超差归给性能改动。

固定首轮输入、缓存与运行顺序，单独检查 T=1，再按尾长统计重复运行差异。

[flash-linear-attention-npu PR #767](https://github.com/flashserve/flash-linear-attention-npu/pull/767)

## 留观 · 长序列上下文并行对照的两个 dk 元素超差（2026-12-23）

A2 的 case31，T=131072、CP=4，AllGather 和 PTP 都在 rank 3 的两个位置出现最大差 0.015625。去除通信后仍能复现，不足以归因于通信。 分片会改变 BF16 分块舍入，两个局部 CPU 参考都未判定设备结果错误，缺少全长独立参考。

分别保存 token 112981 和 115676 的计算分块及上游梯度，比较全长、分片和独立递推。

[flash-linear-attention-npu PR #866](https://github.com/flashserve/flash-linear-attention-npu/pull/866)

## 留观 · A5 KDA 样例的四个余弦指标低于门限（2026-12-23）

BF16、B1 T1024 H16 D128，o、dq、dk、dv 的余弦约 0.9974 至 0.9980，要求 0.999。有限性和 allclose 通过。未证实与 A3 的 #891 同因。 A5 的余弦检查与逐元素检查结论不同，缺少实际输出用于更高精度复算。

在相同输出上以 FP64 重算点积和范数，保留原判据和元素误差。

[flash-linear-attention-npu PR #1077](https://github.com/flashserve/flash-linear-attention-npu/pull/1077) · [flash-linear-attention-npu #891](https://github.com/flashserve/flash-linear-attention-npu/issues/891)

## 留观 · 分组因果卷积的 BF16 激活梯度与打包路径差异（2026-12-23）

Ascend 950DT 的三组 [9,256] 投影旧开发版未通过同输入梯度回归，按输入类型舍入后六组通过。 新 Python 入口的 SiLU 导数舍入位置影响与打包卷积的梯度对照，尚无原有发布路径的失败证据。

对输入梯度和权重梯度分别比较，固定打包顺序与相同的激活梯度舍入位置。

[flash-linear-attention-npu PR #1331](https://github.com/flashserve/flash-linear-attention-npu/pull/1331)

## 留观 · GDN A5 反向的双倍 sigmoid 梯度可能沿用普通系数（2026-12-23）

补丁改为读取包含前向尺度的 beta，与 sigmoid(−beta_raw) 相乘。A5 仅完成内核编译，未提供设备侧修复前后的 dbeta 误差。A2 的 dg 超差另属参考路径。 评审材料指出原 A5 Finalize 未把 allow_neg_eigval 对应的二倍系数带入求导。

固定上游梯度，分别验证一倍、二倍 sigmoid 的解析梯度和 A5 实际 dbeta。

[flash-linear-attention-npu PR #1544](https://github.com/flashserve/flash-linear-attention-npu/pull/1544) · [代码 chunk_gated_delta_rule_bwd_finalize_vector.h](https://github.com/flashserve/flash-linear-attention-npu/blob/729244a6b6d171cdbdd2ad47a3fa8d4b65ca0ca1/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch35/chunk_gated_delta_rule_bwd_finalize_vector.h)

## 留观 · KDA 保存模式切换状态布局时头数与块数相等会掩盖旧转置（2026-12-23）

保存模式从调用方转换 head-major 改为直接接收前向 h。#621 与 #622 已分别合入 v26.9.1 和 main。原分支 A5 的 24 项精度验证全部通过，不能重复计作 main 真机验证。 旧调用方若保留转置，头数等于块数时形状检查可能无法区分轴顺序。未见使用旧转置实际造成梯度偏差的对照。

在头数与块数相等和不等时分别构造每个头可区分的 h，比较保存与重算模式的梯度，并确认调用方的轴顺序。

[flash-linear-attention-npu #1614](https://github.com/flashserve/flash-linear-attention-npu/issues/1614) · [flash-linear-attention-npu PR #621](https://github.com/flashserve/flash-linear-attention-npu/pull/621) · [flash-linear-attention-npu PR #622](https://github.com/flashserve/flash-linear-attention-npu/pull/622)

## 留观 · KDA 开发版 DirectScore 未等待读取完成就覆盖临时寄存器（2026-12-23）

910B3 上 FP16、B4 T1024 H4 K=V128、重算且开启 Q/K 归一化时，KDA-058 的 dq 误差比 0.047024 超过 0.008。补齐屏障后为 0，P0 共 52/52 通过。该文件由本次开发引入并在合入前修正。 新引入的反向 DirectScore 连续执行 Add 与 Muls，重复使用 b 前缺三处向量屏障。

把开发提交与修订版分开，对照同一 KDA-058 的 dq。KDA-125 的大门控跨度前向误差另参 INF-3141。

[flash-linear-attention-npu PR #1637](https://github.com/flashserve/flash-linear-attention-npu/pull/1637) · [#1637 讨论](https://github.com/flashserve/flash-linear-attention-npu/pull/1637#issuecomment-7740824842) · [代码 direct_score.h](https://github.com/flashserve/flash-linear-attention-npu/blob/56caa026a632f98aec9ad253458c4ee030337ac1/fla/ops/ascendc/kda/chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/direct_score.h) · [代码 chunk_kda_fwd_prepare.h](https://github.com/flashserve/flash-linear-attention-npu/blob/56caa026a632f98aec9ad253458c4ee030337ac1/fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_prepare.h) · [flash-linear-attention-npu #519](https://github.com/flashserve/flash-linear-attention-npu/issues/519)

## 留观 · KDA C32 反向的单行补齐与重复重算存在潜在冲突（2026-12-23）

兼容分支 #1657 合入后由 #1658 回退，#1661 在精简重提时提到两处修正。没有旧版错误梯度或受影响执行次数。 重新提交时报告单行输入的跨向量通道清零冲突及 PrepareFactors 的缓存一致性问题。

分别复测 rows=1 的末块和同一输入多次重算、图重放，禁止把两个风险合并归因。

[flash-linear-attention-npu PR #1661](https://github.com/flashserve/flash-linear-attention-npu/pull/1661) · [flash-linear-attention-npu PR #1657](https://github.com/flashserve/flash-linear-attention-npu/pull/1657) · [flash-linear-attention-npu PR #1658](https://github.com/flashserve/flash-linear-attention-npu/pull/1658)

## 不收录 · GridSampler3DGrad 性能与确定性能力变更（2026-12-23）

!424 涉及性能，#192 等描述 950 初始不支持确定性，!487、!495 已合入。 新增能力本身未证实曾返回静默错值。

另按具体精度反例核对执行分支。

[ops-cv !424](https://gitcode.com/cann/ops-cv/merge_requests/424) · [ops-cv #192](https://gitcode.com/cann/ops-cv/issues/192) · [ops-cv !487](https://gitcode.com/cann/ops-cv/merge_requests/487) · [ops-cv !494](https://gitcode.com/cann/ops-cv/merge_requests/494) · [ops-cv !495](https://gitcode.com/cann/ops-cv/merge_requests/495)

## 不收录 · ThreeInterpolateBackward 大尺寸参数被窄化（2026-12-23）

!1940 在 arch35 新增大尺寸分支，覆盖 b×c 超过 2³² 或 m 超过有符号 32 位上限的情形。 未确认存在相应规模的大模型实际调用。

对照大尺寸分支与小尺寸分支在边界位置的索引。

[ops-cv #1098](https://gitcode.com/cann/ops-cv/issues/1098) · [ops-cv #1126](https://gitcode.com/cann/ops-cv/issues/1126) · [ops-cv !1940](https://gitcode.com/cann/ops-cv/merge_requests/1940)

## 不收录 · ThreeInterpolateBackward 大张量偏移在 32 位乘法中回绕（2026-12-23）

!1927 修正 arch22 的输出偏移和清零长度，另校验非法 m。#1436 与 !2231 指向按 N 分核时的输入基址乘法。!2231 已关闭。 具有点云算子级证据，未定位大模型路径。两个乘法位置及提案状态不同。

确认模型后分别核对输入分核偏移、整段清零长度和输出尾部。

[ops-cv #1125](https://gitcode.com/cann/ops-cv/issues/1125) · [ops-cv #1127](https://gitcode.com/cann/ops-cv/issues/1127) · [ops-cv !1927](https://gitcode.com/cann/ops-cv/merge_requests/1927) · [ops-cv #1436](https://gitcode.com/cann/ops-cv/issues/1436) · [ops-cv !2231](https://gitcode.com/cann/ops-cv/merge_requests/2231)

## 不收录 · 二维和三维网格采样反向的尾部读取告警（2026-12-23）

A2 两份报告均有跟进对照，维护者称尾部数据试验未改变输出精度。两项提案已关闭。 这些告警不能用作已观察到的错误梯度证据。

若得到独立输出差异，先核对分支、类型和有效范围。

[ops-cv #1409](https://gitcode.com/cann/ops-cv/issues/1409) · [ops-cv !2359](https://gitcode.com/cann/ops-cv/merge_requests/2359) · [ops-cv #1412](https://gitcode.com/cann/ops-cv/issues/1412) · [ops-cv !2368](https://gitcode.com/cann/ops-cv/merge_requests/2368)

## 不收录 · 最近邻上采样反向的系数工作区尺寸与内核步长不一致（2026-12-23）

!2386 对齐 Host 与内核的两轴系数槽位，旧 Host 仅按宽度方向计算。 没有对应大模型错误输出证据。

按高宽方向分别占主导的输入，对照 Host 分配与内核实际步长。

[ops-cv #1414](https://gitcode.com/cann/ops-cv/issues/1414) · [ops-cv !2386](https://gitcode.com/cann/ops-cv/merge_requests/2386)

## 不收录 · 空网格反向未清零的重复修复提案（2026-12-23）

!1917 已关闭，正文未提供独立触发或验证材料。#1156 及 !1913 已记录在 TRN-1143。 同一 GridSampler2D 反向空网格症状，不重复计入故障数。

复用原条目的预填缓冲复现。

[ops-cv !1917](https://gitcode.com/cann/ops-cv/merge_requests/1917) · [ops-cv #1156](https://gitcode.com/cann/ops-cv/issues/1156) · [ops-cv !1913](https://gitcode.com/cann/ops-cv/merge_requests/1913)

## 不收录 · Dilation2DBackpropInput 缩小边界扫描范围（2026-12-23）

!2001 将 SAME padding 的全边带扫描改为精确候选区间。 主要针对耗时和执行异常，缺少返回成功但数值错误的模型反例。

性能与输出正确性分开验证。

[ops-cv !2001](https://gitcode.com/cann/ops-cv/merge_requests/2001)

## 不收录 · Im2col 反向接受无效窗口几何并返回零梯度（2026-12-23）

报告用 4×4 空间与 6×6 窗口构造不合法参数，!3108 已合入相关修复。 两轴有效滑窗数均为负时，仅判断乘积无法识别非法几何。无实际模型使用该非法输入的证据。

逐轴验证有效窗口数为正，合法边界与非法边界分别检查。

[ops-cv #2173](https://gitcode.com/cann/ops-cv/issues/2173) · [ops-cv !3108](https://gitcode.com/cann/ops-cv/merge_requests/3108)

## 不收录 · ACLNN 可选空参数使输出收集报错（2026-12-23）

!19、!20 与已合入的 !21 均以 ApplyAdamWV2 测试 OptionalRef 等为 None 时的异常或错误登记。 报告指向测试失败，未证明后续有效输出被错误接受。

覆盖可选输入输出为空时的参数与输出列表。

[ops-test-kit !19](https://gitcode.com/cann/ops-test-kit/merge_requests/19) · [ops-test-kit !20](https://gitcode.com/cann/ops-test-kit/merge_requests/20) · [ops-test-kit !21](https://gitcode.com/cann/ops-test-kit/merge_requests/21) · [ops-test-kit #380](https://gitcode.com/cann/ops-test-kit/issues/380)

## 不收录 · BatchNormGradV3 标杆提案误投仓库（2026-12-23）

!668 已撤销 TTK 方案，作者指向 ops-nn 的独立修改。 无 TTK 故障归属证据。

按标杆实际所属仓定位。

[ops-test-kit !668](https://gitcode.com/cann/ops-test-kit/merge_requests/668)

## 不收录 · 稀疏梯度转存的后续提案（2026-12-23）

!825 关联 #701，提出在主机将 COO 梯度按重复坐标累加转为稠密张量，仍待合入。 #701 已留观，该提案没有补充误差被误判的证据。

对照含重复索引的稀疏梯度、稠密参考及导出结果。

[ops-test-kit !825](https://gitcode.com/cann/ops-test-kit/merge_requests/825) · [ops-test-kit #701](https://gitcode.com/cann/ops-test-kit/issues/701)

## 不收录 · GDN 变长前向未初始化序列计数引起设备异常（2026-12-23）

#34 评审提出残值风险，#43 的 Qwen3.5 训练现场报告 MTE 写地址越界，维护者指向 #50。后续 NaN 另报 #105，尚无同因证据。 前向工作区的 gmNumSeq[0] 在首次使用前缺少初始化。

固定输入交替复用工作区，分开核验序列计数、设备状态和前向输出。

[flash-linear-attention-npu #43](https://github.com/flashserve/flash-linear-attention-npu/issues/43) · [flash-linear-attention-npu PR #50](https://github.com/flashserve/flash-linear-attention-npu/pull/50) · [flash-linear-attention-npu PR #34](https://github.com/flashserve/flash-linear-attention-npu/pull/34) · [#43 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/43#issuecomment-4881219579) · [flash-linear-attention-npu #105](https://github.com/flashserve/flash-linear-attention-npu/issues/105) · [代码 block_scheduler_gdn_fwd_h.hpp](https://github.com/flashserve/flash-linear-attention-npu/blob/ba842ae3d6b2363f4b3ebee733ee340d0f35264f/fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/arch35/gemm/block/block_scheduler_gdn_fwd_h.hpp)

## 不收录 · Ascend 950 的 GDN 反向同步超时（2026-12-23）

BSND 下 B=2 可出现超时，B=4 对照未复现。报告未给出已完成任务的梯度偏差。 DHU 的核间同步状态和重复 S/V 同步会阻塞任务。

在同一输入上比较修改前后的执行完成率，单独核验有结果的任务。

[flash-linear-attention-npu #207](https://github.com/flashserve/flash-linear-attention-npu/issues/207) · [flash-linear-attention-npu PR #208](https://github.com/flashserve/flash-linear-attention-npu/pull/208) · [flash-linear-attention-npu PR #209](https://github.com/flashserve/flash-linear-attention-npu/pull/209) · [代码 chunk_bwd_dv_local_vector.h](https://github.com/flashserve/flash-linear-attention-npu/blob/39d7a6475d7c1ece06281e5ebc0b509176dddf13/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_bwd_dv_local/op_kernel/arch35/chunk_bwd_dv_local_vector.h)

## 不收录 · DHU 对变长 B=2 的负向用例处理不一致（2026-12-23）

原报告提及 executor 为空，未给出受支持输入的错误梯度。 变长入口要求 B=1，非法输入有的执行成功，有的在调用阶段报错。

分别断言非法输入被拒绝、合法输入与参考一致。

[flash-linear-attention-npu #309](https://github.com/flashserve/flash-linear-attention-npu/issues/309)

## 不收录 · SFT 训练结束后 opapi 符号冲突导致重复释放（2026-12-23）

#310 追踪主线 #391 与 v26.6.0 回移 #392。异常位于退出阶段，无迭代内静默错算证据。 动态库符号隔离不足，在进程退出时触发 double free。

交叉测试模块加载顺序，检查退出码并与训练中间结果分开记录。

[flash-linear-attention-npu #310](https://github.com/flashserve/flash-linear-attention-npu/issues/310) · [flash-linear-attention-npu PR #311](https://github.com/flashserve/flash-linear-attention-npu/pull/311) · [flash-linear-attention-npu PR #391](https://github.com/flashserve/flash-linear-attention-npu/pull/391) · [flash-linear-attention-npu PR #392](https://github.com/flashserve/flash-linear-attention-npu/pull/392) · [#310 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/310#issuecomment-5582633995)

## 不收录 · DHU 文档未写明实际支持的 K/V 尺寸（2026-12-23）

维护者确认内核实际要求 K=128，V=128 或 256，主线已在 tiling 拒绝其他值。#379 只更新文档。 旧说明把上限当作支持范围，K=V=9 触发 MTE 对齐异常。

核对文档、Host 拒绝路径和支持尺寸的正向精度。

[flash-linear-attention-npu #313](https://github.com/flashserve/flash-linear-attention-npu/issues/313) · [flash-linear-attention-npu PR #379](https://github.com/flashserve/flash-linear-attention-npu/pull/379) · [#313 讨论](https://github.com/flashserve/flash-linear-attention-npu/issues/313#issuecomment-5398292694)

## 不收录 · A5 DHU 三头任务的 L0A 流水停滞（2026-12-23）

BF16、V=128 时后续块可能无法完成。#352 统一缓冲切换，原报告未给出可取回的错误梯度。 三头任务下 K 的双缓冲复用与流水顺序不匹配。

在两头、三头、四头配置中分别检查第二块完成和输出。

[flash-linear-attention-npu #351](https://github.com/flashserve/flash-linear-attention-npu/issues/351) · [flash-linear-attention-npu PR #352](https://github.com/flashserve/flash-linear-attention-npu/pull/352) · [代码 chunk_gated_delta_rule_bwd_dhu_cube.h](https://github.com/flashserve/flash-linear-attention-npu/blob/5d47d6bfd25e28224b10e0cdceff993e653294cd/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/arch35/chunk_gated_delta_rule_bwd_dhu_cube.h)

## 不收录 · GQA 高头比下局部 dV 反向循环等待（2026-12-23）

H_qk=15、H_do=120 时设备挂起。#465 调整同步后定向三组均完成。测试参数覆盖问题见 #462。 QK 工作区只有三个槽位，两条 ready/free 链都按十五次批量确认，消费进度不同。

用头比 8 的三组固定输入验证超时、完成状态与 dV。

[flash-linear-attention-npu #451](https://github.com/flashserve/flash-linear-attention-npu/issues/451) · [flash-linear-attention-npu PR #465](https://github.com/flashserve/flash-linear-attention-npu/pull/465) · [flash-linear-attention-npu #462](https://github.com/flashserve/flash-linear-attention-npu/issues/462) · [flash-linear-attention-npu PR #473](https://github.com/flashserve/flash-linear-attention-npu/pull/473)

## 不收录 · 局部 dV 未完整校验变长元数据（2026-12-23）

两份报告分别描述未拦截和 AICore 异常。#635 增加 Host 校验，另有两个发布分支的修订。没有合法输入的梯度差异证据。 非法 cu_seqlens、chunk_indices 的拒绝逻辑不完整。

对照合法分段与非法索引，验证拒绝时机并在正常分段上核对梯度。

[flash-linear-attention-npu #497](https://github.com/flashserve/flash-linear-attention-npu/issues/497) · [flash-linear-attention-npu #498](https://github.com/flashserve/flash-linear-attention-npu/issues/498) · [flash-linear-attention-npu PR #635](https://github.com/flashserve/flash-linear-attention-npu/pull/635) · [flash-linear-attention-npu PR #718](https://github.com/flashserve/flash-linear-attention-npu/pull/718) · [flash-linear-attention-npu PR #719](https://github.com/flashserve/flash-linear-attention-npu/pull/719) · [代码 aclnn_chunk_bwd_dv_local.cpp](https://github.com/flashserve/flash-linear-attention-npu/blob/594d5832544f32fc39a6b81bf330afae164607f3/fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_bwd_dv_local/op_host/op_api/aclnn_chunk_bwd_dv_local.cpp)

## 不收录 · A5 稠密反向重算超时（2026-12-23）

950PR 上 recompute_w_u_fwd 报 507014，后续未能稳定复现。 问题表现为设备执行超时，缺少已完成输出的数值异常。

保留输入与构建版本，分开统计超时和完成后数值。

[flash-linear-attention-npu #525](https://github.com/flashserve/flash-linear-attention-npu/issues/525)

## 不收录 · MindSpore 展平存储维度后 KDA 反向错误拒绝输入（2026-12-23）

报告给出 561103、EZ1008 等显式错误，#836 与 #844 对齐形状口径，未报告无异常返回的错误梯度。 合法 ViewShape 在适配时被展平的 OriginalShape 遮盖，导致 tiling 误判秩。

分别核验 ViewShape、StorageShape 与实际传给 tiling 的秩，并检查合法输入能够执行。

[flash-linear-attention-npu #615](https://github.com/flashserve/flash-linear-attention-npu/issues/615) · [flash-linear-attention-npu PR #836](https://github.com/flashserve/flash-linear-attention-npu/pull/836) · [flash-linear-attention-npu PR #844](https://github.com/flashserve/flash-linear-attention-npu/pull/844)

## 不收录 · A2 KDA Finalize 分阶段复用工作区触发写者检查（2026-12-23）

#1113 重排 dk_state_raw、dv_b、dAkk_raw 槽位并补静态边界断言，现有材料未把告警与完成后的错误梯度关联。 key 102 下 Cube 与 Vector 在不同阶段写同一片 GM，工具发出写者告警。

对照工作区生命周期及阶段信号，保留检测记录并独立验证梯度。

[flash-linear-attention-npu #988](https://github.com/flashserve/flash-linear-attention-npu/issues/988) · [flash-linear-attention-npu PR #1113](https://github.com/flashserve/flash-linear-attention-npu/pull/1113) · [代码 chunk_kda_bwd_finalize_common.h](https://github.com/flashserve/flash-linear-attention-npu/blob/1ae9a7c503618f4fde7759540d1ed314ca858154/fla/ops/ascendc/kda/chunk_kda_bwd_finalize/op_kernel/arch22/chunk_kda_bwd_finalize_common.h)

## 不收录 · 因果卷积反向在非法 activation 下可能返回全零（2026-12-23）

910B2、910B3 上调用状态成功但输出全零。另一个分支的 #1024 也涉及属性校验，尚无证据说明合法激活同样受影响。 报告以不受支持的 99 或 −1 作为激活类型。

断言非法值被明确拒绝，以合法激活与独立求导结果为正例。

[flash-linear-attention-npu #1054](https://github.com/flashserve/flash-linear-attention-npu/issues/1054) · [flash-linear-attention-npu PR #1024](https://github.com/flashserve/flash-linear-attention-npu/pull/1024)

## 不收录 · 稳定接口执行失败后重复清理执行器（2026-12-23）

方案已关闭未合入，描述的是显式运行时错误后的清理路径。 排队后同步或回调失败被当作尚未提交，重复使用已经消费的执行器可能导致重复释放。

分别对照入队前失败和入队后失败时的执行器归属。

[flash-linear-attention-npu PR #1155](https://github.com/flashserve/flash-linear-attention-npu/pull/1155)

## 不收录 · 因果卷积变长反向重复扫描序列边界（2026-12-23）

原报告关注变长规模增大后的运行开销，没有给出错算。 ResolveChunk 为每个块从头搜索 cu_seqlens，引入额外计算。

分开核对索引等价性和耗时曲线。

[flash-linear-attention-npu #1164](https://github.com/flashserve/flash-linear-attention-npu/issues/1164)

## 不收录 · 旧版 WY 反向的静态规范整改（2026-12-23）

原报告为 prepare_wy_repr_bwd 的源码审查，未记录可重放的梯度偏差。 涉及编码规范、目录和文档，尚无独立数值触发条件。

若后续修改计算次序，使用旧版同输入重放并比对输出。

[flash-linear-attention-npu #1246](https://github.com/flashserve/flash-linear-attention-npu/issues/1246)

## 不收录 · A2/A3 KDA 训练规格扩展草稿（2026-12-23）

提案未合入。新路径的独立缺陷按具体报告另核。 草稿补充 K/V 及 FP16 支持，缺少旧有受支持输入的错误证据。

按各版本支持矩阵区分未实现规格与已实现路径的数值偏差。

[flash-linear-attention-npu PR #1403](https://github.com/flashserve/flash-linear-attention-npu/pull/1403)

## 不收录 · DAV_9201 反向路径的分支和 GVA 范围校验（2026-12-23）

未合入提案未说明哪条已支持用例产生错误结果。 提交意在独立校验 Ascend960 路径并限制分组比。

在各自 SoC 的支持范围内分别验证调用和结果。

[flash-linear-attention-npu PR #1495](https://github.com/flashserve/flash-linear-attention-npu/pull/1495)

## 不收录 · KDA C64 反向补充尺寸、门控和分组头支持（2026-12-23）

报告中的 106 组同缓存反向各执行两次，梯度逐位相同。741 次数值比较满足原阈值，未运行的 C32 不能计作覆盖。 这是兼容分支的后续功能扩展，未发现新的稳定错误。

分开记录 C64 与 C32，对固定前向缓存重复执行反向。

[flash-linear-attention-npu PR #1655](https://github.com/flashserve/flash-linear-attention-npu/pull/1655) · [flash-linear-attention-npu PR #1637](https://github.com/flashserve/flash-linear-attention-npu/pull/1637)

## 不收录 · experimental FAG keepProb NaN/Inf 校验缺口（2026-12-24）

非法入参是 NaN/+Inf/>1 才绕过；合法 dropout 概率路径不受影响，按 GIGO 口径拒收。

[cann/ops-transformer #10263](https://gitcode.com/cann/ops-transformer/issues/10263)

## 不收录 · MaxUnpool2d 非法下标越界写（2026-12-24）

indices≥outHW 属调用方非法输入，正常 PyTorch 训练不会传入，按 GIGO 口径拒收。

[cann/ops-nn #13655](https://gitcode.com/cann/ops-nn/issues/13655)

## 不收录 · HcclAlltoAllV 超大 rdispls 溢出回绕（2026-12-24）

rdispls=UINT64_MAX-3 属契约外非法偏移，只有正常训练路径不可达的 GIGO 用例才触发，拒收。

[cann/hccl #1231](https://gitcode.com/cann/hccl/issues/1231)

## 不收录 · ScaledMaskedSoftmaxBackward out dtype 不一致未拒（2026-12-24）

error-scenario 非法 dtype 组合契约校验缺口，已 closed，无合法输入静默错值证据。

[cann/ops-nn #13631](https://gitcode.com/cann/ops-nn/issues/13631)

## 不收录 · aclStft 多核跨核 GM 竞争（2026-12-24）

音频信号算子，未证实 LLM 训练路径与任务影响，范围外。

[cann/ops-math #6543](https://gitcode.com/cann/ops-math/issues/6543)

## 不收录 · cdist_grad p=NaN 校验缺口（2026-12-26）

p=NaN 属契约外非法入参，正常训练不会传入，按 GIGO 口径拒收。

[cann/ops-math #6561](https://gitcode.com/cann/ops-math/issues/6561)

## 不收录 · InplaceNormal std=NaN 绕过参数校验（2026-12-26）

仅用 std<0 校验导致 std=NaN 绕过，属非法入参 GIGO，拒收。

[cann/ops-math #6592](https://gitcode.com/cann/ops-math/issues/6592)

## 不收录 · EluBackward alpha=NaN 未拦截（2026-12-26）

alpha=NaN 为非法超参，图路径 tiling 未拦截属契约校验缺口，拒收。

[cann/ops-nn #13851](https://gitcode.com/cann/ops-nn/issues/13851)

## 不收录 · AddRmsNorm epsilon NaN/溢出未拦截（2026-12-26）

epsilon=NaN 或 float32 溢出为 +Inf 属契约外非法入参，正常训练不触发，拒收。

[cann/ops-nn #13856](https://gitcode.com/cann/ops-nn/issues/13856)

## 不收录 · SoftmaxBackward format 校验缺失（2026-12-26）

FRACTAL_NZ 未返回 161002 属格式契约校验缺口，无合法输入静默错值证据，拒收。

[cann/ops-nn #13776](https://gitcode.com/cann/ops-nn/issues/13776)

## 不收录 · SparseBincount 负数 size 未拒绝（2026-12-26）

负数常量 size 属非法入参 GIGO，拒收。

[cann/ops-math #6589](https://gitcode.com/cann/ops-math/issues/6589)

## 不收录 · experimental FAG keepProb=NaN 校验缺口（2026-12-26）

keepProb=NaN/+Inf/>1 属契约外非法入参，合法 dropout 路径不受影响，按 GIGO 拒收。

[cann/ops-transformer #10316](https://gitcode.com/cann/ops-transformer/issues/10316)

## 不收录 · ops-cv 反向 uint32 偏移溢出族（2026-12-26）

Im2colBackward 与 GridSampler2D/3DBackward 的 uint32 偏移溢出均属传统 CV 算子，未证实 LLM 训练路径与任务影响，范围外拒收。

[cann/ops-cv #2964](https://gitcode.com/cann/ops-cv/issues/2964) · [cann/ops-cv #2965](https://gitcode.com/cann/ops-cv/issues/2965) · [cann/ops-cv #2966](https://gitcode.com/cann/ops-cv/issues/2966)

## 不收录 · PadV3 edge 末尾漏写（2026-12-26）

复现于 TTS BigVGAN 声码器（音频模型），未证实 LLM 训练路径，范围外拒收。

[cann/ops-math #6575](https://gitcode.com/cann/ops-math/issues/6575)

## 不收录 · CTCLossV3 CopyOut 同步错（2026-12-26）

CTC 损失主要用于语音/序列识别，未证实 LLM 训练主路径，范围外拒收。

[cann/ops-nn #13853](https://gitcode.com/cann/ops-nn/issues/13853)

## 不收录 · 参数校验/NaN 容差 GIGO 族（2026-12-27）

aclnnDropout p=NaN、aclnnInplaceNormalTensor std=NaN、aclnnPdistForward p=NaN、IsClose/approximate_equal NaN 容差、reduce_std epsilon=NaN、roi_pooling spatial_scale=NaN 等属契约外非法入参或 NaN 校验缺口，正常训练不会传入，按 GIGO 口径拒收。

[cann/ops-math #5560](https://gitcode.com/cann/ops-math/issues/5560) · [cann/ops-math #5872](https://gitcode.com/cann/ops-math/issues/5872) · [cann/ops-math #5917](https://gitcode.com/cann/ops-math/issues/5917) · [cann/ops-math #6260](https://gitcode.com/cann/ops-math/issues/6260) · [cann/ops-math #6279](https://gitcode.com/cann/ops-math/issues/6279) · [cann/ops-math #6622](https://gitcode.com/cann/ops-math/issues/6622) · [cann/ops-math #6057](https://gitcode.com/cann/ops-math/issues/6057) · [cann/ops-nn #13896](https://gitcode.com/cann/ops-nn/issues/13896)

## 不收录 · ops-cv 传统 CV 算子与点云算子（2026-12-27）

ResizeBilinearV2Grad/UpsampleBilinear2dBackward NHWC 1x1/1xW 静默丢梯度、ROIAlign 大采样网格 golden 与大坐标精度、StackBallQuery 超大点数邻居下标等均属传统 CV/点云算子，未证实 LLM 训练路径，范围外拒收。

[cann/ops-cv #2977](https://gitcode.com/cann/ops-cv/issues/2977) · [cann/ops-cv #2979](https://gitcode.com/cann/ops-cv/issues/2979) · [cann/ops-math #6141](https://gitcode.com/cann/ops-math/issues/6141)

## 不收录 · 文档/CI/需求/方法提案类（2026-12-27）

文档反馈、需求建议、CI nightly 失败、RFC/方法提案无具体训练期静默正确性故障机制，按边界不编目。

[cann/ops-math #5990](https://gitcode.com/cann/ops-math/issues/5990) · [cann/ops-math #5994](https://gitcode.com/cann/ops-math/issues/5994) · [cann/ops-math #5999](https://gitcode.com/cann/ops-math/issues/5999) · [cann/ops-math #5790](https://gitcode.com/cann/ops-math/issues/5790) · [cann/ops-nn #13863](https://gitcode.com/cann/ops-nn/issues/13863) · [cann/ops-nn #13864](https://gitcode.com/cann/ops-nn/issues/13864) · [deepspeedai/DeepSpeed #9424](https://github.com/deepspeedai/DeepSpeed/issues/9424) · [deepspeedai/DeepSpeed #9430](https://github.com/deepspeedai/DeepSpeed/issues/9430)

## 不收录 · 纯崩溃/挂起或条件性阻塞风险（2026-12-27）

BinaryCrossEntropyTiling/ExtendConvTranspose InferShape 空指针、AdaptiveMaxPool3D/IndexFill 等核内 SyncAll 漏 SetScheduleMode、SparseFlashAttentionGrad 同类调度契约违约等为崩溃或条件性阻塞风险，未见合法训练输入静默错值证据，按 fail-fast/纯稳定性边界暂不编目（继续留观）。

[cann/ops-nn #13900](https://gitcode.com/cann/ops-nn/issues/13900) · [cann/ops-nn #13894](https://gitcode.com/cann/ops-nn/issues/13894) · [cann/ops-nn #13875](https://gitcode.com/cann/ops-nn/issues/13875) · [cann/ops-nn #13876](https://gitcode.com/cann/ops-nn/issues/13876) · [cann/ops-transformer #10417](https://gitcode.com/cann/ops-transformer/issues/10417)


## 不收录 · 2026-12-28 NPU 批次 GIGO/接口/传统 CV/纯崩溃候选

契约外非法入参或 API 错误码（正常训练不会传入）：[cann/ops-math #6641](https://gitcode.com/cann/ops-math/issues/6641) · [cann/ops-math #6232](https://gitcode.com/cann/ops-math/issues/6232) · [cann/ops-math #6644](https://gitcode.com/cann/ops-math/issues/6644) · [cann/ops-nn #21835](https://gitcode.com/cann/ops-nn/issues/21835) · [cann/ops-transformer #10407](https://gitcode.com/cann/ops-transformer/issues/10407) · [cann/ops-transformer #9964](https://gitcode.com/cann/ops-transformer/issues/9964) · [cann/ops-transformer #19910](https://gitcode.com/cann/ops-transformer/merge_requests/19910) · [cann/runtime #2198](https://gitcode.com/cann/runtime/issues/2198) · [cann/hcomm #1855](https://gitcode.com/cann/hcomm/issues/1855) · [cann/hccl #1252](https://gitcode.com/cann/hccl/issues/1252)

传统 CV 算子，未证实 LLM 训练路径：[cann/ops-cv #2987](https://gitcode.com/cann/ops-cv/issues/2987) · [cann/ops-cv !2997](https://gitcode.com/cann/ops-cv/merge_requests/2997) · [cann/ops-cv !4119](https://gitcode.com/cann/ops-cv/merge_requests/4119) · [cann/ops-cv !4097](https://gitcode.com/cann/ops-cv/merge_requests/4097) · [cann/ops-cv !4116](https://gitcode.com/cann/ops-cv/merge_requests/4116) · [cann/ops-cv !4114](https://gitcode.com/cann/ops-cv/merge_requests/4114) · [cann/ops-cv !2588](https://gitcode.com/cann/ops-cv/merge_requests/2588)

纯崩溃/挂起、边界或构建/测试工具问题：[cann/ops-nn #13913](https://gitcode.com/cann/ops-nn/issues/13913) · [cann/ops-nn #21641](https://gitcode.com/cann/ops-nn/issues/21641) · [cann/ops-math #6635](https://gitcode.com/cann/ops-math/issues/6635) · [cann/ops-math #6636](https://gitcode.com/cann/ops-math/issues/6636) · [cann/ops-math #6110](https://gitcode.com/cann/ops-math/issues/6110) · [cann/hcomm #1852](https://gitcode.com/cann/hcomm/issues/1852) · [cann/ops-transformer #9686](https://gitcode.com/cann/ops-transformer/issues/9686)

vllm-ascend 推理服务调度/缓存/量化路径（训练范围外，非 RL 权重更新）：[#28867](https://github.com/vllm-project/vllm-ascend/issues/28867) · [#28865](https://github.com/vllm-project/vllm-ascend/issues/28865) · [#28863](https://github.com/vllm-project/vllm-ascend/issues/28863) · [#27839](https://github.com/vllm-project/vllm-ascend/issues/27839) · [#28805](https://github.com/vllm-project/vllm-ascend/issues/28805) · [#27636](https://github.com/vllm-project/vllm-ascend/issues/27636) · [#28821](https://github.com/vllm-project/vllm-ascend/issues/28821)
