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
