# LLM 全链路生命周期可视化评审 · 历史报告

**[打开新版全量故障图谱](../lifecycle-graph/index.html)**　[编目分布](../lifecycle-graph/index.html#kind=catalog)覆盖全部活跃故障。基础图直接对照原因与影响，精细图支持逐边核对引文。[图谱说明与构建方法](../lifecycle-graph/README.md)

本报告写于 2026-12-16，评审对象是 [`fault_review@5c57fac`](https://github.com/RinshannKaihou/fault_review/tree/5c57facd1d6277629d6cf4485c0ce6a194c9a758) 的本地隔离构建，使用 [12 月 15 日编目快照](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/catalogs/SOURCES.txt)。下文的“当前”、实测数字、截图及改进建议均针对当时的版本。源码与编目链接已固定到该提交。

[早期交互样例](atlas.html) · [桌面实测](current-1440.png) · [手机实测](current-390.png) · [复算脚本](replay.mjs) · [验收与复现](#validation)

**建议保留编目与检索，重建图的含义和交互。** 当前版本可以演示系统有哪些模块，但不宜据此决定“哪个模块免查”。将主入口改为**按现象找先例**，把生命周期图用于解释系统接口，把因果判断留给有来源的单条案例。优先恢复被错误排除的先例，再改布局。

## 1　从一次排障看问题

在一项长上下文评测中，工程师把关键信息从段首挪到中间，模型就找不到了。仅凭输入和输出，还无法区分 KV、位置编码和模型能力问题。当前第三个快捷入口已经替他选了“调度/KV缓存”。

| 实测路径 | 找到的信息 | 排障后果 |
|---|---|---|
| 直接用两道 [long-context 评测原题](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/eval/indy_cases.jsonl#L28) 搜索，沿用题目过滤，Web BM25 | 两条指定先例分别排第 1 | 可直接回原文比较位置偏置和填充效应 |
| 点“长上下文退化 / 并发串扰”，再在此范围内搜同一题 | 入口 891 条，限定推理库后 887 条，保留指定先例 **0/2** | 两条都只落在“输出解析/评测”。候选阶段已经丢失，后续排序无法找回 |
| 从正向“调度/KV缓存”进入“输出解析/评测 255 条暴露” | 519 条来源中有 255 条符合，点击后却出现 **1,143** 条 | 混入 888 条不在来源集合中的记录，无法解释选中的交集 |

两道原题分别对应 [inference INF-1212 `lost_in_the_middle` · documented](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/catalogs/inference/entries/INF-1212.yaml) 和 [inference INF-1214 `padding_reasoning_anticorrelation` · documented](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/catalogs/inference/entries/INF-1214.yaml)。两条的原因都归“模型自身”。这是两道定向回放，不能外推成全站召回率。

**排障的人需要依次弄清自己看到了什么、有哪些值得比对的先例、下一次检查能区分哪些解释。**按模块浏览、看系统全貌和审视编目缺口各有用途，应能独立进入。当前没有现场运行记录、暴露量、统一实验对照和已裁决的现场根因，因而不能从收录频次推算故障率、诊断概率或排查优先级。

## 2　实际运行的架构

| 层次 | 当前行为 | 对评审的影响 |
|---|---|---|
| [结构化条目](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/normalize/SCHEMA.md#L32) → [解析](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/fault_rag/parse.py#L441) | 原始原因是多组“子系统、栈、组件”，全文索引把各列拼成文本，主分类取首项 | 检索文本可复用。图表按对象筛选时必须回到原始元组 |
| [拓扑规范](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/topology/causal_topology.json#L11) → [分类器](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/topology/audit_topology.py#L99) | 6 个阶段、26 个原因子系统、17 个影响对象、52 条具名前向边和 4 条通配规则、7 对耦合关系、5 种反馈 | 能给出可能的依赖和检查点。术语对应、相邻对象符合规则都不能证明个案传播 |
| [站点构建](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/build_site.py#L194) → [图投影](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/topology/build_graph_data.py#L362) | 从 `catalogs/` 直接生成 `docs.json`、`meta.json` 和详情。图投影去重、重排、推断阶段、生成位标记 | 站点图侧只拿到标签、阶段和标志。详情里仍有未经重排的原因与影响对象，可修复而无需回写编目 |
| [网页图](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L5) → [图遍历](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L281) | JS 另写 14 个框、15 条边、坐标、探针和文案，按这些边计算可达性。底层四框在反查时另行加入 | **用户看到的箭头没有从拓扑规范生成。** 修改规范不会同步更新网页的依赖图 |
| [候选](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L221) → [榜单](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L656) → [检索](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/app.js#L325) | 候选按标签命中，榜单按子系统出现次数计数并另判角色，检索只在带范围时按行交集 | 高亮、名单、排名有三套判定。图没有参与大多数候选的生成 |
| [独立演示](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/topology/build_graph_data.py#L146) 与 [模板](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/topology/standalone_template/causal.js#L110) | 默认读本地 `data/entries.jsonl`，把字典和紧凑数组嵌入 HTML，模板再次维护模块与规则 | 本机老演示和旧 `web/dist` 对应 3,248 个故障，本地索引为 3,389，本次重建为 3,669。三者不能混算，也不能据此判断线上版本 |

新构建共 3,749 行，含 3,693 个结构化条目和 56 个负结果块。结构化条目包括 **3,669 个 active 故障**、10 个方法、10 个结论、3 个统计和 1 个指针。故障中 593 个 verified、3,018 个 documented、58 个 speculative。Web 的 `entry_type=fault` 粗分类有 3,692 行，故障母集应按 `kind=故障` 定义。多个视角下的同一问题可能各有条目，因此下文统计单位均为去重的编目记录，不能等同于事故数。

## 3　影响判断的缺陷

### P0　观测点带入了答案

[前端映射](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L164)把原因、受影响对象、观测位置折叠到同一组模块。反查“量化模块”会看到 59/59 都是量化。实际上 295 条涉及“模型权重”的记录中，有量化原因的 59 条才会被送到量化框，其余 236 条都送到检查点。这个 100% 是按定义得到的。

相反，线上“性能/资源”和“可用性/进度”被集中指派给调度/KV，训练侧则送到损失/优化器。891 条调度/KV 暴露记录中，319 条既没有 KV 状态或跨请求/跨样本影响，也没有 KV 或调度原因。这 319 条说明该框的解释超出标签，不能直接认定它们全部无关。

**改法**　把“我看到的现象”“编目记载的影响对象”“编目记载的原因”做成独立条件。用户可以从“模型权重”查看 295 条，再选“量化”得到 59 条。可见性和性能都能独立选择，无需虚构发生位置。

### P0　原始影响被改写成单一路径

[词表](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/normalize/vocab.yaml#L108)规定主次，[第一项是最直接变错的对象](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/normalize/vocab.yaml#L144)。它没有提供相邻两项之间的时间、条件和因果证据。[构建器](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/topology/build_graph_data.py#L99)只要判定一对相邻对象存在“因果逆序”，便按秩重排整个列表。[候选卡](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L772)用箭头展示“传播链”，[定位](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L269)又选第一个映射模块。

- 去重和过滤占位后有 1,872 条具备多个影响对象。221 条被重排，212 条首项改变。只恢复原序并保持其他字段不变，178 条的默认定位模块随之改变。重排标记留在位字段中，候选卡不解释变化。
- [inference INF-0755 `flashinfer_sm107_nvfp4_mm_fp4_kernel_family_silently_disabled_import` · verified](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/catalogs/inference/entries/INF-0755.yaml#L13)记录导入失败、静默回退、性能损失和**可能**的精度差异。图改成“数值结果 → 性能/资源”，把可能的后果放到了已知后果之前。
- [inference INF-0450 `sglang_sm120_page_split_int32_overflow_stray_write` · documented](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/catalogs/inference/entries/INF-0450.yaml#L14)记载两个条件分支，地址未映射时崩溃、已映射时可能污染相邻数据。“KV状态 → 模型权重 → 可用性/进度”让两条分支看起来必然连续发生。

**改法**　保留原序、重复项和占位状态用于回溯，计数使用单独去重集合。默认以并列标签展示并标出首项。只有能指到本条原文、适用条件和具体两端的关系才显示方向。现有 [同步回访](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/scripts/rag_auto_sync.py#L1043)还会据同一判据生成核对重排的工单，建议改成“核对是否为分支、并列或跨步反馈”的开放复核。它目前不会在这里直接修改真源。

### P0　静态可达性被当成排除依据

![同屏冲突。分词入口左侧称调度与 KV 可免查，右侧把调度和服务列为并列第一](current-1440.png)

在 `#view=map&cmod=m_tok`，左下说明把调度/KV 列入“免查”，右侧却有“调度/服务 · 上游”28/78，与分词并列第一。[遍历](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L286)看手写箭头，[榜单](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L666)把非自身、非底层一律叫上游。七个业务节点由反馈环互相连通，正向依次选择损失、检查点、量化、RL、前向、KV、采样，均高亮同一组 8 个框、10 条边。距离文字会变，阶段、栈与表象没有传给遍历函数。

[环境按钮](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L132)还直接移除整类记录。在默认页手动勾选“Temp=0 关投机”后，1,143 条变为 1,034 条。[inference INF-1025 `degeneration_repetition_loop` · verified](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/catalogs/inference/entries/INF-1025.yaml#L13)明确记录 greedy 本身可触发重复循环，恰被删除。关闭前缀复用也不能推出整个 KV 管理路径消失，例如 [inference INF-0436 `vllm_free_blocks_lifo_to_fifo_reversal` · documented](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/catalogs/inference/entries/INF-0436.yaml#L13)描述的恰是关闭前缀缓存时的行为。

**改法**　先移除“真凶、锁定、免查”等断言，取消按环境整类排除。环境记录只显示“符合、冲突、资料不足”及理由。只有用户明确选择过滤才缩小结果，并保留查看和撤销。系统参考图用来解释接口，图上不可达不构成诊断结论。

### P0　数字无法追溯到同一批条目

| 复现操作 | 原因与影响 | 修正要求 |
|---|---|---|
| 对 14 个来源模块逐一点击全部 112 个非空暴露条 | [49 项扩大范围](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L687)。多子系统来源只传一个可为空的 `csub` | 保存来源子系统集合和目标影响集合。逐条比较点击前承诺的 ID 集合与点击后的 ID 集合 |
| 默认页锁定 KV缓存，再选单并发关前缀 | 候选 2、括号未定 11、悬案页签 12，候选内实际未定 0。[三个值](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L592)分别来自锁定集、观测集和[整个切片](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L719) | 显示唯一结果总数。若保留对照分布，明确写出父集及其分母。互斥条件提示冲突 |
| 默认页看原因百分比 | 1,143 条里 11 条未定、13 条多因，分母实际是 1,146 次标签命中。只展示前九且柱长最低 4% | 用“命中记录数 / 当前记录数”，多因可重复计入，不能相加求总数。未定单列，条长从零开始 |
| 选择 SGLang 和运行时/执行 | 14 条中混入 [inference INF-1096 `qwen4exp_dflash_dspark_drafter_serving_five_blockers` · verified](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/catalogs/inference/entries/INF-1096.yaml#L9)。运行时属 vLLM，SGLang 对应模型定义 | 在同一个 `cause.objects[i]` 上同时匹配栈和子系统。跨对象共现另作提示 |
| 从图带范围回检索，再选相同子系统 | 26 个子系统有 11 个口径不一致。图选任一原因，[检索只看主分类](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/search.js#L56) | 图条件保持“任一原因”，另有明确的“仅主分类”筛选。精确编号命中若在范围外要明示 |

### P1　推断、证据和覆盖率混在一起

| 阶段 | 原条目明标 | 由 shared 展开 | 其他规则推断 | 页面总数 |
|---|---:|---:|---:|---:|
| 预训练 | 185 | 489 | 78 | 752 |
| SFT | 125 | 489 | 78 | 692 |
| RL | 205 | 489 | 79 | 773 |
| 检查点/量化导出 | 0 | 0 | 146 | 146 |
| 在线推理 | 0 | 0 | 2,670 | 2,670 |
| 评测与监控 | 0 | 0 | 158 | 158 |

[阶段规则](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/topology/build_graph_data.py#L50)使 3,669 条获得 5,191 次归属。明标只数原始 `labels.stage` 中的对应值。零表示无该枚举明标，原文仍可能明确描述情境。应分开“缺陷引入、产物交接、影响显现、验证位置”，允许多值或未知。8 个栈分组还漏掉 297 条未命中任何组的记录，应保留原始栈和“未分组”入口。

[修复标志](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/topology/build_graph_data.py#L426)只排除精确占位。2,056 条标为有修复，其中 **1,041 条**以“待定”开头，[检索摘要](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/fault_rag/search.py#L216)却显示“未记录”。算子/内核页显示 849/1,176 即 72%，其中有 476 条属于此类。有的待定文字含临时规避，不能直接相减得到真实修复率。另有 270 条只有签名线索、无检测字段置位。建议分别标注签名、检测步骤、规避、修复提议、合入、版本验证，缺证据显示未知。

[训练 Loss 入口](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L778)共 574 条，498 条来自训练库，首批 40 条却全部来自推理库。原因是按原始库序截断。回到默认的输出解析/评测页，146 个模式族只展示前 50 个，点击“只看这一族”未稳定携带原范围。应按查询相关性展示，纯浏览提供排序和完整分页。模式和跨库关系保留来源，不推断同机制。零命中应显示“无匹配”与放宽条件的入口，比例记为“—”，通用建议与命中工具分开。

## 4　重建模型，先拆开三类问题

**建议保留静态站点、现有检索索引和原文抽屉。** 现有规模下可以用构建期投影和浏览器集合运算完成。新增的核心是能追溯到原文的关系，以及一份所有视图都能复用的查询定义。以下为拟议设计，未改动现有产品。

| 用户的问题 | 事实来源 | 视觉表达 | 允许的推断 |
|---|---|---|---|
| 系统怎样运行，哪里可以取对照？ | 有版本和适用条件的参考架构 | 依场景展开的流程泳道，箭头注明传递的对象 | 可能依赖、可检查的边界 |
| 同类现象在库里有哪些先例？ | YAML 原始对象与可追溯分类，按 `repo/id` 去重 | 影响对象 × 原因子系统的计数矩阵，或选一行后的有序列表 | 在同一条目中共现，点击回到对应集合 |
| 这一条实际发生了什么？ | 原始说明、证据索引、明确条件及反例 | 单条的局部关系图或证据列表，分支、缺口、已验证范围分别标记 | 仅对有证据的关系给出方向，不能跨记录拼接路径 |

### 4.1　系统模型围绕交接的对象组织

原图让模型前向把“隐状态”交给 KV，再由采样器“读取 KV”，还把量化权重直接交给调度/KV。[原图边定义](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L111)丢失了注意力读写缓存与采样使用分布的区别。硬件、运行时、编译器与算子也被画成串行关系，容易误读为必经路径。建议同一套参考模型按下列情境展开，默认只显示当前一段及相邻接口。

| 情境 | 展开到能做对照的边界 | 需要显式保留的回路、分支或未知 |
|---|---|---|
| 预训练与 SFT | 数据准备 → 采样/拼接 → 模板、标签与掩码 → 前向 → 损失 → 反向与归约 → 优化器 | 权重与优化器状态从 step t 到 t+1。SFT 的监督范围可单独检查，训练轨迹是跨步观察 |
| 保存、恢复与发布 | 权重、优化器、随机状态、数据游标 → 保存与分片校验 → 恢复训练，或转换/合并 → 可选校准与量化 → 加载校验 | 区分续训和发布。记录运行、版本、分片及校验信息是否可得，缺失不补值 |
| 在线推理 | 请求/多模态预处理 → 编码和调度 → 预填充与逐步前向 → logits 处理与采样 → token → 响应组装/解析 | 注意力读写 KV，下一 token 回到下一次前向。前缀复用、批处理、投机验证是条件分支 |
| RL | 策略版本 → rollout 与 token/logprob → 奖励、参考与优势 → 学习器更新 → 增量或全量同步 | 分开训练端与生成端的版本，同步完成与两端权重相等分别验证。标出轮次，避免跨轮无限回溯 |
| 评测和监控 | 被测输出与独立参照 → 指标和阈值 → 通过/失败 → 告警或发布决定 | 从每个阶段旁接。独立显示评测自身失效、误报、漏报与未覆盖 |
| 共享实现 | 算子与编译、运行时与通信、硬件、构建与配置 | 作为动作的实现条件或软件栈展开，哪些动作使用它需有依据。资源、可用性和隔离是横切观测 |

同一来源的检查点可以跨部署版本复用，一次请求可以经过多个解码步。运行、版本、步次、请求和轮次是解释反馈所需的**上下文**。当前条目没有统一的现场标识，参考图只写角色，例如“上一步权重”“本轮 rollout”，不伪造 trace 或先后时刻。

### 4.2　最小数据契约

建议在 [构建器已经解析出的 YAML](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/build_site.py#L208) 上生成只读投影，全文检索继续使用现有文本。保留一份语义模型，站点和离线页仅在打包方式上有别。

| 数据 | 最小字段或约束 |
|---|---|
| 记录 | `repo/id, kind, status, confidence, file, snapshot, evidence[]`。原因保留 `{subsystem, stack, component, sourceIndex}[]`，影响保留原序、首项和占位，显示文字与集合去重分离 |
| 上下文 | `stage, role, origin, ruleId, sourceRef`。角色区分引入、交接、观察、验证，来源区分原标、共享、规则推断、文本核对、未知。推断标签可关闭 |
| 参考依赖 | `from, to, type, artifact, guard, timeScope, referenceVersion`。区分读写、控制、实现、观测和反馈，布局坐标不决定边的语义 |
| 案例断言 | `caseKey, from, to, predicate, condition, evidenceRef, fieldPath, support, limit`。证据粒度细到原文段落或对照结果。猜测和已观测分开，证据不足可只有节点 |
| 检查建议 | `precondition, variable, control, observation, outcomes, confounders, source`。标出通用建议、案例原有检测和已验证检测，不能把“关闭三项后恢复”解释为单点定位 |
| 构建清单 | 快照提交、源文件摘要、词表、规则与投影版本、各类记录数。运行时校验版本匹配，失配时提示并保留全文检索 |

**关键约束**　案例是关联多方的基本单位。多原因 × 多影响可以计同条共现，但没有逐对证据时不能展开成多条因果边。模式 `var` 和跨库 `cross` 只作关联导航。负结果保留为“已知不适用或盲区”的独立检索入口，方法和指针不进故障计数。

**谁来维护**　首批只为高价值案例写逐条断言，由评审者维护本仓库独立注释表，记录条目键、来源字段摘要、复核人、日期和状态。每日构建校验引用，源字段改变或条目退役即撤下对应断言，其他条目仍可按共现检索。界面显示当前范围中已有复核关系的记录数，避免把“尚未标注”读成“不存在传播”。

### 4.3　一次查询，所有视图使用同一集合

1. 构建期对原因元组、影响、可见性和编目生成倒排集合，保留 `repo/id` 为稳定键。浏览器内部可以用行号，但不得跨快照保存行号。对八组栈之外的原词提供精确选项。
2. URL 记录标准化的查询词、编目、影响、原因集合、栈、阶段来源、置信度、用户显式过滤和选中条目。**看哪个场景、屏幕上高亮哪个节点，不自动改变过滤条件。** 环境假设与硬过滤单独存放。
3. 同维多选取并集，不同维取交集。栈和原因需在同一元组满足。以当前集合 R 为准，统计格等于 `R ∩ 影响对象集合 ∩ 原因元组匹配集合`。点击后传递完整谓词，点击前后比较记录键集合。父分布需要独立标题和分母。
4. 排序不改变用户的筛选范围 R。BM25 只展示正分命中，语义排序可覆盖整个 R。区分“筛选范围”“关键词命中”“当前页”，保留全库查找和范围外精确编号的提示。快筛、分页、详情关闭、返回与链接重放应恢复原集合及焦点。
5. 详情和定位使用同一键，显示全部原因和影响。与旧筛选冲突时提供“保持筛选看单条”或“清除冲突条件”。空结果说明哪一步变为零，允许撤销。旧 `#view=map` 仍可进入，旧剪枝参数只恢复为可见假设。

当前 [启动](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/app.js#L101)会同时下载元数据、文档和 BM25。本次无向量构建中，三份未压缩的 JSON 分别为 4,863、4,214,781、8,102,404 字节。建议按路由区分请求，纯参考图只取架构与轻量投影，查词时再取 BM25。检索先行则按需取图。详情仍按条加载。先用性能记录确认瓶颈，再决定是否分片或移至 Worker。当前数据量没有给出引入图数据库的理由。

## 5　把证据放回操作路径

### 案例 A　上线后质量变差，问题可能从训练带来吗

[inference INF-0006 `training_sdc_checkpoint_inherit` · verified](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/catalogs/inference/entries/INF-0006.yaml#L13) 与 [training TRN-0005 `training_sdc_checkpoint_inherit` · documented](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/catalogs/training/entries/TRN-0005.yaml#L13) 有 `cross` 关联。原文都描述了坏更新随发布权重保留、部署后出现质量差异。当前任取 `serving` 或 `ckpt_export` 都会漏掉二者。

新界面把“训练时引入”“检查点携带”“服务时观察”分别附到对应条目的原文。用户在服务视角也能发现训练线索。两条保留各自的置信度，不能把相互引用当作两次独立验证。建议先固定输入和推理实现、换用可比的参考检查点。如果结果随权重版本变化，只能支持继续检查产物差异，不能据此锁定硬件原因。

### 案例 B　RL 同步返回成功，生成端的权重是否正确

[training TRN-0892 `verl_delta_loader_nested_exp_mamba` · documented](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/catalogs/training/entries/TRN-0892.yaml#L13) 记录稀疏同步时，生成端未更新的参数也被再次变换。把影响项“模型权重”挂到检查点，遮住了增量同步这个接口。

局部图应把学习器与生成端分列，中间标出同步方式和参数变换。原文报告了简化模块上的参数异常，未提供端到端训练指标。将“回报持续下降”单列为待核实影响。下一步可在相同源权重、同一批次下比对增量同步和全量加载后的未更新参数，再决定是否沿 logprob 路径检查。

### 案例 C　最后一轮通过，能代表每轮都通过吗

[training TRN-0664 `verl_rollout_logprob_refit_last_round_only` · documented](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/catalogs/training/entries/TRN-0664.yaml#L12) 记录对拍脚本仅检查末轮，早期超阈、末轮正常时仍报告成功。界面应先对齐逐轮记录和最终判定，再检查模型输出。此处有观测工具失效的记录，不能据此声称训练步存在缺陷。修复提议与发布状态分别记录。

### 视觉与交互验收

| 实测 | 当前代价 | 建议 |
|---|---|---|
| 桌面 1440 × 900，SVG 宽约 706，节点文字折算约 9.6 CSS px。1280 宽时约 8.4 px | 14 框都放入左半屏，右侧案例区起点约在页面纵向 1,140 px，抽屉内又嵌套滚动列表 | 首屏先出现当前范围、至少一条先例和匹配理由。参考图独立占宽，局部只展开相邻接口。保留一个主滚动区 |
| [手机 390 × 900](current-390.png) 节点字约 4.4 px，框高 20.5 px，案例区起点约 2,800 px。320 宽时文档宽 366 px | 缩小总图让标签难读，选择后也看不到反馈 | 小屏使用纵向步骤、可折叠筛选和单列证据。建议正文和图内关键字至少 14 px，点按高度至少 44 px，320 宽无横向溢出 |
| [节点为带点击监听的 SVG 分组](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L459)，14 个节点均无键盘焦点 | 键盘无法完成与鼠标相同的路径选择。颜色同时表示可达、选中、条目角色和排除 | 使用原生按钮或等价语义。Tab 可达，Enter/空格操作，返回恢复焦点。线型、文字和图例补充颜色，提供等价文本列表 |
| [静态说明](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/src/causal_map.js#L103)含“占全库故障 31%”，新快照实际 1,176/3,669 约 32.1% | 切换范围后固定占比和固定建议仍可见 | 动态数字从同一集合计算，注明分母和日期。颜色只表示选中或证据状态，计数不编码成风险 |

<a id="validation"></a>
## 6　落地顺序与验收

| 顺序 | 交付边界 | 通过条件 |
|---|---|---|
| 第一批，消除误导 | 保留现有检索与入口。停用按环境整类排除、免查结论和未经证实的传播箭头，统一“待定”处理与范围传递 | 两道症状题均保留指定先例，greedy 反例保留。遍历全部可点击项，ID 集合错配为零。空集无伪百分比 |
| 第二批，重建共享投影 | 原始元组与影响顺序保真，阶段和证据标来源。站点与离线页共用同一模型、查询逻辑和界面组件 | 新旧快照隔离，明细与集合守恒，跨对象错配为零。推断可关闭，未知可查。旧链接可读且不静默扩大范围 |
| 第三批，替换主视图 | 症状检索、可展开的分布、单条证据、独立参考图。优先打通上述三个案例及长上下文、采样问题 | 桌面与小屏可完成搜索、比较、定位、撤销和返回。每条个案方向边有出处，未证实部分明确留空 |
| 第四批，验证是否帮助排障 | 选取未参与设计的真实脱敏问题，与直接检索做同题对照，顺序交替，预先标好可接受先例和检查 | 分开记录候选保留、首条有用证据耗时、误排、下一项检查是否有区分度。未完成这轮验证前不宣称提高了诊断准确率 |

保留现有检索质量门禁，另加图表契约和浏览器流程回归。[Pages](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/.github/workflows/pages.yml#L55)运行的 [排名脚本](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/web/eval/rank.mjs#L26)直接调用检索内核，无法发现上述点击问题。[同步时的拓扑检查](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/scripts/rag_auto_sync.py#L675)用的 [`--check`](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/topology/audit_topology.py#L585)只检查词表差集。将历史样例的确切数字放进固定夹具，当前全量快照检查守恒、完整性和状态一致性。若新图投影失败，应明确标注图不可用，保留同快照检索，避免拼接新旧数据。

### 复现旧版评审

在包含[回放脚本](replay.mjs)的 `fault_review/` 根目录运行，使用 Node.js 18 或更高版本。若已保存该次旧版构建，直接把 `site` 指向含 `index.html`、`causal_map.js`、`search.js` 和完整 `data/` 的目录，跳过下面的构建步骤。

从旧版源码重建时，需要本地 Git 包含该提交，Python 环境安装 NumPy 和 PyYAML。下列命令导出旧版构建所需的文件到临时目录，保留当前工作区的代码和已有站点。构建只用词法索引，无需模型。

```bash
revision=5c57facd1d6277629d6cf4485c0ce6a194c9a758
workdir=$(mktemp -d)
git archive "$revision" catalogs fault_rag topology web/build_site.py web/src | tar -xf - -C "$workdir"
site="$workdir/site"
GITHUB_SHA="$revision" python3 "$workdir/web/build_site.py" --no-vectors --out "$site"
```

对上面任一来源的旧站点运行以下命令。

```bash
node docs/lifecycle-review/replay.mjs "$site"
node docs/lifecycle-review/replay.mjs "$site" --check
```

- 脚本校验旧站点首页、图脚本、检索脚本的 SHA-256 和两库快照提交，再加载该站点内的 `createCausalMap`、按钮回调和 Web `Index`。脚本内保留[两道原题](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/eval/indy_cases.jsonl#L28-L29)的查询、推理库过滤条件及指定先例，按 BM25 对照，原题默认模式为 hybrid。复算不依赖新版站点源码或当前题库。
- 第一条命令输出 JSON。预期 `forwardBars=112`、`broken=49`、两题 `kept=false`、`greedy.after=false`。第二条命令附加下钻、长上下文快捷入口和 greedy 先例保留断言，**旧版预期退出 1**。新版站点或快照不符时脚本拒绝回放并退出 2。
- 另用本机无头 Chrome 复核交互、布局和旧独立演示，测试视口宽度 320、390、768、1024、1080、1280、1440。文字大小用 SVG 字号乘屏幕变换比例计算。未测试线上部署、向量层、真实手机或现场诊断效果。
- 旧版拓扑测试在评审机 **6 通过、1 失败**。[历史断言](https://github.com/RinshannKaihou/fault_review/blob/5c57facd1d6277629d6cf4485c0ce6a194c9a758/topology/test_topology.py#L191)依赖评审机当时的本地索引，实测重排 227 低于固定下限 230。本次 Web 构建为 221，跨库挂载 75 也不同于固定值 74。可在上方源码导出后另跑 `(cd "$workdir" && python3 -m unittest discover -s topology -t . -v)`，临时目录缺少本地索引时相应测试会跳过。不能靠更新这些常数证明正确性。
- 案例按本地快照的结构化字段和原始说明核对。链接指向相应编目文件，置信度沿用编目。本文未独立复现上游故障或查验最新修复状态。
- [交互样例](atlas.html)使用 8 条精选记录演示操作。分布页来自全部 3,669 条故障的静态汇总，可切换 17 个影响对象及待定、原文首项与任一影响。仅用于评审，未接入线上检索或全库下钻。
