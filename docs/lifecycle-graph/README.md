# 全链路生命周期 · 故障传播图谱

[从一张分支图开始](index.html#id=INF-0006)　·　[对照基础图](index.html#id=INF-0006&layer=basic)　·　[全库编目分布](index.html#kind=catalog)　·　[精细流向](index.html#kind=all)　·　[查看跨领域关系](index.html#cross=1)　·　[只看可能的后果](index.html#kind=possible)

直接用浏览器打开 `index.html`。图、筛选、引文和导出均可离线使用。完整 YAML 和构建说明使用仓库内的相对路径，上游论文和 issue 链接需要联网。

## 从现象找案例

1. 打开[编目分布](index.html#kind=catalog)，先在右列选影响对象，如“输出内容”。左列会显示这些记录涉及哪些原因子系统。再选“解码/采样”，即可查看[两个标签同时出现的案例](index.html#kind=catalog&cause=解码%2F采样&effect=输出内容)。点击标签可取消选择。
2. 点一条案例，沿精细图看触发条件、状态变化和影响。点箭头上的关系词，核对支持这一步的原文。
3. 点“对照基础图”，左侧看编目原因和实现位置，右侧看影响原文。两侧的虚线只表示同条记录。没有明确对应模块的对象继续使用编目标签。点“同原因”或“同影响”会从整个编目查找同类记录。

## 沿精细图的一条路径看证据

1. 首页自动选择涉及领域最多的一条案例，并列时按条目编号排序。也可以直接[打开训练扰动案例](index.html#id=INF-0006)，对应 [inference INF-0006 `training_sdc_checkpoint_inherit` · verified](../../catalogs/inference/entries/INF-0006.yaml)。从上往下读，先看训练时的权重更新如何影响发布的检查点，再看部署后出现的两种表现。
2. 点两个框之间的“导致”或“表现”，在“关系证据”里读对应的原句。较长字段可以展开查看高亮上下文。“证据边界”说明这条记录支持到哪一步。往下滚到“编目原始记录”，展开“查看本条 Agent 抽取结果”，可以核对绘图用的 JSON。
3. 切到“查上游”，点“偶发更差的答案”，看高亮路径。另一条观测分支会淡出。选择“看下游”后再点“前向使用偏离的权重”，两个分支会一起亮起。蓝色关系表示检测或处置，虚线表示仍有不确定性。手机上三列放不下时按关系逐条展示。
4. 切到“精细流向”，勾选“只看跨领域”，点[模型训练 → 模型交付](index.html#cross=1&a=train&b=delivery)。一条记录可以贡献多条关系。点关系明细能直接打开对应的边，点案例保留该案例的完整路径。

旧样例里的长上下文问题也可以复查。[查看案例图](index.html#id=INF-1212&e=2)对应 [inference INF-1212 `lost_in_the_middle` · documented](../../catalogs/inference/entries/INF-1212.yaml)。注意“全局注意力熵随长度升高”和“首尾注意力强而中部弱”各有一条分支。仅凭这条编目，无法认定前者造成漏答。

## 覆盖范围与读法

站点和离线版读取同一份[编目快照](../../catalogs/SOURCES.txt)及抽取记录。2026-12-16 快照包含 3,701 条 active 故障，推理库 2,777 条，训练库 924 条。方法、结论、统计、指针和负结果不进入图谱分母。两个编目可能从不同视角记录同一问题，记录数不能解释为事故数或故障概率。

| 可用的最详细视图 | 该快照的数量 | 展示内容 | 参与精细流向 |
|---|---:|---|---|
| [精细图](index.html#state=ready) | 3,701 | 基础图、逐条关系、引文和适用范围 | 是 |
| [仅基础图](index.html#state=basic) | 0 | 原因、影响原文和可定位的模块 | 否 |
| [字段不齐](index.html#state=partial) | 0 | 保留已有标签和原文，明确标记缺项 | 否 |

3,701 张精细图包含 26,137 个状态、23,361 条关系和 30,666 处原文引用。[有分支的案例](index.html#branch=1)共 2,564 条，同一状态有至少两条指向后续状态的非处置关系。[跨领域案例](index.html#cross=1)共 3,142 条。两个集合有重叠。证据只支持单一路径的案例保留原有路径。

每条记录仍可对照基础图。其中 3,700 条的原因与影响两侧说明完整，另 1 条的基础图保留缺项提示，精细图可由其他原文支撑。源文件更新后，构建时会撤下旧关系，改用新基础图或缺项视图。可用[精细图已过期](index.html#state=stale)检查这部分记录。页面的“构建说明”和 `python3 topology/lifecycle.py --status` 给出当前快照的计数。

编目分布在同一标签内按案例去重，每列以本列最大值为基准。同一条记录可以带多个标签。多个影响对象之间不推断先后。模块筛选匹配基础图的明确映射以及精细图的节点。“有分支”只查精细图。

精细流向按相邻两个状态所属领域汇总。带宽代表关系数量，案例按编号去重。传播包含触发、导致、表现。可能单列未确定关系。检测、规避、修复从问题指向措施。列表每页显示 40 条，导出和带回站内检索使用全部匹配编号。

每个案例有独立的节点空间。同一模块在不同案例中出现，不会自动跨案例连接。原始影响对象保留编目顺序。JSON 导出保存当前范围的记录和 `matched` 命中关系，索引从 0 开始。

## 这批精细图如何复核

本次保留已有的 101 张精细图，对新增的 3,600 份候选逐条做语义评审。评审使用 `gpt-6.3-astra` 的 high 推理强度，先审查风险提示命中的 872 条。每次复审都开独立会话，只提供编目字段、待审图和抽取规范，评审看不到上一轮的结论。部分修订与复审使用同一模型。

| 首轮结果 | 条数 | 后续处理 |
|---|---:|---|
| 通过 | 1,130 | 按生成来源、编目和风险分组抽检 68 条。6 条退回，扩大复核同组其余 786 条，再退回 72 条 |
| 需要修订 | 2,468 | 逐条修订并复审，首轮修订后 2,336 条通过，132 条继续核对 |
| 材料有歧义 | 2 | 对照来源收窄结论，重新送审 |

最终录用的 3,600 张新图中，2,548 张经过修订，1,052 张保留初稿。复核关注触发条件、并列分支、数值范围、模块归属，以及检测、临时规避与已合入修复的区别。录用时把评审结果与具体图稿及来源摘要对应，防止换稿后沿用旧结论。语义评审依据编目快照，不能替代故障复现。

## 一条图怎样产生

- [基础图生成器](../../topology/lifecycle_basic.py)读取 `cause.behavior` 和 `effect.detail`。正文缺失时分别回退到 `original.mechanism` 和 `original.behavior`，保留所用字段和全文。只按明确定义的对象词表映射模块，未映射不影响阅读。每条记录的 `basic` 独立于精细图的 `nodes` 和 `edges`。
- [抽取约定](EXTRACT.md)规定结构、引用和不确定性，[模块词表](ontology.json)定义 6 个领域、27 个模块和 7 类关系。仅对需要精细化的记录，Agent 逐条读编目，节点描述状态，边要能引用同一条目 1–2 处原文。
- 首批 64 条保存在 [extractions](extractions/)，用 [sources.lock.json](sources.lock.json) 固定源文件 SHA-256。后续复核过的单条图在 [approved](approved/) 中，每份带来源摘要和模型。相同 ID 的新版本优先。源文件变更后旧关系失效，条目退役后自动移出范围。
- [编译器](../../topology/lifecycle.py)核对活跃状态、字段原句、节点顺序、连通性、重复边和处置终点。逐字引文可以验证出处，方向、条件、模块与建议强度仍需结合原文检查。编目置信度不表示对每条边独立做过复现实验。
- [页面源文件](src/)和校验后的记录编译为独立 HTML。站点在切换到图谱或恢复检索范围时加载。所有正常构建、浏览、筛选和自动测试都无需调用生成式模型。

## 增量处理

以下命令从 `fault_review` 根目录执行，编译需要 Python 3.9+ 和 PyYAML。新入库和过期记录随构建自动生成基础视图。没有精细图的记录无需补跑模型。

```sh
python3 topology/lifecycle.py --status
python3 topology/lifecycle.py
python3 topology/lifecycle.py --check
python3 topology/kimi_lifecycle.py --status
```

Kimi 的 `--status` 显示已录用的精细图、待复核候选和隔离记录。`eligible` 包括尚未写入结果的在途案例。`latest_run` 显示最近一轮的模型、并行数、已处理数量和停止原因。调度进程持有本地文件锁时显示 `running` 或 `draining`，并列出 `in_flight`。无锁且缺少结束记录时显示 `unconfirmed`。

### 按需精细化

快照更新后，可先筛选“基础图”“字段不齐”或“精细图已过期”，再选模块、原因和影响，导出 JSON。没有匹配记录的选项会变灰，之前保存的同类筛选链接会显示空结果。下列命令只做本地预览。把 `SELECTION` 设为导出文件路径，或把 `ENTRY_ID` 设为单个待处理编号。

```sh
python3 topology/kimi_lifecycle.py --selection "$SELECTION" --limit 5
python3 topology/kimi_lifecycle.py --ids "$ENTRY_ID"
```

按文件选择时，必须显式限制条数。工具先校验每条 ID 和源文件摘要，跳过已录用、已缓存或已隔离的记录，按导出顺序取前 N 条。只从当前编目重新读取模型输入，忽略导出文件中的自由文本。重复运行可能选中下一组，请先查看预览中的 `ids` 和 `requests`。

### 复用 Kimi Code 订阅

使用已通过会员登录的 [Kimi Code CLI](https://www.kimi.com/code/docs/kimi-code-cli/guides/getting-started)，已在 2.5.3 和 2.8.1 上使用。`kimi provider list` 查看本地配置。本适配器显式选择普通版 `kimi-code/k3.1-pro`，需要当前会员计划支持。也可用 `--model` 指定已有的其他 `kimi-code/` 别名。脚本禁用 highspeed，思考强度沿用本机配置。既有结果保留生成时的模型名。

```sh
python3 topology/kimi_lifecycle.py --ids "$ENTRY_ID" --run
```

只有 `--run` 会使用订阅。它在空临时目录中通过[非交互模式](https://www.kimi.com/code/docs/kimi-code-cli/reference/kimi-command.html)调用官方 CLI，使用[禁用工具的独立 Agent](https://www.kimi.com/code/docs/kimi-code-cli/customization/agents.html)。每次只传当前条目的标题、原因、影响、措施、相关原始字段与标签。CLI 自身按官方行为保存会话。仓库脚本不读取登录密钥，不记录提示词或模型思考内容。

### 并行处理和停止

默认串行。`--workers` 支持 1–5 路并行，任一请求完成后立即保存并补位，每 20 条汇总一次。同一工作目录只允许一个 Kimi 批处理进程。全量运行会消耗订阅额度，日常构建无需运行。以下命令可以在项目根目录分别执行。

```sh
# 全部剩余条目，指定普通版并要求本机思考强度为 max
python3 topology/kimi_lifecycle.py --all-pending --model kimi-code/k3.1-pro --require-max --workers 5 --run

# 从另一终端查看进度或停止派发
python3 topology/kimi_lifecycle.py --status
python3 topology/kimi_lifecycle.py --stop
```

`--require-max` 需要 Python 3.11+，启动时和每次请求前检查本机 `~/.kimi-code/config.toml` 中的会员模型映射和思考强度，不修改全局设置。配置变化、额度耗尽、限流、鉴权失败、超时或未知 CLI 错误均会停止派发，允许已发出的请求收尾，不切换服务。再次执行会跳过当前版本已有精细图、合格候选或隔离记录的条目。请先看停止原因再决定是否续跑。

`data/lifecycle/kimi_runs/` 存进度，`candidates/` 存通过结构检查的候选，`rejected/` 存未通过检查的图。可识别但无法解析的图仅记错误码和条目元数据。以上目录均在本机 `data/lifecycle/` 下，不进入站点或 Git。抽取结束后仍需复核和录用。

### 复核与录用

```sh
python3 topology/lifecycle_review.py "$ENTRY_ID"
python3 topology/lifecycle.py --accept "$ENTRY_ID"
python3 topology/lifecycle.py
python3 topology/lifecycle.py --check
```

`ENTRY_ID` 是要复核的完整编号。省略复核命令的编号可查看所有本机候选。先看风险提示，再逐条检查模块、因果和条件分支，核对规避与已合入修复的区别。`--accept` 支持多个已核对的编号，会重读来源、验证摘要和引文。隔离条目可在本机修正为合法的候选后重新导入。可选严格检查 `--status --require-complete` 要求每条至少有完整的基础图或经复核的精细图。`--status --require-detailed` 要求所有案例都有精细图。混合模式正常构建不要求通过这两项。

也可以通过 `python3 topology/lifecycle_batch.py --prepare --limit 10` 导出每行一个独立请求。用 `--import answers.jsonl` 导入带 `id`、`sha256`、`model`、`graph` 的 JSONL，`graph` 遵循抽取约定。另有显式 `--run --model NAME --limit N` 的网关入口，使用 `JUDGE_API_URL` 和 `JUDGE_API_KEY`。这个入口独立于订阅 CLI，默认关闭。

## 构建和回归

```sh
python3 -B -m unittest discover -s topology -t .
python3 docs/lifecycle-graph/check_ui.py --channel chrome
python3 web/build_site.py
python3 web/eval/check_web.py --report web/gate-report.json
python3 web/eval/check_lifecycle.py --channel chrome
```

浏览器回归需要 Python Playwright 和 Chrome。站点构建依赖见 [web/README.md](../../web/README.md)。仅更新图谱且编目快照与站点一致时，可运行 `python3 topology/build_graph_data.py --standalone-html topology/causal_demo_standalone.html --patch-dist web/dist`。检索和图谱之间按完整 ID 集合校验范围，需 HTTPS 或 localhost。页面发布继续由原站点流程管理。
