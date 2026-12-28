# AGENTS — fault-rag 使用约定

本仓库是**故障编目检索工具**（RAG），供任意 interactive agent CLI 通过 Bash 调用。
用户要求**接入新来源**时，先读 [README 的首次接入示例](README.md#组合私有编目)和[下方操作约定](#私有组合)。新来源放在仓库外。

公开编目真源在 `/workspace/inference_error_review` 与
`/workspace/training_error_review`，本仓库对它们**严格只读**。公开检索与引用读的是
`catalogs/` 下的 vendored 快照：两个编目的结构化条目 `catalogs/<repo>/entries/*.yaml`（每日 `03:30 UTC` 在每日审计完成后由 `scripts/rag_auto_sync.py sync` 在隔离 `git worktree` 中经四道质量门禁自动同步已转正的 `active` 条目，新建 `pending_audit` 与单条门禁冲突项自动隔离暂缓；快照对应的上游提交见 `catalogs/SOURCES.txt`）。

## 入口

```bash
./fault-rag --help                  # 从克隆的仓库根目录调用
./fault-rag source --help           # 准备、审核和发布一个来源
./fault-rag profile --help          # 组合、构建、激活和回滚
```

在其他目录可使用启动器的绝对路径。业务命令的 stdout 是 JSON，帮助文本由 `--help` 输出，错误信息在 stderr。

## 私有组合

1. **先识别输入。** 原始表格或文档用 [`source init` 和 `source prepare`](docs/catalog-composition.md#from-a-raw-export)。已审核的 `entries/*.yaml` 用 [`source adopt`](docs/catalog-composition.md#from-an-existing-curated-directory)。已有含 `catalog.json` 的发布包时，直接进入第 3 步。
2. **审核后发布。** 从 `source status <来源>` 读取 `pending[].id`、`draft` 和 `blocked`。逐条核对原文、证据、置信度和敏感信息，通过审核的记录用 `source review <来源> <编号> --action approve` 批准。运行 `source check <来源>` 和 `source release <来源>`，将返回的 `path` 作为 `--pack` 的目录。保留 `pin` 便于后续更新。
3. **选择组合。** 从公开版开始可执行 `./fault-rag profile init --name team --lexical`，无需下载模型或先执行公开 `reindex`。已有组合先用 `profile show` 核对 `active` 与 `desired`。`profile add --from` 从 `desired` 锁派生，使用 [`--out` 保留旧组合](README.md#扩展现有组合)。同来源换版本用 `profile update --expected` 指定该来源的旧 `pin`。
4. **构建成功后再激活。** 依次执行 `profile build --lock <组合> --check`、`profile activate --name <组合>`。确认 `profile show` 的 `active` 与 `desired` 一致，检查 `stats.by_repo`、一条已审核编号的 `lookup` 和带 `--repo <来源>` 的检索。若构建失败，保留当前版本并报告错误。

公开查询可显式使用 `fault-rag --profile public stats`。用户指定私有组合时，查询、精确查找和关联遍历均使用同一个 `--profile <name>`（放在子命令前）。用 `profile show <name>` 核对已激活版本。仅词法构建需显式指定 `search ... --mode bm25`。跨来源编号可能重名，请使用 `lookup <repo>/<id>` 和 `related <repo>/<id>`，按结果原样保留 repo、ID、名称、置信度和 file。

私有工作区、发布目录、锁和索引保存在仓库外的 `$FAULT_RAG_HOME`（默认 `~/.fault-rag`）。`reindex`、同步脚本和 Pages 只构建公开快照。私有组合通过 `profile build` 和 `profile activate` 更新。不要将私有条目、评测结果或站点加入公开提交。见[组合架构与操作说明](docs/catalog-composition.md)。

## 推理后端

神经部分（bge-m3 向量 + bge-reranker-v2-m3 重排）有两个等价运行时，`FAULT_RAG_BACKEND=auto|torch|onnx` 选择，
默认 `auto`：装了 torch 就用 torch（行为与历史版本一致），否则落到 ONNX（`models/bge-m3-onnx` 与
`models/bge-reranker-v2-m3-onnx`，torch-free 安装约 0.5 GB，见 `requirements.txt` 尾注）。两个后端
2026-11-03 实测逐位等价（稠密向量余弦 1.000000、重排 logit 最大差 0.0、12×30 对零换序，证据在
`eval/ACCEPTANCE.md`），因此**切换后端不失效缓存向量**；`meta.json` 的 `embed_backend` 只是记录。
int8 量化档不得引入：重排分数在 12/12 池换序。纯词法使用（`--mode bm25`、`lookup`、`related`、`stats`）
不需要任何模型与 `embeddings.npy`；无模型环境用 `reindex --lexical` 即可构建词法索引（不出向量，
之后有模型再跑普通 `reindex` 补齐）。

## 什么时候用哪个命令

| 你要做什么 | 命令 |
|---|---|
| 用症状/机制描述找相似故障模式 | `search "<描述>" --topk 5` |
| 已知编号或 snake_case 名，取完整条目 | `lookup INF-0044` / `lookup sdc_multibit_warp_spray` |
| 顺覆盖关系/交叉指针找关联条目 | `related TRN-0005 --depth 1` |
| 看某个故障模式下的全部实例 | `search "<描述>" --pattern PAT-INF-0035`，或读模式文件 `catalogs/<repo>/patterns/` |
| 自动/手动在隔离副本执行门禁同步 | `python3 scripts/rag_auto_sync.py sync`（支持 `--dry-run`；传统手工全量脚本 `scripts/sync_catalogs.sh` 仍保留） |
| 查看或裁决自动同步挂起的人工工单 | `python3 scripts/rag_auto_sync.py status` / `python3 scripts/rag_auto_sync.py resolve <item_id> --action approve_exemption\|unquarantine\|dismiss` |

## search 要点

- 默认 hybrid：BM25 + bge-m3 稠密向量 RRF 融合，再用交叉编码器（bge-reranker-v2-m3）重排前 30 名，
  与混合名次再做一次 RRF。中英混排查询都支持。冷启动随硬件与后端差异很大（重排前向是大头）：
  上游 2×48 核机 torch 后端约 11 秒，18 核笔记本 ONNX 后端 7.8 秒 / torch 12.9 秒；
  `--no-rerank` 跳过重排（约 1–6 秒），只在需要快速粗查时用。`rerank_rank`（0 起）是重排名次，
  `null` 表示没经过重排（`--no-rerank`、
  `--mode bm25|dense`，或精排模型缺失——缺失时 stderr 会提示，输出的 `reranked` 为 false）。
- 过滤：`--repo inference|training`（私有组合也可指定已选来源名）、`--category <原因子系统，如 KV缓存；或负结果类型 neg_rejected 等，可选值见 stats>`、
  `--pattern PAT-INF-0035`（只看该故障模式这一族）、
  `--confidence verified|documented|speculative`、
  `--no-neg`（排除负结果块）、`--include-pointers`（显式包含指针行）、
  `--full`（返回条目全部字段）。
- pointer 默认不参与 search；精确 `lookup` 仍可读取并沿 links 找到真实条目。
- hybrid 的向量路会给每个合格条目排名，所以 hybrid **总有结果**，排在后面的不一定相关；
  `bm25_rank: null` 表示该条没有任何关键词命中、只靠向量相似进来，要读原文再判断。
  `--mode bm25` 下关键词零命中返回空列表，这不代表编目里没有相关故障，可换 hybrid 或换说法再查。
- 编号 `INF-xxxx` / `TRN-xxxx` 不含分类语义。旧 Markdown 编号（`1.44`、`HW.01`）和旧分类（`cat1`、`KV9`、`NUM`）2026-10-26 起在本工具中退役：`lookup` 旧编号返回空，stderr 指向 `catalogs/<repo>/id_registry.tsv`（已合并的旧编号如 `1.70` 不在表里，用上游 `tools/catalog_tool.py find`）；`--category` 给旧分类返回空。上游条目 YAML 与正文里仍写着旧编号，读到时先换算，引用一律写新编号。精确查不到的编号不会模糊命中别的编号。
- `status: pending_audit` 的条目是每日扫描刚写入、尚未经次日自动审计的，引用时注明。
- `pattern: PAT-INF-0035` 是条目所属的**故障模式**（同一底层问题的一族）。编号带编目命名空间，
  `PAT-INF-` 与 `PAT-TRN-` 不可混。模式的 `members` 由 `var` 关系派生，**不是**人工策划的分类；
  模式自身的 `title` / `shared_mechanism` 在上游 `catalog/patterns/<id>.yaml`，RAG 不投影它们。
  模式只表示「同族」，**不等于已核实同机制**——深度 >1 的树隐含 var 可传递的假设，
  且 243 个模式（推理 190、训练 53，2026-10-26）里 9 个的共享机制仍是 `待定`。引用时不要据模式声称两条机制相同。
- 每条结果带 `summary`（`现象：…｜原因：…｜修复：…`），先用它判断相关性再决定打开哪条——
  字面撞词的干扰项（如「贪心解码」撞上正则「贪心匹配」）看摘要就能排除。摘要只用于展示，不参与排序。
  `修复：未记录` 只表示**编目没写**，不表示上游没修：2026-10-19 抽样 80 条，来源 issue 有 34%
  上游已有合入的关联 PR 而条目未记录。需要修复信息时去条目 `evidence` 里的链接确认，不要据此断言「无修复」。
- 每条结果带 `file`（条目 YAML）：需要完整上下文时直接用 Read 打开它，
  `original` 下是扫描写的完整原始说明；`title` 和 `cause` / `effect` 等结构化字段是从它抽取的摘要，不要只凭摘要下结论。
- 结果里 `neg: true` 的是**负结果**（rejected/blindspots/附录C/D）——
  它告诉你「这条路被否过」，不要当成可复用故障模式引用。

## 回答用户时的引用纪律

- 引用条目必须带 **编号 + snake_case 名 + file**，例如
  `TRN-0005 training_sdc_checkpoint_inherit`（catalogs/training/entries/TRN-0005.yaml）。
- 置信度照实标注（`verified` / `documented` / `speculative`），不要把
  `documented` 说成已复现。
- 跨仓库关联用 `related` 查，不要凭记忆猜指针。
- `related` 只表示存在编目关联，`link_kind: var` 是来源作者更强的变体断言，不能据此声称机制已核实相同；`INF-0647` 的该关系仍待复核。
- `entry_type: pointer` 不是独立故障，不得作为故障证据引用。
- `name_ambiguous: true` 时必须使用 repo + ID + name + file；不能只写
  snake name。当前同名的 `INF-0421` / `INF-0426` 是两条不同来源记录。
- `name_ambiguous` 只检查**同一编目内**的重名。跨库同名不会被标记，例如
  `training_sdc_checkpoint_inherit` 同时是 `INF-0006` 与 `TRN-0005`（同一机制的推理/训练两个视角），
  按名称 `lookup` 会返回两条。所以任何时候都要写明 repo + ID。

## 本仓库不做什么

- 不写进两个编目仓库（连 `data/` 也不放那边）；`catalogs/` 只是它们的只读快照，不在此手工编辑。
- 不缓存查询结果当知识。公开索引读取 `data/entries.jsonl`，私有组合读取 `profile show` 返回的 `index` 目录下的 `entries.jsonl`。
- 不把 `speculative` 条目当检测结论；检索到负结果要如实转告。

## 发布前检索质量门禁

```bash
cd /workspace/RAG/fault_review
python3 eval/run_eval.py --cases eval/cases.jsonl --check eval/baseline.json
python3 eval/run_eval.py --cases eval/indy_cases.jsonl --check eval/baseline_indy.json --per-case
```

两条命令分别检查 36 条人工核验 query 和 63 条独立盲测 query 的 Recall@5、Recall@10、MRR@10、nDCG@10 及 negative
slice。**bench 用聚合口径**：R@5/R@10 不得低于基线，MRR/nDCG 容差 0.02。

**indy 用逐条口径**（`--per-case`）：基线通过的 query 必须继续通过 R@5 与 R@10，任何一条掉出即 block；
排名在通过集内上下浮动不 block，但会写进报告的 `churn` 字段，每次发布需人工看一遍 `slipped` 列表。
两种口径都不看"聚合少 0.016"，因为 63 条上一条就是 1.6pp，聚合零容差在批量扩容下结构性不可通过
（2026-10-21 推理库 +46% 语料时实测：仅 2 条真失守，聚合却报 4 项回退）。

`eval/fix_list.json` 是逐条门禁的豁免名单，每条必须写 `kind`（缺了评测直接报错），只有两种：

- `weak_gold`：**基线时**单路检索（纯 BM25 / 纯 dense，按该题自己的过滤条件测）都进不了前 20，
  它的基线排名是 RRF 的偶然。必须附单路诊断证据。
- `accepted_regression`：新语料下**真的变差**、经用户确认接受的退化。必须写明前后单路名次、原因和移出条件，
  发布说明里点名。

禁止把真实退化登记成 `weak_gold`。判定要在基线索引上测（按 `baseline_indy.json` 生成时的快照重建，
数值须与基线完全一致），不能只比两个新快照。

标签来自源条目（一律写现行编号；写旧编号会被评测当作未知条目拒绝），不得按当前 top-k 反向生成。
旧题通过不代表新增、退役或修订条目语义正确；每次发布须补本次变更的定向检查。

网页版（`web/`，GitHub Pages）有自己的门禁与基线：推送 `catalogs/` 后 CI 构建站点并跑
`python3 web/eval/check_web.py`（同样的 bench 聚合 / indy 逐条规则，基线在 `web/eval/baselines/`），
失败则线上保持上一版。本地复现：`python3 web/build_site.py && python3 web/eval/check_web.py`，处理规则同上。
网页版没有重排，召回低于本 CLI；agent 检索一律用 CLI，不要用网页结果代替。

### 每日自动同步与异步工单处理（`data/pending_human.json`）

- Web BM25 仅对全文中已有且在标题或结构化原因（`cause_behavior`）出现的词增加一次词频，不改变文档长度、词表或 CLI 索引。
- Web 排序时，中英混合查询去重后仅有一个可检索的拉丁词元，且该词元为至少 3 个纯字母时（短缩写也参与计数），未命中该词的负结果段落词法分减半；无汉字查询中，显式大写缩写（≥3 字母）同时命中标题和倒排表时，每种缩写另加一次 IDF。仅影响 Web 词法排序及其混合融合。
- `rejected.md`、`blindspots.md` 通过解析后的正文比对新增/改写段，避免用位置编号跨版本归因。只对原文及原有分段均未变的末尾追加尝试恢复该文件旧版，整份追加算一次试排除，避免后文改号。须对应题改善、全部门禁通过且两种 Web 模式报告齐全。暂缓记录在回执和发布的 `SOURCES.txt` 注释，下次重试，不写 `NEG-*` 永久隔离或豁免。其他改写仅在熔断工单 `negative_candidates` 记录候选，不认定因果。
- 自动隔离只分析失败端、套件和检索模式。bench 对照对应固定基线逐题检查失败指标（含召回未变的排名下降），indy 只检查明确失守的题；不从 heldout、通过的模式或系统异常归因。最多独立试排除 3 个新增竞争项，每次只排除一个；必须该题指标改善且所有门禁通过才隔离，否则保留原始候选变更清单并熔断。工单 `evidence` 记录基线、试排除前后指标。bench 不适用逐题豁免；修复后经用户确认再 `unquarantine`。

Hermes `third` 每日 `03:30 UTC` 运行 `scripts/rag_auto_sync.py sync`：
- **第一档（低风险编目瑕疵）**：口语症状盲测未进 Top-10、疑似漏标 `var`/`cross` 或 `effect.objects` 因果逆序，自动写入 `/root/.hermes/profiles/third/cache/rag_feedback/{inference,training}_todo.jsonl` 交次日扫描任务回访自动闭环（单签名最多派发 1 次）。
- **第二/三档（需人工裁决）**：单条挤占门禁被自动隔离的新条目（`gate_quarantined_entry`）、疑似实质重复需确认 `merge`（`suspected_duplicate`）、滞留 ≥2 天的 `pending_audit`（`stuck_pending_audit`）以及非单条门禁熔断（`gate_circuit_break`），均持久化在 `data/pending_human.json`。用户在飞书或 CLI 要求处理挂起项时，先跑 `python3 scripts/rag_auto_sync.py status` 阅读单路排名证据与冲突详情，经用户确认后用 `python3 scripts/rag_auto_sync.py resolve` 执行，不得未经用户确认擅自执行 `approve_exemption`。


## 故障排查

- `index not built yet` → 先跑 `reindex`。
- 模型缺失 → `python3 scripts/download_model.py`（bge-m3 与精排模型，可只给一个名字）；访问不了 huggingface.co 时先
  `export HF_ENDPOINT=https://hf-mirror.com`。但若进程走了代理（如指向 mihomo 的 `HTTPS_PROXY=http://127.0.0.1:7890`），
  hf-mirror 会把请求 308 跳回 huggingface.co，hf 客户端随即报 "Local entry not found"。此时二选一（2026-10-22 均实测可用）：
  把 `hf-mirror.com` 加进 `NO_PROXY`/`no_proxy` 直连镜像；或去掉 `HF_ENDPOINT`，经代理直连 huggingface.co。
- `reindex` 报 `No module named 'yaml'` → `pip install -r requirements.txt`（读条目 YAML 需要 PyYAML）。
- 明知编号却查不到 → 对照 `catalogs/SOURCES.txt` 与 `stats`：上游当天新写的条目要等下次手动同步；`git pull` 后还要 `reindex`。
- 编目真源仓库搬家了 → 给 `scripts/sync_catalogs.sh` 设 `FAULT_RAG_SRC_INFERENCE_REPO` / `FAULT_RAG_SRC_TRAINING_REPO`（仓库根目录）环境变量（或改脚本默认值）后重跑。
