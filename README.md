# fault-rag

**在线网页版（GitHub Pages）**：<https://rinshannkaihou.github.io/fault_review/>（浏览器端检索与浏览 · [生命周期图谱](https://rinshannkaihou.github.io/fault_review/#view=map) · 说明见 [web/README.md](web/README.md)）

<picture>
  <source media="(prefers-color-scheme: dark)" type="image/avif" srcset="docs/media/daily-loop-dark.avif">
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/daily-loop-dark.webp">
  <source type="image/avif" srcset="docs/media/daily-loop-light.avif">
  <img src="docs/media/daily-loop-light.webp" alt="故障模式库每日自主增长 Loop：推理 / 训练两库每夜扫描 → 02:00 盲审定稿 → 03:30 隔离门禁同步与分级返工闭环" width="900">
</picture>

<sub>推理与训练两个编目每夜自动扫描、02:00 UTC 盲审定稿，03:30 UTC 经四道质量门禁隔离同步与 Tier-1 返工闭环自动发布。</sub>

推理与训练两个静默故障编目的检索工具：

- **`fault-rag`**（命令行主体）：输入症状、机制或编号，用 BM25 与 `BAAI/bge-m3` 向量混合召回，再由 `BAAI/bge-reranker-v2-m3` 交叉编码器重排前 30 名；输出 JSON，供人或 agent 通过 Bash 调用。
- **[`web/`](web/README.md)**（[GitHub Pages 网页版](https://rinshannkaihou.github.io/fault_review/)）：纯前端静态检索站，在浏览器里运行 BM25 关键词与可选 `multilingual-e5-small` 语义检索，并提供[生命周期图谱](https://rinshannkaihou.github.io/fault_review/#view=map)。可以按现象查故障，沿单条记录的关系核对原文，或把选中的案例带回检索。见[图谱与抽取流程](docs/lifecycle-graph/README.md)。

检索结果**只供参考**，用于提出假设、寻找相似先例；下结论或引用前须打开条目 YAML 核对 `original` 原文（见[引用纪律](#引用纪律)与 [AGENTS.md](AGENTS.md)）。当前快照对应的上游提交与实时条目分布见 [`catalogs/SOURCES.txt`](catalogs/SOURCES.txt) 和 `./fault-rag stats`。

**需要接入其他故障库时**，可以在仓库外独立整理和审核每个来源，再用 profile 组合检索。详见[目录结构、导入流程与更新回滚](docs/catalog-composition.md)。默认的公开索引、上游同步和 GitHub Pages 只读取两个公开编目。

## 快速开始

```bash
git clone https://github.com/RinshannKaihou/fault_review.git
cd fault_review

python3 -m venv "$HOME/fault-rag-venv"      # 已有满足 requirements.txt 的环境可跳过这两行
source "$HOME/fault-rag-venv/bin/activate"
python -m pip install -r requirements.txt
python scripts/download_model.py             # 下载 bge-m3 与 bge-reranker-v2-m3（各约 2.2 GB）到 models/
./fault-rag reindex --full                   # 首次从 catalogs/ 构建索引
./fault-rag stats                            # 确认索引条数
```

无法直连 PyPI 或 Hugging Face 时，可用 `pip install -i <镜像地址>` 安装依赖，下载模型前设置 `export HF_ENDPOINT=https://hf-mirror.com`。检索只需 CPU。

### 精简安装（无 torch，约 0.5 GB 依赖）

不想装 4.8 GB 的 torch 栈时，可用 ONNX Runtime 后端（向量与重排分数和 torch 后端逐位等价，见 [docs/perf-2026-11-03-onnx-backend.md](docs/perf-2026-11-03-onnx-backend.md)）：

```bash
python -m pip install onnxruntime tokenizers "numpy>=1.24" "jieba>=0.42" "pyyaml>=6" tqdm "huggingface_hub>=1.24"
python scripts/download_model.py bge-m3-onnx bge-reranker-v2-m3-onnx
./fault-rag reindex --full
```

未安装 torch 时自动选 ONNX，也可用 `FAULT_RAG_BACKEND=onnx|torch` 显式指定。若只需词法检索（`--mode bm25`、`lookup`、`related`、`stats`），无需下载模型：安装 `numpy`、`jieba`、`pyyaml` 后运行 `./fault-rag reindex --lexical` 即可（后续补好模型再跑普通 `reindex` 即可补齐向量）。

## 组合私有编目

`fault-rag` 是命令行入口，`fault_rag/` 是 Python 实现，`~/.fault-rag/` 是机器上的私有数据目录。可用 `FAULT_RAG_HOME` 指向仓库外的私有卷。每个来源单独发布，组合顺序不影响最终锁文件和条目。新增来源无需新建 Git 分支。

下面假设已有一个审核过的发布目录，路径保存在 `$PACK`。原始 CSV、JSON、JSONL、Markdown、文本及 PDF 先走 [source 准备与审核流程](docs/catalog-composition.md#prepare-one-source)。

```bash
./fault-rag profile init --name team --lexical
./fault-rag profile add --from team --pack "$PACK"
./fault-rag profile build --lock team --check
./fault-rag profile activate --name team
./fault-rag --profile team stats
./fault-rag --profile team search "worker restart" --mode bm25
./fault-rag --profile public stats
```

已有组合可用 `profile add --from team --out pilot --pack "$NEXT_PACK"` 派生新组合，构建、检查和激活后才会切换读者。不同来源可能复用编号，精确查询及引用请带上 `repo/id`。仅对有权读取全部所选来源的用户提供该组合。

## 查询

`fault-rag` 会自动切换到仓库根目录，可从任意工作目录调用，查询命令 stdout 一律为 JSON：

```bash
./fault-rag search "loss spike 但无 NaN" --topk 5
./fault-rag search "GRPO advantage std zero" --repo training --category RL训练回路
./fault-rag lookup INF-0044
./fault-rag related TRN-0005 --depth 1
./fault-rag stats
```

| 命令 | 用途与主要选项 |
|---|---|
| `search "<描述>"` | `--topk N`（默认 8）；`--mode hybrid\|dense\|bm25`（默认 hybrid）；`--no-rerank` 跳过交叉编码器重排 |
| | 过滤：`--repo inference\|training`；`--category <原因子系统或 neg_*>`（可选值见 `stats`）；`--pattern PAT-INF-xxxx`；`--confidence verified\|documented\|speculative`；`--no-neg`；`--include-pointers`；`--full` |
| `lookup <编号或名称>` | 依次精确匹配编号、名称或别名；非编号形式的查询再按名称子串匹配（最多 10 条）。查不到的编号返回空，不会模糊命中其他编号 |
| `related <编号或名称> --depth N` | 沿编目关联（`var` / `cross` / `mentions`）返回关联条目 |
| `stats` / `taxonomy` | 按编目、分类、置信度、类型、状态的统计计数及同名冲突；`taxonomy` 只列分类计数 |
| `reindex [--full \| --lexical]` | 从 `catalogs/` 增量重建索引；`--full` 全量重算向量；`--lexical` 仅构建词法索引 |

### 引用纪律

完整字段语义与 agent 调用规范见 [AGENTS.md](AGENTS.md)，核心红线如下：

- **写全库 + 编号 + 名称 + 文件路径**，如 `TRN-0005 training_sdc_checkpoint_inherit`（`catalogs/training/entries/TRN-0005.yaml`）；跨库或库内可能重名（`name_ambiguous: true`），不能只写名称。
- **读原文再下结论**：结果中的 `summary` 与 YAML 顶层结构化字段均为抽取摘要，引用前须打开 `file` 核对 `original` 原始记录；`修复：未记录` 只代表编目未写，需查 `evidence` 链接确认上游 PR。
- **区分条目性质与置信度**：`documented` 只代表有来源记录（不等于 `verified` 已复现），`speculative` 不能当结论，`status: pending_audit` 需注明待审计；`neg: true` 是被否过的负结果，`entry_type: pointer` 是跳转指针（默认不参与 `search`）；`pattern` 与 `related` 仅作同族导航，不代表机制已核实相同。

## 检索与数据同步

- **检索管线**：BM25（jieba 中文分词 + 代码正则切词）与 `bge-m3` 稠密向量用 RRF 融合，取前 30 名交 `bge-reranker-v2-m3` 交叉编码器重排后与混合名次二次 RRF。索引字段取舍与评测消融依据见 [eval/ACCEPTANCE.md](eval/ACCEPTANCE.md)。
- **数据流与同步**：编目真源位于上游 `inference_error_review` 与 `training_error_review`，本仓库只读 `catalogs/` 快照（含 `entries/*.yaml`、负结果文档与记录上游提交的 `SOURCES.txt`）。每日上游审计定稿后，`scripts/rag_auto_sync.py sync` 在隔离工作树中经质量门禁自动同步已转正条目（维护者也可手动运行 `scripts/sync_catalogs.sh`）。`git pull` 拉取新快照后，需在本机运行 `./fault-rag reindex` 更新本地 `data/` 索引。

## 评测门禁与网页版

```bash
python3 -m unittest discover -s tests -q     # 单元测试
bash tests/smoke.sh                          # CLI 冒烟测试
python3 eval/run_eval.py --cases eval/cases.jsonl      --check eval/baseline.json
python3 eval/run_eval.py --cases eval/indy_cases.jsonl --check eval/baseline_indy.json --per-case
```

评测分 36 条人工核验题（聚合口径）与 63 条独立盲测题（`--per-case` 逐条口径），门槛、豁免名单（`eval/fix_list.json`）与历次验收记录见 [eval/README.md](eval/README.md) 和 [eval/ACCEPTANCE.md](eval/ACCEPTANCE.md)。

网页版（<https://rinshannkaihou.github.io/fault_review/>）在 `main` 快照或相关代码更新后由 `.github/workflows/pages.yml` 自动构建，通过网页门禁（`python3 web/eval/check_web.py`）后发布。设计取舍与本地构建方式见 [web/README.md](web/README.md)。

## 目录结构

```text
fault-rag        CLI 入口（切到仓库根目录后运行 python3 -m fault_rag）
fault_rag/       快照解析、来源导入、组合构建、BM25 与 bge-m3 索引、混合检索与重排
catalogs/        上游两个编目的只读提交快照与 SOURCES.txt
topology/        生命周期图谱、证据校验、增量抽取和词表对齐体检（见 topology/README.md）
web/             GitHub Pages 纯前端检索与生命周期图谱站点（见 web/README.md）
scripts/         rag_auto_sync.py（自动门禁同步）、sync_catalogs.sh、download_model.py
eval/            评测集、基线、run_eval.py 与验收记录（见 eval/README.md）
tests/           单元测试与 CLI 冒烟测试
normalize/       2026-10 编目 YAML 结构化迁移脚本与溯源报告（见 normalize/README.md）
docs/            后端性能报告与 README 顶部每日 Loop 动图及生成脚本（docs/media/）
.github/         pages.yml：构建网页版、运行网页门禁并部署 GitHub Pages
AGENTS.md        面向 agent 的完整调用约定、门禁细则与异步工单处理规范
data/  models/   本机索引与模型缓存（已被 gitignore）
```

## 排错

- 提示 `index not built yet` 或 `git pull` 后结果未变：运行 `./fault-rag reindex`。
- 模型下载失败：运行 `python scripts/download_model.py`；设了 `HF_ENDPOINT=https://hf-mirror.com` 且本机开了代理时，需将 `hf-mirror.com` 加入 `NO_PROXY`（否则 308 跳转会报错），或去掉 `HF_ENDPOINT` 直接走代理。
- 查不到已知编号：先核对 `catalogs/SOURCES.txt` 与 `./fault-rag stats`；若手里是已于 2026-10-26 退役的旧 Markdown 编号（如 `1.44`、`HW.01`），在 `catalogs/<repo>/id_registry.tsv` 换算为 `INF-`/`TRN-` 新编号（已合并的旧编号用上游 `tools/catalog_tool.py find <旧编号>` 查询）。

## 许可证

Copyright 2026 RinshannKaihou。本仓库按 [Apache License 2.0](LICENSE) 发布，以下几项除外：

- `web/src/fonts/` 里的 Barlow 字体是第三方作品，按 SIL Open Font License 1.1 授权，见 [OFL.txt](web/src/fonts/OFL.txt)。
- `catalogs/` 条目中摘录的 issue、PR 等来源原文，版权归原作者；来源链接记在各条目的 `evidence` 里。
- 网页版随站点分发 transformers.js 与 ONNX Runtime 等第三方组件，它们按各自许可证授权；许可文本在 [web/src/licenses/](web/src/licenses/README.txt)，随站点一起发布。
