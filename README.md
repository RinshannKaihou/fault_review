# fault-rag

**在线网页版（GitHub Pages）**：<https://rinshannkaihou.github.io/fault_review/>（浏览器端检索与浏览 · [生命周期因果图](https://rinshannkaihou.github.io/fault_review/#view=map) · 说明见[网页版](#网页版)）

<picture>
  <source media="(prefers-color-scheme: dark)" type="image/avif" srcset="docs/media/daily-loop-dark.avif">
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/daily-loop-dark.webp">
  <source type="image/avif" srcset="docs/media/daily-loop-light.avif">
  <img src="docs/media/daily-loop-light.webp" alt="故障模式库每日自主增长 Loop：推理 / 训练两库每夜扫描 → 记录 → 审计 → 合入，人只在发布前拍板" width="900">
</picture>

<sub>两个编目每夜自动扫描、记录、审计与合入（`daily_scan.prompt.md` · `daily_audit.sh`），检索库的快照同步须经人工审查。动图由 [`docs/media/build_daily_loop.py`](docs/media/build_daily_loop.py) 生成配置、[`render_daily_loop.py`](docs/media/render_daily_loop.py) 按 2 倍像素渲染，节奏为示意。</sub>

推理 / 训练两个故障编目的命令行与网页检索工具，以及把这两个编目迁移成结构化 YAML 时留下的工具与记录。

- **`fault-rag`**（主体）：输入症状、机制或编号，从两个编目里找相似故障。BM25 与 `BAAI/bge-m3` 向量混合检索，再用 `BAAI/bge-reranker-v2-m3` 交叉编码器重排，中英混排都能查；输出 JSON，供人或 agent 通过 Bash 调用。
- **`web/`**（[GitHub Pages 网页版](https://rinshannkaihou.github.io/fault_review/)）：纯前端静态检索站，在浏览器里运行 BM25 关键词与可选 `multilingual-e5-small` 语义检索，并提供[生命周期因果图](https://rinshannkaihou.github.io/fault_review/#view=map)按异常模块倒推候选根因；无交叉编码器重排，需要最高召回时用命令行版（详见 [web/README.md](web/README.md)）。
- **`normalize/`**：2026-10 编目结构化迁移的流水线、网关模型审计、每日扫描切换手册，以及后续批量任务（如 NPU 历史存量回扫）的方案与脚本。

检索结果**只供参考**，用于提出假设、寻找相似先例，不能直接当结论。引用前要打开条目原文核对（见[引用纪律](#引用纪律)）。

当前快照（2026-10-26）含 **2,638 条**已审计故障条目（推理 2,187、训练 451），其中 **619 条**来自 2026-10-20/21 的 NPU 存量回填。仓库、硬件、来源的覆盖明细见 [1022 故障条目快照](#1022-故障条目快照)（按 10-22 的 2,481 条统计）。

## 数据流

编目的真源不在本仓库。两个上游仓库每天由扫描任务写入新条目，本仓库只读取它们的快照：

```text
上游真源   inference_error_review/catalog/entries/INF-*.yaml
          training_error_review/catalog/entries/TRN-*.yaml
   │      每日扫描写入（status: pending_audit），次日 02:00 UTC 网关审计后定稿
   ▼
scripts/sync_catalogs.sh   维护者审查后手动运行：复制快照 → reindex → 两道评测门禁
   ▼
catalogs/                  已提交的快照；catalogs/SOURCES.txt 记录对应的上游提交与条目数
   ▼      ./fault-rag reindex
data/、models/               本机索引与模型（bge-m3、bge-reranker-v2-m3，或对应的 *-onnx 精简版），不入 Git
   ▼
./fault-rag search | lookup | related
```

因此：上游当天新写的条目，要等下一次手动同步后才查得到；`git pull` 拿到新快照后，还要在本机运行 `reindex`，索引才会更新。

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

不想装 4.8 GB 的 torch 栈时，用 ONNX Runtime 后端（向量与重排分数和 torch 后端逐位一致，见
[docs/perf-2026-11-03-onnx-backend.md](docs/perf-2026-11-03-onnx-backend.md)）：

```bash
python -m pip install onnxruntime tokenizers "numpy>=1.24" "jieba>=0.42" "pyyaml>=6" tqdm "huggingface_hub>=1.24"
python scripts/download_model.py bge-m3-onnx bge-reranker-v2-m3-onnx
./fault-rag reindex --full
```

没有 torch 时后端自动选 ONNX；也可用 `FAULT_RAG_BACKEND=onnx|torch` 显式指定（默认 `auto`：
两者都装了用 torch）。只需词法检索（`--mode bm25`、`lookup`、`related`、`stats`）时同样不用下载模型：
`pip install "numpy>=1.24" "jieba>=0.42" "pyyaml>=6"` 后运行 `./fault-rag reindex --lexical`，
只构建 `entries.jsonl` + `bm25.pkl`（不出向量）；以后要用稠密/混合检索，再按上面任一后端装好模型跑一次
普通 `reindex` 补上向量即可。

## 查询

`fault-rag` 会自己切换到仓库根目录，所以从任意目录用绝对路径调用都可以。

```bash
# 按症状/机制检索（默认 hybrid，返回 8 条）
./fault-rag search "loss spike 但无 NaN" --topk 5

# 限定编目与原因子系统（可选值见 stats 的 by_category）
./fault-rag search "GRPO advantage std zero" --repo training --category RL训练回路

# 按编号或名称取完整条目
./fault-rag lookup INF-0044
./fault-rag lookup training_sdc_checkpoint_inherit   # 两库同名，返回 INF-0006 与 TRN-0005 两条

# 沿编目里的关联走一层
./fault-rag related TRN-0005 --depth 1

# 索引统计与分类
./fault-rag stats
./fault-rag taxonomy
```

| 命令 | 用途与选项 |
|---|---|
| `search "<描述>"` | `--topk N`（默认 8）；`--mode hybrid\|dense\|bm25`（默认 hybrid） |
| | 过滤：`--repo inference\|training`；`--category <原因子系统或负结果类型>`（如 `KV缓存`、`neg_rejected`，可选值见 `stats`）；`--confidence verified\|documented\|speculative` |
| | `--no-neg` 排除负结果；`--include-pointers` 让指针条目参加检索；`--full` 附带条目全部字段 |
| `lookup <编号或名称>` | 依次精确匹配编号、名称或别名；不是编号形式的查询再按名称子串匹配（最多 10 条）。**编号形式的查询查不到时返回空，不会模糊命中别的编号** |
| `related <编号或名称> --depth N` | 返回关联条目（不含自身），每条带 `link_kind` |
| `stats` / `taxonomy` | 索引按库、分类、置信度、类型、状态的计数，以及同名冲突；`taxonomy` 只列分类计数 |
| `reindex [--full]` | 从 `catalogs/` 重建索引；默认只为文本变化的条目重算向量，`--full` 全部重算 |

查询命令的 stdout 一律是 JSON，错误信息在 stderr；`reindex` 另外打印构建进度。

旧 Markdown 编号（`1.44`、`HW.01`）和旧分类（`cat1`、`KV9`、`NUM`）已于 2026-10-26 在本工具中退役，不再作为输入、输出、过滤条件或检索文本：`lookup 1.44` 返回空，stderr 提示去 `catalogs/<repo>/id_registry.tsv` 换算；`--category cat1` 返回空，stderr 说明可选值。

## 结果怎么读

`search` 的单条结果如下（节选自 `./fault-rag search "topk single core ignores indices_tensor" --mode bm25 --repo inference`；排名会随编目更新而变化）：

```json
{
  "rank": 1,
  "dense_rank": null,
  "bm25_rank": 0,
  "id": "INF-0044",
  "name": "ttmetal_topk_singlecore_ignores_indices_tensor",
  "title": "ttnn.topk 单核路径忽略传入的 indices_tensor",
  "repo": "inference",
  "category": "算子/内核",
  "confidence": "documented",
  "status": "active",
  "neg": false,
  "entry_type": "fault",
  "file": "/…/catalogs/inference/entries/INF-0044.yaml",
  "links": []
}
```

- `id`：编号 `INF-xxxx` / `TRN-xxxx`，只表示分配顺序，不含分类含义。
- `category`：原因子系统（条目里第一个 `cause.objects[].subsystem`）。
- `dense_rank` / `bm25_rank`：两路检索各自的名次（从 0 起；`null` 表示这一路没有召回该条）。
- `file`：条目 YAML。主要字段有 `title`、`kind`、`status`、`cause`（原因对象与行为）、`effect`（影响对象、详情、可见性）、`mitigation`（检测与修复，多数仍为 `待定`）、`labels`（置信度、阶段等）、`evidence`（来源链接）、`relations`（`var` / `cross`）、`original`（扫描写下的原始叙述）、`migration`（迁移与审计记录）。结构化字段是从 `original` 抽取的摘要，下结论前请读 `original`。

### 引用纪律

- 写全 **库 + 编号 + 名称 + file**，例如：`TRN-0005 training_sdc_checkpoint_inherit`（`catalogs/training/entries/TRN-0005.yaml`）。只写名称不够：`name_ambiguous: true` 表示同一编目内有同名条目，`same_name_ids` 列出全部同名编号；跨库同名（如上面的 `INF-0006` / `TRN-0005`）不会被标记。
- 置信度照实写：`documented` 不等于已复现，`speculative` 不能当结论。
- `status: pending_audit`：每日扫描刚写入、还没经过次日审计的条目，引用时要注明。
- `neg: true`：负结果，来自训练编目的 `rejected.md`、`blindspots.md` 和推理 Markdown 编目的附录 C/D。它表示“这条路被否过”，不是可复用的故障案例。
- `entry_type: pointer`：指向其他记录的说明，不是独立故障。默认不参加 `search`，`lookup` 仍能读到。
- `related` 只用于导航。`link_kind` 分三种：`var`（编目作者断言的变体，最强）、`cross`（显式交叉引用，常见于训推两库之间）、`mentions`（正文提到了对方编号；迁移条目和负结果的正文仍按旧编号书写，建索引时按快照里的 `legacy_ids` 换算成新编号，切换后写入的条目不换算）。即使是 `var`，也不能仅凭这条关联断定两个故障机制相同。

## 检索方式

- **BM25**：中文用 jieba 分词，代码与英文用正则切词。索引文本包括编号、名称、原因子系统、标题，以及叙述字段（机制、行为、签名、触发面、复现、来源、回访记录）。
- **向量**：`bge-m3` 只编码叙述原文（名称、原因子系统、机制、行为、签名、触发面）。
- **重排**：hybrid 取融合后前 30 名，交给 `bge-reranker-v2-m3` 把查询和条目（标题、现象、叙述原文）放在一起读、重新打分，最终名次是混合名次与重排名次的 RRF。只按重排分数排会把只共享表面现象（如"乱码"）的条目顶到具体机制之前，所以保留混合名次。进程内隐藏 GPU，避免 CUDA 驱动探测白耗 3 秒。冷启动延迟取决于硬件与后端（重排前向是大头）：上游 2×48 核机 torch 后端约 11 秒（查询向量与重排用 bf16，CPU 原生支持时自动启用），18 核笔记本 ONNX 后端实测 7.8 秒 / torch 12.9 秒，`--no-rerank` 约 1–6 秒。两个后端逐位等价（见 [docs/perf-2026-11-03-onnx-backend.md](docs/perf-2026-11-03-onnx-backend.md)）；重排依据见 [eval/ACCEPTANCE.md](eval/ACCEPTANCE.md) 2026-10-22。
- **融合**：hybrid 模式用 RRF 合并两路名次。向量路会给每个合格条目排名，所以 hybrid 总有结果；`--mode bm25` 时如果没有任何关键词命中，会返回空列表。空列表不代表编目里没有相关故障，可以换 hybrid 或换个说法再查。

`cause`、`effect` 等结构化字段刻意**没有**加进向量文本，也没有整批加进 BM25。在 63 条独立集上实测：加进向量文本后，向量偏向机制措辞，离用户的症状描述更远（R@10 0.984 → 0.968）；加进 BM25 后，主题相近的条目反超正确条目（R@5 0.952 → 0.937）。详见 [eval/ACCEPTANCE.md](eval/ACCEPTANCE.md)，以及 `fault_rag/parse.py:embed_text`、`fault_rag/index.py:bm25_text` 的注释。

## 快照与同步

| 路径 | 内容 |
|---|---|
| `catalogs/{inference,training}/entries/*.yaml` | 两个编目的结构化条目，每条一个 YAML（字段规范见上游 `catalog/SCHEMA.md`） |
| `catalogs/*/id_registry.tsv` | 上游编号登记表，含旧编号对照；RAG 不读，留作旧编号的人工换算 |
| `catalogs/inference/FAULT_MASTER_REFERENCE.zh.md` | 已冻结的推理 Markdown 编目，只取附录 C/D 作负结果 |
| `catalogs/training/rejected.md`、`blindspots.md` | 训练编目的拒录证据与盲区，作负结果 |
| `catalogs/SOURCES.txt` | 本次快照对应的上游提交与条目数 |

快照由维护者手动发布：

1. 先在隔离副本里运行 `scripts/sync_catalogs.sh`，并对本次新增、修订、退役的条目做定向检查（评测门禁只能发现已有查询的退步，覆盖不到新条目）。
2. 确认没有人在使用时，在正式仓库重跑，核对无误后提交并推送 `catalogs/`。

`sync_catalogs.sh` 依次复制快照、重建索引、运行两道评测门禁。它**不是原子操作**：中途失败时，`catalogs/` 和索引可能已经改了。它也不会自己提交 Git，所以不要挂在每日扫描后面无人值守运行。上游仓库换了位置时，用 `FAULT_RAG_SRC_INFERENCE_REPO` / `FAULT_RAG_SRC_TRAINING_REPO` 指定新的仓库根目录。

## 1022 故障条目快照

2026-10-22 发布的快照：推理 `e9b7871`（2,117 条）、训练 `2671871`（364 条），合计 **2,481 条**，全部 `status: active`、`pending_audit: 0`。

上游 23:00 扫描当天新写的 20 条（`INF-2098..2117`）已在 02:00 审计定稿后单独增量同步进来，因此本快照与上游 `e9b7871` 完全一致。

### 仓库覆盖

按每条的主来源链接（`evidence[0].url`）聚合，同一仓库的多条 issue 各计一次；`(无 issue 链接)` 是 Markdown 时代迁移过来、没有可回溯外链的历史条目。

| 来源仓库 | 条目 |
|---|---|
| `vllm-project/vllm` | 556 |
| `tenstorrent/tt-metal` | 289 |
| `sgl-project/sglang` | 263 |
| `(无 issue 链接)` | 197 |
| `vllm-project/vllm-ascend` | 180 |
| `cann/ops-nn` | 102 |
| `Ascend/pytorch` | 75 |
| `cann/ops-transformer` | 72 |
| `NVIDIA/Megatron-LM` | 61 |
| `NVIDIA/TensorRT-LLM` | 56 |
| `huggingface/transformers` | 50 |
| `mindspore/mindspore` | 49 |
| `huggingface/trl` | 44 |
| `deepspeedai/DeepSpeed` | 41 |
| `cann/ops-math` | 40 |
| 其余 40 个来源 | 406 |

### 来源平台

| 平台 | 条目 | 占比 |
|---|---|---|
| GitHub | 1,740 | 70.1% |
| GitCode | 542 | 21.8% |
| AtomGit | 2 | 0.1% |
| 无外链（历史迁移条目） | 197 | 7.9% |

### 硬件覆盖

条目 schema **没有硬件字段**，下表是按标题、`trigger_note`（10-23 已取消，是 `original.trigger_surface` 的复述；复算请改用后者）、`mechanism`、`behavior`、`source` 里出现的代号做的文本统计，**可多重计数**（一条同时提到 A3 与 910C 会各计一次），只能当覆盖面的粗略估计：

| 硬件 | 提及条目 |
|---|---|
| 910B（含 B2/B3/B4） | 211 |
| A3 | 88 |
| 950 / 950PR | 59 |
| A2 | 59 |
| 310P / 300I Duo | 13 |
| 910C | 12 |
| Ascend / Atlas / CANN（未指明代际） | 730 |
| tt-metal（Tenstorrent，非 Ascend） | 292 |
| NVIDIA / CUDA / ROCm | 534 |
| 文本里未提任何硬件 | **995（40.1%）** |

各行的口径是"文本里出现过该代号"，彼此**重叠**（一条同时写 A3 与 CANN 会两行都计），所以不能相加。**40% 的条目说不清跑在什么硬件上**，这是当前编目的真实短板——需要硬件信息时读 `original.trigger_surface` 与 `source`，不要按分类猜。

### 原因与影响分布

| 原因子系统 | 条目 | | 影响可见性 | 条目 |
|---|---|---|---|---|
| 算子/内核 | 625 | | 静默错误 | 1,607 |
| KV缓存 | 348 | | 报错 | 241 |
| 量化 | 197 | | 质量退化 | 226 |
| 解码/采样 | 149 | | 数值异常 | 137 |
| 编译器 | 145 | | 性能退化 | 102 |
| 运行时/执行 | 141 | | 不可复现 | 101 |
| 调度/服务 | 88 | | 挂起 | 62 |
| 观测/评测 | 88 | | 待定 | 5 |

置信度：`verified` 612、`documented` 1,850、`speculative` 18、待定 1。`documented` 只表示"有来源记录"，不等于已复现。

### 补齐的 NPU 存量

2026-10-20/21 做了一次历史存量回扫，来源是 22 个仓库在 `2026-10-07` 之前创建的 issue：

| 阶段 | 数量 |
|---|---|
| 索引到的 pre-cutoff issue | 42,002 |
| 关键词命中 / 强命中 | 34,848 / 16,896 |
| 逐条读正文并判定的候选 | 2,317（100% 覆盖，台账可查） |
| 判为硬报错（`fail_loud`）未收录 | 62.1%（1,440 条） |
| **写成条目** | **619**（推理 582、训练 37） |
| 来源 issue | 619 个（GitCode 437、GitHub 182），跨 23 个仓库 |

619 条全部经过多模型评审与逐条证据核对，`pending_audit: 0`。评审阵容当天换过一次：早期是 3 个基础评审 + 4 个面板模型，10-21 下午起改为 `glm-5.3-flash` / `deepseek-v4.1-flash` / `qwen3.8-flash` 基础评 + `kimi-k3` / `glm-5.3` / `qwen3.8-max` 面板；另有 27 个"改写后未过复核"的字段由 Opus 5.5 独立复核，15 条重写。未收录的候选不是"没有故障"，而是缺可落地机制、纯报错、纯性能或文档类。

回填条目的仓库分布：

| 仓库 | 回填条目 | | 仓库 | 回填条目 |
|---|---|---|---|---|
| `vllm-project/vllm-ascend` | 166 | | `cann/ge` | 22 |
| `cann/ops-nn` | 68 | | `mindspore/mindformers` | 20 |
| `Ascend/pytorch` | 62 | | `Ascend/msprobe` | 19 |
| `cann/ops-transformer` | 55 | | `Ascend/torchair` | 15 |
| `mindspore/mindspore` | 49 | | `Ascend/op-plugin` | 15 |
| `cann/ops-math` | 28 | | `Ascend/msmodelslim` | 12 |
| `Ascend/MindSpeed-LLM` | 26 | | `triton-lang/triton-ascend` | 12 |
| | | | 其余 9 个仓库 | 50 |

### 复算这些数字

上面的计数都来自快照文件本身，没有外部台账。复算示例：

```bash
cd /workspace/RAG/fault_review
python3 - <<'PY'
import glob, re, yaml, collections
url = re.compile(r"https?://(?:github|gitcode)\.com/([^/]+/[^/]+)/(?:issues|pull)/\d+")
rows = [yaml.safe_load(open(p)) for p in glob.glob("catalogs/*/entries/*.yaml")]
print(len(rows), collections.Counter(
    (url.search(d["evidence"][0]["url"]).group(1) if d.get("evidence") and url.search(d["evidence"][0]["url"]) else "(no link)")
    for d in rows).most_common(5))
PY
```

硬件那一节是文本正则统计，换一套代号写法会得到略有出入的数字；引用时说明是"提及量"而非"条目归属"。

## 评测门禁与测试

```bash
python3 -m unittest discover -s tests -q     # 单元测试
bash tests/smoke.sh                          # CLI 冒烟测试
python3 eval/run_eval.py --cases eval/cases.jsonl      --check eval/baseline.json
python3 eval/run_eval.py --cases eval/indy_cases.jsonl --check eval/baseline_indy.json --per-case
```

两个评测集：`cases.jsonl` 是 36 条按来源核验的查询；`indy_cases.jsonl` 是 63 条独立盲测查询，由只读过源条目的独立生成者编写，2026-10-14 起纳入门禁。

**bench 用聚合口径**：Recall@5 / Recall@10 不得低于基线，MRR@10 / nDCG@10 最多下降 0.02，另有绝对下限与负结果分片门槛。

**indy 用逐条口径**（`--per-case`）：基线通过的 query 必须继续通过 R@5 与 R@10，任意一条掉出即 block；通过集内的名次浮动不 block，但写进报告的 `churn` 字段，发布前要人工看一遍 `slipped` 列表。聚合口径在批量扩容下结构性不可通过——63 条上一条就是 1.6pp，语料 +46% 时只有 2 条真失守，聚合却报 4 项回退。`eval/fix_list.json` 是豁免名单，每条必须标 `kind`：`weak_gold`（基线时纯 BM25 / 纯 dense 都进不了前 20，附单路诊断证据）或 `accepted_regression`（真实退化，经用户确认接受，写明原因与移出条件）；真实退化不得记成 `weak_gold`。标注一律写现行编号（`INF-`/`TRN-`/`NEG-`），写旧编号会被评测当作未知条目直接拒绝。

检索结果只供参考，用户关心的是正确条目能否出现在浏览窗口内，所以 Recall@5/@10 是硬指标，MRR 等排序指标只作参考。通过门禁**不代表**新增、修订或退役的条目语义正确。字段说明、门槛和基线更新流程见 [eval/README.md](eval/README.md)，历次验收记录见 [eval/ACCEPTANCE.md](eval/ACCEPTANCE.md)。

## normalize/：编目结构化工作区

2026-10，两个编目从自由格式 Markdown 改成每条一个 YAML 的 FMEA 式结构（原因对象 / 行为 → 影响对象 / 详情 → 改进措施），编号改为不含分类含义的新编号。迁移成品已部署到两个上游仓库，上游从 2026-10-13 起直接写 YAML。`normalize/` 现在保存这次迁移的工具与记录，以及后续批量任务的方案。

| 日期 | 里程碑 | 记录 |
|---|---|---|
| 10-12 | 1607 条 Markdown 条目转为 YAML：机械转换，Claude 抽取结构化字段，再由多个网关模型交叉审计（审计不用 Claude） | [normalize/README.md](normalize/README.md)、`run/REPORT.md`、`audit/REPORT.md` |
| 10-13 | 每日扫描写 YAML 的离线试点：glm-5.3 输出 JSON，脚本转成 YAML 并校验 | `scan_pilot/REPORT*.md` |
| 10-13 | 上游切换：Markdown 冻结，每日扫描通过 `tools/catalog_tool.py` 写 YAML，新增 02:00 UTC 每日审计 | [normalize/cutover/CUTOVER.md](normalize/cutover/CUTOVER.md)（含回滚材料） |
| 10-13 | 本仓库改读 YAML 快照，两道门禁的 Recall 均未下降 | [eval/ACCEPTANCE.md](eval/ACCEPTANCE.md) |
| 10-20/21 | NPU 历史存量回扫：索引 22 仓、42,002 条 pre-cutoff issue，逐条判定 2,317 条候选，写入 619 条条目（推理 582、训练 37） | [1022 故障条目快照](#1022-故障条目快照) |
| 10-21/22 | 评审阵容换为 3 个 flash 基础评 + 3 个强模型面板；27 个"改写后未过复核"的字段由 Opus 5.5 独立复核，15 条重写（其中 5 条模型的措辞也不合格，手工修正） | 见下方门禁与 `eval/fix_list.json` |
| 10-22 | 快照发布 2,097 + 364 条；indy 门禁改为"逐条通过集"口径 | [评测门禁与测试](#评测门禁与测试) |
| 10-22 | 交叉编码器重排上线（前 30 名，bf16）；新写 50 条口语留出题 R@5 0.76→0.88，冷启动延迟与之前持平（约 11 秒） | [eval/ACCEPTANCE.md](eval/ACCEPTANCE.md) |
| 10-23 | 取消 `family` / `trigger` / `trigger_review` / `trigger_note` 四个标签（研究期判定轴，issue/PR 给不出依据；扫描期 `family` 775 条有 774 条是 `infra_off`），`--trigger` 过滤与网页触发筛选随之下线；迁移条目的历史取值留在 `original.meta`。快照 2,141 + 387 条 | 上游 `catalog/SCHEMA.md` |
| 10-26 | 每日审计：空票（调用失败、输出无法解析、标签不在词表）重试一次，仍空则记下原因与原始输出开头；"不确定"中单列"票数不足"，飞书摘要同步显示；`run --ids` 可重审已定稿条目并保留上一轮记录。当天因空票未能定稿的 TRN-0444 / TRN-0451 已重审。快照 2,187 + 451 条 | 上游 `tools/catalog_audit.py` |
| 11-03 | RAG 侧：ONNX Runtime 推理后端上线（torch-free 安装约 0.5 GB 依赖，与 torch 后端逐位等价，冷启动 12.9→7.8 s）；BM25-only 路径不再依赖向量文件；快照 2,372 + 606 条 | [docs/perf-2026-11-03-onnx-backend.md](docs/perf-2026-11-03-onnx-backend.md) |

后续计划按顺序进行：修复悬空的 `var` 关联 → 模式/实例分层（合并近重复条目）→ 补全改进措施 → 口语/模糊症状 query 的检索改进（诊断与 A/B 结论见 [eval/ACCEPTANCE.md](eval/ACCEPTANCE.md) 2026-10-22 一节）。NPU 历史存量回扫已于 2026-10-21 完成，不再是待办（原方案见 [normalize/npu_backfill/PLAN.md](normalize/npu_backfill/PLAN.md)）。

使用时注意：

- `normalize/SCHEMA.md`、`normalize/vocab.yaml` 是迁移时的版本，现行版本以上游的 `catalog/SCHEMA.md`、`catalog/vocab.yaml` 为准。
- `normalize/out/entries/` 是迁移当时的成品，之后不再更新；现行条目以上游和本仓库的 `catalogs/` 为准。
- `normalize/sync_upstream.py` 用于切换期间把上游 Markdown 里有、YAML 里还没有的条目补转到上游。
- `normalize/audit/votes/` 保存各模型的原始投票，作溯源材料。

## 网页版

`web/` 是部署到 GitHub Pages 的静态检索站（<https://rinshannkaihou.github.io/fault_review/>）：关键词检索（BM25，中文 bigram）在浏览器里运行，首屏约 2.3 MB；可选的语义档另下载约 135 MB 的 `multilingual-e5-small`（int8）。没有交叉编码器重排，召回低于命令行版（indy R@5 0.905 / 0.921 对命令行 0.952），需要最好的结果时用命令行。`main` 上快照或代码变动后，CI 构建站点、跑网页门禁（`web/eval/check_web.py`，网页自己的基线），通过才发布。设计取舍、实测数字与本地构建见 [web/README.md](web/README.md)。

## 目录结构

```text
fault-rag        CLI 入口（bash；切到仓库根目录后运行 python3 -m fault_rag）
fault_rag/       parse.py 读快照 → index.py 建 BM25 与向量索引 → search.py 检索；embed.py 封装 bge-m3；rerank.py 交叉编码器重排
catalogs/        上游编目的已提交快照（只读，不手工编辑）
scripts/         sync_catalogs.sh（发布快照）、download_model.py（下载模型）
eval/            评测集、基线、run_eval.py、验收记录
tests/           单元测试与冒烟测试
web/             GitHub Pages 静态检索站（构建脚本、页面、网页门禁；见 web/README.md）
.github/         pages.yml：构建网页版、跑网页门禁、发布
normalize/       编目结构化迁移的工具与记录（见上）
docs/media/      README 顶部的每日 Loop 动图（深 / 浅两版，AVIF 为主、WebP 兜底）及其生成与渲染脚本
AGENTS.md        给 agent 的调用与引用约定
LICENSE          Apache License 2.0 全文
data/  models/   本机索引与模型（torch 版或 *-onnx 精简版；已被 gitignore）
```

## 排错

- 提示 `index not built yet`：运行 `./fault-rag reindex`。
- 提示模型缺失：运行 `python scripts/download_model.py`；访问不了 Hugging Face 时先设置 `HF_ENDPOINT`。
- 明知编号却查不到：先对照 `catalogs/SOURCES.txt` 和 `./fault-rag stats`，确认快照和本机索引都是新的（上游当天的新条目要等下次同步）；手里是旧编号（`1.44`、`HW.01`）时，先在 `catalogs/<repo>/id_registry.tsv` 换算成新编号；已合并的旧编号（如 `1.70`）不在登记表里，用上游 `tools/catalog_tool.py find <旧编号>` 查。
- `git pull` 之后结果没变：本机索引还是旧的，运行 `./fault-rag reindex`。

## 许可证

Copyright 2026 RinshannKaihou。本仓库按 [Apache License 2.0](LICENSE) 发布，以下几项除外：

- `web/src/fonts/` 里的 Barlow 字体是第三方作品，按 SIL Open Font License 1.1 授权，见 [OFL.txt](web/src/fonts/OFL.txt)。
- `catalogs/` 条目中摘录的 issue、PR 等来源原文，版权归原作者；来源链接记在各条目的 `evidence` 里。
- 网页版随站点分发 transformers.js 与 ONNX Runtime 等第三方组件，它们按各自许可证授权；许可文本在 [web/src/licenses/](web/src/licenses/README.txt)，随站点一起发布。
