# 生命周期图谱

站点与离线版共用 [lifecycle.py](lifecycle.py)，直接读取 `catalogs/` 中的活跃故障和独立的抽取记录。每条关系必须能定位到该条目原字段中的具体文本。[基础图](lifecycle_basic.py)使用同一条目的原因和影响全文，缺失一侧时保留原有字段。只有与当前源文件一致的精细图参与传播统计。

- 从仓库根目录运行 `python3 topology/lifecycle.py` 构建[本地交互图谱](../docs/lifecycle-graph/index.html)。
- 运行 `python3 topology/lifecycle.py --status` 检查基础图、精细图、字段不齐和过期数量。加 `--require-complete` 检查缺项，`--require-detailed` 可单独要求全部有精细关系。
- `python3 topology/build_graph_data.py --standalone-html topology/causal_demo_standalone.html` 保留历史命令入口。`--out` 导出新结构，`--patch-dist web/dist` 只刷新当前同版站点。若快照变更，请重建站点。
- [Kimi CLI 适配器](kimi_lifecycle.py)支持订阅登录。[网关和离线交换](lifecycle_batch.py)提供独立的可选入口。构建和页面本身不调用 LLM。详见[操作与证据规范](../docs/lifecycle-graph/README.md)。

## 参考拓扑与历史审计

将 `vocab.yaml`（v1.3）中的 **26 个原因子系统（`subsystem`）** 与 **17 个状态/观测载体（`effect_object`）** 形式化为跨 6 个生命周期阶段的双平面二分因果图，并在零第三方依赖下对全库快照（`data/entries.jsonl`）执行拓扑映射与数据质量体检。

## 文件说明

| 文件 | 说明 |
|---|---|
| `causal_topology.json` | 拓扑规范 v1.0：6 个宏观阶段、17 个带拓扑秩（`rank`）与二分探针（`probe`）的状态载体、50 条前向骨干 DAG 边、7 对同层紧耦合对、5 条跨步/跨阶段显式反馈环（`LOOP-1..5`）、26 个子系统的平面归属与直连/跨层注入边界 |
| `build_graph_data.py` | 提供新图谱的兼容导出命令。历史投影函数仅供旧版对照，站点和离线图均不使用其推断结果 |
| `audit_topology.py` | 纯 Python 标准库全库映射体检工具（输出 JSON 指标，支持 `--check` 门禁校验词表对齐） |
| `test_topology.py` | 拓扑规范不变量测试（前向骨干严格拓扑秩单调递增、逆序自动归一化、动态阶段挂载与词表 1:1 对齐） |
| `REPORT.md` | 2026-11-17 快照（`2,508 INF + 764 TRN = 3,272` 条）拓扑定稿与七维映射体检完整报告 |

## 运行方式

```bash
# 1. 运行拓扑规范不变量与快照守恒单元测试（纯标准库，约 0.1s）
python3 -m unittest discover -s topology -t . -v

# 2. 执行全库映射体检并校验 vocab.yaml 枚举对齐门禁
python3 topology/audit_topology.py --check --write-json /tmp/topology_health.json
```

> 审计读取本地索引与受控词表。可视化单独读取编目快照。两者都不修改编目或上游仓库。
