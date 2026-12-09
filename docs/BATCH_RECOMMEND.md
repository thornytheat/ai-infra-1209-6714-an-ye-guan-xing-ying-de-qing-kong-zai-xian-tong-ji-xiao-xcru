# 拆批全局共识、预报撤回与回滚围栏 (`batch_recommend`)

本文档定义在既有七阶段管线之上新增的**拆批推荐一致性层**。它解决五类线上故障：

1. 同一预约把营地拆成多批分别精排/重排后，晴空名单与整批计算不一致（批内 Softmax 归一化、批内配额打散导致跨批不可比）；
2. 晴空预报更新后，旧推荐与缓存里仍能看到已撤回的时段；
3. 乱序切批、分批补空位时，暗夜评分、地貌排位与最终名单必须与整批严格一致；
4. 晴空预报晚到更正时，月落推荐不得再采用撤回的时段；
5. 并发发布/回滚后，旧策略名单不能冒充现网；但整批从头重算可能错过观测窗，需要检查点增量续算；
6. 千处营地规模下，拆批的耗时与峰值内存以原整批实测值为上限。

纯 Python 3.11 标准库实现，零第三方依赖。

## 1. 模块与入口

| 文件 | 职责 |
|---|---|
| `batch_recommend/contracts.py` | `ForecastRevision`、`CampScoreArtifact`、`BatchSlicePlan`、`PolicyCurrency`、`BatchRecommendationOutcome`、`BatchBudgetReport` 与状态/动作常量 |
| `batch_recommend/splitter.py` | 确定性等距切分、切片内容摘要、`input/reverse/shuffled` 处理顺序置换（种子可复现） |
| `batch_recommend/forecast_book.py` | 预报修订台账：整窗更正、半开区间抠除撤回片段、恢复；`ClearForecastBook.effective_fragments` |
| `batch_recommend/score_map.py` | Map 阶段：对每个切片用**冻结** Welford 统计量做归一化，复用 `compute_camp_channel_logits` / `helmholtz_free_energy` / `compute_camp_raw_logit`，产出与切分无关的 `CampScoreArtifact`（不做跨营 Softmax） |
| `batch_recommend/compose.py` | Merge 阶段：全量并集一次全局 `shifted_logsumexp_softmax` → 重建 `FineRankedCamp` → `mix_terrain_slate` → 单窗/多片段 `MoonsetRerankService` → 归档 → 组装与 `execute_ranking_pipeline` 同形的响应；`compare_slate_sections` 一致性比对 |
| `batch_recommend/checkpoint_store.py` | SQLite WAL 表 `batch_recommend_sessions` / `batch_slice_artifacts`（内容寻址）/ `forecast_revision_journal` |
| `batch_recommend/orchestrator.py` | `BatchRecommendService`：`run/run_outcome` 一键拆批、`create_session/process_slice/append_candidates/finalize_session` 流式与补位、`reconcile_session` 回滚后增量续算、`serve_live` 现网围栏、`apply_forecast_revisions` |
| `batch_recommend/benchmark.py` / `bench_worker.py` | 1000 营确定性数据生成、进程内 tracemalloc 预算测量、独立子进程 wall-time + `ru_maxrss` 实测对比 |
| `batch_recommend/fault_replay.py` | `run_fault_replay()` 五项对抗不变量重放（CLI `fault-replay` / `fuzz`） |

兼容导入路径：`stargaze_camp_rank.batch`、`batch_slate`、`batch_consistency`、`batch_ranking`、`batch_split`、`batch_pipeline`、`split_batch`、`batch_recommendation`，以及 `batch_recommend.service.BatchRecommendService`；类别名 `BatchRecommendationService` / `BatchRecommendationOrchestrator` / `BatchRankOrchestrator` / `BatchConsensusEngine`。

运行时入口：

```python
from stargaze_camp_rank.cli import StargazeRankRuntime
rt = StargazeRankRuntime(db_path="rank.sqlite3")

# 一键拆批（返回与 execute_ranking_pipeline 同形的 dict，额外含 batch_recommendation）
out = rt.execute_batched_ranking_pipeline(
    expedition_payload=exp, candidates_payload=camps,
    batch_size=64, batch_order="shuffled", shuffle_seed=7,
    forecast_revisions=[...],          # 可选：晚到预报更正/撤回
    durable=False,                     # True 时写 SQLite 检查点
)

# 也可直接用原入口委托
rt.execute_ranking_pipeline(exp, camps, batch_size=3, batch_order="reverse")
```

CLI：

```bash
python -m stargaze_camp_rank.cli batch --batch-size 3 --batch-order shuffled \
    --forecast revisions.json [--session-id S] [--durable-checkpoints] \
    [--require-current-policy]
python -m stargaze_camp_rank.cli bench --camps 1000 --batch-size 64 [--strict-budget]
python -m stargaze_camp_rank.cli fault-replay
```

HTTP：`POST /api/astro/batch/rank`、`POST /api/astro/forecast/revise`。

## 2. 为什么朴素拆批不一致，以及如何保证等价

原管线中 `SkyFineRankerService.score_candidates` 的 Softmax 是**在传入候选集合内**归一化的：

$$p_j = \frac{\exp(s_j/T)}{\sum_{k\in B}\exp(s_k/T)}$$

若把营地切成 $B_1,\dots,B_m$ 分别调用，每个切片得到的 `calibrated_prob` 处于不同的归一化分母下，跨批按概率排序、Hamilton 配额后的滑动窗选择、月落重排都会改变。此外 Welford 若按批拟合会让统计量随切片组成漂移。

本层的不变式设计：

1. **解析只做一次且保持全局顺序**：`prepare_expedition_bundle` 产出的 `eligible_camps` 保持输入顺序（重复/畸形/越界记录进入隔离清单）。切分只是对该元组的连续位置切片，`CampSlicePlan` 记录全局 `[start_seq, end_seq)` 与内容摘要。
2. **冻结统计量**：默认使用策略 `calibration_priors` 构造 `FrozenScalerStats`（与整批默认路径一致）；`use_batch_welford=True` 时在**全量并集**上单次 `fit_welford_stats`，绝不按切片拟合。因此每个营的 $z$ 值、通道 logits、自由能、原始 logit 与切分方式无关。
3. **Map 阶段只产出逐营 artifact**：`CampScoreArtifact.raw_logit` 是未归一化的单营得分；OOD 门控与整批同一阈值/物理边界。
4. **Merge 阶段全局一次归一化**：所有被接受 artifact 按全局 `seq` 排序后，调用同一个 `shifted_logsumexp_softmax(logits, T)`（含 Decimal 残差吸收到最大概率项），再按 `(-prob, bortle, camp_id)` 排序——与 `SkyFineRankerService` 内部顺序完全一致。
5. **地貌与月落阶段复用原函数/服务**：`mix_terrain_slate` 的 Hamilton 配额、滑动窗四遍选择逻辑不变；`MoonsetRerankService.rerank`（单窗）或 `rerank_with_clear_fragments`（预报片段）使用同一套衰减公式与排序键。
6. **顺序无关性**：切片可以按 `input/reverse/shuffled(seed)` 任意顺序处理，也可以经 `process_slice` 乱序到达；merge 只认全局 `seq` 与内容。`append_candidates` 把补位营地并入载荷后重新规划并集，已映射切片通过内容缓存复用，最终在完整并集上 merge。

数值一致性由 `tests/test_batch_recommend_consistency.py` 中 15 组 `(batch_size, order, seed)` 组合与 `compare_slate_sections` 断言：fine 段 `raw_logit/calibrated_prob` 误差 `< 1e-9`、`decimal_prob` 字符串相等；terrain 配额与 slot 顺序相等；final slate 的 id 序列与 `final_score/overlap/...` 完全相等。

## 3. 预报撤回与晚到更正

修订载荷（JSON 对象或数组元素）支持的动作：

- `REVISE_CLEAR_WINDOW`（别名 `REVISE/UPDATE_WINDOW/CORRECT_WINDOW` 不适用；动作别名见 `normalize_action`）：提供 `clear_start_utc/clear_end_utc`（或 epoch），用新半开区间**整体替换**该营有效晴空窗。
- `REVOKE_CLEAR_SLOT`（别名 `REVOKE/WITHDRAW/WITHDRAW_SLOT/REMOVE_SLOT`）：提供 `revoke_start_utc/revoke_end_utc`（缺省回退到 `clear_*` 键），从当前有效片段中做严格半开差集 `fragments \ [r_s,r_e)`，可能把一个窗切成多个不相交片段；整窗被抠空时片段为空。
- `RESTORE_CLEAR_WINDOW`：恢复原始发布窗。

所有时间经 `parse_utc_epoch` 归一为 UTC 纪元秒，区间严格 `[start, end)`；非法修订抛 `ERR_INVALID_FORECAST_REVISION`（HTTP 400）。

交集计算升级为多片段版本 `compute_multi_fragment_clear_overlap`：

$$L_j = \sum_{F\in\mathcal F_j} \max(0,\ \min(o_e,m_e,F_e)-\max(o_s,m_s,F_s))$$

其中 $\mathcal F_j$ 是观测窗 $\cap$ 月落无月窗 $\cap$ 有效晴空片段；衰减仍用首个重叠片段起点计算 $\Delta t$，覆盖率用总时长。片段为空（整窗撤回）时 overlap=0，营地进入 `window_blocked`（`NO_CLEAR_WINDOW`），不会进入终排。

缓存防复活：`SkyFineRankerService` 的批缓存键与 `MoonsetRerankService.rerank` 的 slot 缓存键现在都包含完整 `(moonset_start,moonset_end,clear_start,clear_end)` 窗口签名；片段重排使用独立的 `clear_fragments` 键与 `overlap_mode`。预报变更后即使 camp id/特征不变也不会命中携带旧时段的缓存。

## 4. 并发回滚围栏与增量续算

每份拆批结果的 `batch_recommendation.currency` 给出：

```json
{
  "pinned_policy_version": 2, "pinned_config_hash": "...",
  "active_policy_version": 1, "active_config_hash": "...",
  "forecast_revision_seq": 1, "latest_forecast_revision_seq": 1,
  "is_current": false, "status": "STALE_POLICY_VERSION", "served_as_current": false
}
```

- 会话在 `create_session` 时**钉住**当时的 `DarkSkyPolicySnapshot`，map 与 merge 全程使用该快照；finalize 时重新读取 SQLite 活跃指针做围栏判定。并发发布/回滚发生在计算中途也不会把旧权重结果重新标签为现网。
- `BatchRecommendService.serve_live(expedition_id[, session_id])` 只返回与当前活跃策略版本/哈希及最新预报序号一致的名单；否则抛 `DarkSkyDomainError("ERR_STALE_BATCH_POLICY_FENCED", http_status=409)`。`finalize_session(..., require_current_policy=True)` 同理。
- 检查点：每个切片的 map 产物以

  `artifact_key = sha 逻辑键 (expedition.raw_fingerprint | policy.config_hash | slice_digest)`

  存入进程内缓存（默认）与可选 SQLite 表 `batch_slice_artifacts`（`durable=True`）。`slice_digest` 覆盖切片内 camp id、5 维特征与四个窗口纪元。
- 回滚到历史版本后调用 `reconcile_session(session_id)`：把会话重新钉到活跃策略、重建策略绑定的冻结统计量、清空会话内数组并按活跃哈希重走 `_map_plan`；凡该哈希下已映射过的切片（例如回滚目标 v1 正是本会话早先运行过的版本）全部内容寻址命中，只有全局 Softmax/配额/重排/归档需要重跑（千营规模约数毫秒至十几毫秒），避免“整批从头算”错过观测窗。
- 策略发布/回滚仍走既有 `BEGIN IMMEDIATE` + `expected_version` 乐观锁（`ERR_STALE_POLICY_VERSION`，409），并通过 `ConfigInvalidationRegistry` 清空三个下游模块缓存；拆批层的内容寻址 map 缓存按 `policy_config_hash` 隔离，故回滚后历史哈希的检查点依然可安全复用，不会把 v2 产物用于 v1 合并。

## 5. 性能与内存预算

- 计算总量与整批同阶：每营恰好一次归一化 + 通道/自由能/logit 打分；全局 Softmax、排序、配额混合、K（≤ `slate_size` ≤ 50）个 slot 的重排与归档各一次。切分只增加 $O(m)$ 次摘要与调度开销（$m=\lceil N/b\rceil$）。
- 默认一键路径不写 SQLite 切片检查点（`durable=False`），进程内内容缓存仅保存紧凑 `CampScoreArtifact`；`bench` 独立子进程实测 1000 营、`batch_size=64`：拆批 wall-time 与整批同量级（最佳多次测量约 1.0–1.2×，差异为调度/噪声与 artifact 层构造），进程峰值 RSS 比值 ≈ 1.00–1.01；进程内 tracemalloc 峰值分配比值 ≈ 1.01。
- `cli bench` 默认在**独立子进程**中分别运行 whole/batch worker（`batch_recommend.bench_worker`），各取多次重复的最小耗时与最大 `ru_maxrss`，输出 `ratios` 与 `budget.within_budget`；`--strict-budget` 在超过 `--tolerance`（默认 0）时以退出码 2 失败。`run_budget_benchmark` 提供进程内 tracemalloc 版本供测试调用。
- 对抗重放 `fault-replay` 的千营预算检查采用 CI 宽松上界（时间 < 1.5×、分配 < 2×），并同时校验 9 组等价组合、预报三类变更、乱序补位与回滚围栏全链路。

## 6. 新增错误码 / 状态

| 码 | HTTP | 含义 |
|---|---|---|
| `ERR_INVALID_BATCH_SIZE` | 400 | `batch_size` 非正整数 |
| `ERR_INVALID_BATCH_ORDER` | 400 | 处理顺序不在 `input/reverse/shuffled` |
| `ERR_INVALID_FORECAST_REVISION` | 400 | 修订动作未知、camp_id 缺失、半开区间退化 |
| `ERR_INVALID_FORECAST_FILE` | 400 | 预报文件既非数组也无 `revisions` 数组 |
| `ERR_BATCH_SESSION_NOT_FOUND` | 404 | 未知批处理会话 |
| `ERR_BATCH_SLICE_NOT_FOUND` | 404 | 会话无指定切片 |
| `ERR_STALE_BATCH_POLICY_FENCED` | 409 | 尝试把非活跃策略/旧预报名单作为现网服务 |
| `ERR_NO_LIVE_BATCH_SLATE` | 404 | 该预约没有已完成且现行的拆批名单 |

`batch_recommendation.currency.status` 取值：`CURRENT` / `STALE_POLICY_VERSION` / `STALE_FORECAST_REVISION`。

## 7. 验证

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m stargaze_camp_rank.cli fault-replay
PYTHONPATH=src python3 -m stargaze_camp_rank.cli bench --camps 1000
```

新增 `tests/test_batch_recommend_consistency.py`（18 个用例）覆盖：多批大小/顺序等价、运行时委托、padding 隔离、逐营分数一致、区间差集、整窗撤回/部分抠除/晚到整窗更正、缓存防复活与窗口签名、乱序流式提交、补位并集与检查点命中、回滚围栏/乐观锁竞争/增量对账/现网服务、1000 营等价与预算、CLI 与 HTTP 面。
