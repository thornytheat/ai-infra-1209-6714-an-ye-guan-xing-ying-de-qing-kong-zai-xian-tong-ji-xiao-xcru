# 暗夜观星营地精排与地貌打散晴空时效重排系统设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：面向暗夜天文观测营地的精排打分、地貌多样性配额调度与月落晴空观测窗时效重排引擎，基于 SQLite WAL 事务账本与配置哈希传播机制保证策略发布、缓存失效与归档回溯的一致性。
- 目标场景：天文观测领队、暗夜营地推荐服务与观测调度后端在多地貌候选中生成光害均衡、窗口有效且可追溯的观星营地终排单。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `astro_ctx_prep` | 解析观测上下文、望远镜孔径约束与严格半开 UTC 窗口，隔离畸变遥测 | `prepare_expedition_bundle` | `src/stargaze_camp_rank/astro_ctx_prep/expedition_parser.py` | `tests/test_astro_ctx_prep.py` |
| `bortle_welford` | 在线单趟 Welford 特征均值/方差归一化与零方差安全保护 | `normalize_camp_features` | `src/stargaze_camp_rank/bortle_welford/welford_scaler.py` | `tests/test_bortle_welford.py` |
| `sky_fine_ranker` | 平移稳定 LogSumExp/Softmax 精排、Decimal 归一与自由能 OOD 拒识 | `score_camp_candidates` | `src/stargaze_camp_rank/sky_fine_ranker/free_energy_scorer.py` | `tests/test_sky_fine_ranker.py` |
| `terrain_div_mix` | 地貌与光害等级滑动窗口打散及最大余额配额守恒分配 | `mix_terrain_slate` | `src/stargaze_camp_rank/terrain_div_mix/hamilton_mixer.py` | `tests/test_terrain_div_mix.py` |
| `moonset_rerank` | 月落无月窗与晴空窗半开交集计算、半衰期衰减重排及空池安全状态处理 | `rerank_by_clear_window` | `src/stargaze_camp_rank/moonset_rerank/clear_window_decay.py` | `tests/test_moonset_rerank.py` |
| `darksky_cfg_hub` | 基于 SQLite WAL 乐观锁发布/回滚权重与观测窗策略并广播失效指纹 | `CLI publish/rollback` / `POST /api/astro/policy/*` | `src/stargaze_camp_rank/darksky_cfg_hub/policy_registry.py` | `tests/test_darksky_cfg_hub.py` |
| `astro_rank_log` | 绑定 `config_hash` 的观星排单归档台账、防陈旧校验与原子 JSON 导出 | `CLI logs` / `GET /api/astro/logs` | `src/stargaze_camp_rank/astro_rank_log/slate_archive.py` | `tests/test_astro_rank_log.py` |
| `batch_recommend` | 拆批全局共识（任意切分/乱序/补位等价整批）、预报撤回片段台账、回滚围栏与内容寻址检查点增量续算、千营预算基准与对抗重放 | `StargazeRankRuntime.execute_batched_ranking_pipeline` / `BatchRecommendService.run` / `CLI batch|bench|fault-replay` / `POST /api/astro/batch/rank` | `src/stargaze_camp_rank/batch_recommend/orchestrator.py` | `tests/test_batch_recommend_consistency.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 相邻观测与月落 UTC 区间边界 | 闭区间判定导致边界秒重复计入或跨时区漂移 | 统一折算为 UTC 纪元秒并采用严格半开 `[start, end)` 区间运算 | `src/stargaze_camp_rank/astro_ctx_prep/expedition_parser.py` | `tests/test_astro_ctx_prep.py::TestAstroCtxPrep::test_adjacent_half_open_utc_windows` |
| 极端光害或传感器异常值导致的极大 Logits | 直接计算 `exp(x)` 发生上溢 `inf` 或下溢 `0/0` 导致排序崩溃 | 先减去局部最大 Logit 再执行指数运算，并对比 `Decimal` 参考值与概率和为 1 校验 | `src/stargaze_camp_rank/sky_fine_ranker/free_energy_scorer.py` | `tests/test_sky_fine_ranker.py::TestSkyFineRanker::test_shifted_logsumexp_extreme_logits` |
| 大常数偏移或全恒定天空亮度序列 | `E[x^2] - E[x]^2` 产生负方差 `NaN` 或零方差除以零 | 单趟 Welford 增量更新并把 `eps` 置于 `sqrt(var + eps)` 内 | `src/stargaze_camp_rank/bortle_welford/welford_scaler.py` | `tests/test_bortle_welford.py::TestBortleWelford::test_large_offset_and_zero_variance` |
| 高置信度伪暗夜/市区强光污染点位 | 未校准 Softmax 对分布外噪声给出虚高概率导致误放行 | 温度缩放校准配合 Helmholtz 自由能阈值检测，触发显式 OOD 拒识标记 | `src/stargaze_camp_rank/sky_fine_ranker/free_energy_scorer.py` | `tests/test_sky_fine_ranker.py::TestSkyFineRanker::test_helmholtz_ood_rejection_and_calibration` |
| 异长/动态填充批次与单条推理混跑 | 填充槽位影响统计量或泄露进分布，破坏批不变性 | 使用冻结校准参数与逐样本有效掩码隔离填充槽位，保证 `batch=1` 与填充批次严格等价 | `src/stargaze_camp_rank/sky_fine_ranker/free_energy_scorer.py` | `tests/test_sky_fine_ranker.py::TestSkyFineRanker::test_batch_invariance_with_padding` |
| 非整除目标展示数的地貌配额切分 | 各自四舍五入后总名额与目标 `slate_size` 产生偏差 | 采用最大余额（Hamilton）算法按余数降序补齐名额并校验总量精确守恒 | `src/stargaze_camp_rank/terrain_div_mix/hamilton_mixer.py` | `tests/test_terrain_div_mix.py::TestTerrainDivMix::test_hamilton_quota_conservation` |
| 策略并发发布与历史回滚覆盖 | 后发陈旧请求无条件覆盖最新已生效版本 | SQLite `BEGIN IMMEDIATE` 事务校验 `expected_version`，拒绝过期提交 | `src/stargaze_camp_rank/darksky_cfg_hub/policy_registry.py` | `tests/test_darksky_cfg_hub.py::TestDarkskyCfgHub::test_optimistic_lock_rejects_stale_version` |
| 策略变更后下游缓存陈旧复用或阶段成环 | 修改特征权重或晴空衰变参数后仍命中旧缓存结果 | 迭代版 Tarjan 强连通环检测 + 基于 `config_hash` 的跨模块自动缓存失效 | `src/stargaze_camp_rank/core/darksky_wal_store.py` | `tests/test_end_to_end.py::TestEndToEnd::test_policy_hash_invalidation_across_modules` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`darksky_cfg_hub` 每次发布或回滚均在 SQLite WAL 单事务内递增版本号并生成规范 `config_hash`，随后触发 `sky_fine_ranker`、`moonset_rerank` 与 `astro_rank_log` 三个下游模块的缓存失效与版本对齐校验。
- **确定性与数值守恒**：同配置哈希与同输入样本集合在单条或填充批处理下保持逐元素一致（误差 `< 1e-9`）；精排概率在 `Decimal` 域内满足总和精确为 `1`；地貌配额整数总和精确等于有效展示容量。
- **幂等写入与原子落盘**：审计归档采用 `tempfile.NamedTemporaryFile` 与 `os.replace` 原子替换；在目标目录不可写或父路径为普通文件时显式返回结构化降级状态而不破坏主排单响应。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，不依赖第三方数值库、外部气象 API 或在线星历服务。
- 已知非目标范围：实时卫星云图栅格解码、多节点分布式共识锁与前端可视化看板不在当前后端服务范围内。
