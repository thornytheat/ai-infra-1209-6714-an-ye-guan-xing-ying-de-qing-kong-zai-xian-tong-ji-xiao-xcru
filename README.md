> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 暗夜观星营地精排与地貌打散晴空时效重排 (`stargaze_camp_rank`)

基于 Python 3.11 标准库构建的暗夜观星营地精排、光害地貌多样性打散与月落晴空观测窗时效重排后端引擎。

## 核心能力

- **观测上下文解析 (`astro_ctx_prep`)**：解析天文爱好者望远镜孔径、可接受最高波特尔（Bortle）光害等级、地貌偏好与严格半开 `[start, end)` UTC 观测窗口。
- **在线光害特征归一化 (`bortle_welford`)**：采用单趟 Welford 算法在线归约 SQM 天空亮度（mag/arcsec²）、云量指数、视宁度（arcsec）、地平线遮挡角与阵风风速，消除大偏移下的数值抵消误差并安全处理零方差常数特征。
- **平移稳定精排与自由能拒识 (`sky_fine_ranker`)**：采用最大值平移 LogSumExp/Softmax 计算多维精排概率并做 `Decimal` 归一守恒校核；引入温度缩放校准与 Helmholtz 自由能 OOD 拒识拦截异常高光害/传感器畸变点位；支持单条与动态填充批次严格一致。
- **地貌滑动窗打散与最大余额配额 (`terrain_div_mix`)**：结合最大余额法（Hamilton 配额分配）保证高山、荒漠、高原、海岸四类地貌名额严格守恒等于目标展示数，并在滑动窗口内限制同地貌与同波特尔等级连屏。
- **月落晴空窗时效重排 (`moonset_rerank`)**：按半开 UTC 区间求取观测窗、无月暗夜窗与晴空预报窗交集，按半衰期衰减系数与有效覆盖率重排，并对空候选池给出显式安全状态码。
- **版本化策略治理 (`darksky_cfg_hub`)**：基于 SQLite WAL `BEGIN IMMEDIATE` 事务乐观锁发布与回滚精排权重和观测窗策略，更新 `config_hash` 并自动失效下游精排、重排与归档缓存。
- **配置绑定审计归档 (`astro_rank_log`)**：将最终观星营地排单、拦截清单、配额统计与当前 `config_hash` 写入 SQLite WAL 审计台账，支持临时文件 + 原子替换导出 JSON 报告。
- **拆批全局共识与预报时效治理 (`batch_recommend`)**：千处营地可按任意 `batch_size` 切批、按 `input/reverse/shuffled` 乱序处理或增量补空位；映射阶段只产出与切分无关的逐营暗夜评分 artifact，合并阶段在全量并集上一次性做全局 Softmax、Hamilton 地貌配额打散与半开晴空交集重排，保证暗夜评分、地貌排位与最终名单与整批计算逐元素一致（误差 `< 1e-9`）。
- **预报撤回/晚到更正台账 (`ClearForecastBook`)**：支持 `REVISE_CLEAR_WINDOW`（整窗更正）与 `REVOKE_CLEAR_SLOT`（半开区间抠除撤回时段，可产生多片段），月落重排按有效晴空片段求和交集；缓存键覆盖完整月落/晴空窗口状态，预报变更后旧时段不会经缓存复活。
- **回滚围栏与检查点增量续算 (`BatchGovernanceStore`)**：每份拆批名单绑定 `policy_version/config_hash` 与预报修订序号，服务路径对非现网策略名单返回 `ERR_STALE_BATCH_POLICY_FENCED`（409）；逐片 map 产物按 `(expedition_fingerprint, policy_config_hash, slice_digest)` 内容寻址落 SQLite 检查点，并发回滚到历史版本后 `reconcile_session` 仅重跑廉价全局合并，避免整批从头算错过观测窗。
- **千营预算基准与对抗重放**：`cli bench` 在独立子进程中实测整批 vs 拆批的耗时与峰值 RSS（默认 1000 营），`cli fault-replay`（别名 `fuzz`）一次性重放乱序切批、补空位、预报撤回、并发回滚围栏与预算五项不变量。

## 快速运行

```bash
# 运行完整单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行 CLI 演示与退化场景演练
PYTHONPATH=src python3 -m stargaze_camp_rank.cli demo
PYTHONPATH=src python3 -m stargaze_camp_rank.cli degraded

# 拆批共识：任意批大小/乱序处理，结果与整批严格一致
PYTHONPATH=src python3 -m stargaze_camp_rank.cli batch \
  --candidates sample_data/camp_telemetry_nominal.json \
  --batch-size 3 --batch-order shuffled --shuffle-seed 7

# 预报晚到更正/撤回时段（JSON 数组或 {"revisions": [...]}）
PYTHONPATH=src python3 -m stargaze_camp_rank.cli batch --forecast revisions.json

# 千营耗时/峰值内存预算对比（独立子进程实测；--strict-budget 超预算退出码 2）
PYTHONPATH=src python3 -m stargaze_camp_rank.cli bench --camps 1000 --batch-size 64

# 对抗重放：乱序切批/补空位/预报撤回/并发回滚围栏/预算
PYTHONPATH=src python3 -m stargaze_camp_rank.cli fault-replay

# 启动 HTTP 服务 (默认 0.0.0.0:8000)
PYTHONPATH=src python3 -m stargaze_camp_rank.server
```

## HTTP 接口清单

- `GET /healthz`：服务健康检查与当前活跃策略版本/配置哈希
- `GET /routes`：路由目录清单
- `POST /api/astro/rank`：执行观星营地精排、地貌打散与月落晴空重排（支持 `batch_size` 委托拆批共识与 `forecast_revisions`）
- `POST /api/astro/batch/rank`：拆批全局共识排单（`batch_size`/`batch_order`/`shuffle_seed`/`forecast_revisions`/`session_id`/`durable_checkpoints`）
- `POST /api/astro/forecast/revise`：登记晚到晴空更正或撤回时段（`expedition_id` + `revisions`）
- `POST /api/astro/policy/publish`：乐观锁发布新权重与观测窗策略
- `POST /api/astro/policy/rollback`：乐观锁回滚至历史策略版本
- `GET /api/astro/logs`：查询历史排单与审计摘要

## 拆批一致性与预报时效治理

详见 [docs/BATCH_RECOMMEND.md](docs/BATCH_RECOMMEND.md)。核心不变式：**切批只改变计算调度，不改变结果**——逐营暗夜评分在冻结统计量下与切片无关，全局 Softmax、Hamilton 配额打散与三区间半开交集重排只在全量并集的合并阶段执行一次；预报撤回以半开区间差集生成有效晴空片段并进入缓存键；每份名单绑定策略版本/哈希与预报序号，回滚后旧名单经 `ERR_STALE_BATCH_POLICY_FENCED` 拒绝现网服务，内容寻址检查点支持只重跑合并的增量续算。
