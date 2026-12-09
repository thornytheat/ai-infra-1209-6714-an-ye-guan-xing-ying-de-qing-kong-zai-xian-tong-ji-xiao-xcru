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

## 快速运行

```bash
# 运行完整单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行 CLI 演示与退化场景演练
PYTHONPATH=src python3 -m stargaze_camp_rank.cli demo
PYTHONPATH=src python3 -m stargaze_camp_rank.cli degraded

# 启动 HTTP 服务 (默认 0.0.0.0:8000)
PYTHONPATH=src python3 -m stargaze_camp_rank.server
```

## HTTP 接口清单

- `GET /healthz`：服务健康检查与当前活跃策略版本/配置哈希
- `GET /routes`：路由目录清单
- `POST /api/astro/rank`：执行观星营地精排、地貌打散与月落晴空重排
- `POST /api/astro/policy/publish`：乐观锁发布新权重与观测窗策略
- `POST /api/astro/policy/rollback`：乐观锁回滚至历史策略版本
- `GET /api/astro/logs`：查询历史排单与审计摘要
