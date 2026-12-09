# 暗夜观星营地精排与重排技术规格 (`SPEC`)

## 1. 数据结构与特征契约

### 1.1 观测上下文 (`ExpeditionContext`)
- `expedition_id: str`：非空观测活动标识。
- `max_bortle_class: int`：可接受光害等级上限，整数范围 `[1, 9]`。
- `aperture_mm: float`：望远镜主镜孔径（毫米），必须 `> 0.0`。
- `preferred_terrains: tuple[str, ...]`：优先地貌列表，元素取自 `{"alpine", "desert", "plateau", "coastal"}`。
- `obs_start_utc: int` / `obs_end_utc: int`：由 ISO-8601 字符串（支持 `Z` 与 `±HH:MM`）归一的 UTC 纪元秒，严格约束为半开区间 `[obs_start_utc, obs_end_utc)`，满足 `obs_start_utc < obs_end_utc`。
- `slate_size: int`：期望输出终排数量，整数范围 `[1, 50]`。

### 1.2 营地遥测特征向量 (`CampTelemetry`)
- 特征维度顺序固定为 5 维：`[sqm_mag, cloud_cover_idx, seeing_arcsec, horizon_clearance_deg, wind_gust_mps]`。
- `sqm_mag`：天空质量仪亮度（mag/arcsec²），合法常规区间 `[16.5, 22.5]`。
- `cloud_cover_idx`：总云量指数，合法区间 `[0.0, 1.0]`。
- `seeing_arcsec`：大气视宁度（角秒），合法区间 `(0.0, 8.0]`。
- `horizon_clearance_deg`：地平线可观测仰角余量（度），合法区间 `[0.0, 90.0]`。
- `wind_gust_mps`：瞬时阵风（m/s），合法区间 `[0.0, 35.0]`。
- 月落暗夜窗 `[moonset_start_utc, moonset_end_utc)` 与晴空窗 `[clear_start_utc, clear_end_utc)` 均为半开 UTC 区间；若任一区间 `start >= end`，则该营地进入隔离清单并标记原因码 `ERR_INVALID_HALF_OPEN_WINDOW`。

## 2. 核心数学定义与容限

### 2.1 在线 Welford 归一化
对第 $k$ 维特征样本序列 $\{x_i\}_{i=1}^N$：
- $\mu_i = \mu_{i-1} + \frac{x_i - \mu_{i-1}}{i}$
- $M_{2,i} = M_{2,i-1} + (x_i - \mu_{i-1})(x_i - \mu_i)$
- 总体方差 $\sigma^2 = \frac{M_{2,N}}{N}$（若 $N < 1$ 则使用先验均值与方差），标准差 $\sigma_{\text{safe}} = \sqrt{\max(0.0, \sigma^2) + \epsilon}$，其中 $\epsilon = 10^{-8}$。
- 标准化特征 $z_k = \frac{x_k - \mu_k}{\sigma_{\text{safe},k}}$。推理期锁定冻结统计量，不随同批次其他样本漂移。

### 2.2 平移稳定 Softmax、温度校准与自由能拒识
给定候选原始得分向量 $\mathbf{s} = (s_1, \dots, s_M)$ 与温度参数 $T > 0$：
- $\tilde{s}_j = \frac{s_j}{T}$，$\tilde{s}_{\max} = \max_j \tilde{s}_j$
- $\text{LogSumExp}(\mathbf{s} / T) = \tilde{s}_{\max} + \ln \sum_{j=1}^M \exp(\tilde{s}_j - \tilde{s}_{\max})$
- 校准概率 $p_j = \exp(\tilde{s}_j - \text{LogSumExp}(\mathbf{s} / T))$，并在 `Decimal(1e-12)` 量化格点上把微小残差吸收到最大概率项上以保证 $\sum_{j=1}^M p_j = 1.000000000000$。
- 相对 `Decimal(prec=50)` 参考基线的最大绝对误差 `< 1e-9`。
- 单个候选在 4 类天空质量原型通道（深空极暗、高原良夜、海岸轻霾、城郊光害）上的通道对数得分向量 $\mathbf{u}_j \in \mathbb{R}^4$ 用于计算 Helmholtz 自由能：
  $$F(x_j) = -T \cdot \text{LogSumExp}(\mathbf{u}_j / T)$$
  当 $F(x_j) > E_{\text{ood}}$（默认 `-1.45`）或物理边界越界时，触发 `OOD_REJECTED` 拒识。

### 2.3 Hamilton 最大余额配额与滑动窗口打散
设有效可排候选中各地貌需求权重为 $w_t$，目标容量 $K = \min(\text{slate\_size}, |\text{eligible}|)$：
- 理论配额 $q_t = K \cdot \frac{w_t}{\sum_u w_u}$，先取整数部分 $\lfloor q_t \rfloor$，剩余名额 $R = K - \sum_t \lfloor q_t \rfloor$ 按小数余额 $q_t - \lfloor q_t \rfloor$ 降序（同余数按地貌字典序）逐一补齐，严格满足 $\sum_t Q_t = K$。
- 滑动窗口尺寸 $W$ 内限制同地貌出现次数 $\le c_{\text{terrain}}$、同 Bortle 等级 $\le c_{\text{bortle}}$，若受限于供给不足需放松窗口则标记 `WINDOW_RELAXED` 或 `QUOTA_RELAXED`。

### 2.4 半开窗交集与晴空衰减重排
有效观测净窗口为三区间半开交集：
$$I_j = [\text{obs\_start}, \text{obs\_end}) \cap [\text{moonset\_start}, \text{moonset\_end}) \cap [\text{clear\_start}, \text{clear\_end})$$
交集时长 $L_j = \max(0, \text{end}(I_j) - \text{start}(I_j))$（秒），覆盖率 $r_j = \frac{L_j}{\text{obs\_end} - \text{obs\_start}}$。
以窗口剩余中点偏移 $\Delta t_j$（分钟）与半衰期 $H$ 计算时效衰减因子：
$$d_j = r_j \cdot 2^{-\Delta t_j / H}$$
终排分 $\text{final\_score}_j = (1 - \alpha)\,\text{fine\_prob}_j + \alpha\, d_j$。若候选池为空或无任何营地满足最低净晴空时长，返回安全状态码 `EMPTY_POOL` / `ALL_OOD_REJECTED` / `NO_CLEAR_WINDOW`，不产生除零异常。

## 3. 错误码与状态传播规范
- `ERR_INVALID_EXPEDITION` (HTTP 400)：观测参数缺失、类型错误或时间窗口 `start >= end`。
- `ERR_INVALID_HALF_OPEN_WINDOW` (隔离原因码)：单条营地月落或晴空窗口无效。
- `OOD_REJECTED` (拒识原因码)：自由能超阈或光害传感器越界。
- `ERR_STALE_POLICY_VERSION` (HTTP 409 / 400)：发布或回滚传入过期版本号。
- `ERR_CYCLE_DETECTED` (HTTP 400)：阶段依赖图存在环路。
- `ERR_ARCHIVE_EXPORT_FALLBACK` (降级标志)：导出路径不可写时保留数据库记录并回退响应。
