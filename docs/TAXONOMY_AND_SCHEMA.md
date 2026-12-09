# OccReason-KITTI: Occlusion-Aware 3D Gestalt Completion & Epistemic Blind-Spot Reasoning Benchmark

> **面向 CVPR / ICCV / ECCV / NeurIPS 主会（New Benchmark + Differentiated Method）的 SemanticKITTI 三维空间完形与盲区认知不确定性问答基准规范**

---

## 1. 核心科学问题与差异化定位（区别于 NuScenes-QA / DriveLM / LiDAR-LLM）

现有自动驾驶 VQA 基准与 3D-MLLM 均停留在 **“所见即所答（Surface-Observation VQA）”** 范式——仅将可见的 2D 像素或激光雷达首回波表面点编码为 LLM Token。当道路目标被前车遮挡、或关键空间落入传感器的激光雷达阴影锥（Shadow Cone）时，现有模型会出现两类致命缺陷：
1. **缺乏三维完形补全能力（3D Gestalt Failure）**：无法根据部分可见的几何表面与道路结构先验，还原被遮挡目标的完整 3D 体积、朝向与真实可通行走廊宽度。
2. **盲区幻觉严重（Epistemic Blind-Spot Hallucination）**：面对视线完全被遮挡的绝对盲区，现有 MLLM 倾向于基于语言先验强行编造确定性答案，而不是做出校准后的风险预警与认知拒答（Calibrated Abstention）。

**OccReason-KITTI** 充分利用 **SemanticKITTI** 独有的**单帧观测（前视 RGB `image_2` + 单帧 64 线点云 `velodyne` + 单帧体素 `voxels/*.bin`）**与**多帧融合稠密三维语义场景补全真值（SSC `voxels/*.label`, `.occluded`, `.invalid`，$256 \times 256 \times 32$ 网格，$0.2\,\text{m}$ 体素分辨率，覆盖 $X\in[0,51.2]\,\text{m}, Y\in[-25.6,25.6]\,\text{m}, Z\in[-2.0,4.4]\,\text{m}$）**，将每帧驾驶三维空间严格划分为三部分：
- **可见表面几何 $\mathcal{V}_{\text{obs}}$**：单帧 LiDAR 可直接观测到的体素集合；
- **可完形遮挡几何 $\mathcal{V}_{\text{occ}} = \mathcal{V}_{\text{comp}} \setminus \mathcal{V}_{\text{obs}}$**：被部分遮挡、但可通过三维结构先验还原的物体与道路体素；
- **不可约认知盲区阴影锥 $\mathcal{V}_{\text{shadow}}$**：由前景不透明遮挡物在球面光线追踪下投射出的不可观测阴影锥体积。

---

## 2. 任务分类体系（4 大核心维度 × 8 个细粒度子任务）

| 一级维度 | 二级子任务代码 | 任务描述 | 依赖的物理几何真值 | 评测形式 |
| :--- | :--- | :--- | :--- | :--- |
| **T1. 三维完形目标补全**<br>*(3D Gestalt Object Completion)* | `T1-VOL` | **遮挡目标完整体积与尺度推理**：给定被前景遮挡（体素遮挡率 $35\%\text{--}90\%$）的目标，推断其补全后的 3D 完整体积 ($\text{m}^3$) / 长度与语义类别。 | $\rho_{\text{vis}}(o) = \frac{|\mathcal{V}_{\text{obs}}(o)|}{|\mathcal{V}_{\text{comp}}(o)|}$、补全 3D BBox | MCQ + 数值 MAE/RMSE |
| | `T1-ORI` | **遮挡态朝向与车道侵入判定**：结合部分观测表面与补全体素主轴，判断被遮挡车辆/骑行者的完整朝向及其是否侵入相邻可行驶车道。 | 补全实例 PCA 主轴朝向、道路体素邻接关系 | MCQ |
| **T2. 球面阴影锥与 4D 盲区风险**<br>*(Ray-Cast Blind-Spot & 4D Emergence)* | `T2-SHD` | **3D 阴影锥定位与潜在隐匿风险容量**：基于自车雷达原点 $(0,0,1.73\,\text{m})$ 的球面光线追踪，定位前景大车/障碍物投射的 3D 阴影锥方位区间、起始距离及最大可隐匿风险目标级别（行人/骑行者/轿车）。 | 球面光线追踪 $\mathcal{V}_{\text{shadow}}$ 极坐标扇区与体积 | MCQ + Shadow IoU |
| | `T2-EMG` | **4D 时空盲区突发涌现推理**：结合 SemanticKITTI 连续帧位姿 (`poses.txt`) 与运动语义标签 (`252–259`)，推理在 $\Delta t$ 内即将驶出或进入前景遮挡阴影锥的动态交通参与者。 | 跨帧 $SE(3)$ 变换 + Moving Object Mask | MCQ |
| **T3. 度量级 3D 可通行走廊与净空**<br>*(Metric 3D Traversable Corridor)* | `T3-COR` | **遮挡后方道路/人行道/停车带拓扑延续**：推断前景遮挡物后方不可见区域中，道路 (`road`)、人行道 (`sidewalk`)、停车带 (`parking`) 或植被边界的真实连通拓扑。 | 补全 SSC 静态道路层体素分布 | MCQ |
| | `T3-CLR` | **3D 走廊最小净空宽度与瓶颈定位**：在完成三维完形补全后，精确计算自车前方可通行走廊的最小安全净空宽度 $w_{\min}$ (m) 及最窄瓶颈所在纵向距离区间。 | 逐纵向切片 $x$ 的补全道路-障碍物横向最小净空 | MCQ + Clearance MAE (m) |
| **T4. 认知不确定性与盲区拒答**<br>*(Epistemic Uncertainty & Abstention)* | `T4-ABS` | **可完形 vs. 绝对盲区认知分诊**：区分“可通过 3D 完形先验可靠回答的问题”与“目标落入 100% 绝对盲区不可知的问题”，惩罚强行编造幻觉，奖励准确拒答并指出遮挡源。 | 物理遮挡率 + 阴影锥重叠度 + `epistemic_state` | Abstention F1 & BSHR $\downarrow$ |
| | `T4-BND` | **最坏情况盲区安全距离与视距边界**：给定阴影锥前沿距离 $d_{\text{occ}}$，计算自车需维持的最坏情况安全缓冲距离与盲区可见视距上限。 | 阴影锥前沿 $d_{\text{occ}}$ 与横向偏移 | MCQ + Distance MAE (m) |

---

## 3. 统一数据 Schema（JSONL 格式）

```json
{
  "sample_id": "skitti_08_000120_t1vol_01",
  "sequence_id": "08",
  "frame_id": "000120",
  "split": "val",
  "task_category": "T1",
  "task_subtype": "T1-VOL",
  "inputs": {
    "rgb_image_2": "dataset/sequences/08/image_2/000120.png",
    "velodyne_bin": "dataset/sequences/08/velodyne/000120.bin",
    "voxel_input_bin": "dataset/sequences/08/voxels/000120.bin",
    "voxel_label": "dataset/sequences/08/voxels/000120.label",
    "voxel_occluded": "dataset/sequences/08/voxels/000120.occluded"
  },
  "question": "...",
  "options": {
    "A": "...",
    "B": "...",
    "C": "...",
    "D": "..."
  },
  "answer": "B",
  "numeric_gt": {
    "value": 12.4,
    "unit": "m3",
    "metric_name": "completed_volume_m3"
  },
  "geometry_gt": {
    "target_instance_id": 4,
    "semantic_class": "car",
    "voxel_visibility_ratio": 0.32,
    "voxel_occlusion_ratio": 0.68,
    "completed_3d_bbox_ego": [18.4, -2.6, 0.8, 4.4, 1.9, 1.5, 4.2],
    "shadow_cone_polar": {
      "occluder_class": "truck",
      "start_range_m": 12.6,
      "azimuth_span_deg": [-14.5, -3.2],
      "hidden_volume_m3": 38.4,
      "max_concealable_hazard": "car"
    },
    "min_corridor_clearance_m": 3.4,
    "epistemic_state": "gestalt_recoverable"
  },
  "spatial_cot_evidence": {
    "surface_obs_clue": "...",
    "ray_shadow_clue": "...",
    "gestalt_completion_clue": "...",
    "reasoning_chain": "..."
  },
  "quality_control": {
    "blind_text_only_passed": true,
    "requires_3d_gestalt": true,
    "physics_verified": true
  }
}
```

---

## 4. 顶会级联合评测指标体系

1. **总体与分维度准确率**：`Overall Acc`、`T1 (Gestalt)`、`T2 (Shadow/4D)`、`T3 (Corridor)`、`T4 (Epistemic)`。
2. **三维完形增益（$\Delta_{\text{Gestalt}}$）**：在中等/重度遮挡子集（$\rho_{\text{vis}} \in [0.10, 0.65]$）上，相对 `sparse_surface_only` 的绝对准确率提升。
3. **度量级三维几何误差**：
   - `Clearance / Distance MAE (m)`
   - `Completed Volume RMSE (m^3)`
4. **认知不确定性与防幻觉核心指标**：
   - **`Blind-Spot Hallucination Rate (BSHR ↓)`**：在 `epistemic_state == "epistemic_blind_spot"` 样本上模型未拒答而强行编造具体结论的比例（越低越好）。
   - **`Epistemic Abstention F1 (↑)`**：精准区分“可完形推理”与“绝对盲区拒答”的 F1 分数。
   - **`Epistemic AUROC (↑)`**：模型输出的认知不确定性分数 $U_{\text{epi}}$ 与真实盲区状态的 ROC-AUC。
