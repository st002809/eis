# EIS API 文档

## 模块接口说明

### 1. 运动计算模块 (MotionCalculator)

#### 接口定义
```python
class MotionCalculator:
    def __init__(self, algorithm_name: str, config: Dict[str, Any])
    def calculate(self, frame_prev: np.ndarray, frame_curr: np.ndarray,
                  frame_index: int, timestamp: float) -> MotionData
    def switch_algorithm(self, algorithm_name: str, config: Dict[str, Any])
    @classmethod
    def get_available_algorithms(cls) -> list
```

#### 输入
- `frame_prev`: 前一帧图像（BGR或灰度）
- `frame_curr`: 当前帧图像（BGR或灰度）
- `frame_index`: 帧索引（整数）
- `timestamp`: 时间戳（秒，浮点数）

#### 输出 (MotionData)
```python
@dataclass
class MotionData:
    timestamp: float           # 时间戳
    frame_index: int           # 帧索引
    dx: float                  # X方向平移（像素）
    dy: float                  # Y方向平移（像素）
    dz: float                  # Z方向平移（深度变化）
    rx: float                  # X轴旋转（弧度）
    ry: float                  # Y轴旋转（弧度）
    rz: float                  # Z轴旋转（弧度）
    confidence: float         # 计算置信度 [0-1]
    algorithm: str             # 算法名称
    features_count: int        # 检测到的特征点数量
    matched_features: int      # 成功匹配的特征点数量
```

#### 支持的算法
- **ORB**: ORB特征匹配（快速，实时性优）
- **SIFT**: SIFT特征匹配（精度高，实时性一般）
- **KLT**: KLT稀疏光流（实时性优）
- **Farneback**: Farneback稠密光流（精度高，实时性一般）

---

### 2. 运动估计模块 (MotionEstimator)

#### 接口定义
```python
class MotionEstimator:
    def __init__(self, algorithm_name: str, config: Dict[str, Any])
    def add_motion(self, motion: MotionData)
    def estimate(self) -> List[TrajectoryData]
    def get_trajectory(self, frame_index: int) -> TrajectoryData
    def switch_algorithm(self, algorithm_name: str, config: Dict[str, Any])
    def clear_history(self)
```

#### 输入
- `motion`: 运动计算模块输出的MotionData对象

#### 输出 (TrajectoryData)
```python
@dataclass
class TrajectoryData:
    timestamp: float
    frame_index: int
    # 平滑后的运动（有效运动）
    dx_smooth: float
    dy_smooth: float
    dz_smooth: float
    rx_smooth: float
    ry_smooth: float
    rz_smooth: float
    # 干扰分量（需要补偿）
    dx_interference: float
    dy_interference: float
    dz_interference: float
    rx_interference: float
    ry_interference: float
    rz_interference: float
    algorithm: str
    prediction_error: float
```

#### 支持的算法
- **Kalman**: 卡尔曼滤波（精度高，自适应）
- **Gaussian**: 高斯滤波（平滑效果好）
- **Median**: 中值滤波（抗噪能力强）
- **SlidingWindow**: 滑动窗口平滑（简单高效）

---

### 3. 运动补偿模块 (MotionCompensator)

#### 接口定义
```python
class MotionCompensator:
    def __init__(self, algorithm_name: str, config: Dict[str, Any],
                 edge_processor: EdgeProcessor)
    def compensate(self, frame: np.ndarray, trajectory: TrajectoryData,
                   frame_index: int, timestamp: float) -> tuple[np.ndarray, CompensatedFrameData]
    def switch_algorithm(self, algorithm_name: str, config: Dict[str, Any])
```

#### 输入
- `frame`: 原始帧图像（BGR）
- `trajectory`: 运动估计模块输出的TrajectoryData对象
- `frame_index`: 帧索引
- `timestamp`: 时间戳

#### 输出
- `compensated_frame`: 补偿后的帧图像（BGR）
- `compensated_data`: 补偿数据对象

```python
@dataclass
class CompensatedFrameData:
    timestamp: float
    frame_index: int
    transform_matrix: np.ndarray    # 3x3变换矩阵
    crop_region: Dict[str, int]    # 裁剪区域 {x, y, width, height}
    scale_factor: float            # 缩放因子
    algorithm: str
    interpolation: str
    edge_loss: float               # 边缘损失比例
```

#### 支持的算法
- **Affine**: 仿射变换（快速，适合平移+旋转）
- **Homography**: 透视变换（精度高，适合复杂运动）
- **Rigid**: 刚性变换（无缩放，适合纯旋转）

#### 边缘处理
- 裁剪核心区域（可配置比例，默认85%）
- 放大至原始分辨率
- 支持多种插值方法（双线性、双三次、最近邻）

---

### 4. 数据存储模块 (DataStorage)

#### 接口定义
```python
class DataStorage:
    def __init__(self, storage_dir: str = './data_output',
                 format: str = 'pickle', cache_size: int = 1000)
    def store_motion(self, data: MotionData)
    def store_trajectory(self, data: TrajectoryData)
    def store_compensated(self, data: CompensatedFrameData)
    def get_motion(self, frame_index: int) -> Optional[MotionData]
    def get_trajectory(self, frame_index: int) -> Optional[TrajectoryData]
    def get_compensated(self, frame_index: int) -> Optional[CompensatedFrameData]
    def flush_all()
    def clear_cache()
```

#### 支持的存储格式
- **pickle**: Python原生序列化格式
- **json**: 人类可读的文本格式
- **h5**: HDF5二进制格式（高效）

---

### 5. 性能评估模块 (EISEvaluator)

#### 接口定义
```python
class EISEvaluator:
    def __init__(self, config: Dict[str, Any], thresholds: Dict[str, float])
    def set_algorithm_combo(self, motion_calc: str, motion_est: str, motion_comp: str)
    def start_evaluation()
    def record_module_time(self, module_name: str, time_ms: float)
    def evaluate_accuracy(self) -> Dict[str, Any]
    def generate_report(self, output_path: str, accuracy_results: Optional[Dict[str, Any]] = None)
```

#### 精度评估指标

##### 运动计算模块
- **fundamental_error**: 对极几何约束误差（阈值: 1像素）
- **reprojection_error**: 重投影误差（阈值: 2像素）
- **matching_accuracy**: 特征点匹配准确率（阈值: 90%）

##### 运动估计模块
- **trajectory_translation_error**: 平滑轨迹平移误差（阈值: 1像素）
- **trajectory_rotation_error**: 平滑轨迹旋转误差（阈值: 0.5度）
- **interference_residual**: 干扰分量残留率（阈值: 5%）

##### 运动补偿模块
- **frame_offset_std**: 帧间偏移量标准差（阈值: 1.5像素）
- **distortion_index**: 画面畸变指数（阈值: 0.05）
- **content_retention**: 核心区域内容保留率（阈值: 95%）

---

### 6. 主流程控制器 (EISController)

#### 接口定义
```python
class EISController:
    def __init__(self, config_path: Optional[str] = None)
    def process_frame(self, frame: np.ndarray) -> Optional[Tuple[np.ndarray, int]]
    def process_video(self, input_path: str, output_path: str,
                       start_time: float = 0.0, duration: Optional[float] = None,
                       show_progress: bool = True)
    def switch_algorithm(self, module: str, algorithm_name: str)
    def get_statistics(self) -> Dict[str, Any]
    def reset()
```

#### 使用示例
```python
from eis_main.eis_controller import EISController

# 创建控制器
controller = EISController(config_path='configs/default_config.yaml')

# 处理视频文件
controller.process_video(
    input_path='input.mp4',
    output_path='output.mp4',
    show_progress=True
)

# 切换算法
controller.switch_algorithm('motion_calc', 'KLT')

# 实时处理
while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = controller.process_frame(frame)
    if result is not None:
        stabilized_frame, frame_idx = result
        cv2.imshow('Stabilized', stabilized_frame)
        cv2.waitKey(1)
```

---

## 数据标准化格式

### 运动数据标准格式
所有运动相关数据使用统一的6自由度表示：
- 平移: (dx, dy, dz) - X/Y方向平移（像素），Z方向深度变化
- 旋转: (rx, ry, rz) - 绕X/Y/Z轴的旋转（弧度）

### 时间戳格式
- 使用Unix时间戳（秒，浮点数）
- 精度到毫秒级别

### 帧索引
- 从0开始递增的整数
- 用于数据关联和追溯

---

## 配置参数说明

### 全局配置 (global)
```yaml
fps: 30                      # 目标帧率
max_delay_frames: 125        # 最大延迟帧数（5秒@25fps）
resolution: [1920, 1080]     # 输出分辨率
use_gpu: false               # 是否使用GPU
verbose: true                # 是否输出详细日志
```

### 运动计算配置 (motion_calc)
```yaml
algorithm: "ORB"             # 算法名称
max_features: 1000           # 最大特征点数
feature_quality: 0.01        # 特征点质量阈值
min_distance: 7              # 特征点最小间距
```

### 运动估计配置 (motion_est)
```yaml
algorithm: "Kalman"          # 算法名称
```

### 运动补偿配置 (motion_comp)
```yaml
algorithm: "Affine"          # 算法名称
interpolation: "Bilinear"    # 插值方法
```

### 边缘处理配置 (edge_proc)
```yaml
enabled: true                # 是否启用边缘处理
core_region_ratio: 0.85      # 核心区域占比（≥0.8）
interpolation: "Bicubic"     # 插值方法
crop_mode: "center"         # 裁剪模式
min_content_ratio: 0.95      # 最小内容保留率
```
