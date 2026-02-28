"""
配置管理模块
"""
import yaml
import os
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class GlobalConfig:
    """全局配置"""
    fps: int = 30
    max_delay_frames: int = 125
    resolution: list = field(default_factory=lambda: [1920, 1080])
    use_gpu: bool = False
    verbose: bool = True


@dataclass
class MotionCalcConfig:
    """运动计算配置"""
    algorithm: str = "ORB"
    max_features: int = 1000
    feature_quality: float = 0.01
    min_distance: int = 7
    orb_params: Dict[str, Any] = field(default_factory=dict)
    sift_params: Dict[str, Any] = field(default_factory=dict)
    klt_params: Dict[str, Any] = field(default_factory=dict)
    farneback_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MotionEstConfig:
    """运动估计配置"""
    algorithm: str = "Kalman"
    kalman_params: Dict[str, Any] = field(default_factory=dict)
    gaussian_params: Dict[str, Any] = field(default_factory=dict)
    median_params: Dict[str, Any] = field(default_factory=dict)
    sliding_window_params: Dict[str, Any] = field(default_factory=dict)
    bezier_params: Dict[str, Any] = field(default_factory=dict)
    spline_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MotionCompConfig:
    """运动补偿配置"""
    algorithm: str = "Affine"
    interpolation: str = "Bilinear"
    affine_params: Dict[str, Any] = field(default_factory=dict)
    homography_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EdgeProcConfig:
    """边缘处理配置"""
    enabled: bool = True
    core_region_ratio: float = 0.85
    interpolation: str = "Bicubic"
    crop_mode: str = "center"
    min_content_ratio: float = 0.95


@dataclass
class EvaluationConfig:
    """性能评估配置"""
    enabled: bool = False
    save_intermediate: bool = True
    output_format: str = "HTML"
    motion_calc_thresholds: Dict[str, float] = field(default_factory=dict)
    motion_est_thresholds: Dict[str, float] = field(default_factory=dict)
    motion_comp_thresholds: Dict[str, float] = field(default_factory=dict)
    efficiency_params: Dict[str, float] = field(default_factory=dict)
    resources_params: Dict[str, float] = field(default_factory=dict)


class ConfigManager:
    """
    配置管理器
    加载、验证和管理配置
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化配置管理器

        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self._config: Dict[str, Any] = {}

        if config_path and os.path.exists(config_path):
            self.load_config(config_path)
        else:
            self._load_default_config()

    def load_config(self, config_path: str):
        """
        加载配置文件

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self._config = yaml.safe_load(f)

        self.config_path = config_path

    def save_config(self, output_path: str):
        """
        保存配置到文件

        Args:
            output_path: 输出文件路径
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(self._config, f, allow_unicode=True, default_flow_style=False)

    def _load_default_config(self):
        """加载默认配置"""
        # 设置默认值
        self._config = {
            'global': {
                'fps': 30,
                'max_delay_frames': 125,
                'resolution': [1920, 1080],
                'use_gpu': False,
                'verbose': True
            },
            'motion_calc': {
                'algorithm': 'ORB',
                'max_features': 1000,
                'feature_quality': 0.01,
                'min_distance': 7
            },
            'motion_est': {
                'algorithm': 'Kalman'
            },
            'motion_comp': {
                'algorithm': 'Affine',
                'interpolation': 'Bilinear'
            },
            'edge_proc': {
                'enabled': True,
                'core_region_ratio': 0.85,
                'interpolation': 'Bicubic'
            },
            'evaluation': {
                'enabled': False
            }
        }

    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置项

        Args:
            key: 配置键（支持点号分隔，如 'motion_calc.algorithm'）
            default: 默认值

        Returns:
            配置值
        """
        keys = key.split('.')
        value = self._config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any):
        """
        设置配置项

        Args:
            key: 配置键（支持点号分隔）
            value: 配置值
        """
        keys = key.split('.')
        config = self._config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def get_global_config(self) -> GlobalConfig:
        """获取全局配置"""
        return GlobalConfig(
            fps=self.get('global.fps', 30),
            max_delay_frames=self.get('global.max_delay_frames', 125),
            resolution=self.get('global.resolution', [1920, 1080]),
            use_gpu=self.get('global.use_gpu', False),
            verbose=self.get('global.verbose', True)
        )

    def get_motion_calc_config(self) -> MotionCalcConfig:
        """获取运动计算配置"""
        return MotionCalcConfig(
            algorithm=self.get('motion_calc.algorithm', 'ORB'),
            max_features=self.get('motion_calc.max_features', 1000),
            feature_quality=self.get('motion_calc.feature_quality', 0.01),
            min_distance=self.get('motion_calc.min_distance', 7),
            orb_params=self.get('motion_calc.orb', {}),
            sift_params=self.get('motion_calc.sift', {}),
            klt_params=self.get('motion_calc.klt', {}),
            farneback_params=self.get('motion_calc.farneback', {})
        )

    def get_motion_est_config(self) -> MotionEstConfig:
        """获取运动估计配置"""
        return MotionEstConfig(
            algorithm=self.get('motion_est.algorithm', 'Kalman'),
            kalman_params=self.get('motion_est.kalman', {}),
            gaussian_params=self.get('motion_est.gaussian', {}),
            median_params=self.get('motion_est.median', {}),
            sliding_window_params=self.get('motion_est.sliding_window', {}),
            bezier_params=self.get('motion_est.bezier', {}),
            spline_params=self.get('motion_est.spline', {})
        )

    def get_motion_comp_config(self) -> MotionCompConfig:
        """获取运动补偿配置"""
        return MotionCompConfig(
            algorithm=self.get('motion_comp.algorithm', 'Affine'),
            interpolation=self.get('motion_comp.interpolation', 'Bilinear'),
            affine_params=self.get('motion_comp.affine', {}),
            homography_params=self.get('motion_comp.homography', {})
        )

    def get_edge_proc_config(self) -> EdgeProcConfig:
        """获取边缘处理配置"""
        return EdgeProcConfig(
            enabled=self.get('edge_proc.enabled', True),
            core_region_ratio=self.get('edge_proc.core_region_ratio', 0.85),
            interpolation=self.get('edge_proc.interpolation', 'Bicubic'),
            crop_mode=self.get('edge_proc.crop_mode', 'center'),
            min_content_ratio=self.get('edge_proc.min_content_ratio', 0.95)
        )

    def get_evaluation_config(self) -> EvaluationConfig:
        """获取性能评估配置"""
        return EvaluationConfig(
            enabled=self.get('evaluation.enabled', False),
            save_intermediate=self.get('evaluation.save_intermediate', True),
            output_format=self.get('evaluation.output_format', 'HTML'),
            motion_calc_thresholds=self.get('evaluation.motion_calc_thresholds', {}),
            motion_est_thresholds=self.get('evaluation.motion_est_thresholds', {}),
            motion_comp_thresholds=self.get('evaluation.motion_comp_thresholds', {}),
            efficiency_params=self.get('evaluation.efficiency', {}),
            resources_params=self.get('evaluation.resources', {})
        )

    def validate_config(self) -> bool:
        """
        验证配置的有效性

        Returns:
            是否有效
        """
        # 验证全局配置
        if self.get('global.max_delay_frames', 0) <= 0:
            raise ValueError("max_delay_frames must be positive")

        if self.get('global.fps', 0) <= 0:
            raise ValueError("fps must be positive")

        # 验证边缘处理配置
        core_ratio = self.get('edge_proc.core_region_ratio', 0)
        if not (0.7 <= core_ratio <= 1.0):
            raise ValueError("core_region_ratio must be between 0.7 and 1.0")

        return True
