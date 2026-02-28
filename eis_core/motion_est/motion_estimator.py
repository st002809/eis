"""
运动估计模块控制器
"""
from typing import Dict, Any, List
import numpy as np

from .base import MotionEstAlgorithm
from .algorithms import (
    KalmanFilter,
    GaussianSmoother,
    MedianSmoother,
    SlidingWindowSmoother
)
from eis_data.data_storage import MotionData, TrajectoryData


class MotionEstimator:
    """
    运动估计模块控制器
    管理多种运动估计算法，提供统一接口
    """

    # 算法注册表
    ALGORITHMS = {
        'Kalman': KalmanFilter,
        'Gaussian': GaussianSmoother,
        'Median': MedianSmoother,
        'SlidingWindow': SlidingWindowSmoother,
    }

    def __init__(self, algorithm_name: str, config: Dict[str, Any]):
        """
        初始化运动估计模块

        Args:
            algorithm_name: 算法名称
            config: 配置参数
        """
        if algorithm_name not in self.ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {algorithm_name}. "
                           f"Available: {list(self.ALGORITHMS.keys())}")

        self.algorithm_name = algorithm_name
        self.config = config

        # 创建算法实例
        algorithm_class = self.ALGORITHMS[algorithm_name]
        self.algorithm = algorithm_class(config)

        # 缓存运动历史
        self._motion_history: List[MotionData] = []
        self._trajectory_cache: List[TrajectoryData] = []

    def add_motion(self, motion: MotionData):
        """
        添加运动数据

        Args:
            motion: 运动数据
        """
        self._motion_history.append(motion)

    def estimate(self) -> List[TrajectoryData]:
        """
        估计平滑轨迹

        Returns:
            轨迹数据列表
        """
        if not self._motion_history:
            return []

        # 使用算法估计轨迹
        trajectories = self.algorithm.estimate(self._motion_history)
        self._trajectory_cache = trajectories

        return trajectories

    def get_trajectory(self, frame_index: int) -> TrajectoryData:
        """
        获取指定帧的轨迹数据

        Args:
            frame_index: 帧索引

        Returns:
            轨迹数据
        """
        for trajectory in reversed(self._trajectory_cache):
            if trajectory.frame_index == frame_index:
                return trajectory

        # 如果缓存中没有，尝试重新估计
        trajectories = self.estimate()
        for trajectory in reversed(trajectories):
            if trajectory.frame_index == frame_index:
                return trajectory

        raise ValueError(f"No trajectory found for frame {frame_index}")

    def get_algorithm_name(self) -> str:
        """获取当前算法名称"""
        return self.algorithm_name

    @classmethod
    def get_available_algorithms(cls) -> list:
        """获取可用算法列表"""
        return list(cls.ALGORITHMS.keys())

    def switch_algorithm(self, algorithm_name: str, config: Dict[str, Any]):
        """
        切换算法

        Args:
            algorithm_name: 新算法名称
            config: 新算法配置
        """
        if algorithm_name not in self.ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {algorithm_name}")

        self.algorithm_name = algorithm_name
        self.config = config
        algorithm_class = self.ALGORITHMS[algorithm_name]
        self.algorithm = algorithm_class(config)

        # 清空缓存
        self._trajectory_cache.clear()

    def clear_history(self):
        """清空历史数据"""
        self._motion_history.clear()
        self._trajectory_cache.clear()
