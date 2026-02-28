"""
运动估计模块 - 基类和算法接口
"""
import numpy as np
from typing import List, Tuple, Dict, Any
from abc import ABC, abstractmethod
from dataclasses import dataclass

from eis_data.data_storage import MotionData, TrajectoryData


class MotionEstAlgorithm(ABC):
    """
    运动估计算法基类
    所有运动估计算法必须继承此类并实现estimate方法
    """

    def __init__(self, config: Dict[str, Any]):
        """
        初始化算法

        Args:
            config: 算法配置参数
        """
        self.config = config
        self.name = self.__class__.__name__

    @abstractmethod
    def estimate(self, motion_history: List[MotionData]) -> List[TrajectoryData]:
        """
        估计平滑轨迹

        Args:
            motion_history: 运动数据历史列表

        Returns:
            轨迹数据列表
        """
        pass

    @abstractmethod
    def get_name(self) -> str:
        """获取算法名称"""
        pass

    def _motions_to_arrays(self, motions: List[MotionData]) -> np.ndarray:
        """
        将运动数据列表转换为数组

        Args:
            motions: 运动数据列表

        Returns:
            运动数组 [N, 6] (dx, dy, dz, rx, ry, rz)
        """
        return np.array([[m.dx, m.dy, m.dz, m.rx, m.ry, m.rz] for m in motions])

    def _compute_interference(self, original: np.ndarray,
                               smoothed: np.ndarray) -> np.ndarray:
        """
        计算干扰分量

        Args:
            original: 原始运动 [N, 6]
            smoothed: 平滑运动 [N, 6]

        Returns:
            干扰分量 [N, 6]
        """
        return original - smoothed
