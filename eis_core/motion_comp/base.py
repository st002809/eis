"""
运动补偿模块 - 基类和算法接口
"""
import cv2
import numpy as np
from typing import Tuple, Dict, Any
from abc import ABC, abstractmethod

from eis_data.data_storage import TrajectoryData


class MotionCompAlgorithm(ABC):
    """
    运动补偿算法基类
    所有运动补偿算法必须继承此类并实现compensate方法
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
    def compensate(self, frame: np.ndarray, trajectory: TrajectoryData) -> np.ndarray:
        """
        补偿帧运动

        Args:
            frame: 原始帧
            trajectory: 轨迹数据

        Returns:
            补偿后的帧
        """
        pass

    @abstractmethod
    def get_name(self) -> str:
        """获取算法名称"""
        pass

    def _create_transform_matrix(self, dx: float, dy: float, rz: float) -> np.ndarray:
        """
        创建变换矩阵

        Args:
            dx: X方向平移
            dy: Y方向平移
            rz: 旋转角度

        Returns:
            3x3变换矩阵
        """
        # 创建旋转和平移矩阵
        cos_theta = np.cos(rz)
        sin_theta = np.sin(rz)

        transform = np.eye(3, dtype=np.float32)
        transform[0, 0] = cos_theta
        transform[0, 1] = -sin_theta
        transform[0, 2] = -dx
        transform[1, 0] = sin_theta
        transform[1, 1] = cos_theta
        transform[1, 2] = -dy

        return transform
