"""
运动计算模块 - 基类和算法接口
"""
import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any
from abc import ABC, abstractmethod
from dataclasses import dataclass

from eis_data.data_storage import MotionData


@dataclass
class FeatureMatches:
    """特征匹配结果"""
    keypoints_prev: np.ndarray  # 前一帧关键点 [N, 2]
    keypoints_curr: np.ndarray  # 当前帧关键点 [N, 2]
    matches: np.ndarray  # 匹配索引 [M, 2]
    confidence: np.ndarray  # 匹配置信度 [M]


class MotionCalcAlgorithm(ABC):
    """
    运动计算算法基类
    所有运动计算算法必须继承此类并实现calculate方法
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
    def calculate(self, frame_prev: np.ndarray, frame_curr: np.ndarray,
                  frame_index: int, timestamp: float) -> MotionData:
        """
        计算帧间运动

        Args:
            frame_prev: 前一帧图像（灰度或彩色）
            frame_curr: 当前帧图像（灰度或彩色）
            frame_index: 当前帧索引
            timestamp: 时间戳

        Returns:
            运动数据
        """
        pass

    @abstractmethod
    def get_name(self) -> str:
        """获取算法名称"""
        pass

    def _compute_affine_from_matches(self, keypoints_prev: np.ndarray,
                                     keypoints_curr: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        从特征匹配计算仿射变换和置信度

        Args:
            keypoints_prev: 前一帧关键点 [N, 2]
            keypoints_curr: 当前帧关键点 [N, 2]

        Returns:
            (变换矩阵, 置信度)
        """
        if len(keypoints_prev) < 3:
            return np.eye(3), 0.0

        # 计算仿射变换
        transform, inliers = cv2.estimateAffinePartial2D(
            keypoints_curr, keypoints_prev, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )

        if transform is None:
            return np.eye(3), 0.0

        # 扩展到3x3矩阵
        transform_3x3 = np.eye(3)
        transform_3x3[:2, :3] = transform

        # 计算置信度（内点比例）
        confidence = np.sum(inliers) / len(keypoints_prev) if len(inliers) > 0 else 0.0

        return transform_3x3, confidence

    def _decompose_transform(self, transform: np.ndarray) -> Tuple[float, float, float, float, float, float]:
        """
        分解变换矩阵为6自由度运动分量

        Args:
            transform: 3x3变换矩阵

        Returns:
            (dx, dy, dz, rx, ry, rz)
        """
        # 提取平移分量
        dx, dy = transform[0, 2], transform[1, 2]

        # 提取旋转分量（假设为小角度）
        rx = np.arctan2(-transform[1, 0], transform[1, 1])
        ry = np.arctan2(transform[0, 1], transform[0, 0])

        # 缩放分量（深度变化近似）
        scale_x = np.sqrt(transform[0, 0]**2 + transform[0, 1]**2)
        scale_y = np.sqrt(transform[1, 0]**2 + transform[1, 1]**2)
        dz = (scale_x + scale_y) / 2 - 1.0

        # 旋转分量rz（来自非对角元素）
        rz = (transform[0, 1] - transform[1, 0]) / 2.0

        return dx, dy, dz, rx, ry, rz
