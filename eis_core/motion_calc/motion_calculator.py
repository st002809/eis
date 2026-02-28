"""
运动计算模块控制器
"""
from typing import Dict, Any
import numpy as np

from .base import MotionCalcAlgorithm
from .algorithms import (
    ORBFeatureMatcher,
    SIFTFeatureMatcher,
    KLTOpticalFlow,
    FarnebackOpticalFlow
)
from eis_data.data_storage import MotionData


class MotionCalculator:
    """
    运动计算模块控制器
    管理多种运动计算算法，提供统一接口
    """

    # 算法注册表
    ALGORITHMS = {
        'ORB': ORBFeatureMatcher,
        'SIFT': SIFTFeatureMatcher,
        'KLT': KLTOpticalFlow,
        'Farneback': FarnebackOpticalFlow,
    }

    def __init__(self, algorithm_name: str, config: Dict[str, Any]):
        """
        初始化运动计算模块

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

    def calculate(self, frame_prev: np.ndarray, frame_curr: np.ndarray,
                  frame_index: int, timestamp: float) -> MotionData:
        """
        计算帧间运动

        Args:
            frame_prev: 前一帧
            frame_curr: 当前帧
            frame_index: 帧索引
            timestamp: 时间戳

        Returns:
            运动数据
        """
        return self.algorithm.calculate(frame_prev, frame_curr, frame_index, timestamp)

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
        algorithm_class = self.ALGORITHMS[algorithm_name]
        self.algorithm = algorithm_class(config)
