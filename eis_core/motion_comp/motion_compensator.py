"""
运动补偿模块控制器
"""
from typing import Dict, Any
import numpy as np

from .base import MotionCompAlgorithm
from .algorithms import (
    AffineCompensator,
    HomographyCompensator,
    RigidCompensator
)
from .edge_processor import EdgeProcessor
from eis_data.data_storage import TrajectoryData, CompensatedFrameData


class MotionCompensator:
    """
    运动补偿模块控制器
    管理多种运动补偿算法和边缘处理
    """

    # 算法注册表
    ALGORITHMS = {
        'Affine': AffineCompensator,
        'Homography': HomographyCompensator,
        'Rigid': RigidCompensator,
    }

    def __init__(self, algorithm_name: str, config: Dict[str, Any],
                 edge_processor: EdgeProcessor):
        """
        初始化运动补偿模块

        Args:
            algorithm_name: 算法名称
            config: 配置参数
            edge_processor: 边缘处理器
        """
        if algorithm_name not in self.ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {algorithm_name}. "
                           f"Available: {list(self.ALGORITHMS.keys())}")

        self.algorithm_name = algorithm_name
        self.config = config

        # 创建算法实例
        algorithm_class = self.ALGORITHMS[algorithm_name]
        self.algorithm = algorithm_class(config)

        # 边缘处理器
        self.edge_processor = edge_processor

    def compensate(self, frame: np.ndarray, trajectory: TrajectoryData,
                   frame_index: int, timestamp: float) -> tuple[np.ndarray, CompensatedFrameData]:
        """
        补偿帧运动

        Args:
            frame: 原始帧
            trajectory: 轨迹数据
            frame_index: 帧索引
            timestamp: 时间戳

        Returns:
            (补偿后的帧, 补偿数据)
        """
        # 使用算法补偿运动
        compensated_frame = self.algorithm.compensate(frame, trajectory)

        # 创建临时补偿数据（获取变换矩阵）
        temp_compensated_data = CompensatedFrameData(
            timestamp=timestamp,
            frame_index=frame_index,
            transform_matrix=self.algorithm._create_transform_matrix(
                trajectory.dx_interference,
                trajectory.dy_interference,
                trajectory.rz_interference
            ),
            crop_region={'x': 0, 'y': 0, 'width': frame.shape[1], 'height': frame.shape[0]},
            scale_factor=1.0,
            algorithm=self.algorithm_name,
            interpolation=self.config.get('interpolation', 'Bilinear'),
            edge_loss=0.0
        )

        # 应用边缘处理
        final_frame, final_compensated_data = self.edge_processor.process(
            compensated_frame,
            temp_compensated_data.transform_matrix,
            frame_index,
            timestamp
        )

        # 更新补偿数据中的算法名称
        final_compensated_data.algorithm = self.algorithm_name

        return final_frame, final_compensated_data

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
