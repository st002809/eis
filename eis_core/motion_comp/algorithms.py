"""
运动补偿算法实现
"""
import cv2
import numpy as np
from typing import Tuple, Dict, Any

from .base import MotionCompAlgorithm
from eis_data.data_storage import TrajectoryData


class AffineCompensator(MotionCompAlgorithm):
    """
    仿射变换补偿算法
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        affine_config = config.get('affine', {})
        border_mode_map = {
            'constant': cv2.BORDER_CONSTANT,
            'reflect': cv2.BORDER_REFLECT,
            'replicate': cv2.BORDER_REPLICATE,
            'wrap': cv2.BORDER_WRAP
        }

        self.border_mode = border_mode_map.get(
            affine_config.get('border_mode', 'reflect'),
            cv2.BORDER_REFLECT
        )
        self.border_value = affine_config.get('border_value', 0)
        self.interpolation = config.get('interpolation', 'Bilinear')

        self.interp_map = {
            'Nearest': cv2.INTER_NEAREST,
            'Bilinear': cv2.INTER_LINEAR,
            'Bicubic': cv2.INTER_CUBIC,
            'Lanczos': cv2.INTER_LANCZOS4
        }

    def compensate(self, frame: np.ndarray, trajectory: TrajectoryData) -> np.ndarray:
        """使用仿射变换补偿帧运动"""
        # 创建变换矩阵（仅平移和旋转）
        transform = self._create_transform_matrix(
            trajectory.dx_interference,
            trajectory.dy_interference,
            trajectory.rz_interference
        )

        # 应用仿射变换
        compensated = cv2.warpAffine(
            frame,
            transform[:2, :],
            (frame.shape[1], frame.shape[0]),
            flags=self.interp_map.get(self.interpolation, cv2.INTER_LINEAR),
            borderMode=self.border_mode,
            borderValue=self.border_value
        )

        return compensated

    def get_name(self) -> str:
        return "Affine"


class HomographyCompensator(MotionCompAlgorithm):
    """
    透视变换（单应性矩阵）补偿算法
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        homography_config = config.get('homography', {})
        self.ransac_threshold = homography_config.get('ransac_threshold', 3.0)
        self.max_iters = homography_config.get('max_iters', 2000)
        self.confidence = homography_config.get('confidence', 0.995)
        self.interpolation = config.get('interpolation', 'Bilinear')

        self.interp_map = {
            'Nearest': cv2.INTER_NEAREST,
            'Bilinear': cv2.INTER_LINEAR,
            'Bicubic': cv2.INTER_CUBIC,
            'Lanczos': cv2.INTER_LANCZOS4
        }

    def compensate(self, frame: np.ndarray, trajectory: TrajectoryData) -> np.ndarray:
        """使用透视变换补偿帧运动"""
        # 创建透视变换矩阵
        transform = self._create_transform_matrix(
            trajectory.dx_interference,
            trajectory.dy_interference,
            trajectory.rz_interference
        )

        # 对于透视变换，可以添加z分量的影响
        scale_z = 1.0 + trajectory.dz_interference
        transform[2, 2] = 1.0 / scale_z

        # 应用透视变换
        compensated = cv2.warpPerspective(
            frame,
            transform,
            (frame.shape[1], frame.shape[0]),
            flags=self.interp_map.get(self.interpolation, cv2.INTER_LINEAR)
        )

        return compensated

    def get_name(self) -> str:
        return "Homography"


class RigidCompensator(MotionCompAlgorithm):
    """
    刚性变换补偿算法
    仅包含平移和旋转，不包含缩放
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.interpolation = config.get('interpolation', 'Bilinear')

        self.interp_map = {
            'Nearest': cv2.INTER_NEAREST,
            'Bilinear': cv2.INTER_LINEAR,
            'Bicubic': cv2.INTER_CUBIC,
            'Lanczos': cv2.INTER_LANCZOS4
        }

    def compensate(self, frame: np.ndarray, trajectory: TrajectoryData) -> np.ndarray:
        """使用刚性变换补偿帧运动"""
        # 创建刚性变换矩阵（仅平移和旋转）
        transform = self._create_transform_matrix(
            trajectory.dx_interference,
            trajectory.dy_interference,
            trajectory.rz_interference
        )

        # 确保无缩放（矩阵的左上2x2部分应该是旋转矩阵）
        transform[0, 0] = np.cos(trajectory.rz_interference)
        transform[0, 1] = -np.sin(trajectory.rz_interference)
        transform[1, 0] = np.sin(trajectory.rz_interference)
        transform[1, 1] = np.cos(trajectory.rz_interference)

        # 应用仿射变换
        compensated = cv2.warpAffine(
            frame,
            transform[:2, :],
            (frame.shape[1], frame.shape[0]),
            flags=self.interp_map.get(self.interpolation, cv2.INTER_LINEAR),
            borderMode=cv2.BORDER_REFLECT
        )

        return compensated

    def get_name(self) -> str:
        return "Rigid"
