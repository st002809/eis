"""
边缘处理模块
"""
import cv2
import numpy as np
from typing import Tuple, Dict, Any
from dataclasses import dataclass

from eis_data.data_storage import CompensatedFrameData


@dataclass
class CropRegion:
    """裁剪区域"""
    x: int
    y: int
    width: int
    height: int


class EdgeProcessor:
    """
    边缘处理器
    裁剪核心区域并放大至原始分辨率
    """

    def __init__(self, config: Dict[str, Any]):
        """
        初始化边缘处理器

        Args:
            config: 配置参数
        """
        self.enabled = config.get('enabled', True)
        self.core_region_ratio = config.get('core_region_ratio', 0.85)
        self.interpolation = config.get('interpolation', 'Bicubic')
        self.crop_mode = config.get('crop_mode', 'center')
        self.min_content_ratio = config.get('min_content_ratio', 0.95)

        # 映射插值方法
        self.interp_map = {
            'Nearest': cv2.INTER_NEAREST,
            'Bilinear': cv2.INTER_LINEAR,
            'Bicubic': cv2.INTER_CUBIC,
            'Lanczos': cv2.INTER_LANCZOS4
        }

    def process(self, frame: np.ndarray, transform_matrix: np.ndarray,
                frame_index: int, timestamp: float) -> Tuple[np.ndarray, CompensatedFrameData]:
        """
        处理帧：应用变换、裁剪核心区域、放大

        Args:
            frame: 输入帧
            transform_matrix: 3x3变换矩阵
            frame_index: 帧索引
            timestamp: 时间戳

        Returns:
            (处理后的帧, 补偿数据)
        """
        if not self.enabled:
            return frame, self._create_compensated_data(frame, transform_matrix,
                                                       frame_index, timestamp,
                                                       0, 0, frame.shape[1], frame.shape[0], 1.0)

        h, w = frame.shape[:2]

        # 计算核心区域
        crop_region = self._compute_crop_region(w, h)

        # 裁剪核心区域
        cropped = frame[crop_region.y:crop_region.y + crop_region.height,
                       crop_region.x:crop_region.x + crop_region.width]

        # 放大至原始分辨率
        resized = cv2.resize(cropped, (w, h), interpolation=self.interp_map.get(self.interpolation, cv2.INTER_CUBIC))

        # 计算边缘损失
        edge_loss = 1.0 - (crop_region.width * crop_region.height) / (w * h)

        # 创建补偿数据
        compensated_data = self._create_compensated_data(
            frame, transform_matrix, frame_index, timestamp,
            crop_region.x, crop_region.y, crop_region.width, crop_region.height,
            1.0, edge_loss
        )

        return resized, compensated_data

    def _compute_crop_region(self, width: int, height: int) -> CropRegion:
        """
        计算裁剪区域

        Args:
            width: 原始宽度
            height: 原始高度

        Returns:
            裁剪区域
        """
        # 计算核心区域尺寸
        core_width = int(width * self.core_region_ratio)
        core_height = int(height * self.core_region_ratio)

        if self.crop_mode == 'center':
            # 中心裁剪
            x = (width - core_width) // 2
            y = (height - core_height) // 2
        else:
            # 动态裁剪（可根据运动方向调整，这里简化为中心裁剪）
            x = (width - core_width) // 2
            y = (height - core_height) // 2

        return CropRegion(x=x, y=y, width=core_width, height=core_height)

    def _create_compensated_data(self, frame: np.ndarray, transform_matrix: np.ndarray,
                                  frame_index: int, timestamp: float,
                                  crop_x: int, crop_y: int, crop_w: int, crop_h: int,
                                  scale_factor: float, edge_loss: float = 0.0) -> CompensatedFrameData:
        """
        创建补偿数据

        Args:
            frame: 原始帧
            transform_matrix: 变换矩阵
            frame_index: 帧索引
            timestamp: 时间戳
            crop_x: 裁剪区域x坐标
            crop_y: 裁剪区域y坐标
            crop_w: 裁剪区域宽度
            crop_h: 裁剪区域高度
            scale_factor: 缩放因子
            edge_loss: 边缘损失

        Returns:
            补偿数据
        """
        crop_region = {
            'x': crop_x,
            'y': crop_y,
            'width': crop_w,
            'height': crop_h
        }

        return CompensatedFrameData(
            timestamp=timestamp,
            frame_index=frame_index,
            transform_matrix=transform_matrix,
            crop_region=crop_region,
            scale_factor=scale_factor,
            algorithm='EdgeProcess',
            interpolation=self.interpolation,
            edge_loss=edge_loss
        )
