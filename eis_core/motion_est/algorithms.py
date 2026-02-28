"""
运动估计算法实现
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import savgol_filter
from typing import List, Dict, Any
from dataclasses import dataclass

from .base import MotionEstAlgorithm
from eis_data.data_storage import MotionData, TrajectoryData


class KalmanFilter(MotionEstAlgorithm):
    """
    卡尔曼滤波算法
    使用卡尔曼滤波平滑运动轨迹
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        # 卡尔曼滤波参数
        self.process_noise = config.get('process_noise', 0.01)
        self.measurement_noise = config.get('measurement_noise', 0.1)
        self.initial_error = config.get('initial_error', 1.0)

        # 为每个运动分量创建卡尔曼滤波器
        self.kf_list = None

    def _create_kalman_filter(self):
        """创建卡尔曼滤波器"""
        # 状态维度: 2 (位置, 速度)
        # 测量维度: 1 (位置)

        kf = cv2.KalmanFilter(2, 1)

        # 转移矩阵 (假设恒定速度模型)
        kf.transitionMatrix = np.array([[1., 1.], [0., 1.]], dtype=np.float32)

        # 测量矩阵
        kf.measurementMatrix = np.array([[1., 0.]], dtype=np.float32)

        # 过程噪声协方差
        kf.processNoiseCov = self.process_noise * np.eye(2, dtype=np.float32)

        # 测量噪声协方差
        kf.measurementNoiseCov = self.measurement_noise * np.eye(1, dtype=np.float32)

        # 初始误差协方差
        kf.errorCovPost = self.initial_error * np.eye(2, dtype=np.float32)

        return kf

    def estimate(self, motion_history: List[MotionData]) -> List[TrajectoryData]:
        """使用卡尔曼滤波估计平滑轨迹"""
        if not motion_history:
            return []

        # 转换为数组
        motions = self._motions_to_arrays(motion_history)
        n_frames = motions.shape[0]
        n_components = motions.shape[1]  # 6个分量

        # 为每个分量初始化卡尔曼滤波器
        if self.kf_list is None:
            self.kf_list = [self._create_kalman_filter() for _ in range(n_components)]

        # 存储平滑结果
        smoothed = np.zeros_like(motions)

        # 对每个分量分别滤波
        for comp_idx in range(n_components):
            kf = self.kf_list[comp_idx]

            # 重置滤波器状态
            kf.statePost = np.zeros((2, 1), dtype=np.float32)
            kf.statePost[0, 0] = motions[0, comp_idx]

            # 滤波
            for i in range(n_frames):
                # 预测
                kf.predict()

                # 更新
                measurement = np.array([[motions[i, comp_idx]]], dtype=np.float32)
                kf.correct(measurement)

                # 保存平滑后的位置
                smoothed[i, comp_idx] = kf.statePost[0, 0]

        # 计算干扰分量
        interference = self._compute_interference(motions, smoothed)

        # 构建轨迹数据
        trajectories = []
        for i, motion in enumerate(motion_history):
            trajectory = TrajectoryData(
                timestamp=motion.timestamp,
                frame_index=motion.frame_index,
                # 平滑后的运动
                dx_smooth=smoothed[i, 0],
                dy_smooth=smoothed[i, 1],
                dz_smooth=smoothed[i, 2],
                rx_smooth=smoothed[i, 3],
                ry_smooth=smoothed[i, 4],
                rz_smooth=smoothed[i, 5],
                # 干扰分量
                dx_interference=interference[i, 0],
                dy_interference=interference[i, 1],
                dz_interference=interference[i, 2],
                rx_interference=interference[i, 3],
                ry_interference=interference[i, 4],
                rz_interference=interference[i, 5],
                algorithm=self.get_name(),
                prediction_error=np.mean(np.abs(interference[i]))
            )
            trajectories.append(trajectory)

        return trajectories

    def get_name(self) -> str:
        return "Kalman"


class GaussianSmoother(MotionEstAlgorithm):
    """
    高斯平滑算法
    使用高斯滤波平滑运动轨迹
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        self.sigma = config.get('sigma', 2.0)
        self.window_size = config.get('window_size', 5)

    def estimate(self, motion_history: List[MotionData]) -> List[TrajectoryData]:
        """使用高斯滤波估计平滑轨迹"""
        if not motion_history:
            return []

        motions = self._motions_to_arrays(motion_history)

        # 对每个分量应用高斯滤波
        smoothed = np.zeros_like(motions)
        for i in range(motions.shape[1]):
            smoothed[:, i] = gaussian_filter1d(motions[:, i], sigma=self.sigma)

        # 计算干扰分量
        interference = self._compute_interference(motions, smoothed)

        # 构建轨迹数据
        trajectories = []
        for i, motion in enumerate(motion_history):
            trajectory = TrajectoryData(
                timestamp=motion.timestamp,
                frame_index=motion.frame_index,
                dx_smooth=smoothed[i, 0],
                dy_smooth=smoothed[i, 1],
                dz_smooth=smoothed[i, 2],
                rx_smooth=smoothed[i, 3],
                ry_smooth=smoothed[i, 4],
                rz_smooth=smoothed[i, 5],
                dx_interference=interference[i, 0],
                dy_interference=interference[i, 1],
                dz_interference=interference[i, 2],
                rx_interference=interference[i, 3],
                ry_interference=interference[i, 4],
                rz_interference=interference[i, 5],
                algorithm=self.get_name(),
                prediction_error=np.mean(np.abs(interference[i]))
            )
            trajectories.append(trajectory)

        return trajectories

    def get_name(self) -> str:
        return "Gaussian"


class MedianSmoother(MotionEstAlgorithm):
    """
    中值平滑算法
    使用中值滤波平滑运动轨迹
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        self.window_size = config.get('window_size', 5)

    def estimate(self, motion_history: List[MotionData]) -> List[TrajectoryData]:
        """使用中值滤波估计平滑轨迹"""
        if not motion_history:
            return []

        motions = self._motions_to_arrays(motion_history)

        # 对每个分量应用中值滤波
        smoothed = np.zeros_like(motions)
        for i in range(motions.shape[1]):
            smoothed[:, i] = median_filter(motions[:, i], size=self.window_size)

        # 计算干扰分量
        interference = self._compute_interference(motions, smoothed)

        # 构建轨迹数据
        trajectories = []
        for i, motion in enumerate(motion_history):
            trajectory = TrajectoryData(
                timestamp=motion.timestamp,
                frame_index=motion.frame_index,
                dx_smooth=smoothed[i, 0],
                dy_smooth=smoothed[i, 1],
                dz_smooth=smoothed[i, 2],
                rx_smooth=smoothed[i, 3],
                ry_smooth=smoothed[i, 4],
                rz_smooth=smoothed[i, 5],
                dx_interference=interference[i, 0],
                dy_interference=interference[i, 1],
                dz_interference=interference[i, 2],
                rx_interference=interference[i, 3],
                ry_interference=interference[i, 4],
                rz_interference=interference[i, 5],
                algorithm=self.get_name(),
                prediction_error=np.mean(np.abs(interference[i]))
            )
            trajectories.append(trajectory)

        return trajectories

    def get_name(self) -> str:
        return "Median"


class SlidingWindowSmoother(MotionEstAlgorithm):
    """
    滑动窗口平滑算法
    使用滑动窗口平均平滑运动轨迹
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        self.window_size = config.get('window_size', 10)

    def estimate(self, motion_history: List[MotionData]) -> List[TrajectoryData]:
        """使用滑动窗口平均估计平滑轨迹"""
        if not motion_history:
            return []

        motions = self._motions_to_arrays(motion_history)
        n_frames = motions.shape[0]

        # 对每个分量应用滑动窗口平均
        smoothed = np.zeros_like(motions)
        half_window = self.window_size // 2

        for i in range(n_frames):
            start = max(0, i - half_window)
            end = min(n_frames, i + half_window + 1)
            smoothed[i] = np.mean(motions[start:end], axis=0)

        # 计算干扰分量
        interference = self._compute_interference(motions, smoothed)

        # 构建轨迹数据
        trajectories = []
        for i, motion in enumerate(motion_history):
            trajectory = TrajectoryData(
                timestamp=motion.timestamp,
                frame_index=motion.frame_index,
                dx_smooth=smoothed[i, 0],
                dy_smooth=smoothed[i, 1],
                dz_smooth=smoothed[i, 2],
                rx_smooth=smoothed[i, 3],
                ry_smooth=smoothed[i, 4],
                rz_smooth=smoothed[i, 5],
                dx_interference=interference[i, 0],
                dy_interference=interference[i, 1],
                dz_interference=interference[i, 2],
                rx_interference=interference[i, 3],
                ry_interference=interference[i, 4],
                rz_interference=interference[i, 5],
                algorithm=self.get_name(),
                prediction_error=np.mean(np.abs(interference[i]))
            )
            trajectories.append(trajectory)

        return trajectories

    def get_name(self) -> str:
        return "SlidingWindow"
