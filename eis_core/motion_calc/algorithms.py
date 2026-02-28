"""
运动计算算法实现
"""
import cv2
import numpy as np
from typing import Tuple, Dict, Any, List, Optional

from .base import MotionCalcAlgorithm, FeatureMatches
from eis_data.data_storage import MotionData


class ORBFeatureMatcher(MotionCalcAlgorithm):
    """
    ORB特征匹配算法
    基于FAST角点检测和BRIEF描述符
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        # ORB参数
        orb_config = config.get('orb', {})
        self.orb = cv2.ORB_create(
            nfeatures=orb_config.get('nfeatures', 1000),
            scaleFactor=orb_config.get('scaleFactor', 1.2),
            nlevels=orb_config.get('nlevels', 8),
            edgeThreshold=orb_config.get('edgeThreshold', 31),
            firstLevel=orb_config.get('firstLevel', 0),
            WTA_K=orb_config.get('WTA_K', 2),
            scoreType=orb_config.get('scoreType', 0),
            patchSize=orb_config.get('patchSize', 31),
            fastThreshold=orb_config.get('fastThreshold', 20)
        )

        # 匹配器
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def calculate(self, frame_prev: np.ndarray, frame_curr: np.ndarray,
                  frame_index: int, timestamp: float) -> MotionData:
        """计算帧间运动"""
        # 转换为灰度图
        if len(frame_prev.shape) == 3:
            gray_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2GRAY)
            gray_curr = cv2.cvtColor(frame_curr, cv2.COLOR_BGR2GRAY)
        else:
            gray_prev = frame_prev
            gray_curr = frame_curr

        # 检测关键点和描述符
        kp_prev, des_prev = self.orb.detectAndCompute(gray_prev, None)
        kp_curr, des_curr = self.orb.detectAndCompute(gray_curr, None)

        if des_prev is None or des_curr is None or len(kp_prev) < 10:
            return self._create_empty_motion(frame_index, timestamp)

        # 特征匹配
        matches = self.matcher.knnMatch(des_prev, des_curr, k=2)

        # Lowe比率测试
        good_matches = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        if len(good_matches) < 10:
            return self._create_empty_motion(frame_index, timestamp)

        # 提取匹配点
        keypoints_prev = np.float32([kp_prev[m.queryIdx].pt for m in good_matches]).reshape(-1, 2)
        keypoints_curr = np.float32([kp_curr[m.trainIdx].pt for m in good_matches]).reshape(-1, 2)

        # 计算变换
        transform, confidence = self._compute_affine_from_matches(keypoints_prev, keypoints_curr)

        # 分解运动分量
        dx, dy, dz, rx, ry, rz = self._decompose_transform(transform)

        return MotionData(
            timestamp=timestamp,
            frame_index=frame_index,
            dx=dx, dy=dy, dz=dz,
            rx=rx, ry=ry, rz=rz,
            confidence=confidence,
            algorithm=self.get_name(),
            features_count=len(kp_curr),
            matched_features=len(good_matches)
        )

    def get_name(self) -> str:
        return "ORB"

    def _create_empty_motion(self, frame_index: int, timestamp: float) -> MotionData:
        """创建空运动数据（匹配失败时）"""
        return MotionData(
            timestamp=timestamp,
            frame_index=frame_index,
            dx=0.0, dy=0.0, dz=0.0,
            rx=0.0, ry=0.0, rz=0.0,
            confidence=0.0,
            algorithm=self.get_name(),
            features_count=0,
            matched_features=0
        )


class SIFTFeatureMatcher(MotionCalcAlgorithm):
    """
    SIFT特征匹配算法
    基于尺度不变特征变换
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        sift_config = config.get('sift', {})
        self.sift = cv2.SIFT_create(
            nfeatures=sift_config.get('nfeatures', 0),
            nOctaveLayers=sift_config.get('nOctaveLayers', 3),
            contrastThreshold=sift_config.get('contrastThreshold', 0.04),
            edgeThreshold=sift_config.get('edgeThreshold', 10),
            sigma=sift_config.get('sigma', 1.6)
        )

        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    def calculate(self, frame_prev: np.ndarray, frame_curr: np.ndarray,
                  frame_index: int, timestamp: float) -> MotionData:
        """计算帧间运动"""
        if len(frame_prev.shape) == 3:
            gray_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2GRAY)
            gray_curr = cv2.cvtColor(frame_curr, cv2.COLOR_BGR2GRAY)
        else:
            gray_prev = frame_prev
            gray_curr = frame_curr

        # 检测关键点和描述符
        kp_prev, des_prev = self.sift.detectAndCompute(gray_prev, None)
        kp_curr, des_curr = self.sift.detectAndCompute(gray_curr, None)

        if des_prev is None or des_curr is None or len(kp_prev) < 10:
            return self._create_empty_motion(frame_index, timestamp)

        # 特征匹配
        matches = self.matcher.knnMatch(des_prev, des_curr, k=2)

        # Lowe比率测试
        good_matches = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        if len(good_matches) < 10:
            return self._create_empty_motion(frame_index, timestamp)

        # 提取匹配点
        keypoints_prev = np.float32([kp_prev[m.queryIdx].pt for m in good_matches]).reshape(-1, 2)
        keypoints_curr = np.float32([kp_curr[m.trainIdx].pt for m in good_matches]).reshape(-1, 2)

        # 计算变换
        transform, confidence = self._compute_affine_from_matches(keypoints_prev, keypoints_curr)

        # 分解运动分量
        dx, dy, dz, rx, ry, rz = self._decompose_transform(transform)

        return MotionData(
            timestamp=timestamp,
            frame_index=frame_index,
            dx=dx, dy=dy, dz=dz,
            rx=rx, ry=ry, rz=rz,
            confidence=confidence,
            algorithm=self.get_name(),
            features_count=len(kp_curr),
            matched_features=len(good_matches)
        )

    def get_name(self) -> str:
        return "SIFT"

    def _create_empty_motion(self, frame_index: int, timestamp: float) -> MotionData:
        return MotionData(
            timestamp=timestamp,
            frame_index=frame_index,
            dx=0.0, dy=0.0, dz=0.0,
            rx=0.0, ry=0.0, rz=0.0,
            confidence=0.0,
            algorithm=self.get_name(),
            features_count=0,
            matched_features=0
        )


class KLTOpticalFlow(MotionCalcAlgorithm):
    """
    KLT稀疏光流算法
    Lucas-Kanade光流跟踪
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        klt_config = config.get('klt', {})
        self.feature_params = {
            'maxCorners': klt_config.get('maxCorners', 1000),
            'qualityLevel': klt_config.get('qualityLevel', 0.01),
            'minDistance': klt_config.get('minDistance', 7),
            'blockSize': klt_config.get('blockSize', 7)
        }

        self.lk_params = {
            'winSize': tuple(klt_config.get('winSize', [15, 15])),
            'maxLevel': klt_config.get('maxLevel', 3),
            'criteria': (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                         klt_config.get('criteria_count', 30),
                         klt_config.get('criteria_eps', 0.01))
        }

        # 保存前一帧的特征点
        self.prev_points = None
        self.prev_gray = None

    def calculate(self, frame_prev: np.ndarray, frame_curr: np.ndarray,
                  frame_index: int, timestamp: float) -> MotionData:
        """计算帧间运动"""
        if len(frame_prev.shape) == 3:
            gray_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2GRAY)
            gray_curr = cv2.cvtColor(frame_curr, cv2.COLOR_BGR2GRAY)
        else:
            gray_prev = frame_prev
            gray_curr = frame_curr

        # 检测新特征点
        points_prev = cv2.goodFeaturesToTrack(gray_prev, **self.feature_params)

        if points_prev is None or len(points_prev) < 10:
            return self._create_empty_motion(frame_index, timestamp)

        # 计算光流
        points_curr, status, error = cv2.calcOpticalFlowPyrLK(
            gray_prev, gray_curr, points_prev, None, **self.lk_params
        )

        # 选择良好跟踪点
        good_prev = points_prev[status == 1].reshape(-1, 2)
        good_curr = points_curr[status == 1].reshape(-1, 2)

        if len(good_prev) < 10:
            return self._create_empty_motion(frame_index, timestamp)

        # 计算变换
        transform, confidence = self._compute_affine_from_matches(good_prev, good_curr)

        # 分解运动分量
        dx, dy, dz, rx, ry, rz = self._decompose_transform(transform)

        return MotionData(
            timestamp=timestamp,
            frame_index=frame_index,
            dx=dx, dy=dy, dz=dz,
            rx=rx, ry=ry, rz=rz,
            confidence=confidence,
            algorithm=self.get_name(),
            features_count=len(points_prev),
            matched_features=len(good_prev)
        )

    def get_name(self) -> str:
        return "KLT"

    def _create_empty_motion(self, frame_index: int, timestamp: float) -> MotionData:
        return MotionData(
            timestamp=timestamp,
            frame_index=frame_index,
            dx=0.0, dy=0.0, dz=0.0,
            rx=0.0, ry=0.0, rz=0.0,
            confidence=0.0,
            algorithm=self.get_name(),
            features_count=0,
            matched_features=0
        )


class FarnebackOpticalFlow(MotionCalcAlgorithm):
    """
    Farneback稠密光流算法
    基于多项式展开的稠密光流计算
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        farneback_config = config.get('farneback', {})
        self.params = {
            'pyr_scale': farneback_config.get('pyr_scale', 0.5),
            'levels': farneback_config.get('levels', 3),
            'winsize': farneback_config.get('winsize', 15),
            'iterations': farneback_config.get('iterations', 3),
            'poly_n': farneback_config.get('poly_n', 5),
            'poly_sigma': farneback_config.get('poly_sigma', 1.2),
            'flags': farneback_config.get('flags', 0)
        }

    def calculate(self, frame_prev: np.ndarray, frame_curr: np.ndarray,
                  frame_index: int, timestamp: float) -> MotionData:
        """计算帧间运动"""
        if len(frame_prev.shape) == 3:
            gray_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2GRAY)
            gray_curr = cv2.cvtColor(frame_curr, cv2.COLOR_BGR2GRAY)
        else:
            gray_prev = frame_prev
            gray_curr = frame_curr

        # 计算稠密光流
        flow = cv2.calcOpticalFlowFarneback(gray_prev, gray_curr, None, **self.params)

        # 采样点
        h, w = flow.shape[:2]
        step = max(1, min(w, h) // 50)

        y_coords, x_coords = np.mgrid[0:h:step, 0:w:step]
        flow_x = flow[x_coords, y_coords, 0]
        flow_y = flow[x_coords, y_coords, 1]

        # 构建匹配点
        points_prev = np.column_stack([x_coords.flatten(), y_coords.flatten()])
        points_curr = points_prev + np.column_stack([flow_x.flatten(), flow_y.flatten()])

        if len(points_prev) < 10:
            return self._create_empty_motion(frame_index, timestamp)

        # 计算变换
        transform, confidence = self._compute_affine_from_matches(points_prev, points_curr)

        # 分解运动分量
        dx, dy, dz, rx, ry, rz = self._decompose_transform(transform)

        # 统计平均光流幅度作为特征数量近似
        avg_flow = np.mean(np.sqrt(flow_x**2 + flow_y**2))

        return MotionData(
            timestamp=timestamp,
            frame_index=frame_index,
            dx=dx, dy=dy, dz=dz,
            rx=rx, ry=ry, rz=rz,
            confidence=confidence,
            algorithm=self.get_name(),
            features_count=len(points_prev),
            matched_features=len(points_prev)
        )

    def get_name(self) -> str:
        return "Farneback"

    def _create_empty_motion(self, frame_index: int, timestamp: float) -> MotionData:
        return MotionData(
            timestamp=timestamp,
            frame_index=frame_index,
            dx=0.0, dy=0.0, dz=0.0,
            rx=0.0, ry=0.0, rz=0.0,
            confidence=0.0,
            algorithm=self.get_name(),
            features_count=0,
            matched_features=0
        )
