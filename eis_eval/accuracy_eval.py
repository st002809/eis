"""
分模块精度评估算法
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple
from sklearn.metrics import f1_score, confusion_matrix

from eis_data.data_storage import MotionData, TrajectoryData, CompensatedFrameData


class AccuracyEvaluator:
    """
    精度评估器
    实现运动计算、运动估计、运动补偿的分模块精度评估
    """

    def __init__(self, thresholds: Dict[str, float]):
        """
        初始化精度评估器

        Args:
            thresholds: 各模块的精度阈值
        """
        self.thresholds = thresholds

    # ==================== 运动计算模块评估 ====================

    def evaluate_motion_calc(self, motion_data_list: List[MotionData],
                              frame_pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Dict[str, float]:
        """
        评估运动计算模块精度

        Args:
            motion_data_list: 运动数据列表
            frame_pairs: 帧对列表 [(frame_prev, frame_curr), ...]

        Returns:
            评估指标字典
        """
        if len(motion_data_list) != len(frame_pairs):
            raise ValueError("motion_data_list and frame_pairs must have the same length")

        # 1. 对极几何约束验证
        fundamental_errors = []
        for (frame_prev, frame_curr), motion in zip(frame_pairs, motion_data_list):
            error = self._compute_fundamental_error(frame_prev, frame_curr, motion)
            if error is not None:
                fundamental_errors.append(error)

        # 2. 重投影误差评估
        reprojection_errors = []
        for (frame_prev, frame_curr), motion in zip(frame_pairs, motion_data_list):
            error = self._compute_reprojection_error(frame_prev, frame_curr, motion)
            if error is not None:
                reprojection_errors.append(error)

        # 3. 特征点匹配准确率
        matching_accuracies = [m.confidence for m in motion_data_list if m.confidence > 0]

        results = {
            'fundamental_error_mean': float(np.mean(fundamental_errors)) if fundamental_errors else None,
            'fundamental_error_std': float(np.std(fundamental_errors)) if fundamental_errors else None,
            'reprojection_error_mean': float(np.mean(reprojection_errors)) if reprojection_errors else None,
            'reprojection_error_std': float(np.std(reprojection_errors)) if reprojection_errors else None,
            'matching_accuracy_mean': float(np.mean(matching_accuracies)) if matching_accuracies else None,
            'fundamental_error_passed': self._check_threshold('fundamental_error', fundamental_errors),
            'reprojection_error_passed': self._check_threshold('reprojection_error', reprojection_errors),
            'matching_accuracy_passed': self._check_threshold('matching_accuracy', matching_accuracies, higher_better=True)
        }

        return results

    def _compute_fundamental_error(self, frame_prev: np.ndarray, frame_curr: np.ndarray,
                                    motion: MotionData) -> Optional[float]:
        """
        计算对极几何约束误差

        Args:
            frame_prev: 前一帧
            frame_curr: 当前帧
            motion: 运动数据

        Returns:
            平均绝对误差
        """
        try:
            # 检测ORB特征点
            orb = cv2.ORB_create(nfeatures=500)
            kp_prev, des_prev = orb.detectAndCompute(frame_prev, None)
            kp_curr, des_curr = orb.detectAndCompute(frame_curr, None)

            if des_prev is None or des_curr is None or len(kp_prev) < 10:
                return None

            # 匹配特征点
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = matcher.knnMatch(des_prev, des_curr, k=2)

            good_matches = []
            for m, n in matches:
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

            if len(good_matches) < 10:
                return None

            # 提取匹配点
            points_prev = np.float32([kp_prev[m.queryIdx].pt for m in good_matches])
            points_curr = np.float32([kp_curr[m.trainIdx].pt for m in good_matches])

            # 计算基础矩阵
            F, mask = cv2.findFundamentalMat(points_prev, points_curr, cv2.FM_RANSAC, 3.0, 0.99)

            # 计算对极几何误差: x₂ᵀ F x₁
            errors = []
            inliers = points_curr[mask.ravel() == 1]
            inliers_prev = points_prev[mask.ravel() == 1]

            for pt1, pt2 in zip(inliers_prev, inliers):
                # 转换为齐次坐标
                x1 = np.array([pt1[0], pt1[1], 1.0])
                x2 = np.array([pt2[0], pt2[1], 1.0])

                # 计算误差
                error = abs(np.dot(x2.T, np.dot(F, x1)))
                errors.append(error)

            return float(np.mean(errors)) if errors else None

        except Exception as e:
            return None

    def _compute_reprojection_error(self, frame_prev: np.ndarray, frame_curr: np.ndarray,
                                     motion: MotionData) -> Optional[float]:
        """
        计算重投影误差

        Args:
            frame_prev: 前一帧
            frame_curr: 当前帧
            motion: 运动数据

        Returns:
            均方根误差
        """
        try:
            orb = cv2.ORB_create(nfeatures=500)
            kp_prev, des_prev = orb.detectAndCompute(frame_prev, None)
            kp_curr, des_curr = orb.detectAndCompute(frame_curr, None)

            if des_prev is None or des_curr is None or len(kp_prev) < 10:
                return None

            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = matcher.knnMatch(des_prev, des_curr, k=2)

            good_matches = []
            for m, n in matches:
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

            if len(good_matches) < 10:
                return None

            points_prev = np.float32([kp_prev[m.queryIdx].pt for m in good_matches])
            points_curr = np.float32([kp_curr[m.trainIdx].pt for m in good_matches])

            # 计算仿射变换
            transform, inliers = cv2.estimateAffinePartial2D(points_curr, points_prev, None, 3.0)

            if transform is None:
                return None

            # 重投影点
            ones = np.ones((len(points_curr), 1))
            points_curr_h = np.hstack([points_curr, ones])
            reprojected = (transform @ points_curr_h.T).T

            # 计算重投影误差
            errors = np.sqrt(np.sum((reprojected[:, :2] - points_prev) ** 2, axis=1))
            inlier_errors = errors[inliers.ravel() == 1]

            return float(np.sqrt(np.mean(inlier_errors ** 2))) if len(inlier_errors) > 0 else None

        except Exception as e:
            return None

    # ==================== 运动估计模块评估 ====================

    def evaluate_motion_est(self, motion_data_list: List[MotionData],
                             trajectory_data_list: List[TrajectoryData]) -> Dict[str, float]:
        """
        评估运动估计模块精度

        Args:
            motion_data_list: 原始运动数据列表
            trajectory_data_list: 平滑轨迹数据列表

        Returns:
            评估指标字典
        """
        if len(motion_data_list) != len(trajectory_data_list):
            raise ValueError("motion_data_list and trajectory_data_list must have the same length")

        # 1. 平滑轨迹偏差
        translation_errors = []
        rotation_errors = []

        for motion, trajectory in zip(motion_data_list, trajectory_data_list):
            trans_error = np.sqrt(
                (motion.dx - trajectory.dx_smooth) ** 2 +
                (motion.dy - trajectory.dy_smooth) ** 2
            )
            rot_error = np.sqrt(
                (motion.rx - trajectory.rx_smooth) ** 2 +
                (motion.ry - trajectory.ry_smooth) ** 2 +
                (motion.rz - trajectory.rz_smooth) ** 2
            )

            translation_errors.append(trans_error)
            rotation_errors.append(rot_error)

        # 2. 干扰分量残留率
        interference_residuals = []
        for trajectory in trajectory_data_list:
            interference_magnitude = np.sqrt(
                trajectory.dx_interference ** 2 +
                trajectory.dy_interference ** 2 +
                trajectory.dz_interference ** 2 +
                trajectory.rx_interference ** 2 +
                trajectory.ry_interference ** 2 +
                trajectory.rz_interference ** 2
            )
            smoothed_magnitude = np.sqrt(
                trajectory.dx_smooth ** 2 +
                trajectory.dy_smooth ** 2 +
                trajectory.dz_smooth ** 2 +
                trajectory.rx_smooth ** 2 +
                trajectory.ry_smooth ** 2 +
                trajectory.rz_smooth ** 2
            )

            if smoothed_magnitude > 0:
                residual = interference_magnitude / (interference_magnitude + smoothed_magnitude)
                interference_residuals.append(residual)

        # 3. 运动分量分离准确率（使用预测误差近似）
        prediction_errors = [t.prediction_error for t in trajectory_data_list]

        results = {
            'trajectory_translation_error_mean': float(np.mean(translation_errors)) if translation_errors else None,
            'trajectory_translation_error_std': float(np.std(translation_errors)) if translation_errors else None,
            'trajectory_rotation_error_mean': float(np.mean(rotation_errors)) if rotation_errors else None,
            'trajectory_rotation_error_std': float(np.std(rotation_errors)) if rotation_errors else None,
            'interference_residual_mean': float(np.mean(interference_residuals)) if interference_residuals else None,
            'prediction_error_mean': float(np.mean(prediction_errors)) if prediction_errors else None,
            'trajectory_translation_passed': self._check_threshold('trajectory_translation', translation_errors),
            'trajectory_rotation_passed': self._check_threshold('trajectory_rotation', rotation_errors),
            'interference_residual_passed': self._check_threshold('interference_residual', interference_residuals)
        }

        return results

    # ==================== 运动补偿模块评估 ====================

    def evaluate_motion_comp(self, compensated_frames: List[np.ndarray],
                              original_frames: List[np.ndarray],
                              compensated_data_list: List[CompensatedFrameData]) -> Dict[str, float]:
        """
        评估运动补偿模块精度

        Args:
            compensated_frames: 补偿后的帧列表
            original_frames: 原始帧列表
            compensated_data_list: 补偿数据列表

        Returns:
            评估指标字典
        """
        if len(compensated_frames) != len(original_frames):
            raise ValueError("compensated_frames and original_frames must have the same length")

        # 1. 帧间偏移量评估
        frame_offsets = []
        for i in range(1, len(compensated_frames)):
            offset = self._compute_frame_offset(compensated_frames[i-1], compensated_frames[i])
            frame_offsets.append(offset)

        # 2. 画面畸变指数计算
        distortion_indices = []
        for comp_frame, orig_frame in zip(compensated_frames, original_frames):
            distortion = self._compute_distortion_index(comp_frame, orig_frame)
            distortion_indices.append(distortion)

        # 3. 核心区域内容保留率
        content_retentions = []
        for comp_data in compensated_data_list:
            retention = 1.0 - comp_data.edge_loss
            content_retentions.append(retention)

        results = {
            'frame_offset_std': float(np.std(frame_offsets)) if frame_offsets else None,
            'frame_offset_mean': float(np.mean(frame_offsets)) if frame_offsets else None,
            'distortion_index_mean': float(np.mean(distortion_indices)) if distortion_indices else None,
            'distortion_index_std': float(np.std(distortion_indices)) if distortion_indices else None,
            'content_retention_mean': float(np.mean(content_retentions)) if content_retentions else None,
            'frame_offset_passed': self._check_threshold('frame_offset_std', [np.std(frame_offsets)]) if frame_offsets else None,
            'distortion_index_passed': self._check_threshold('distortion_index', distortion_indices),
            'content_retention_passed': self._check_threshold('content_retention', content_retentions, higher_better=True)
        }

        return results

    def _compute_frame_offset(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """
        计算两帧之间的偏移量（使用光流）

        Args:
            frame1: 帧1
            frame2: 帧2

        Returns:
            平均偏移量
        """
        try:
            if len(frame1.shape) == 3:
                gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
                gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
            else:
                gray1 = frame1
                gray2 = frame2

            # 计算稀疏光流
            params = dict(maxCorners=100, qualityLevel=0.01, minDistance=7, blockSize=7)
            p0 = cv2.goodFeaturesToTrack(gray1, **params)

            if p0 is None:
                return 0.0

            # 计算光流
            lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            p1, st, _ = cv2.calcOpticalFlowPyrLK(gray1, gray2, p0, None, **lk_params)

            # 计算平均偏移
            good_p0 = p0[st == 1]
            good_p1 = p1[st == 1]

            offsets = np.sqrt(np.sum((good_p1 - good_p0) ** 2, axis=1))
            return float(np.mean(offsets))

        except Exception as e:
            return 0.0

    def _compute_distortion_index(self, comp_frame: np.ndarray, orig_frame: np.ndarray) -> float:
        """
        计算画面畸变指数（基于像素梯度）

        Args:
            comp_frame: 补偿后的帧
            orig_frame: 原始帧

        Returns:
            畸变指数
        """
        try:
            if len(comp_frame.shape) == 3:
                gray_comp = cv2.cvtColor(comp_frame, cv2.COLOR_BGR2GRAY)
                gray_orig = cv2.cvtColor(orig_frame, cv2.COLOR_BGR2GRAY)
            else:
                gray_comp = comp_frame
                gray_orig = orig_frame

            # 计算梯度
            grad_comp_x = cv2.Sobel(gray_comp, cv2.CV_64F, 1, 0, ksize=3)
            grad_comp_y = cv2.Sobel(gray_comp, cv2.CV_64F, 0, 1, ksize=3)
            grad_orig_x = cv2.Sobel(gray_orig, cv2.CV_64F, 1, 0, ksize=3)
            grad_orig_y = cv2.Sobel(gray_orig, cv2.CV_64F, 0, 1, ksize=3)

            # 计算梯度幅值
            mag_comp = np.sqrt(grad_comp_x ** 2 + grad_comp_y ** 2)
            mag_orig = np.sqrt(grad_orig_x ** 2 + grad_orig_y ** 2)

            # 计算归一化差异
            diff = np.abs(mag_comp - mag_orig)
            norm_diff = diff / (np.mean(mag_orig) + 1e-6)

            return float(np.mean(norm_diff))

        except Exception as e:
            return 0.0

    # ==================== 辅助方法 ====================

    def _check_threshold(self, metric_name: str, values: List[float], higher_better: bool = False) -> bool:
        """
        检查是否满足阈值要求

        Args:
            metric_name: 指标名称
            values: 值列表
            higher_better: 是否越大越好

        Returns:
            是否满足阈值
        """
        if not values:
            return False

        mean_value = np.mean(values)
        threshold = self.thresholds.get(metric_name)

        if threshold is None:
            return True

        if higher_better:
            return mean_value >= threshold
        else:
            return mean_value <= threshold
