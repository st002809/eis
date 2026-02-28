"""
EIS主流程控制器
实现实时视频流防抖处理
"""
import cv2
import time
import os
from typing import Optional, Dict, Any, Tuple
import numpy as np
from datetime import datetime

from eis_config.config_manager import ConfigManager
from eis_data.data_storage import DataStorage, MotionData, TrajectoryData
from eis_core.motion_calc import MotionCalculator
from eis_core.motion_est import MotionEstimator
from eis_core.motion_comp import MotionCompensator, EdgeProcessor
from eis_eval.evaluator import EISEvaluator
from .frame_buffer import FrameBuffer
from eis_utils.logger import setup_logger, Timer


class EISController:
    """
    EIS控制器
    协调所有模块，实现实时防抖处理
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化EIS控制器

        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        self.config_manager = ConfigManager(config_path)
        self.config_manager.validate_config()

        self.global_config = self.config_manager.get_global_config()
        self.motion_calc_config = self.config_manager.get_motion_calc_config()
        self.motion_est_config = self.config_manager.get_motion_est_config()
        self.motion_comp_config = self.config_manager.get_motion_comp_config()
        self.edge_proc_config = self.config_manager.get_edge_proc_config()
        self.evaluation_config = self.config_manager.get_evaluation_config()

        # 初始化日志
        log_file = self.config_manager.get('logging.file', './logs/eis.log')
        log_level = self.config_manager.get('logging.level', 'INFO')
        self.logger = setup_logger('EIS', log_level, log_file)

        # 初始化数据存储
        data_storage_config = {
            'format': self.config_manager.get('data_storage.format', 'pickle'),
            'cache_size': self.config_manager.get('data_storage.cache_size', 1000)
        }
        self.data_storage = DataStorage(
            storage_dir=self.config_manager.get('data_storage.output_dir', './data_output'),
            **data_storage_config
        )

        # 初始化运动计算模块
        self.motion_calc = MotionCalculator(
            algorithm_name=self.motion_calc_config.algorithm,
            config=self.config_manager._config.get('motion_calc', {})
        )

        # 初始化运动估计模块
        self.motion_est = MotionEstimator(
            algorithm_name=self.motion_est_config.algorithm,
            config=self.config_manager._config.get('motion_est', {})
        )

        # 初始化边缘处理器
        edge_config = {
            'enabled': self.edge_proc_config.enabled,
            'core_region_ratio': self.edge_proc_config.core_region_ratio,
            'interpolation': self.edge_proc_config.interpolation,
            'crop_mode': self.edge_proc_config.crop_mode,
            'min_content_ratio': self.edge_proc_config.min_content_ratio
        }
        self.edge_processor = EdgeProcessor(edge_config)

        # 初始化运动补偿模块
        self.motion_comp = MotionCompensator(
            algorithm_name=self.motion_comp_config.algorithm,
            config=self.config_manager._config.get('motion_comp', {}),
            edge_processor=self.edge_processor
        )

        # 初始化帧缓存
        self.frame_buffer = FrameBuffer(
            max_delay_frames=self.global_config.max_delay_frames
        )

        # 初始化性能评估器
        self.evaluator = EISEvaluator(
            config=self.config_manager._config.get('evaluation', {}),
            thresholds={
                'fundamental_error': self.config_manager.get('evaluation.motion_calc_thresholds.fundamental_matrix_error', 1.0),
                'reprojection_error': self.config_manager.get('evaluation.motion_calc_thresholds.reprojection_error', 2.0),
                'matching_accuracy': self.config_manager.get('evaluation.motion_calc_thresholds.matching_accuracy', 0.9),
                'trajectory_translation': self.config_manager.get('evaluation.motion_est_thresholds.trajectory_translation_error', 1.0),
                'trajectory_rotation': self.config_manager.get('evaluation.motion_est_thresholds.trajectory_rotation_error', 0.5),
                'interference_residual': self.config_manager.get('evaluation.motion_est_thresholds.interference_residual', 0.05),
                'frame_offset_std': self.config_manager.get('evaluation.motion_comp_thresholds.frame_offset_std', 1.5),
                'distortion_index': self.config_manager.get('evaluation.motion_comp_thresholds.distortion_index', 0.05),
                'content_retention': self.config_manager.get('evaluation.motion_comp_thresholds.core_region_retention', 0.95)
            }
        )
        self.evaluator.set_algorithm_combo(
            motion_calc=self.motion_calc_config.algorithm,
            motion_est=self.motion_est_config.algorithm,
            motion_comp=self.motion_comp_config.algorithm
        )

        # 处理状态
        self.prev_frame = None
        self.frame_count = 0
        self.output_count = 0

        self.logger.info("EIS Controller initialized")
        self.logger.info(f"Motion Calculation: {self.motion_calc_config.algorithm}")
        self.logger.info(f"Motion Estimation: {self.motion_est_config.algorithm}")
        self.logger.info(f"Motion Compensation: {self.motion_comp_config.algorithm}")
        self.logger.info(f"Max Delay Frames: {self.global_config.max_delay_frames}")

    def process_frame(self, frame: np.ndarray) -> Optional[Tuple[np.ndarray, int]]:
        """
        处理单帧（实时流模式）

        Args:
            frame: 输入帧

        Returns:
            (防抖后的帧, 帧索引)，如果不满足延迟条件返回None
        """
        timestamp = time.time()

        # 添加帧到缓存
        frame_index = self.frame_buffer.add_frame(frame, timestamp)

        # 保存前一帧用于运动计算
        if self.prev_frame is None:
            self.prev_frame = frame.copy()
            return None

        # === 阶段1: 运动计算 ===
        with Timer('motion_calc', self.logger) if self.global_config.verbose else nullcontext():
            motion_data = self.motion_calc.calculate(
                frame_prev=self.prev_frame,
                frame_curr=frame,
                frame_index=frame_index,
                timestamp=timestamp
            )

        # 保存运动数据
        self.frame_buffer.update_frame_motion(frame_index, motion_data)
        self.motion_est.add_motion(motion_data)
        self.data_storage.store_motion(motion_data)

        if self.evaluator.enabled:
            self.evaluator.add_motion_data(motion_data, self.prev_frame, frame)

        # 更新前一帧
        self.prev_frame = frame.copy()

        # === 阶段2: 运动估计 ===
        with Timer('motion_est', self.logger) if self.global_config.verbose else nullcontext():
            trajectories = self.motion_est.estimate()

        # 获取当前帧的轨迹数据
        try:
            trajectory = self.motion_est.get_trajectory(frame_index)
        except ValueError:
            trajectory = None

        if trajectory:
            self.frame_buffer.update_frame_trajectory(frame_index, trajectory)
            self.data_storage.store_trajectory(trajectory)

            if self.evaluator.enabled:
                self.evaluator.add_trajectory_data(trajectory)

        # === 阶段3: 运动补偿 ===
        if trajectory:
            with Timer('motion_comp', self.logger) if self.global_config.verbose else nullcontext():
                compensated_frame, compensated_data = self.motion_comp.compensate(
                    frame=frame,
                    trajectory=trajectory,
                    frame_index=frame_index,
                    timestamp=timestamp
                )

            self.frame_buffer.update_frame_compensated(frame_index, compensated_data, compensated_frame)
            self.data_storage.store_compensated(compensated_data)

            if self.evaluator.enabled:
                self.evaluator.add_compensated_data(compensated_data, compensated_frame, frame)

        # === 检查是否可以输出 ===
        if not self.frame_buffer.is_ready_for_output():
            self.frame_count += 1
            if self.evaluator.enabled:
                self.evaluator.increment_frame()
            return None

        # 获取应该输出的帧
        output_frame_data = self.frame_buffer.get_next_output_frame()
        if output_frame_data is None:
            self.frame_count += 1
            if self.evaluator.enabled:
                self.evaluator.increment_frame()
            return None

        self.output_count += 1
        self.frame_count += 1

        if self.evaluator.enabled:
            self.evaluator.increment_frame()

        return output_frame_data.image, output_frame_data.index

    def process_video(self, input_path: str, output_path: str,
                       start_time: float = 0.0, duration: Optional[float] = None,
                       show_progress: bool = True):
        """
        处理视频文件

        Args:
            input_path: 输入视频路径
            output_path: 输出视频路径
            start_time: 开始时间（秒）
            duration: 处理时长（秒），None表示处理整个视频
            show_progress: 是否显示进度
        """
        self.logger.info(f"Processing video: {input_path}")
        self.logger.info(f"Output: {output_path}")

        # 打开视频
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")

        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.logger.info(f"Video info: {width}x{height}, {fps}fps, {total_frames} frames")

        # 创建输出视频
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # 启动评估
        if self.evaluator.enabled:
            self.evaluator.start_evaluation()

        # 跳转到开始时间
        cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)

        # 计算结束帧
        end_frame = total_frames
        if duration is not None:
            end_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) + int(duration * fps)

        # 处理每一帧
        current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        while current_frame < end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            # 处理帧
            result = self.process_frame(frame)

            # 输出帧
            if result is not None:
                output_frame, frame_idx = result
                out.write(output_frame)

                if show_progress:
                    self.logger.info(f"Output frame {frame_idx} (total processed: {self.frame_count})")

            current_frame += 1

            # 更新进度
            if show_progress and current_frame % 30 == 0:
                progress = (current_frame / end_frame) * 100
                self.logger.info(f"Progress: {progress:.1f}%")

        # 释放资源
        cap.release()
        out.release()

        # 刷新数据存储
        self.data_storage.flush_all()

        # 生成评估报告
        if self.evaluator.enabled:
            report_path = output_path.rsplit('.', 1)[0] + '_report.' + self.evaluator.output_format.lower()
            self.evaluator.generate_report(report_path)
            self.logger.info(f"Evaluation report saved to: {report_path}")

        self.logger.info(f"Video processing completed")
        self.logger.info(f"Total frames processed: {self.frame_count}")
        self.logger.info(f"Total frames output: {self.output_count}")

    def reset(self):
        """重置控制器状态"""
        self.frame_buffer.clear()
        self.motion_est.clear_history()
        self.data_storage.clear_cache()
        self.prev_frame = None
        self.frame_count = 0
        self.output_count = 0
        self.evaluator.reset()

        self.logger.info("EIS Controller reset")

    def switch_algorithm(self, module: str, algorithm_name: str):
        """
        切换算法

        Args:
            module: 模块名称 ('motion_calc', 'motion_est', 'motion_comp')
            algorithm_name: 算法名称
        """
        if module == 'motion_calc':
            config = self.config_manager._config.get('motion_calc', {})
            self.motion_calc.switch_algorithm(algorithm_name, config)
            self.evaluator.current_algorithm_combo['motion_calc'] = algorithm_name
        elif module == 'motion_est':
            config = self.config_manager._config.get('motion_est', {})
            self.motion_est.switch_algorithm(algorithm_name, config)
            self.evaluator.current_algorithm_combo['motion_est'] = algorithm_name
        elif module == 'motion_comp':
            config = self.config_manager._config.get('motion_comp', {})
            self.motion_comp.switch_algorithm(algorithm_name, config)
            self.evaluator.current_algorithm_combo['motion_comp'] = algorithm_name
        else:
            raise ValueError(f"Unknown module: {module}")

        self.logger.info(f"Switched {module} to {algorithm_name}")

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计信息字典
        """
        return {
            'frame_buffer': self.frame_buffer.get_statistics(),
            'data_storage': self.data_storage.get_cache_stats(),
            'evaluator': self.evaluator.get_statistics() if self.evaluator.enabled else {}
        }


# 辅助类
class nullcontext:
    """空上下文管理器（Python < 3.7 兼容）"""
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
