"""
可视化工具
"""
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Any, Optional
import cv2

from eis_data.data_storage import MotionData, TrajectoryData


class Visualizer:
    """
    可视化工具类
    生成各种图表和可视化结果
    """

    def __init__(self, output_dir: str = './visualizations'):
        """
        初始化可视化工具

        Args:
            output_dir: 输出目录
        """
        self.output_dir = output_dir
        self._setup_output_dir()

    def _setup_output_dir(self):
        """创建输出目录"""
        import os
        os.makedirs(self.output_dir, exist_ok=True)

    def plot_trajectory(self, motion_data_list: List[MotionData],
                         trajectory_data_list: List[TrajectoryData],
                         save_path: Optional[str] = None):
        """
        绘制运动轨迹对比

        Args:
            motion_data_list: 原始运动数据
            trajectory_data_list: 平滑轨迹数据
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Motion Trajectory Comparison', fontsize=16)

        # 提取原始运动
        original = np.array([[m.dx, m.dy, m.dz, m.rx, m.ry, m.rz] for m in motion_data_list])

        # 提取平滑运动
        smoothed = np.array([[t.dx_smooth, t.dy_smooth, t.dz_smooth,
                               t.rx_smooth, t.ry_smooth, t.rz_smooth] for t in trajectory_data_list])

        # 提取干扰
        interference = np.array([[t.dx_interference, t.dy_interference, t.dz_interference,
                                   t.rx_interference, t.ry_interference, t.rz_interference]
                                  for t in trajectory_data_list])

        frame_indices = [m.frame_index for m in motion_data_list]

        # 绘制6个自由度
        components = ['dx', 'dy', 'dz', 'rx', 'ry', 'rz']
        units = ['px', 'px', '', 'rad', 'rad', 'rad']

        for i, (comp, unit) in enumerate(zip(components, units)):
            row = i // 3
            col = i % 3

            ax = axes[row, col]
            ax.plot(frame_indices, original[:, i], 'b-', label='Original', alpha=0.5)
            ax.plot(frame_indices, smoothed[:, i], 'g-', label='Smoothed', linewidth=2)
            ax.plot(frame_indices, smoothed[:, i] + interference[:, i], 'r--', label='Original + Interference', alpha=0.3)
            ax.set_xlabel('Frame Index')
            ax.set_ylabel(f'{comp} ({unit})')
            ax.set_title(f'{comp.upper()} Component')
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Trajectory plot saved to: {save_path}")
        else:
            save_path = f"{self.output_dir}/trajectory_comparison.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Trajectory plot saved to: {save_path}")

        plt.close()

    def plot_motion_components(self, motion_data_list: List[MotionData],
                                save_path: Optional[str] = None):
        """
        绘制运动分量

        Args:
            motion_data_list: 运动数据列表
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Motion Components', fontsize=16)

        # 提取数据
        dx = [m.dx for m in motion_data_list]
        dy = [m.dy for m in motion_data_list]
        dz = [m.dz for m in motion_data_list]
        rx = [m.rx for m in motion_data_list]
        ry = [m.ry for m in motion_data_list]
        rz = [m.rz for m in motion_data_list]
        confidence = [m.confidence for m in motion_data_list]

        frame_indices = [m.frame_index for m in motion_data_list]

        # 绘制
        axes[0, 0].plot(frame_indices, dx, 'b-')
        axes[0, 0].set_xlabel('Frame Index')
        axes[0, 0].set_ylabel('dx (px)')
        axes[0, 0].set_title('X Translation')
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(frame_indices, dy, 'g-')
        axes[0, 1].set_xlabel('Frame Index')
        axes[0, 1].set_ylabel('dy (px)')
        axes[0, 1].set_title('Y Translation')
        axes[0, 1].grid(True, alpha=0.3)

        axes[0, 2].plot(frame_indices, dz, 'r-')
        axes[0, 2].set_xlabel('Frame Index')
        axes[0, 2].set_ylabel('dz')
        axes[0, 2].set_title('Z Translation')
        axes[0, 2].grid(True, alpha=0.3)

        axes[1, 0].plot(frame_indices, rx, 'b-')
        axes[1, 0].set_xlabel('Frame Index')
        axes[1, 0].set_ylabel('rx (rad)')
        axes[1, 0].set_title('X Rotation')
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].plot(frame_indices, ry, 'g-')
        axes[1, 1].set_xlabel('Frame Index')
        axes[1, 1].set_ylabel('ry (rad)')
        axes[1, 1].set_title('Y Rotation')
        axes[1, 1].grid(True, alpha=0.3)

        axes[1, 2].plot(frame_indices, rz, 'r-')
        axes[1, 2].set_xlabel('Frame Index')
        axes[1, 2].set_ylabel('rz (rad)')
        axes[1, 2].set_title('Z Rotation')
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Motion components plot saved to: {save_path}")
        else:
            save_path = f"{self.output_dir}/motion_components.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Motion components plot saved to: {save_path}")

        plt.close()

    def plot_confidence(self, motion_data_list: List[MotionData],
                        save_path: Optional[str] = None):
        """
        绘制特征点匹配置信度

        Args:
            motion_data_list: 运动数据列表
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        fig.suptitle('Feature Matching Confidence', fontsize=16)

        frame_indices = [m.frame_index for m in motion_data_list]
        confidence = [m.confidence for m in motion_data_list]
        features_count = [m.features_count for m in motion_data_list]
        matched_features = [m.matched_features for m in motion_data_list]

        # 置信度
        axes[0].plot(frame_indices, confidence, 'b-', linewidth=2)
        axes[0].set_xlabel('Frame Index')
        axes[0].set_ylabel('Confidence')
        axes[0].set_title('Matching Confidence')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim([0, 1])

        # 特征点数量
        axes[1].plot(frame_indices, features_count, 'b-', label='Detected Features')
        axes[1].plot(frame_indices, matched_features, 'r-', label='Matched Features')
        axes[1].set_xlabel('Frame Index')
        axes[1].set_ylabel('Count')
        axes[1].set_title('Feature Count')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Confidence plot saved to: {save_path}")
        else:
            save_path = f"{self.output_dir}/confidence.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Confidence plot saved to: {save_path}")

        plt.close()

    def create_comparison_video(self, original_frames: List[np.ndarray],
                                 compensated_frames: List[np.ndarray],
                                 output_path: str,
                                 frame_indices: Optional[List[int]] = None):
        """
        创建对比视频

        Args:
            original_frames: 原始帧列表
            compensated_frames: 补偿帧列表
            output_path: 输出视频路径
            frame_indices: 帧索引列表（可选）
        """
        if len(original_frames) != len(compensated_frames):
            raise ValueError("Frame lists must have same length")

        h, w = original_frames[0].shape[:2]

        # 创建并排对比视频
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, 30, (w * 2, h))

        for i, (orig, comp) in enumerate(zip(original_frames, compensated_frames)):
            # 调整大小
            orig_resized = cv2.resize(orig, (w, h))
            comp_resized = cv2.resize(comp, (w, h))

            # 并排显示
            combined = np.hstack([orig_resized, comp_resized])

            # 添加标签
            cv2.putText(combined, 'Original', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(combined, 'Stabilized', (w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # 添加帧索引
            if frame_indices:
                cv2.putText(combined, f'Frame: {frame_indices[i]}', (10, h - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            out.write(combined)

        out.release()
        print(f"Comparison video saved to: {output_path}")

    def plot_performance_metrics(self, statistics: Dict[str, Any],
                                   save_path: Optional[str] = None):
        """
        绘制性能指标

        Args:
            statistics: 统计信息字典
            save_path: 保存路径
        """
        # 提取模块耗时
        module_times = {}
        for key, value in statistics.items():
            if '_time_mean' in key:
                module_name = key.replace('_time_mean', '')
                module_times[module_name] = value

        if not module_times:
            print("No module time data found")
            return

        fig, ax = plt.subplots(figsize=(10, 6))

        modules = list(module_times.keys())
        times = list(module_times.values())

        bars = ax.bar(modules, times, color='steelblue', alpha=0.7)
        ax.set_xlabel('Module')
        ax.set_ylabel('Time (ms)')
        ax.set_title('Module Processing Times')
        ax.set_xticklabels(modules, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')

        # 添加数值标签
        for bar, time in zip(bars, times):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(times)*0.01,
                   f'{time:.2f}', ha='center', va='bottom')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Performance metrics plot saved to: {save_path}")
        else:
            save_path = f"{self.output_dir}/performance_metrics.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Performance metrics plot saved to: {save_path}")

        plt.close()
