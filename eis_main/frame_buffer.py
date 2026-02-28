"""
帧缓存队列和延迟逻辑
"""
from collections import deque
from typing import Optional, List, Tuple
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime

from eis_data.data_storage import MotionData, TrajectoryData, CompensatedFrameData


@dataclass
class BufferedFrame:
    """
    缓存的帧
    """
    index: int
    image: np.ndarray
    timestamp: float
    motion_data: Optional[MotionData] = None
    trajectory_data: Optional[TrajectoryData] = None
    compensated_data: Optional[CompensatedFrameData] = None
    processed: bool = False


class FrameBuffer:
    """
    帧缓存队列
    实现最多125帧的延迟逻辑
    """

    def __init__(self, max_delay_frames: int = 125):
        """
        初始化帧缓存

        Args:
            max_delay_frames: 最大延迟帧数
        """
        self.max_delay_frames = max_delay_frames
        self.buffer: deque[BufferedFrame] = deque(maxlen=max_delay_frames)
        self.current_frame_index = 0
        self.output_ready_index = 0  # 准备输出的帧索引
        self.total_frames_processed = 0

    def add_frame(self, frame: np.ndarray, timestamp: Optional[float] = None) -> int:
        """
        添加新帧到缓存

        Args:
            frame: 视频帧
            timestamp: 时间戳

        Returns:
            帧索引
        """
        if timestamp is None:
            timestamp = (datetime.now() - datetime(1970, 1, 1)).total_seconds()

        frame_index = self.current_frame_index

        buffered_frame = BufferedFrame(
            index=frame_index,
            image=frame.copy(),  # 复制以避免引用问题
            timestamp=timestamp
        )

        self.buffer.append(buffered_frame)
        self.current_frame_index += 1

        return frame_index

    def get_frame(self, frame_index: int) -> Optional[BufferedFrame]:
        """
        获取指定索引的帧

        Args:
            frame_index: 帧索引

        Returns:
            缓存的帧，如果不存在返回None
        """
        for buffered_frame in self.buffer:
            if buffered_frame.index == frame_index:
                return buffered_frame
        return None

    def get_prev_frame(self) -> Optional[BufferedFrame]:
        """
        获取前一帧

        Returns:
            前一帧，如果不存在返回None
        """
        if len(self.buffer) < 2:
            return None
        return self.buffer[-2]

    def get_current_frame(self) -> Optional[BufferedFrame]:
        """
        获取当前帧

        Returns:
            当前帧，如果不存在返回None
        """
        if not self.buffer:
            return None
        return self.buffer[-1]

    def get_next_output_frame(self) -> Optional[BufferedFrame]:
        """
        获取下一个应该输出的帧（满足延迟条件后）

        Returns:
            应该输出的帧，如果不满足延迟条件返回None

        规则：
        - 前125帧（索引0-124）仅缓存，不输出
        - 输入第126帧时，输出第1帧（索引0）
        - 输入第n帧（n>125）时，输出第n-125帧
        """
        if self.current_frame_index <= self.max_delay_frames:
            return None

        output_index = self.current_frame_index - self.max_delay_frames - 1

        # 在缓存中查找该帧
        for buffered_frame in self.buffer:
            if buffered_frame.index == output_index:
                self.output_ready_index = output_index
                return buffered_frame

        return None

    def is_ready_for_output(self) -> bool:
        """
        检查是否准备好输出

        Returns:
            是否准备好输出
        """
        return self.get_next_output_frame() is not None

    def get_delay_info(self) -> dict:
        """
        获取延迟信息

        Returns:
            延迟信息字典
        """
        return {
            'current_frame_index': self.current_frame_index,
            'output_ready_index': self.output_ready_index,
            'buffer_size': len(self.buffer),
            'max_delay_frames': self.max_delay_frames,
            'delay_frames': min(self.current_frame_index, self.max_delay_frames),
            'is_outputting': self.current_frame_index > self.max_delay_frames
        }

    def get_buffered_frames(self) -> List[BufferedFrame]:
        """
        获取所有缓存的帧

        Returns:
            缓存帧列表
        """
        return list(self.buffer)

    def get_motion_history(self, count: int = 10) -> List[MotionData]:
        """
        获取最近的运动数据历史

        Args:
            count: 数据数量

        Returns:
            运动数据列表
        """
        motions = []
        for buffered_frame in reversed(self.buffer):
            if buffered_frame.motion_data is not None:
                motions.append(buffered_frame.motion_data)
                if len(motions) >= count:
                    break
        return motions

    def get_trajectory_history(self, count: int = 10) -> List[TrajectoryData]:
        """
        获取最近的轨迹数据历史

        Args:
            count: 数据数量

        Returns:
            轨迹数据列表
        """
        trajectories = []
        for buffered_frame in reversed(self.buffer):
            if buffered_frame.trajectory_data is not None:
                trajectories.append(buffered_frame.trajectory_data)
                if len(trajectories) >= count:
                    break
        return trajectories

    def clear(self):
        """清空缓存"""
        self.buffer.clear()
        self.current_frame_index = 0
        self.output_ready_index = 0
        self.total_frames_processed = 0

    def size(self) -> int:
        """
        获取当前缓存大小

        Returns:
            缓存大小
        """
        return len(self.buffer)

    def is_full(self) -> bool:
        """
        检查缓存是否已满

        Returns:
            是否已满
        """
        return len(self.buffer) >= self.max_delay_frames

    def update_frame_motion(self, frame_index: int, motion_data: MotionData):
        """
        更新帧的运动数据

        Args:
            frame_index: 帧索引
            motion_data: 运动数据
        """
        frame = self.get_frame(frame_index)
        if frame:
            frame.motion_data = motion_data

    def update_frame_trajectory(self, frame_index: int, trajectory_data: TrajectoryData):
        """
        更新帧的轨迹数据

        Args:
            frame_index: 帧索引
            trajectory_data: 轨迹数据
        """
        frame = self.get_frame(frame_index)
        if frame:
            frame.trajectory_data = trajectory_data

    def update_frame_compensated(self, frame_index: int, compensated_data: CompensatedFrameData,
                                  compensated_image: Optional[np.ndarray] = None):
        """
        更新帧的补偿数据

        Args:
            frame_index: 帧索引
            compensated_data: 补偿数据
            compensated_image: 补偿后的图像
        """
        frame = self.get_frame(frame_index)
        if frame:
            frame.compensated_data = compensated_data
            if compensated_image is not None:
                frame.image = compensated_image
            frame.processed = True

    def mark_processed(self, frame_index: int):
        """
        标记帧为已处理

        Args:
            frame_index: 帧索引
        """
        frame = self.get_frame(frame_index)
        if frame:
            frame.processed = True

    def increment_processed(self):
        """增加已处理帧计数"""
        self.total_frames_processed += 1

    def get_statistics(self) -> dict:
        """
        获取统计信息

        Returns:
            统计信息字典
        """
        processed_frames = sum(1 for f in self.buffer if f.processed)

        return {
            'current_frame_index': self.current_frame_index,
            'buffer_size': len(self.buffer),
            'processed_frames': processed_frames,
            'total_frames_processed': self.total_frames_processed,
            'output_ready': self.is_ready_for_output(),
            'max_delay_frames': self.max_delay_frames,
            'frames_with_motion': sum(1 for f in self.buffer if f.motion_data is not None),
            'frames_with_trajectory': sum(1 for f in self.buffer if f.trajectory_data is not None),
            'frames_compensated': sum(1 for f in self.buffer if f.compensated_data is not None)
        }
