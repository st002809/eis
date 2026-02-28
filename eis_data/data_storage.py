"""
标准化数据存储模块
"""
import os
import pickle
import json
import numpy as np
from dataclasses import dataclass, asdict, field
from typing import Optional, List, Dict, Any
from datetime import datetime
import h5py


@dataclass
class MotionData:
    """
    运动计算模块输出数据
    包含帧间6自由度运动分量
    """
    timestamp: float  # 时间戳
    frame_index: int  # 帧索引
    dx: float  # X方向平移（像素）
    dy: float  # Y方向平移（像素）
    dz: float  # Z方向平移（深度变化）
    rx: float  # X轴旋转（弧度）
    ry: float  # Y轴旋转（弧度）
    rz: float  # Z轴旋转（弧度）
    confidence: float  # 计算置信度 [0-1]
    algorithm: str  # 使用的算法名称
    features_count: int  # 检测到的特征点数量
    matched_features: int  # 成功匹配的特征点数量
    raw_data: Optional[Dict[str, Any]] = None  # 原始数据（可选）

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'MotionData':
        """从字典创建"""
        return cls(**data)

    def to_numpy(self) -> np.ndarray:
        """转换为numpy数组 [dx, dy, dz, rx, ry, rz]"""
        return np.array([self.dx, self.dy, self.dz, self.rx, self.ry, self.rz])


@dataclass
class TrajectoryData:
    """
    运动估计模块输出数据
    包含平滑后的轨迹和分离的运动分量
    """
    timestamp: float
    frame_index: int
    # 平滑后的运动（有效运动）
    dx_smooth: float
    dy_smooth: float
    dz_smooth: float
    rx_smooth: float
    ry_smooth: float
    rz_smooth: float
    # 干扰分量（需要补偿）
    dx_interference: float
    dy_interference: float
    dz_interference: float
    rx_interference: float
    ry_interference: float
    rz_interference: float
    algorithm: str  # 使用的平滑算法
    prediction_error: float  # 预测误差

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TrajectoryData':
        """从字典创建"""
        return cls(**data)

    def get_smoothed_motion(self) -> np.ndarray:
        """获取平滑后的运动向量"""
        return np.array([
            self.dx_smooth, self.dy_smooth, self.dz_smooth,
            self.rx_smooth, self.ry_smooth, self.rz_smooth
        ])

    def get_interference(self) -> np.ndarray:
        """获取干扰分量"""
        return np.array([
            self.dx_interference, self.dy_interference, self.dz_interference,
            self.rx_interference, self.ry_interference, self.rz_interference
        ])


@dataclass
class CompensatedFrameData:
    """
    运动补偿模块输出数据
    包含补偿后的变换矩阵和边缘处理信息
    """
    timestamp: float
    frame_index: int
    transform_matrix: np.ndarray  # 3x3变换矩阵
    crop_region: Dict[str, int]  # 裁剪区域 {x, y, width, height}
    scale_factor: float  # 缩放因子
    algorithm: str  # 使用的补偿算法
    interpolation: str  # 插值方法
    edge_loss: float  # 边缘损失比例

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        data = asdict(self)
        data['transform_matrix'] = self.transform_matrix.tolist()
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CompensatedFrameData':
        """从字典创建"""
        data['transform_matrix'] = np.array(data['transform_matrix'])
        return cls(**data)


class DataStorage:
    """
    标准化数据存储管理器
    支持多种存储格式：pickle, json, h5
    """

    def __init__(self, storage_dir: str = './data_output', format: str = 'pickle',
                 cache_size: int = 1000):
        """
        初始化数据存储

        Args:
            storage_dir: 存储目录
            format: 存储格式 ('pickle', 'json', 'h5')
            cache_size: 缓存大小
        """
        self.storage_dir = storage_dir
        self.format = format.lower()
        self.cache_size = cache_size

        # 创建存储目录
        os.makedirs(storage_dir, exist_ok=True)

        # 内存缓存
        self._motion_cache: List[MotionData] = []
        self._trajectory_cache: List[TrajectoryData] = []
        self._compensated_cache: List[CompensatedFrameData] = []

    def _get_cache(self, data_type: str) -> List:
        """获取指定类型的缓存"""
        if data_type == 'motion':
            return self._motion_cache
        elif data_type == 'trajectory':
            return self._trajectory_cache
        elif data_type == 'compensated':
            return self._compensated_cache
        return []

    def store_motion(self, data: MotionData):
        """
        存储运动计算数据

        Args:
            data: 运动数据
        """
        self._motion_cache.append(data)
        if len(self._motion_cache) >= self.cache_size:
            self._flush_cache('motion')

    def store_trajectory(self, data: TrajectoryData):
        """
        存储运动估计数据

        Args:
            data: 轨迹数据
        """
        self._trajectory_cache.append(data)
        if len(self._trajectory_cache) >= self.cache_size:
            self._flush_cache('trajectory')

    def store_compensated(self, data: CompensatedFrameData):
        """
        存储运动补偿数据

        Args:
            data: 补偿数据
        """
        self._compensated_cache.append(data)
        if len(self._compensated_cache) >= self.cache_size:
            self._flush_cache('compensated')

    def get_motion(self, frame_index: int) -> Optional[MotionData]:
        """
        获取指定帧的运动数据

        Args:
            frame_index: 帧索引

        Returns:
            运动数据，如果不存在返回None
        """
        # 先从缓存中查找
        for data in reversed(self._motion_cache):
            if data.frame_index == frame_index:
                return data

        # 从磁盘加载（如果需要）
        return self._load_from_disk('motion', frame_index)

    def get_trajectory(self, frame_index: int) -> Optional[TrajectoryData]:
        """
        获取指定帧的轨迹数据

        Args:
            frame_index: 帧索引

        Returns:
            轨迹数据，如果不存在返回None
        """
        for data in reversed(self._trajectory_cache):
            if data.frame_index == frame_index:
                return data

        return self._load_from_disk('trajectory', frame_index)

    def get_compensated(self, frame_index: int) -> Optional[CompensatedFrameData]:
        """
        获取指定帧的补偿数据

        Args:
            frame_index: 帧索引

        Returns:
            补偿数据，如果不存在返回None
        """
        for data in reversed(self._compensated_cache):
            if data.frame_index == frame_index:
                return data

        return self._load_from_disk('compensated', frame_index)

    def get_recent_motions(self, count: int = 10) -> List[MotionData]:
        """
        获取最近的运动数据

        Args:
            count: 数据数量

        Returns:
            运动数据列表
        """
        return self._motion_cache[-count:] if self._motion_cache else []

    def get_recent_trajectories(self, count: int = 10) -> List[TrajectoryData]:
        """
        获取最近的轨迹数据

        Args:
            count: 数据数量

        Returns:
            轨迹数据列表
        """
        return self._trajectory_cache[-count:] if self._trajectory_cache else []

    def _flush_cache(self, data_type: str):
        """
        将缓存刷新到磁盘

        Args:
            data_type: 数据类型
        """
        if self.format == 'pickle':
            self._flush_pickle(data_type)
        elif self.format == 'json':
            self._flush_json(data_type)
        elif self.format == 'h5':
            self._flush_h5(data_type)

    def _flush_pickle(self, data_type: str):
        """使用pickle格式刷新缓存"""
        cache = self._get_cache(data_type)
        if not cache:
            return

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath = os.path.join(self.storage_dir, f'{data_type}_{timestamp}.pkl')

        with open(filepath, 'wb') as f:
            pickle.dump([d.to_dict() for d in cache], f)

        cache.clear()

    def _flush_json(self, data_type: str):
        """使用JSON格式刷新缓存"""
        cache = self._get_cache(data_type)
        if not cache:
            return

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath = os.path.join(self.storage_dir, f'{data_type}_{timestamp}.json')

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump([d.to_dict() for d in cache], f, indent=2, ensure_ascii=False)

        cache.clear()

    def _flush_h5(self, data_type: str):
        """使用HDF5格式刷新缓存"""
        cache = self._get_cache(data_type)
        if not cache:
            return

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath = os.path.join(self.storage_dir, f'{data_type}_{timestamp}.h5')

        with h5py.File(filepath, 'w') as f:
            for i, data in enumerate(cache):
                grp = f.create_group(f'frame_{data.frame_index}')
                grp.attrs['timestamp'] = data.timestamp
                grp.attrs['frame_index'] = data.frame_index

                # 根据数据类型存储不同字段
                if isinstance(data, MotionData):
                    grp.attrs['dx'] = data.dx
                    grp.attrs['dy'] = data.dy
                    grp.attrs['dz'] = data.dz
                    grp.attrs['rx'] = data.rx
                    grp.attrs['ry'] = data.ry
                    grp.attrs['rz'] = data.rz
                    grp.attrs['confidence'] = data.confidence
                    grp.attrs['algorithm'] = data.algorithm
                    grp.attrs['features_count'] = data.features_count
                    grp.attrs['matched_features'] = data.matched_features

        cache.clear()

    def _load_from_disk(self, data_type: str, frame_index: int) -> Optional[Any]:
        """
        从磁盘加载数据

        Args:
            data_type: 数据类型
            frame_index: 帧索引

        Returns:
            数据对象，如果不存在返回None
        """
        # 这里可以实现从磁盘文件加载的逻辑
        # 为简化，暂时返回None
        return None

    def flush_all(self):
        """刷新所有缓存到磁盘"""
        self._flush_cache('motion')
        self._flush_cache('trajectory')
        self._flush_cache('compensated')

    def clear_cache(self):
        """清空所有缓存"""
        self._motion_cache.clear()
        self._trajectory_cache.clear()
        self._compensated_cache.clear()

    def get_cache_stats(self) -> Dict[str, int]:
        """
        获取缓存统计信息

        Returns:
            统计信息字典
        """
        return {
            'motion_cache_size': len(self._motion_cache),
            'trajectory_cache_size': len(self._trajectory_cache),
            'compensated_cache_size': len(self._compensated_cache)
        }
