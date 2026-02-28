"""
性能指标收集器
"""
import time
import psutil
import numpy as np
from collections import defaultdict
from typing import Dict, List, Any, Optional


class MetricsCollector:
    """性能指标收集器"""

    def __init__(self):
        self.metrics = defaultdict(list)
        self.current_frame = 0
        self.start_time = None
        self.memory_baseline = None

    def start_collection(self):
        """开始指标收集"""
        self.start_time = time.time()
        process = psutil.Process()
        self.memory_baseline = process.memory_info().rss / 1024 / 1024  # MB

    def record_module_time(self, module_name: str, time_ms: float):
        """
        记录模块耗时

        Args:
            module_name: 模块名称
            time_ms: 耗时（毫秒）
        """
        self.metrics[f"{module_name}_time"].append(time_ms)

    def record_interaction_time(self, interaction_name: str, time_ms: float):
        """
        记录模块间交互耗时

        Args:
            interaction_name: 交互名称
            time_ms: 耗时（毫秒）
        """
        self.metrics[f"{interaction_name}_interaction"].append(time_ms)

    def record_accuracy(self, module_name: str, metric_name: str, value: float):
        """
        记录精度指标

        Args:
            module_name: 模块名称
            metric_name: 指标名称
            value: 指标值
        """
        self.metrics[f"{module_name}_{metric_name}"].append(value)

    def record_resource(self, resource_type: str, value: float):
        """
        记录资源占用

        Args:
            resource_type: 资源类型 (cpu, memory, gpu)
            value: 资源占用值
        """
        self.metrics[resource_type].append(value)

    def increment_frame(self):
        """帧计数递增"""
        self.current_frame += 1

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计信息字典
        """
        stats = {
            'total_frames': self.current_frame,
            'total_time': time.time() - self.start_time if self.start_time else 0,
            'average_fps': 0
        }

        if stats['total_time'] > 0:
            stats['average_fps'] = self.current_frame / stats['total_time']

        # 计算各模块的平均耗时
        for key, values in self.metrics.items():
            if isinstance(values, list) and values:
                values_array = np.array(values)
                stats[f"{key}_mean"] = float(np.mean(values_array))
                stats[f"{key}_std"] = float(np.std(values_array))
                stats[f"{key}_min"] = float(np.min(values_array))
                stats[f"{key}_max"] = float(np.max(values_array))

        # 计算峰值内存
        if 'memory' in self.metrics and self.memory_baseline:
            memory_values = np.array(self.metrics['memory'])
            stats['memory_peak'] = float(np.max(memory_values))
            stats['memory_avg'] = float(np.mean(memory_values))

        return stats

    def reset(self):
        """重置指标收集器"""
        self.metrics.clear()
        self.current_frame = 0
        self.start_time = None
        self.memory_baseline = None


class ResourceMonitor:
    """资源占用监控器"""

    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.cpu_values = []
        self.memory_values = []
        self.process = psutil.Process()

    def start_monitoring(self):
        """开始监控"""
        pass  # 在实际应用中可以启动线程持续监控

    def sample(self) -> Dict[str, float]:
        """
        采集当前资源占用

        Returns:
            资源占用字典
        """
        cpu_percent = self.process.cpu_percent()
        memory_mb = self.process.memory_info().rss / 1024 / 1024

        self.cpu_values.append(cpu_percent)
        self.memory_values.append(memory_mb)

        return {
            'cpu': cpu_percent,
            'memory': memory_mb
        }

    def get_peak(self) -> Dict[str, float]:
        """
        获取峰值资源占用

        Returns:
            峰值资源占用字典
        """
        peak = {}
        if self.cpu_values:
            peak['cpu'] = max(self.cpu_values)
        if self.memory_values:
            peak['memory'] = max(self.memory_values)
        return peak

    def reset(self):
        """重置监控数据"""
        self.cpu_values.clear()
        self.memory_values.clear()
