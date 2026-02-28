"""
EIS性能评估模块主控制器
"""
import time
import os
from typing import Dict, List, Optional, Any
import pandas as pd
import json
import numpy as np
from datetime import datetime

from .accuracy_eval import AccuracyEvaluator
from eis_utils.metrics import MetricsCollector, ResourceMonitor
from eis_data.data_storage import MotionData, TrajectoryData, CompensatedFrameData


class EISEvaluator:
    """
    EIS性能评估器
    收集多维性能指标并生成报告
    """

    def __init__(self, config: Dict[str, Any], thresholds: Dict[str, float]):
        """
        初始化评估器

        Args:
            config: 评估配置
            thresholds: 精度阈值
        """
        self.config = config
        self.thresholds = thresholds

        self.metrics_collector = MetricsCollector()
        self.resource_monitor = ResourceMonitor()
        self.accuracy_evaluator = AccuracyEvaluator(thresholds)

        self.enabled = config.get('enabled', False)
        self.save_intermediate = config.get('save_intermediate', True)
        self.output_format = config.get('output_format', 'HTML')

        # 存储中间数据
        self.motion_data_list: List[MotionData] = []
        self.trajectory_data_list: List[TrajectoryData] = []
        self.compensated_data_list: List[CompensatedFrameData] = []
        self.frame_pairs: List[tuple] = []
        self.compensated_frames: List[np.ndarray] = []
        self.original_frames: List[np.ndarray] = []

        # 算法组合信息
        self.current_algorithm_combo = {}

    def set_algorithm_combo(self, motion_calc: str, motion_est: str, motion_comp: str):
        """
        设置当前算法组合

        Args:
            motion_calc: 运动计算算法
            motion_est: 运动估计算法
            motion_comp: 运动补偿算法
        """
        self.current_algorithm_combo = {
            'motion_calc': motion_calc,
            'motion_est': motion_est,
            'motion_comp': motion_comp
        }

    def start_evaluation(self):
        """开始评估"""
        self.metrics_collector.start_collection()
        self.resource_monitor.start_monitoring()
        self._clear_data()

    def record_module_time(self, module_name: str, time_ms: float):
        """记录模块耗时"""
        self.metrics_collector.record_module_time(module_name, time_ms)

    def record_interaction_time(self, interaction_name: str, time_ms: float):
        """记录交互耗时"""
        self.metrics_collector.record_interaction_time(interaction_name, time_ms)

    def sample_resources(self):
        """采集资源占用"""
        resources = self.resource_monitor.sample()
        self.metrics_collector.record_resource('cpu', resources['cpu'])
        self.metrics_collector.record_resource('memory', resources['memory'])

    def add_motion_data(self, data: MotionData, frame_prev: Optional[np.ndarray] = None,
                         frame_curr: Optional[np.ndarray] = None):
        """添加运动数据"""
        self.motion_data_list.append(data)
        if frame_prev is not None and frame_curr is not None:
            self.frame_pairs.append((frame_prev, frame_curr))

    def add_trajectory_data(self, data: TrajectoryData):
        """添加轨迹数据"""
        self.trajectory_data_list.append(data)

    def add_compensated_data(self, data: CompensatedFrameData, compensated_frame: np.ndarray,
                               original_frame: np.ndarray):
        """添加补偿数据"""
        self.compensated_data_list.append(data)
        self.compensated_frames.append(compensated_frame)
        self.original_frames.append(original_frame)

    def increment_frame(self):
        """增加帧计数"""
        self.metrics_collector.increment_frame()
        self.sample_resources()

    def evaluate_accuracy(self) -> Dict[str, Any]:
        """
        评估所有模块的精度

        Returns:
            精度评估结果
        """
        results = {
            'algorithm_combo': self.current_algorithm_combo,
            'motion_calc': {},
            'motion_est': {},
            'motion_comp': {}
        }

        # 评估运动计算模块
        if self.motion_data_list and self.frame_pairs:
            results['motion_calc'] = self.accuracy_evaluator.evaluate_motion_calc(
                self.motion_data_list, self.frame_pairs
            )

        # 评估运动估计模块
        if self.motion_data_list and self.trajectory_data_list:
            results['motion_est'] = self.accuracy_evaluator.evaluate_motion_est(
                self.motion_data_list, self.trajectory_data_list
            )

        # 评估运动补偿模块
        if self.compensated_frames and self.original_frames:
            results['motion_comp'] = self.accuracy_evaluator.evaluate_motion_comp(
                self.compensated_frames, self.original_frames, self.compensated_data_list
            )

        return results

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计信息字典
        """
        stats = self.metrics_collector.get_statistics()
        stats['algorithm_combo'] = self.current_algorithm_combo
        stats['resource_peak'] = self.resource_monitor.get_peak()

        return stats

    def generate_report(self, output_path: str, accuracy_results: Optional[Dict[str, Any]] = None):
        """
        生成评估报告

        Args:
            output_path: 输出路径
            accuracy_results: 精度评估结果
        """
        # 收集所有数据
        statistics = self.get_statistics()
        if accuracy_results is None:
            accuracy_results = self.evaluate_accuracy()

        # 合并结果
        full_results = {
            'algorithm_combo': statistics['algorithm_combo'],
            'statistics': statistics,
            'accuracy': accuracy_results
        }

        # 根据格式输出
        if self.output_format == 'CSV':
            self._save_csv_report(output_path, full_results)
        elif self.output_format == 'JSON':
            self._save_json_report(output_path, full_results)
        elif self.output_format == 'HTML':
            self._save_html_report(output_path, full_results)
        else:
            self._save_json_report(output_path, full_results)

    def _save_csv_report(self, output_path: str, results: Dict[str, Any]):
        """保存CSV格式报告"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # 创建多张CSV表
        dfs = {}

        # 统计信息
        stats_df = pd.DataFrame.from_dict(results['statistics'], orient='index', columns=['value'])
        dfs['statistics'] = stats_df

        # 运动计算精度
        if results['accuracy']['motion_calc']:
            motion_calc_df = pd.DataFrame.from_dict(
                results['accuracy']['motion_calc'], orient='index', columns=['value']
            )
            dfs['motion_calc_accuracy'] = motion_calc_df

        # 运动估计精度
        if results['accuracy']['motion_est']:
            motion_est_df = pd.DataFrame.from_dict(
                results['accuracy']['motion_est'], orient='index', columns=['value']
            )
            dfs['motion_est_accuracy'] = motion_est_df

        # 运动补偿精度
        if results['accuracy']['motion_comp']:
            motion_comp_df = pd.DataFrame.from_dict(
                results['accuracy']['motion_comp'], orient='index', columns=['value']
            )
            dfs['motion_comp_accuracy'] = motion_comp_df

        # 保存到文件
        base_path = output_path.rsplit('.', 1)[0]
        for sheet_name, df in dfs.items():
            df.to_csv(f"{base_path}_{sheet_name}.csv")

    def _save_json_report(self, output_path: str, results: Dict[str, Any]):
        """保存JSON格式报告"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    def _save_html_report(self, output_path: str, results: Dict[str, Any]):
        """保存HTML格式报告"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        html = self._generate_html(results)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html)

    def _generate_html(self, results: Dict[str, Any]) -> str:
        """生成HTML报告"""
        html = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>EIS性能评估报告</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        h1 { color: #333; border-bottom: 3px solid #007bff; padding-bottom: 10px; }
        h2 { color: #555; margin-top: 30px; border-bottom: 2px solid #ddd; padding-bottom: 5px; }
        table { width: 100%; border-collapse: collapse; margin: 20px 0; }
        th, td { border: 1px solid #ddd; padding: 10px; text-align: left; }
        th { background-color: #007bff; color: white; }
        tr:nth-child(even) { background-color: #f2f2f2; }
        .passed { color: green; font-weight: bold; }
        .failed { color: red; font-weight: bold; }
        .algorithm-info { background-color: #e7f3ff; padding: 15px; margin: 10px 0; border-radius: 5px; }
        .metric-section { margin: 20px 0; }
    </style>
</head>
<body>
    <div class="container">
        <h1>EIS性能评估报告</h1>
        <p><strong>生成时间:</strong> {timestamp}</p>
"""

        html = html.format(timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

        # 算法组合信息
        algo_combo = results['algorithm_combo']
        html += f"""
        <div class="algorithm-info">
            <h2>算法组合</h2>
            <p><strong>运动计算:</strong> {algo_combo.get('motion_calc', 'N/A')}</p>
            <p><strong>运动估计:</strong> {algo_combo.get('motion_est', 'N/A')}</p>
            <p><strong>运动补偿:</strong> {algo_combo.get('motion_comp', 'N/A')}</p>
        </div>
"""

        # 统计信息
        stats = results['statistics']
        html += """
        <div class="metric-section">
            <h2>性能统计</h2>
            <table>
                <tr><th>指标</th><th>值</th></tr>
"""
        for key, value in stats.items():
            if key != 'algorithm_combo' and key != 'resource_peak' and isinstance(value, (int, float)):
                html += f"<tr><td>{key}</td><td>{value:.4f}</td></tr>"
        html += """
            </table>
        </div>
"""

        # 精度评估结果
        accuracy = results['accuracy']

        # 运动计算精度
        if accuracy['motion_calc']:
            html += """
        <div class="metric-section">
            <h2>运动计算精度</h2>
            <table>
                <tr><th>指标</th><th>值</th><th>是否达标</th></tr>
"""
            for key, value in accuracy['motion_calc'].items():
                if 'passed' in key:
                    status = '<span class="passed">通过</span>' if value else '<span class="failed">未通过</span>'
                    html += f"<tr><td>{key}</td><td>{value}</td><td>{status}</td></tr>"
                elif value is not None:
                    html += f"<tr><td>{key}</td><td>{value:.4f}</td><td></td></tr>"
            html += """
            </table>
        </div>
"""

        # 运动估计精度
        if accuracy['motion_est']:
            html += """
        <div class="metric-section">
            <h2>运动估计精度</h2>
            <table>
                <tr><th>指标</th><th>值</th><th>是否达标</th></tr>
"""
            for key, value in accuracy['motion_est'].items():
                if 'passed' in key:
                    status = '<span class="passed">通过</span>' if value else '<span class="failed">未通过</span>'
                    html += f"<tr><td>{key}</td><td>{value}</td><td>{status}</td></tr>"
                elif value is not None:
                    html += f"<tr><td>{key}</td><td>{value:.4f}</td><td></td></tr>"
            html += """
            </table>
        </div>
"""

        # 运动补偿精度
        if accuracy['motion_comp']:
            html += """
        <div class="metric-section">
            <h2>运动补偿精度</h2>
            <table>
                <tr><th>指标</th><th>值</th><th>是否达标</th></tr>
"""
            for key, value in accuracy['motion_comp'].items():
                if 'passed' in key:
                    status = '<span class="passed">通过</span>' if value else '<span class="failed">未通过</span>'
                    html += f"<tr><td>{key}</td><td>{value}</td><td>{status}</td></tr>"
                elif value is not None:
                    html += f"<tr><td>{key}</td><td>{value:.4f}</td><td></td></tr>"
            html += """
            </table>
        </div>
"""

        html += """
    </div>
</body>
</html>
"""
        return html

    def _clear_data(self):
        """清空数据"""
        self.motion_data_list.clear()
        self.trajectory_data_list.clear()
        self.compensated_data_list.clear()
        self.frame_pairs.clear()
        self.compensated_frames.clear()
        self.original_frames.clear()

    def reset(self):
        """重置评估器"""
        self.metrics_collector.reset()
        self.resource_monitor.reset()
        self._clear_data()
        self.current_algorithm_combo.clear()
