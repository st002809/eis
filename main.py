#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
EIS主入口脚本
提供命令行接口
"""

import argparse
import sys
import os
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from eis_main.eis_controller import EISController
from eis_config.config_manager import ConfigManager


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='EIS - Electronic Image Stabilization System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 处理视频
  python main.py -i input.mp4 -o output.mp4

  # 使用指定配置文件
  python main.py -i input.mp4 -o output.mp4 -c my_config.yaml

  # 启用性能评估
  python main.py -i input.mp4 -o output.mp4 --eval

  # 切换算法
  python main.py -i input.mp4 -o output.mp4 --motion-calc KLT --motion-est Kalman --motion-comp Affine

  # 指定处理时间段
  python main.py -i input.mp4 -o output.mp4 --start 5 --duration 10
        """
    )

    parser.add_argument('-i', '--input', required=True, help='输入视频路径')
    parser.add_argument('-o', '--output', required=True, help='输出视频路径')
    parser.add_argument('-c', '--config', default='configs/default_config.yaml',
                       help='配置文件路径 (默认: configs/default_config.yaml)')
    parser.add_argument('--eval', action='store_true', help='启用性能评估')
    parser.add_argument('--motion-calc', help='运动计算算法 (ORB, SIFT, KLT, Farneback)')
    parser.add_argument('--motion-est', help='运动估计算法 (Kalman, Gaussian, Median, SlidingWindow)')
    parser.add_argument('--motion-comp', help='运动补偿算法 (Affine, Homography, Rigid)')
    parser.add_argument('--start', type=float, default=0.0, help='开始时间（秒）')
    parser.add_argument('--duration', type=float, help='处理时长（秒）')
    parser.add_argument('--verbose', '-v', action='store_true', help='显示详细信息')

    args = parser.parse_args()

    # 检查输入文件
    if not os.path.exists(args.input):
        print(f"错误: 输入文件不存在: {args.input}")
        sys.exit(1)

    # 检查配置文件
    if not os.path.exists(args.config):
        print(f"警告: 配置文件不存在: {args.config}")
        print("使用默认配置")

    # 创建控制器
    print(f"初始化EIS系统...")
    print(f"  输入视频: {args.input}")
    print(f"  输出视频: {args.output}")
    print(f"  配置文件: {args.config}")
    print()

    controller = EISController(config_path=args.config)

    # 切换算法（如果指定）
    if args.motion_calc:
        print(f"切换运动计算算法: {args.motion_calc}")
        controller.switch_algorithm('motion_calc', args.motion_calc)

    if args.motion_est:
        print(f"切换运动估计算法: {args.motion_est}")
        controller.switch_algorithm('motion_est', args.motion_est)

    if args.motion_comp:
        print(f"切换运动补偿算法: {args.motion_comp}")
        controller.switch_algorithm('motion_comp', args.motion_comp)

    # 启用评估（如果指定）
    if args.eval:
        print("启用性能评估模式")
        controller.evaluator.enabled = True

    print()

    # 处理视频
    try:
        print("开始处理视频...")
        controller.process_video(
            input_path=args.input,
            output_path=args.output,
            start_time=args.start,
            duration=args.duration,
            show_progress=args.verbose
        )

        print()
        print("=" * 60)
        print("视频处理完成!")
        print("=" * 60)
        print(f"输出文件: {args.output}")

        # 如果启用了评估，显示报告位置
        if args.eval:
            report_path = args.output.rsplit('.', 1)[0] + '_report.html'
            if os.path.exists(report_path):
                print(f"评估报告: {report_path}")

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
