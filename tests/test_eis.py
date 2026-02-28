"""
EIS系统测试脚本
"""
import os
import cv2
import numpy as np
from typing import List
from pathlib import Path

from eis_main.eis_controller import EISController
from eis_utils.visualization import Visualizer


def test_basic_usage():
    """测试基本使用"""
    print("=" * 60)
    print("Testing Basic EIS Usage")
    print("=" * 60)

    # 创建控制器
    controller = EISController(config_path='configs/default_config.yaml')

    # 生成测试视频（带抖动）
    test_video_path = 'tests/test_video.mp4'
    output_video_path = 'tests/test_video_stabilized.mp4'

    # 创建测试视频（如果不存在）
    if not os.path.exists(test_video_path):
        print(f"Creating test video: {test_video_path}")
        create_test_video_with_shake(test_video_path, duration=3, fps=30)

    # 处理视频
    print(f"Processing video: {test_video_path}")
    controller.process_video(
        input_path=test_video_path,
        output_path=output_video_path,
        show_progress=True
    )

    print(f"Stabilized video saved to: {output_video_path}")
    print("\nTest completed!")


def test_algorithm_switching():
    """测试算法切换"""
    print("\n" + "=" * 60)
    print("Testing Algorithm Switching")
    print("=" * 60)

    controller = EISController(config_path='configs/default_config.yaml')

    # 测试不同的运动计算算法
    algorithms = ['ORB', 'KLT', 'Farneback']

    for algo in algorithms:
        print(f"\nTesting with {algo} for motion calculation...")
        controller.switch_algorithm('motion_calc', algo)

        test_video_path = 'tests/test_video.mp4'
        output_path = f'tests/test_video_{algo}_stabilized.mp4'

        if os.path.exists(test_video_path):
            controller.process_video(
                input_path=test_video_path,
                output_path=output_path,
                show_progress=False
            )
            print(f"Output saved to: {output_path}")


def test_evaluation_mode():
    """测试评估模式"""
    print("\n" + "=" * 60)
    print("Testing Evaluation Mode")
    print("=" * 60)

    # 启用评估
    import yaml
    config_path = 'configs/default_config.yaml'

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    config['evaluation']['enabled'] = True

    eval_config_path = 'configs/evaluation_config.yaml'
    with open(eval_config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True)

    # 使用评估配置
    controller = EISController(config_path=eval_config_path)

    test_video_path = 'tests/test_video.mp4'
    output_video_path = 'tests/test_video_eval.mp4'

    if os.path.exists(test_video_path):
        print(f"Processing video with evaluation enabled...")
        controller.process_video(
            input_path=test_video_path,
            output_path=output_video_path,
            show_progress=True
        )

        # 评估报告会自动生成
        report_path = output_video_path.rsplit('.', 1)[0] + '_report.html'
        if os.path.exists(report_path):
            print(f"Evaluation report generated: {report_path}")


def test_delay_logic():
    """测试延迟逻辑"""
    print("\n" + "=" * 60)
    print("Testing Delay Logic (125 frames)")
    print("=" * 60)

    controller = EISController(config_path='configs/default_config.yaml')

    # 检查配置
    max_delay = controller.frame_buffer.max_delay_frames
    print(f"Max delay frames: {max_delay}")

    # 创建测试视频（足够长）
    test_video_path = 'tests/test_video_long.mp4'
    if not os.path.exists(test_video_path):
        print(f"Creating long test video: {test_video_path}")
        create_test_video_with_shake(test_video_path, duration=6, fps=30)

    output_video_path = 'tests/test_video_long_stabilized.mp4'

    print(f"Processing long video to verify delay logic...")
    controller.process_video(
        input_path=test_video_path,
        output_path=output_video_path,
        show_progress=True
    )

    stats = controller.get_statistics()
    print(f"\nBuffer statistics:")
    print(f"  Total frames processed: {stats['frame_buffer']['total_frames_processed']}")
    print(f"  Frames in buffer: {stats['frame_buffer']['buffer_size']}")


def create_test_video_with_shake(output_path: str, duration: float = 3.0,
                                   fps: int = 30, resolution: tuple = (640, 480)):
    """
    创建带抖动的测试视频

    Args:
        output_path: 输出路径
        duration: 持续时间（秒）
        fps: 帧率
        resolution: 分辨率
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, resolution)

    # 创建渐变色背景
    width, height = resolution

    for frame_idx in range(int(duration * fps)):
        # 创建渐变背景
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # 添加渐变色
        for y in range(height):
            for x in range(width):
                frame[y, x] = [
                    int(255 * x / width),
                    int(255 * y / height),
                    int(255 * (x + y) / (width + height))
                ]

        # 添加一些纹理
        cv2.putText(frame, f'Frame {frame_idx}', (50, height // 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)

        # 添加随机抖动
        shake_x = int(np.random.normal(0, 10))  # X方向抖动
        shake_y = int(np.random.normal(0, 10))  # Y方向抖动
        rotation = np.random.normal(0, 0.5)  # 旋转抖动

        # 应用抖动
        M = cv2.getRotationMatrix2D((width // 2, height // 2), rotation, 1.0)
        M[:, 2] += [shake_x, shake_y]

        frame = cv2.warpAffine(frame, M, resolution)

        # 添加一些运动物体
        t = frame_idx / (duration * fps)
        center_x = int(width * (0.5 + 0.3 * np.sin(2 * np.pi * t)))
        center_y = int(height * (0.5 + 0.3 * np.cos(2 * np.pi * t)))

        cv2.circle(frame, (center_x, center_y), 30, (0, 255, 255), -1)
        cv2.circle(frame, (center_x, center_y), 30, (0, 0, 255), 3)

        out.write(frame)

    out.release()
    print(f"Test video created: {output_path}")


def run_all_tests():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("Running All EIS Tests")
    print("=" * 60 + "\n")

    # 确保测试目录存在
    os.makedirs('tests', exist_ok=True)
    os.makedirs('visualizations', exist_ok=True)

    try:
        test_basic_usage()
        test_delay_logic()
        test_algorithm_switching()
        test_evaluation_mode()

        print("\n" + "=" * 60)
        print("All tests completed successfully!")
        print("=" * 60)

    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    run_all_tests()
