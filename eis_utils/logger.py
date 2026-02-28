"""
日志管理工具
"""
import logging
import os
from datetime import datetime


def setup_logger(name='EIS', level='INFO', log_file=None):
    """
    设置日志记录器

    Args:
        name: 日志记录器名称
        level: 日志级别
        log_file: 日志文件路径

    Returns:
        logger: 配置好的日志记录器
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # 清除现有处理器
    logger.handlers.clear()

    # 创建格式化器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件处理器
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


class Timer:
    """计时器上下文管理器"""

    def __init__(self, name=None, logger=None):
        self.name = name
        self.logger = logger
        self.start_time = None
        self.end_time = None
        self.elapsed = None

    def __enter__(self):
        self.start_time = self._get_time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = self._get_time()
        self.elapsed = self.end_time - self.start_time

        if self.logger and self.name:
            self.logger.debug(f"{self.name} 耗时: {self.elapsed:.4f}s")

    @staticmethod
    def _get_time():
        """获取当前时间（秒）"""
        return (datetime.now() - datetime(1970, 1, 1)).total_seconds()
