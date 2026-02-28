"""
EIS - Electronic Image Stabilization
纯视觉电子防抖系统
"""

__version__ = '1.0.0'
__author__ = 'EIS Team'

from eis_main.eis_controller import EISController
from eis_config.config_manager import ConfigManager

__all__ = ['EISController', 'ConfigManager']
