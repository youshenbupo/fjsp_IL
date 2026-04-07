"""
统一的日志配置模块

为所有脚本提供一致的日志记录功能
"""
import os
import sys
import logging
from datetime import datetime
from pathlib import Path


class LoggerManager:
    """
    日志管理器 - 统一管理所有脚本的日志输出
    
    特性：
    - 自动创建logs目录
    - 按日期组织日志文件
    - 同时输出到文件和控制台
    - 支持不同的日志级别
    """
    
    _instance = None
    _log_dir = None
    
    def __new__(cls, log_dir=None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._log_dir = log_dir or cls._get_default_log_dir()
            cls._ensure_log_dir()
        return cls._instance
    
    @staticmethod
    def _get_default_log_dir():
        """获取默认日志目录"""
        # 获取项目根目录（IL的父目录）
        current_file = Path(__file__).resolve()
        project_root = current_file.parent.parent
        return project_root / 'logs'
    
    @classmethod
    def _ensure_log_dir(cls):
        """确保日志目录存在"""
        if cls._log_dir:
            os.makedirs(cls._log_dir, exist_ok=True)
            # 创建子目录按日期组织
            today = datetime.now().strftime('%Y%m%d')
            daily_dir = Path(cls._log_dir) / today
            os.makedirs(daily_dir, exist_ok=True)
    
    @classmethod
    def get_logger(cls, name, log_file=None, level=logging.INFO):
        """
        获取配置好的logger
        
        Args:
            name: logger名称（通常用__name__）
            log_file: 日志文件名（可选，默认自动生成）
            level: 日志级别
            
        Returns:
            logging.Logger: 配置好的logger
        """
        # 确保实例已初始化
        if cls._instance is None:
            cls()
        
        logger = logging.getLogger(name)
        
        # 避免重复配置
        if logger.handlers:
            return logger
        
        logger.setLevel(level)
        
        # 确定日志文件路径
        if log_file is None:
            timestamp = datetime.now().strftime('%H%M%S')
            script_name = Path(sys.argv[0]).stem
            log_file = f"{script_name}_{timestamp}.log"
        
        today = datetime.now().strftime('%Y%m%d')
        log_path = Path(cls._log_dir) / today / log_file
        
        # 确保目录存在
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 文件处理器
        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setLevel(level)
        file_formatter = logging.Formatter(
            '[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        
        # 控制台处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_formatter = logging.Formatter(
            '[%(asctime)s] %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)
        
        # 记录启动信息
        logger.info("=" * 70)
        logger.info(f"Script: {sys.argv[0]}")
        logger.info(f"Log file: {log_path}")
        logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 70)
        
        return logger
    
    @classmethod
    def get_log_dir(cls):
        """获取日志目录路径"""
        if cls._log_dir is None:
            cls._log_dir = cls._get_default_log_dir()
            cls._ensure_log_dir()
        return cls._log_dir


def get_logger(name=None, log_file=None, level=logging.INFO):
    """
    便捷函数：获取logger
    
    用法：
        from logger_config import get_logger
        logger = get_logger(__name__)
        logger.info("Message")
    """
    if name is None:
        name = Path(sys.argv[0]).stem
    return LoggerManager.get_logger(name, log_file, level)


def setup_logging_for_script(script_name=None, log_file=None):
    """
    为脚本设置日志记录
    
    自动重定向print输出到日志
    
    用法：
        from logger_config import setup_logging_for_script
        logger = setup_logging_for_script()
        print("This will be logged")  # 输出会被记录
    """
    if script_name is None:
        script_name = Path(sys.argv[0]).stem
    
    logger = get_logger(script_name, log_file)
    
    # 创建PrintRedirector来捕获print输出
    class PrintRedirector:
        def __init__(self, logger):
            self.logger = logger
            self.original_stdout = sys.stdout
            
        def write(self, message):
            if message.strip():  # 忽略空行
                self.logger.info(message.strip())
            self.original_stdout.write(message)
            
        def flush(self):
            self.original_stdout.flush()
    
    # 重定向stdout
    sys.stdout = PrintRedirector(logger)
    
    return logger


# 兼容性函数（用于替换原有的TrainingLogger）
class TrainingLogger:
    """
    兼容旧代码的训练日志记录器
    
    内部使用新的LoggerManager
    """
    def __init__(self, log_dir='logs'):
        self.logger = get_logger('training', level=logging.INFO)
        self.metrics = {
            'epoch': [],
            'loss': [],
            'accuracy': [],
            'makespan': [],
            'reward': []
        }
        self.log_dir = LoggerManager.get_log_dir()
    
    def log(self, message):
        """记录日志"""
        self.logger.info(message)
    
    def log_metric(self, epoch, **kwargs):
        """记录指标"""
        self.metrics['epoch'].append(epoch)
        for key, value in kwargs.items():
            if key not in self.metrics:
                self.metrics[key] = []
            self.metrics[key].append(value)
    
    def save_metrics(self):
        """保存指标到文件"""
        import json
        today = datetime.now().strftime('%Y%m%d')
        timestamp = datetime.now().strftime('%H%M%S')
        metrics_file = Path(self.log_dir) / today / f'metrics_{timestamp}.json'
        metrics_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(metrics_file, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        self.logger.info(f"Metrics saved to {metrics_file}")


if __name__ == '__main__':
    # 测试
    logger = get_logger('test')
    logger.info("Test message")
    logger.warning("Test warning")
    logger.error("Test error")
    
    print(f"\nLog directory: {LoggerManager.get_log_dir()}")
