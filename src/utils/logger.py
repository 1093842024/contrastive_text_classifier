"""日志工具模块"""
import sys
from pathlib import Path
from loguru import logger


# 移除默认处理器
logger.remove()


def setup_logger(
    log_file: str | Path | None = None,
    level: str = "INFO",
    rotation: str = "10 MB",
    retention: str = "7 days"
) -> None:
    """配置日志器
    
    Args:
        log_file: 日志文件路径，可选
        level: 日志级别，默认INFO
        rotation: 日志文件轮转大小
        retention: 日志保留时间
    """
    # 添加控制台处理器
    logger.add(
        sys.stdout,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True
    )
    
    # 如果指定了日志文件，添加文件处理器
    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        logger.add(
            str(log_file),
            level=level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation=rotation,
            retention=retention,
            encoding="utf-8"
        )


def get_logger(name: str = __name__):
    """获取logger实例
    
    Args:
        name: 模块名称
    
    Returns:
        绑定了模块名的logger
    """
    return logger.bind(name=name)
