"""用于学习工具注册与执行的简单确定性工具。"""

from langchain.tools import tool


@tool
def count_words(text: str) -> int:
    """按空白字符拆分并统计文本中的单词数。"""
    return len(text.split())
