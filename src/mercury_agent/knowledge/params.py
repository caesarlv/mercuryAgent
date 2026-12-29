"""检索链路的集中调参点。

此前 top_k、输出上限、并行度等数字散落在 search/ranking/graph_search/retrieval
四个文件里，调一次参要跨文件找。统一收敛到这里，评测对比时只改这一处。
"""

# 每个绑定库在一次检索中取回的片段数（bound_search / 多库门面）。
PER_LIBRARY_TOP_K = 4
# 跨库合并后的片段上限（含去重前的候选）。
MERGE_LIMIT = 12
# 单库检索工具（knowledge_search / graph_search）每轮对话最多调用的次数；
# 与 memory_search 的两轮上限同一机制，超限返回终止提示。
TOOL_CALL_LIMIT = 3
# 多库并行检索的线程池上限。
MAX_LIBRARY_WORKERS = 4
# 图谱检索返回的边数上限（重排后的输出行数）。
MAX_OUTPUT_EDGES = 12
# 图谱检索回带原文切片的条数上限与单条摘录长度。
MAX_EVIDENCE = 6
EXCERPT_CHARS = 240
