// Only reviewed operations enter a preset. Newly discovered operations remain individually selectable.
const presets=[
 ["volcengine_search","联网搜索",false,{web_search:"搜索公开网页"}],
 ["local_filesystem","读取工作区文件",false,{list_allowed_directories:"查看可访问目录",list_directory:"列出目录",list_directory_with_sizes:"查看目录及文件大小",directory_tree:"浏览目录树",get_file_info:"查看文件信息",search_files:"查找文件",read_file:"读取文件",read_text_file:"读取文本",read_media_file:"读取媒体",read_multiple_files:"批量读取文件"}],
 ["local_filesystem","修改工作区文件",true,{create_directory:"新建目录",append_file:"追加内容",copy_file:"复制文件",edit_file:"编辑文件",move_file:"移动或重命名",write_file:"写入文件"}],
 ["weather","查询天气",false,{search_location:"查找地点",get_current_conditions:"查询实况",get_forecast:"查询预报",get_weather_summary:"查看天气摘要",get_alerts:"查看预警",get_air_quality:"查询空气质量"}],
 ["weather","专业气象资料",false,{get_agricultural_weather:"农业天气",get_aviation_weather:"航空天气",get_climate_trend:"气候趋势",get_historical_weather:"历史天气",get_lightning_activity:"雷电活动",get_marine_conditions:"海洋天气",get_river_conditions:"河流水情",get_space_weather:"空间天气",get_weather_imagery:"气象影像",get_wildfire_info:"山火信息",check_service_status:"查询服务状态"}],
 ["weather","读取常用地点",false,{get_saved_location:"读取地点",list_saved_locations:"列出地点"}],
 ["weather","管理常用地点",true,{save_location:"保存地点",remove_saved_location:"删除地点"}],
 ["mercury_agent.knowledge.graph_search","知识图谱",false,{graph_search:"查找实体与关系"}],
 ["mercury_agent.knowledge.bound_search","知识库",false,{knowledge_search:"检索已绑定的知识库原文"}],
 ["mercury_agent.tools.word_count","文本统计",false,{count_words:"按空白分隔统计词数"}],
];
