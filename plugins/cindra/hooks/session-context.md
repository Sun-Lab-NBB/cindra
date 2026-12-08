The cindra plugin's cindra-mcp MCP server prepares, configures, runs, and queries the cindra imaging pipelines through
prepare_single_recording_batch_tool or prepare_multi_recording_batch_tool, then execute_processing_jobs_tool, and its
cindra-gui server opens result viewers through launch_viewer_tool. The cindra and cindra-gui CLIs refuse AI agent calls
to the commands these tools replace. When one of these tools is missing from your tool list, load it by name through
ToolSearch. The cindra:cindra-pipeline skill is the entry point for this work.
