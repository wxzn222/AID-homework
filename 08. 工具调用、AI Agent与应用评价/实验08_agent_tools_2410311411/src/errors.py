"""把可预期失败分成稳定、可评价的错误类型。"""


class AgentLabError(Exception):
    """实验项目全部业务异常的基类。"""

    code = "agent_lab_error"


class ToolNotFoundError(AgentLabError):
    code = "tool_not_found"


class ToolArgumentError(AgentLabError):
    code = "argument_error"


class ToolSecurityError(AgentLabError):
    code = "security_error"


class ToolExecutionError(AgentLabError):
    code = "execution_error"


class DuplicateCallError(AgentLabError):
    code = "duplicate_call"


class MaxStepsError(AgentLabError):
    code = "max_steps_exceeded"


class PlannerServiceError(AgentLabError):
    code = "planner_service_error"
