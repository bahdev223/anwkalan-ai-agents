"""Provider-neutral harness boundary. Native runtimes are optional."""
from .base import AgentTask, HarnessResult, HarnessUnavailable, AgentHarness
from .router import HarnessRouter
