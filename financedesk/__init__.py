"""The Desk That Remembers — multi-agent finance desk on shared Meko memory.

ContextCon: Remember Everything (HackerEarth + Yugabyte). Theme 5:
Financial planning — "The Planner That Remembers."

Three agents, one shared memory: research writes findings, risk vetoes
from recorded rules and past mistakes, alert composes cited alerts from
retrieved context only. Every call stores a decision trace; outcomes
write back as memories. Context is infrastructure, not prompt stuffing.
"""

from .agents import AlertAgent, DeskCall, FinanceDesk, ResearchAgent, RiskAgent
from .errors import (DataSourceError, DeskError, MekoError,
                     MemoryBackendError, ValidationError)
from .marketdata import MarketData, MarketEvent
from .memory import (DecisionTrace, MekoMemory, Memory, MemoryLayer,
                     MockMemory, Retrieved, default_memory)

__version__ = "0.2.0"

__all__ = [
    "AlertAgent", "DataSourceError", "DecisionTrace", "DeskCall",
    "DeskError", "FinanceDesk", "MarketData", "MarketEvent", "MekoError",
    "MekoMemory", "Memory", "MemoryBackendError", "MemoryLayer",
    "MockMemory", "ResearchAgent", "Retrieved", "RiskAgent",
    "ValidationError", "default_memory", "__version__",
]
