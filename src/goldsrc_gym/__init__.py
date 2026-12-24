"""
GoldSrc Gym (`goldsrc-gym`) — Clean-room Embodied RL Environment,
Cross-Modal Playthrough Video Accelerator, and Automated Campaign Bug Oracle.
"""

from goldsrc_gym.agents import GoExploreFrontierPool, TaintGatedRewardShaper
from goldsrc_gym.envs import GoldSrcGymEnv, GoldSrcVectorEnv
from goldsrc_gym.oracle import (
    BugWatchdogSuite,
    TaintTracker,
    bisect_action_trace,
    format_issue_bundle_json,
    format_issue_markdown,
)
from goldsrc_gym.procedural_gyms import (
    PROCEDURAL_GYM_SPECS,
    FaultInjectionConfig,
    list_procedural_gyms,
)
from goldsrc_gym.protocol import QaRpcClient, QaShmSlot, SharedMemorySlotBuffer
from goldsrc_gym.types import (
    ActionCmd,
    BugFinding,
    ButtonMask,
    LocomotionFlags,
    Observation,
    OracleTelemetry,
    SlotFlags,
    TaintFlags,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ActionCmd",
    "BugFinding",
    "BugWatchdogSuite",
    "ButtonMask",
    "FaultInjectionConfig",
    "GoExploreFrontierPool",
    "GoldSrcGymEnv",
    "GoldSrcVectorEnv",
    "LocomotionFlags",
    "Observation",
    "OracleTelemetry",
    "PROCEDURAL_GYM_SPECS",
    "QaRpcClient",
    "QaShmSlot",
    "SharedMemorySlotBuffer",
    "SlotFlags",
    "TaintFlags",
    "TaintGatedRewardShaper",
    "TaintTracker",
    "bisect_action_trace",
    "format_issue_bundle_json",
    "format_issue_markdown",
    "list_procedural_gyms",
]
