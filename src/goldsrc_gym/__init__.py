"""
GoldSrc Gym (`goldsrc-gym`) — Clean-room Embodied RL Environment,
Cross-Modal Playthrough Video Accelerator, and Automated Campaign Bug Oracle.
"""

from goldsrc_gym.agents import (
    CampaignRLTrainer,
    GoExploreFrontierPool,
    RecurrentNumpyPpoPolicy,
    RecurrentRolloutBuffer,
    RndE3bCuriosity,
    TaintGatedRewardShaper,
    TrainerConfig,
    TrainingSummary,
    evaluate_checkpoint,
)
from goldsrc_gym.envs import (
    EngineWorkerConfig,
    EngineWorkerHandle,
    EngineWorkerPool,
    GoldSrcGymEnv,
    GoldSrcVectorEnv,
)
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
from goldsrc_gym.protocol import (
    NamedSharedMemorySlot,
    QaRpcClient,
    QaShmSlot,
    SharedMemorySlotBuffer,
)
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

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "ActionCmd",
    "BugFinding",
    "BugWatchdogSuite",
    "ButtonMask",
    "CampaignRLTrainer",
    "EngineWorkerConfig",
    "EngineWorkerHandle",
    "EngineWorkerPool",
    "FaultInjectionConfig",
    "GoExploreFrontierPool",
    "GoldSrcGymEnv",
    "GoldSrcVectorEnv",
    "LocomotionFlags",
    "NamedSharedMemorySlot",
    "Observation",
    "OracleTelemetry",
    "PROCEDURAL_GYM_SPECS",
    "QaRpcClient",
    "QaShmSlot",
    "RecurrentNumpyPpoPolicy",
    "RecurrentRolloutBuffer",
    "RndE3bCuriosity",
    "SharedMemorySlotBuffer",
    "SlotFlags",
    "TaintFlags",
    "TaintGatedRewardShaper",
    "TaintTracker",
    "TrainerConfig",
    "TrainingSummary",
    "bisect_action_trace",
    "evaluate_checkpoint",
    "format_issue_bundle_json",
    "format_issue_markdown",
    "list_procedural_gyms",
]
