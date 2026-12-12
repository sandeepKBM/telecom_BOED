"""[telecom_boed] tau2_agent_loop_v3: no new behaviour. It makes BOTH agent names run Tau2TelecomAgentLoopV2.

verl's register() (verl/experimental/agent_loop/agent_loop.py:470) overwrites the registry entry every time it runs. Importing
tau2_agent_loop_v2 imports the v1 module, whose @register("tau2_telecom") puts that name back on the v1 class, after
agent_loops_tau2_v3.yaml had pointed it at v2. Split try 11 then mixed v1 and v2 samples in one batch (13 v1 / 2 v2 episode dumps),
and verl's _postprocess failed with KeyError 'eval_error' (the v1 loop does not set that key). The task files set
agent_name: tau2_telecom, so that name must map to v2. This module imports v1 and v2 first and re-points the name last; the agent
loop file (agent_loops_tau2_v4.yaml) targets this module, so the import that instantiates a loop always ends with this mapping.
"""
from telecom_boed.learn import tau2_agent_loop as T
from telecom_boed.learn.tau2_agent_loop_v2 import AGENT_NAME_V2, Tau2TelecomAgentLoopV2

AGENT_NAME_V1 = "tau2_telecom"
T.register(AGENT_NAME_V1)(Tau2TelecomAgentLoopV2)
T.register(AGENT_NAME_V2)(Tau2TelecomAgentLoopV2)

__all__ = ["Tau2TelecomAgentLoopV2", "AGENT_NAME_V1", "AGENT_NAME_V2"]
