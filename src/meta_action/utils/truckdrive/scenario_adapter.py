"""Build a ``TemporalScenario`` directly from TruckDrive pose data.

``TemporalScenario.__init__`` expects a trajdata ``SceneBatch`` (it reads
``scene_batch_data.agent_names[0]`` and hands the whole object to
``get_agent_data``, a trajdata-shaped extractor). TruckDrive has no trajdata
backend and none is being written for it (ego-only, no lane/map data means
none of trajdata's multi-agent/map machinery is needed -- see
``docs`` discussion). This constructs the object via ``__new__`` and sets
exactly the attributes the ego-only, map-free code paths
(``meta_action.processor.{longitudinal,lateral}``) actually read, skipping
``__init__`` entirely so no real ``SceneBatch`` is ever required.
"""

from __future__ import annotations

from typing import Any, Dict

from meta_action.data_structures.scenario import TemporalScenario
from meta_action.utils.constant import START_TS, STEP


def build_truckdrive_scenario(clip_id: str, agent_trajdata: Dict[str, Any]) -> TemporalScenario:
    """Construct a ``TemporalScenario`` for one TruckDrive scene, ego-only, no lane/map data."""
    scenario = TemporalScenario.__new__(TemporalScenario)
    scenario.clip_id = clip_id
    scenario.cfg = None
    scenario.all_agents_names = agent_trajdata["agent_names"]
    scenario.agent_trajdata = agent_trajdata
    scenario.scene_len = int(agent_trajdata["agent_xyh"].shape[1])
    scenario.all_ts = list(range(START_TS, scenario.scene_len, STEP))
    scenario.segment_cache = {}
    scenario.scene_batch = None  # no lane/map queries ever issued (use_lane=False)
    return scenario
