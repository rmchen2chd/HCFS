"""Shared route screening with selectable physical charging control."""
from copy import copy, deepcopy
from dataclasses import replace
import torch
from hcfs.environment.recorded import RecordedEnvironment
from hcfs.environment.simulator import FleetEnvironment
from hcfs.learning.networks import DEVICE
from hcfs.learning.mappo import MAPPO

class ScreenedEnvironment(RecordedEnvironment):
    """Share the Full HCFS dispatch screen while leaving the station mode on self."""

    def build_shield(self):
        query = copy(self)
        query.veh = deepcopy(self.veh)
        query.station_data = deepcopy(self.station_data)
        query.deb_debug_records_last = deepcopy(self.deb_debug_records_last)
        query.t_dep_debug_records_last = deepcopy(self.t_dep_debug_records_last)
        query.station_admission_enabled = True
        query.adaptive_deb_enabled = True
        query.use_full_horizon_admission = True
        shield = FleetEnvironment.build_shield(query)
        shield._rcsc_query_state = query
        return shield

    def get_candidate_actions(self, vid, shield, shield_flag, admission_flag=True):
        if not shield_flag:
            return super().get_candidate_actions(vid, shield, shield_flag, admission_flag)
        return FleetEnvironment.get_candidate_actions(shield._rcsc_query_state, vid, shield, True, True)

    def _assert_rcsc_dispatch(self, vehicle, action):
        validation = copy(self)
        validation.station_admission_enabled = True
        FleetEnvironment._assert_rcsc_dispatch(validation, vehicle, action)

    def _enter_station(self, vid, sid, *, t_now=None, deb_admitted=False):
        super()._enter_station(vid, sid, t_now=t_now, deb_admitted=deb_admitted)
        if not self.adaptive_deb_enabled and sid in self.station_data:
            self.veh[vid]['charge_arrival_energy'] = float(self.veh[vid]['E'])

    def _release_ready_station_vehicles(self, station_id, t_now, *, deb_mode, eligible_ids=None):
        released = super()._release_ready_station_vehicles(station_id, t_now, deb_mode=deb_mode, eligible_ids=eligible_ids)
        if not self.adaptive_deb_enabled:
            for vid in released:
                self.veh[vid].pop('charge_arrival_energy', None)
        return released

class RewardOnlyMAPPO(MAPPO):
    """Keep the native reward update and diagnostics with zero cost-critic modules."""

    def __init__(self, cfg, global_ctx_dim):
        super().__init__(replace(cfg, K_costs=0), global_ctx_dim)
        self.cfg = cfg
        self.K = cfg.K_costs
        self.lam = torch.zeros(self.K, device=DEVICE)
