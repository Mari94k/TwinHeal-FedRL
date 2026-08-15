import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))

import torch
from twinheal_refinement_experiment import (
    Scenario, ScenarioFactory, graph_observation, GraphAgent, fedavg,
    transition, preferred_action
)

def test_confidence_aware_graph_observation_shape():
    sc = ScenarioFactory(1).sample(0, 0)
    x, a, g = graph_observation(sc, True, True, confidence_aware=True)
    assert x.shape == (12, 7)
    assert a.shape == (12, 12)
    assert g.shape == (14,)

def test_graph_agent_forward():
    sc = ScenarioFactory(2).sample(1, 0)
    obs = graph_observation(sc, True, True, confidence_aware=True)
    ag = GraphAgent(3)
    action = ag.act(obs, False)
    assert 0 <= action < 6

def test_fedavg_preserves_parameter_keys():
    ag1, ag2 = GraphAgent(1), GraphAgent(2)
    w = fedavg([(ag1.weights(), 1), (ag2.weights(), 1)])
    assert set(w) == set(ag1.weights())

def test_topology_can_change_preferred_link_failure_action():
    low = Scenario(1, 0, 'link_failure', .70, .55, 1.2, .15, .45, .90, 0, .40, 'link_failure', .70)
    high = Scenario(2, 0, 'link_failure', .70, .55, 1.2, .15, .70, .90, 0, .85, 'link_failure', .70)
    assert preferred_action(low) == 'repair_link'
    assert preferred_action(high) == 'reroute'

def test_preferred_action_is_not_worse_than_none_on_reference_scenario():
    sc = ScenarioFactory(4, force_quality=.95).sample(0, 0)
    good = transition(sc, preferred_action(sc), True, True)
    bad = transition(sc, 'none', False, False)
    assert good['resilience_score'] >= bad['resilience_score']
