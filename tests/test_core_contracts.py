"""Contracts between the parts of a network (CR-9, R-0079)."""

import numpy as np
import pytest

from ddma.core import (
    Box,
    ContinuousTime,
    Contract,
    LinearCoupling,
    LinearSystem,
    check_compatibility,
    check_component,
    check_contracts,
    falsify_contracts,
    interconnect,
)

RECEIVED = Box([-1, -0.4], [1, 0.4])
SWAP = LinearCoupling(F_y=[[0, 1], [0, 0], [1, 0], [0, 0]], F_v=[[0, 0], [1, 0], [0, 0], [0, 1]])


def zone(a, c, init=1.0):
    return LinearSystem(
        [[a]],
        [[0.0]],
        input_space=Box([0], [0]),
        state_space=Box([-3], [3]),
        E=[[c, 0.1]],
        disturbance=RECEIVED,
        initial=Box([-init], [init]),
    )


def network(a1=0.7, a2=0.5, contracts=None, reads="state", init=1.0, coupling=SWAP):
    if contracts is None:
        contracts = {nm: Contract(Box([-1], [1]), disturbances=RECEIVED) for nm in ("z1", "z2")}
    return interconnect(
        [zone(a1, -0.25, init), zone(a2, 0.05, init)],
        names=["z1", "z2"],
        reads=reads,
        disturbance_coupling=coupling,
        disturbance=Box([-0.4, -0.4], [0.4, 0.4]),
        contracts=contracts,
    )


def test_two_zones_compose():
    net = network()
    r = net.check_contracts()
    assert r.proven and r.holds and bool(r)
    assert all(c.how in ("interval", "successor_box") for c in r.compatibility + r.components)
    g = r.guarantee
    assert g.claim.kind == "contracts_kept" and g.claim.names == ("z1", "z2")
    assert g.status == "published" and "R-0079" in g.results
    assert g.sources[0].key == "saoud2018composition"
    assert falsify_contracts(net, steps=40, runs=300) is None


def test_incompatible_assumption_is_reported():
    narrow = Box([-0.5, -0.4], [0.5, 0.4])
    cs = [
        Contract(Box([-1], [1]), disturbances=narrow),
        Contract(Box([-1], [1]), disturbances=RECEIVED),
    ]
    r = network().check_contracts(cs)
    assert not r.holds and not r.proven and r.guarantee is None
    (line,) = r.failures()
    assert "'z1'" in line and "[-1, 1]" in line and "[-0.5, 0.5]" in line


def test_component_that_leaves_its_guarantee():
    # 0.9 + 0.25 + 0.04 > 1: one step from [-1, 1] can leave it
    r = network(a1=0.9).check_contracts()
    assert not r.holds
    assert any("one step from the invariant" in f for f in r.failures())
    assert falsify_contracts(network(a1=1.3), steps=40) is not None


def test_guarantee_must_hold_at_step_zero():
    r = network(init=1.5).check_contracts()
    assert not r.holds
    assert any("initial set" in f for f in r.failures())


def test_dict_and_sequence_forms_and_errors():
    net = network()
    assert len(net.contracts) == 2 and all(isinstance(c, Contract) for c in net.contracts)
    with pytest.raises(ValueError, match="unknown components"):
        network(contracts={"z9": Contract(Box([-1], [1]))})
    with pytest.raises(ValueError, match="one contract per component"):
        network(contracts=[Contract(Box([-1], [1]))])
    with pytest.raises(TypeError, match="Contract"):
        network(contracts=[None, "promise"])
    d = net.to_dict()["contracts"][0]
    assert d["reading"] == "step_by_step" and d["guarantee"] == {"lo": [-1.0], "hi": [1.0]}


def test_component_without_contract_guarantees_nothing():
    net = network(contracts=[None, Contract(Box([-1], [1]), disturbances=RECEIVED)])
    r = net.check_contracts()
    # z2 assumes z1 in [-1, 1], but z1 promises nothing
    assert not r.holds and any("'z2'" in f for f in r.failures())


def test_nonlinear_coupling_is_only_sampled():
    def coupling(y, d):
        return np.column_stack([np.tanh(y[:, 1]), d[:, 0], np.tanh(y[:, 0]), d[:, 1]])

    r = network(coupling=coupling).check_contracts()
    assert r.holds and not r.proven and r.guarantee is None
    assert r.compatibility[1].how == "samples"

    def loud(y, d):
        return np.column_stack([3 * y[:, 1], d[:, 0], y[:, 0], d[:, 1]])

    bad = network(coupling=loud).check_contracts()
    assert not bad.holds and "outside" in bad.failures()[0]


def test_output_reading_and_explicit_invariant():
    comp = LinearSystem(
        [[0.5, 0.0], [0.0, 0.5]],
        [[0.0], [0.0]],
        input_space=Box([0], [0]),
        state_space=Box([-3, -3], [3, 3]),
        C=[[1.0, 1.0]],
        E=[[0.1], [0.1]],
        disturbance=Box([-1], [1]),
        initial=Box([-0.5, -0.5], [0.5, 0.5]),
    )
    c = Contract(Box([-2], [2]), invariant=Box([-1, -1], [1, 1]))
    ok = check_component(comp, c, reads="output")
    assert ok.proven and ok.how == "successor_box"
    tight = Contract(Box([-1.5], [1.5]), invariant=Box([-1, -1], [1, 1]))
    bad = check_component(comp, tight, reads="output")
    assert not bad.holds and "read signal" in bad.failures[0]
    # no invariant and output reading: only short sampled runs
    s = check_component(comp, Contract(Box([-2], [2])), reads="output")
    assert s.holds and not s.proven


def test_continuous_time_refused():
    ct = LinearSystem(
        [[-1.0]],
        [[0.0]],
        input_space=Box([0], [0]),
        state_space=Box([-2], [2]),
        E=[[1.0]],
        disturbance=Box([-1], [1]),
        time=ContinuousTime(),
    )
    net = interconnect([ct, ct], names=["a", "b"])
    with pytest.raises(NotImplementedError, match="discrete time"):
        check_contracts(net, [Contract(Box([-1], [1])), None])
    with pytest.raises(NotImplementedError):
        check_compatibility(net, [None, None])


def test_guide_example_runs():
    from pathlib import Path

    text = (Path(__file__).parents[1] / "docs" / "guides" / "composition.md").read_text()
    block = text.split("## Contracts between components")[1].split("```python")[1].split("```")[0]
    ns: dict = {}
    exec(block, ns)
    assert ns["report"].proven and ns["report"].guarantee.status == "published"


def test_network_initial_set_is_used():
    # z2 has no initial set: the network starts anywhere in the state set, so z1's own
    # initial box is not where the network's runs start
    net = interconnect(
        [
            zone(0.7, -0.25),
            LinearSystem(
                [[0.5]],
                [[0.0]],
                input_space=Box([0], [0]),
                state_space=Box([-3], [3]),
                E=[[0.05, 0.1]],
                disturbance=RECEIVED,
            ),
        ],
        names=["z1", "z2"],
        reads="state",
        disturbance_coupling=SWAP,
        disturbance=Box([-0.4, -0.4], [0.4, 0.4]),
        contracts={"z1": Contract(Box([-1], [1]), disturbances=RECEIVED)},
    )
    r = net.check_contracts()
    assert not r.holds  # z2 promises nothing, so z1's assumption on it fails
    narrowed = interconnect(
        [zone(0.7, -0.25), zone(0.5, 0.05)],
        names=["z1", "z2"],
        reads="state",
        disturbance_coupling=SWAP,
        disturbance=Box([-0.4, -0.4], [0.4, 0.4]),
        initial=Box([-2, -1], [2, 1]),
        contracts={nm: Contract(Box([-1], [1]), disturbances=RECEIVED) for nm in ("z1", "z2")},
    )
    bad = narrowed.check_contracts()
    assert not bad.holds and any("initial set" in f for f in bad.failures())


def test_integer_dict_keys():
    c = Contract(Box([-1], [1]), disturbances=RECEIVED)
    net = interconnect([zone(0.7, -0.25), zone(0.5, 0.05)], contracts={0: c})
    assert net.contracts == (c, None)


def test_networks_nest():
    inner = network()
    other = LinearSystem(
        [[0.5]],
        [[0.0]],
        input_space=Box([0], [0]),
        state_space=Box([-3], [3]),
        E=[[0.1]],
        disturbance=Box([-1], [1]),
        initial=Box([-1], [1]),
    )
    outer = interconnect(
        [inner.system, other],
        names=["inner", "other"],
        reads="state",
        contracts={"inner": Contract(Box([-1, -1], [1, 1]))},
    )
    r = outer.check_contracts()
    # the inner network has no successor box: sampled, so it holds but is not proven
    assert r.holds and not r.proven
