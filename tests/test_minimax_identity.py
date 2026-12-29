"""A finite search must respect a known zero witness and order symmetry."""
from dataclasses import replace

import pytest

from kane3d.discovery.minimax import protocols as P


@pytest.mark.parametrize("zone", ["A1", "A2", "A3", "A4", "Q7"])
@pytest.mark.parametrize("protocol", [
    P.NaiveSingleMesaDCProtocol(), P.ProtocolB1WeibullMesa(),
    P.ProtocolB2ConjugatePixel(), P.ProtocolB1B2Combined(), P.ProtocolB3FluenceScaling(),
])
def test_no_separation_for_a_law_compared_with_itself(zone, protocol):
    law, _ = P.canonical_zone_hypothesis_pair(zone)
    # Vary the label so an ID equality shortcut would not pass.
    twin = replace(law, hypothesis_id="another_id")
    c = P.compute_minimax_separability(protocol, law, twin, "identity", seed=26123000)
    assert c.delta_sep == c.sep_over_sigma == 0.
    assert not c.passed_3sigma_gate
    assert c.worst_case_dirt_a1 == c.worst_case_dirt_a2
    assert "upper bound" in c.falsification_notes


def test_divergence_gate_is_applied_only_to_mixed_pairs():
    q, classical = P.canonical_zone_hypothesis_pair("A2")
    assert P._resolved_law(q, q).w_quantum == q.resolved_quantum_weight() == 1.
    assert P._resolved_law(classical, q).w_quantum == 0.
    assert P._resolved_law(replace(q, w_quantum=.12), classical).w_quantum == .12
    close = replace(q, is_coherent_quantum=False)
    assert P._resolved_law(q, close).w_quantum == 0.


def test_search_invariant_to_argument_order_and_maps_witness_back():
    q, c = P.canonical_zone_hypothesis_pair("A2")
    protocol = P.ProtocolB2ConjugatePixel()
    budget = P.MinimaxOptimizationBudget(8, 1, 1, 1, 15, 1, 20)
    def trial(a, b):
        return P.compute_minimax_separability(protocol, a, b, "order", budget=budget)
    x = trial(q, c)
    y = trial(c, q)
    assert x.delta_sep == y.delta_sep > 0.
    assert x.worst_case_dirt_a1 == y.worst_case_dirt_a2
    assert x.worst_case_dirt_a2 == y.worst_case_dirt_a1
    assert y.competing_hypothesis_l1 == c.hypothesis_id
    assert y.competing_hypothesis_l2 == q.hypothesis_id
