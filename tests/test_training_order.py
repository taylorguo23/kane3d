"""Keep the structural comparison independent of last-bit differences in training scores."""
import math
import numpy as np
import pytest

from kane3d.discovery.hunter import mdl_distiller as mdl
from kane3d.discovery.hunter.prediction import prediction_metrics


def test_proportional_correlations_have_one_comparison_key():
    # Three / (1 + coherence length) and four / (1 + coherence length)
    # are proportional. These correlations came from a seven-case A2 fit.
    a, b = 0.5710753094710236, 0.5710753094710237
    assert a != b
    assert mdl._training_rank(a) == mdl._training_rank(b)
    assert mdl._training_rank(a) < mdl._training_rank(a + 1.0e-7)
    assert mdl._training_rank(1.923852931652e5) == mdl._training_rank(1.923852931651e5)
    assert mdl._training_rank(1.0e-4) < mdl._training_rank(1.0001e-4)
    for invalid in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError, match="finite"):
            mdl._training_rank(invalid)


def test_training_order_is_total_and_independent_of_insertion_order():
    small = mdl.make_const(3)
    large = mdl.make_const(4)
    complex_node = mdl.make_op("add", mdl.make_const(1), small)
    scores = [(np.nextafter(25., math.inf), small),
              (25., large), (np.nextafter(25., -math.inf), complex_node)]
    records = [(s, s, 0., 0., 0., node) for s,node in scores]
    expected = [small,large,complex_node]
    for items in (records,records[::-1]):
        assert [x[5] for x in sorted(items,key=mdl._candidate_order)] == expected
    assert records[0][0] > records[1][0] > records[2][0]


def test_search_keeps_same_order_under_opposite_dot_product_roundoff(monkeypatch):
    observed = [1.3, 2.4, 3.7, 2.8, 1.8, 2.3, 4.7]
    training = [{"coherence_length_dots": c, "neck_ratio": d}
                for c,d in zip([5.,3.,1.,2.,3.,2.,1.],[.40,.61,.51,.53,.56,.44,.59])]
    native = np.dot
    def trace(direction):
        def perturbed(x,y):
            v = native(x,y)
            # Vary the sign of the perturbation across the proportional candidates.
            sign = 1. if abs(y[0]) > .25 else -1.
            return np.nextafter(v,sign*direction)
        with monkeypatch.context() as m:
            m.setattr(np,"dot",perturbed)
            d=mdl.BarePrimitiveMDLDistiller(seed=20261222,beam_width_per_dim=16)
            pools=d._generate_seed_pool("A2",training,np.array(observed),mdl.DIM_ONE,28,True,
                                        ("coherence_length_dots","neck_ratio"))
        return [[node.to_expression_str() for node in pool] for pool in pools]
    positive=trace(math.inf)
    assert positive[0] and positive==trace(-math.inf)


def test_rank_quantization_never_rounds_an_audit_into_a_pass():
    value = np.nextafter(1.5, math.inf)
    assert mdl._training_rank(value) == 1.5
    q = prediction_metrics([1.,10.,100.],[value,10.*value,100.*value])
    assert q["r2"] > .5 and q["median_relative_error"] > .5 and not q["passed"]
    invalid = prediction_metrics([1.,2.,4.],[1.,-1.,4.])
    assert invalid["r2"] is None and not invalid["passed"]
    assert invalid["undefined_reason"] == "outside_log_domain"
