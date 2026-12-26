"""Checks on simulated data where the right answer is known. Run: pytest"""
import numpy as np
import pytest

from uplift import check_file, diff_ci, dr_learner, gain_curve, lin_clf, lin_reg, pair, qini, t_learner, tree_clf, tree_reg, x_learner


@pytest.fixture(scope="module")
def world():
    """The email adds 10 points for half the customers and nothing for the rest."""
    r = np.random.default_rng(0)
    n = 60_000
    X = np.column_stack([r.integers(0, 2, n), r.normal(size=n)]).astype(float)
    w = r.integers(0, 2, n)
    y = (r.random(n) < 0.1 + 0.1 * X[:, 0] * w).astype(int)
    return X, w, y


def test_qini_matches_theory(world):
    X, w, y = world
    assert qini(X[:, 0], w, y) == pytest.approx(12.5, abs=3)
    assert qini(-X[:, 0], w, y) == pytest.approx(-12.5, abs=3)
    assert qini(np.random.default_rng(1).random(len(y)), w, y) == pytest.approx(0, abs=3)


def test_curve_ends_at_overall_uplift(world):
    X, w, y = world
    share, gain = gain_curve(X[:, 1], w, y)
    assert share[-1] == pytest.approx(1)
    assert gain[-1] == pytest.approx(1000 * diff_ci(y, w == 1)[0])


def test_unit_weights_change_nothing(world):
    X, w, y = world
    assert qini(X[:, 0], w, y, np.ones(len(y))) == pytest.approx(qini(X[:, 0], w, y))


@pytest.mark.parametrize("learner", [t_learner(tree_clf), t_learner(lin_clf), x_learner(tree_clf, tree_reg),
                                     dr_learner(tree_clf, tree_reg), dr_learner(lin_clf, lin_reg)])
def test_learners_recover_known_uplift(world, learner):
    X, w, y = world
    predicted = learner(X, w, y, np.array([[0.0, 0.0], [1.0, 0.0]]))
    assert predicted == pytest.approx([0, 0.1], abs=0.03)


def test_pair_keeps_only_one_email_and_control():
    arm = np.array([0, 1, 2, 0, 2])
    i, w = pair(arm, np.array([1, 2, 3, 4]), 2)
    assert i.tolist() == [2, 3, 4] and w.tolist() == [1, 0, 1]


def test_wrong_file_is_rejected():
    with pytest.raises(ValueError):
        check_file(b"not the data")
