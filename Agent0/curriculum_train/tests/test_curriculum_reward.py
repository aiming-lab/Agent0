import numpy as np

from examples.reward_function.curriculum_reward import _bleu_distance_matrix, cluster_share_per_problem


def test_repetition_penalty_is_independent_of_reference_order():
    short = "What is the square root of 144?"
    questions = [short, short + " Give the answer in decimal.", "How many faces does a cube have?"]
    order = [1, 0, 2]
    shuffled = [questions[i] for i in order]

    distances = _bleu_distance_matrix(questions)
    np.testing.assert_allclose(_bleu_distance_matrix(shuffled), distances[np.ix_(order, order)])
    np.testing.assert_array_equal(distances.diagonal(), 0)
    assert cluster_share_per_problem(questions) == [2 / 3, 2 / 3, 1 / 3]
    assert cluster_share_per_problem(shuffled) == [2 / 3, 2 / 3, 1 / 3]
