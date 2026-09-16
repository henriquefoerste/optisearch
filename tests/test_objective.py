from optisearch.fitness.evaluator import CandidateMetrics, SeedMetrics
from optisearch.fitness.objective import ObjectiveWeights, objective_vector, pareto_rank, scalarize


def _seed(val_acc, diverged=False, timed_out=False, wall_time_to_target_s=None):
    return SeedMetrics(
        seed=0,
        val_acc=val_acc,
        val_loss=1.0 - val_acc,
        epoch_to_target_loss=None,
        wall_time_to_target_s=wall_time_to_target_s,
        wall_time_s=1.0,
        diverged=diverged,
        timed_out=timed_out,
        total_steps=1,
        steps_per_second=1.0,
        grad_norm_mean=1.0,
        grad_norm_final=1.0,
        update_norm_mean=1.0,
        update_norm_final=1.0,
    )


def _metrics(seeds, memory=100, num_state=1):
    return CandidateMetrics(per_seed=seeds, optimizer_memory_bytes=memory, num_state_tensors=num_state)


def test_scalarize_all_diverged_is_negative_infinity():
    metrics = _metrics([_seed(0.0, diverged=True)])
    assert scalarize(metrics, program_node_count=5) == float("-inf")


def test_scalarize_prefers_higher_accuracy():
    good = _metrics([_seed(0.9)])
    bad = _metrics([_seed(0.3)])
    assert scalarize(good, 5) > scalarize(bad, 5)


def test_scalarize_penalizes_partial_divergence():
    stable = _metrics([_seed(0.8), _seed(0.8)])
    flaky = _metrics([_seed(0.9), _seed(0.0, diverged=True)])
    assert scalarize(stable, 5) > scalarize(flaky, 5)


def test_scalarize_treats_timeout_and_divergence_as_distinct_penalties():
    # Same accuracy on the seeds that did complete; one candidate has a
    # numerically diverged seed, the other has a merely slow (timed-out,
    # not diverged) seed. Timeout must be penalized less harshly.
    diverged_case = _metrics([_seed(0.8), _seed(0.0, diverged=True)])
    timed_out_case = _metrics([_seed(0.8), _seed(0.0, timed_out=True)])
    assert scalarize(timed_out_case, 5) > scalarize(diverged_case, 5)


def test_scalarize_all_timed_out_is_negative_infinity():
    metrics = _metrics([_seed(0.0, timed_out=True)])
    assert scalarize(metrics, program_node_count=5) == float("-inf")


def test_scalarize_ignores_memory_and_complexity():
    # Regression test for the simplified fitness function: memory and
    # program_node_count no longer compete with performance in the score.
    small = _metrics([_seed(0.8)], memory=1_000)
    large = _metrics([_seed(0.8)], memory=1_000_000_000)
    assert scalarize(small, program_node_count=5) == scalarize(large, program_node_count=5)
    assert scalarize(small, program_node_count=5) == scalarize(small, program_node_count=500)


def test_pareto_rank_identifies_dominated_points():
    vectors = [
        (0.9, -0.5, -0.0),  # dominates the next one
        (0.8, -0.5, -0.0),  # dominated by index 0
        (0.5, -0.0, -0.0),  # non-dominated: much lower performance but zero divergence penalty
    ]
    ranks = pareto_rank(vectors)
    assert ranks[0] == 0
    assert ranks[2] == 0
    assert ranks[1] > 0


def test_objective_vector_all_diverged_is_negative_infinity():
    metrics = _metrics([_seed(0.0, diverged=True)])
    vec = objective_vector(metrics, program_node_count=5)
    assert len(vec) == 4
    assert all(v == float("-inf") for v in vec)


def test_objective_vector_covers_the_same_dimensions_as_scalarize():
    # objective_vector() must reflect every objective scalarize() weighs --
    # a Pareto front computed over a different set of dimensions than the
    # scalar fitness would silently rank candidates on different criteria
    # than selection actually uses.
    partially_diverged = _metrics([_seed(0.8), _seed(0.0, diverged=True)])
    partially_timed_out = _metrics([_seed(0.8), _seed(0.0, timed_out=True)])
    assert objective_vector(partially_diverged, 5) != objective_vector(partially_timed_out, 5)


def test_variance_penalty_is_a_noop_by_default():
    # Same mean val_acc, very different seed-to-seed spread -- with the
    # default weights (variance_penalty=0.0) this must NOT distinguish them,
    # so every existing single-seed config is scored identically to before.
    consistent = _metrics([_seed(0.7), _seed(0.7)])
    spread_out = _metrics([_seed(0.9), _seed(0.5)])
    assert scalarize(consistent, 5) == scalarize(spread_out, 5)


def test_variance_penalty_is_a_noop_with_a_single_seed():
    # pstdev of one value is always 0, regardless of the weight -- a
    # single-seed run can't be penalized for "spread" it never measured.
    weights = ObjectiveWeights(variance_penalty=5.0)
    metrics = _metrics([_seed(0.7)])
    assert scalarize(metrics, 5, weights=weights) == scalarize(metrics, 5)


def test_variance_penalty_prefers_the_more_consistent_candidate_when_weighted():
    # Same mean val_acc (0.7), different spread -- only distinguishable once
    # variance_penalty is actually turned on.
    consistent = _metrics([_seed(0.7), _seed(0.7)])
    spread_out = _metrics([_seed(0.9), _seed(0.5)])
    weights = ObjectiveWeights(variance_penalty=1.0)
    assert scalarize(consistent, 5, weights=weights) > scalarize(spread_out, 5, weights=weights)
