from optisearch.fitness.evaluator import CandidateMetrics, SeedMetrics
from optisearch.fitness.objective import objective_vector, pareto_rank, scalarize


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


def test_scalarize_rewards_faster_time_to_target():
    fast = _metrics([_seed(0.8, wall_time_to_target_s=2.0)])
    slow = _metrics([_seed(0.8, wall_time_to_target_s=10.0)])
    assert scalarize(fast, 5) > scalarize(slow, 5)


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


def test_scalarize_penalizes_larger_memory_and_complexity():
    small = _metrics([_seed(0.8)], memory=1_000)
    large = _metrics([_seed(0.8)], memory=1_000_000_000)
    assert scalarize(small, program_node_count=5) > scalarize(large, program_node_count=5)
    assert scalarize(small, program_node_count=5) > scalarize(small, program_node_count=500)


def test_pareto_rank_identifies_dominated_points():
    vectors = [
        (0.9, -100.0, -0.01, -5.0),  # dominates the next one
        (0.8, -200.0, -0.02, -6.0),  # dominated by index 0
        (0.5, -50.0, -0.01, -3.0),  # non-dominated: less memory than index 0
    ]
    ranks = pareto_rank(vectors)
    assert ranks[0] == 0
    assert ranks[2] == 0
    assert ranks[1] > 0


def test_objective_vector_all_diverged_is_negative_infinity():
    metrics = _metrics([_seed(0.0, diverged=True)])
    vec = objective_vector(metrics, program_node_count=5)
    assert len(vec) == 7
    assert all(v == float("-inf") for v in vec)


def test_time_term_penalizes_seeds_that_never_reach_target():
    # Regression test: a finite (non-diverged, non-timed-out) seed that ran
    # to completion WITHOUT ever reaching the target loss used to be
    # excluded from the time-to-target average entirely, rather than
    # scoring 0 -- so "reaches target on 1 of 2 seeds" got the same time
    # bonus as "reaches target on 2 of 2 seeds" whenever the one seed that
    # did succeed was equally fast. Neither `diverged_fraction` nor
    # `timeout_fraction` covers this failure mode (the seed is numerically
    # healthy and didn't time out -- it just never got there).
    same_hit_time = 2.0
    reaches_on_both = _metrics(
        [_seed(0.8, wall_time_to_target_s=same_hit_time), _seed(0.8, wall_time_to_target_s=same_hit_time)]
    )
    reaches_on_one = _metrics(
        [_seed(0.8, wall_time_to_target_s=same_hit_time), _seed(0.8, wall_time_to_target_s=None)]
    )
    vec_both = objective_vector(reaches_on_both, program_node_count=5)
    vec_one = objective_vector(reaches_on_one, program_node_count=5)
    assert vec_both[4] > vec_one[4]  # index 4 is time_term; performance (index 0) is equal in both cases
    assert vec_both[0] == vec_one[0]
    assert scalarize(reaches_on_both, 5) > scalarize(reaches_on_one, 5)


def test_objective_vector_covers_the_same_dimensions_as_scalarize():
    # objective_vector() must reflect every objective scalarize() weighs --
    # a Pareto front computed over a narrower set of dimensions than the
    # scalar fitness would silently rank candidates on different criteria
    # than selection actually uses.
    fast_low_time = _metrics([_seed(0.8, wall_time_to_target_s=1.0)])
    slow_low_time = _metrics([_seed(0.8, wall_time_to_target_s=100.0)])
    fast_vec = objective_vector(fast_low_time, program_node_count=5)
    slow_vec = objective_vector(slow_low_time, program_node_count=5)
    assert fast_vec != slow_vec  # time-to-target must show up in the vector

    partially_diverged = _metrics([_seed(0.8), _seed(0.0, diverged=True)])
    partially_timed_out = _metrics([_seed(0.8), _seed(0.0, timed_out=True)])
    assert objective_vector(partially_diverged, 5) != objective_vector(partially_timed_out, 5)
