from optisearch.fitness.evaluator import evaluate
from optisearch.fitness.parallel import ParallelEvaluator
from optisearch.fitness.tasks import synthetic_classification_task
from optisearch.library import known_optimizers as lib


def test_parallel_evaluator_matches_sequential_evaluate():
    # device="cpu", a fixed-seed synthetic task, and torch.manual_seed(seed)
    # set locally inside evaluate_seed all mean the computation is fully
    # deterministic regardless of which process runs it -- so results from
    # a spawned worker must match calling evaluate() directly, bit for bit.
    task = synthetic_classification_task(seed=0)
    genomes = [lib.adam(), lib.lion(), lib.sgd_momentum()]
    kwargs = dict(lr=0.05, seeds=[0, 1], epochs=2, max_wall_time_s=10.0, device="cpu")

    sequential = [evaluate(g, task, **kwargs) for g in genomes]

    parallel_evaluator = ParallelEvaluator("synthetic", {"seed": 0}, num_workers=2)
    try:
        parallel = parallel_evaluator.evaluate_all(genomes, **kwargs)
    finally:
        parallel_evaluator.close()

    assert len(parallel) == len(sequential)
    for seq_m, par_m in zip(sequential, parallel):
        assert seq_m.optimizer_memory_bytes == par_m.optimizer_memory_bytes
        assert len(seq_m.per_seed) == len(par_m.per_seed)
        for seq_s, par_s in zip(seq_m.per_seed, par_m.per_seed):
            assert seq_s.seed == par_s.seed
            assert seq_s.diverged == par_s.diverged
            assert seq_s.val_acc == par_s.val_acc
            assert seq_s.val_loss == par_s.val_loss


def test_parallel_evaluator_preserves_input_order():
    # Genomes with very different costs (SGD is trivial, Adam/Lion do more
    # per-step work) so workers are unlikely to finish in submission order
    # by chance -- evaluate_all must still return results zipped to the
    # ORIGINAL genome order, not completion order.
    task = synthetic_classification_task(seed=0)
    genomes = [lib.sgd_momentum(), lib.adam(), lib.lion(), lib.sgd_momentum(nesterov=True)]
    kwargs = dict(lr=0.05, seeds=[0], epochs=1, max_wall_time_s=10.0, device="cpu")

    evaluator = ParallelEvaluator("synthetic", {"seed": 0}, num_workers=4)
    try:
        results = evaluator.evaluate_all(genomes, **kwargs)
    finally:
        evaluator.close()

    expected = [evaluate(g, task, **kwargs) for g in genomes]
    for got, want in zip(results, expected):
        assert got.per_seed[0].val_acc == want.per_seed[0].val_acc
