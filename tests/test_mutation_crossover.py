import random

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import Clamp, Const, Grad, Rsqrt, iter_nodes, tree_depth
from optisearch.dsl.validate import validate_genome
from optisearch.evolution.crossover import RandomCrossover
from optisearch.evolution.mutation import RandomMutation
from optisearch.evolution.population import init_population, random_genome
from optisearch.evolution.selection import elites, tournament_select
from optisearch.library import known_optimizers as lib


def test_mutation_produces_independent_genome_and_never_raises():
    rng = random.Random(0)
    seed = lib.adam()
    mutator = RandomMutation()
    for _ in range(50):
        child = mutator.mutate(seed, rng)
        assert child is not seed
        assert child.direction_expr is not seed.direction_expr
        validate_genome(child)  # must not raise, regardless of validity


def test_structural_mutation_never_raises_on_ternary_nodes():
    # Regression test: `_swap_same_arity` used to only handle arity 0/1/2
    # (`a, b = node.children()` blew up with ValueError on Clamp's 3
    # children). `adam()`/`lion()` seeds never exercised this because
    # neither contains a Clamp -- only `adabound`/`stable_adamw` do (see
    # library/known_optimizers.py) -- so this bug shipped silently until a
    # structural mutation happened to land on the Clamp node itself.
    # `_mutate_structure` picks a node uniformly at random, so enough
    # trials against a genome containing exactly one Clamp is expected to
    # land on it at least once.
    rng = random.Random(0)
    mutator = RandomMutation()
    for seed_factory in (lib.adabound, lib.stable_adamw):
        genome = seed_factory()
        for _ in range(500):
            child = mutator.mutate(genome, rng)
            validate_genome(child)  # must not raise, regardless of validity


def test_subtree_mutation_can_change_arity():
    # `_mutate_structure` (same-arity swap) can NEVER introduce a `Clamp`
    # (3 Node-typed children) onto a position that didn't already have one
    # -- it only ever swaps within the arity the position already had (see
    # `_swap_same_arity`). `_mutate_grow` (subtree mutation, added
    # alongside it) regrows an entire subtree with unconstrained arity, so
    # it can. `adam()` has no `Clamp` anywhere; enough trials against
    # `RandomMutation` (which mixes both kinds) should eventually hit the
    # ~20% chance of drawing `_mutate_grow` and land one.
    rng = random.Random(2)
    mutator = RandomMutation()
    genome = lib.adam()
    context = {"max_genome_depth": 10}

    found_clamp = False
    for _ in range(50000):
        child = mutator.mutate(genome, rng, context=context)
        trees = [child.direction_expr, child.scale_expr, *child.state_defs.values()]
        if any(isinstance(n, Clamp) for t in trees for n in iter_nodes(t)):
            found_clamp = True
            break
    assert found_clamp


def test_subtree_mutation_respects_max_genome_depth_budget():
    # Regression test for the depth-budget computation in `_mutate_grow`
    # (`node_depth_at_index` in `evolution/_tree_ops.py`): the regrown
    # subtree's depth allowance is `max_genome_depth` MINUS however deep its
    # position already sits, not a flat `max_genome_depth` reapplied at
    # every position -- the latter would let repeated mutation at a deep
    # position blow the whole tree's depth past `max_genome_depth`.
    rng = random.Random(3)
    mutator = RandomMutation()
    max_depth = 4
    genome = random_genome(rng, max_depth=max_depth)  # starts within budget by construction
    context = {"max_genome_depth": max_depth}

    for _ in range(3000):
        genome = mutator.mutate(genome, rng, context=context)
        trees = [genome.direction_expr, genome.scale_expr, *genome.state_defs.values()]
        for t in trees:
            assert tree_depth(t) <= max_depth


def test_random_mutation_favors_structural_changes():
    # RandomMutation weights structural mutation (0.45) above hyperparameter
    # perturbation (0.30) -- specifically to counter premature convergence
    # to a single architecture (see mutation.py's docstring). With 400
    # trials, structural changes should clearly exceed the ~25% a uniform
    # choice among the 4 kinds would give.
    rng = random.Random(9)
    mutator = RandomMutation()
    seed = lib.adam()
    structural = 0
    for _ in range(400):
        child = mutator.mutate(seed, rng)
        if (
            child.direction_expr != seed.direction_expr
            or child.scale_expr != seed.scale_expr
            or child.state_defs != seed.state_defs
        ):
            structural += 1
    assert structural > 400 * 0.35


def test_hyperparam_mutation_never_touches_a_key_the_genome_does_not_use():
    # Regression test: a freshly random genome carries the full
    # `STANDARD_HYPERPARAMS` namespace (population.py) regardless of which
    # keys its particular tree actually reaches, so picking a mutation
    # target uniformly among ALL hyperparams mostly changed a key nothing
    # reads -- a phenotypically-identical "mutant" that still consumed an
    # evaluation slot.
    rng = random.Random(11)
    genome = random_genome(rng, max_depth=3)
    used = genome.used_hyperparam_keys()
    mutator = RandomMutation()
    for _ in range(500):
        child = mutator.mutate(genome.clone(), rng)
        changed = {
            key
            for key, value in genome.hyperparams.items()
            if child.hyperparams.get(key) != value
        }
        assert changed <= used, f"mutation changed unused key(s) {changed - used}"


def test_hyperparam_mutation_can_escape_a_zero_valued_weight_decay():
    # Regression test: multiplicative mutation (`value = current * factor`)
    # can never move exactly 0 away from 0 -- it used to floor at exactly
    # 1e-12 every time, from which a zero-drift log-normal random walk
    # would need dozens of successive favorable draws to reach a scale
    # that matters (e.g. weight_decay ~1e-4..1e-2).
    genome = lib.adamw(weight_decay=0.0)  # weight_decay_mode="decoupled", so the key is "used"
    rng = random.Random(13)
    mutator = RandomMutation()
    reached_useful_scale = False
    for _ in range(200):
        genome = mutator.mutate(genome, rng)
        if genome.hyperparams["weight_decay"] >= 1e-4:
            reached_useful_scale = True
            break
    assert reached_useful_scale


def test_repeated_mutation_yields_at_least_some_valid_genomes():
    rng = random.Random(1)
    mutator = RandomMutation()
    genome = lib.adam()
    valid_count = sum(
        1
        for _ in range(100)
        if validate_genome(genome := mutator.mutate(genome, rng))
    )
    assert valid_count > 0


def test_crossover_produces_independent_genome_and_never_raises():
    rng = random.Random(2)
    crossover = RandomCrossover()
    a, b = lib.adam(), lib.lion()
    for _ in range(50):
        child = crossover.crossover(a, b, rng)
        assert child is not a and child is not b
        validate_genome(child)


def test_crossover_of_same_topology_siblings_never_clones():
    # Two same-family genomes differing only in a hyperparameter VALUE have
    # identical tree topology (Const references a key, not a value), so a
    # naive subtree swap is a silent no-op. RandomCrossover must detect this
    # and either find a genuinely different splice point or fall back to
    # mutation -- never quietly return a clone of the first parent.
    rng = random.Random(6)
    a = lib.cautious_lion(beta2=0.99)
    b = lib.cautious_lion(beta2=0.87)
    crossover = RandomCrossover()
    for _ in range(20):
        child = crossover.crossover(a, b, rng)
        assert child != a


def test_crossover_name_length_stays_bounded_across_many_generations():
    # Regression test: `child.name` used to embed BOTH parents' full names
    # every crossover, which -- since names are read again on the NEXT
    # crossover -- made name length grow exponentially with lineage depth.
    # In practice this reached ~190KB after ~80 generations and bloated a
    # run's telemetry file to 36GB. `signsgd`/`tiger` have structurally
    # different trees (different Lerp beta_key strings), so crossover
    # between them succeeds directly instead of falling back to mutation,
    # exercising the name-building path every iteration.
    rng = random.Random(8)
    crossover = RandomCrossover()
    partner = lib.tiger()
    genome = lib.signsgd()
    max_name_len_seen = len(genome.name)
    for _ in range(200):
        genome = crossover.crossover(genome, partner, rng)
        max_name_len_seen = max(max_name_len_seen, len(genome.name))
    assert max_name_len_seen < 200


def test_crossover_brings_donor_hyperparam_values_along_with_its_subtree():
    # Regression test: the spliced-in subtree used to keep the RECIPIENT's
    # hyperparameter values for any key it references -- a donor subtree
    # that only performed well under the donor's tuned `eps` arrived still
    # wired to the recipient's unrelated `eps`, so structure recombined but
    # the tuning that made it good didn't.
    a = OptimizerGenome(
        name="a",
        state_defs={},
        direction_expr=Const("eps"),  # single-node slot: any successful splice replaces it wholesale
        scale_expr=Const("one"),  # identical in both genomes -- never a productive splice target
        hyperparams={"eps": 1e-8, "one": 1.0},
    )
    b = OptimizerGenome(
        name="b",
        state_defs={},
        direction_expr=Rsqrt("eps", Grad()),  # structurally different from a's direction_expr
        scale_expr=Const("one"),
        hyperparams={"eps": 1e-3, "one": 1.0},
    )
    rng = random.Random(4)
    crossover = RandomCrossover()
    for _ in range(30):
        child = crossover.crossover(a, b, rng)
        if child.direction_expr == b.direction_expr:
            assert child.hyperparams["eps"] == b.hyperparams["eps"]
            return
    raise AssertionError("crossover never spliced the donor's direction_expr in 30 tries")


def test_crossover_of_identical_genomes_falls_back_to_mutation():
    rng = random.Random(7)
    a, b = lib.adam(), lib.adam()
    crossover = RandomCrossover()
    child = crossover.crossover(a, b, rng)
    assert child != a


def test_crossover_between_population_genomes_is_often_valid():
    rng = random.Random(3)
    population = init_population(rng, size=8)
    crossover = RandomCrossover()
    valid_count = 0
    for _ in range(50):
        a, b = rng.sample(population, 2)
        if validate_genome(crossover.crossover(a, b, rng)):
            valid_count += 1
    assert valid_count > 0


def test_init_population_returns_all_valid_genomes():
    rng = random.Random(4)
    population = init_population(rng, size=10)
    assert len(population) == 10
    for genome in population:
        assert validate_genome(genome)


def test_tournament_select_and_elites():
    genomes = [lib.adam(), lib.lion(), lib.adabelief()]
    scored = list(zip(genomes, [0.1, 0.9, 0.5]))
    rng = random.Random(5)
    picked = tournament_select(scored, rng, k=3)
    assert picked in genomes

    top2 = elites(scored, 2)
    assert top2 == [genomes[1], genomes[2]]


def test_elites_deduplicates_by_structural_architecture():
    # Two `signsgd` instances tuned differently (different momentum) plus one
    # genuinely different architecture. A raw top-2 would return both
    # signsgd instances (higher fitness) and never surface adam at all --
    # exactly the elite-pool monoculture this dedup exists to avoid.
    signsgd_a = lib.signsgd()
    signsgd_a.hyperparams["momentum"] = 0.9
    signsgd_b = lib.signsgd()
    signsgd_b.hyperparams["momentum"] = 0.1
    adam = lib.adam()
    scored = [(signsgd_a, 0.9), (signsgd_b, 0.8), (adam, 0.5)]

    top2 = elites(scored, 2)
    assert top2 == [signsgd_a, adam]  # best signsgd instance, then the next-best DISTINCT architecture


def test_elites_returns_fewer_than_n_if_population_lacks_that_many_architectures():
    signsgd_a = lib.signsgd()
    signsgd_a.hyperparams["momentum"] = 0.9
    signsgd_b = lib.signsgd()
    signsgd_b.hyperparams["momentum"] = 0.1
    scored = [(signsgd_a, 0.9), (signsgd_b, 0.8)]

    assert elites(scored, 2) == [signsgd_a]
