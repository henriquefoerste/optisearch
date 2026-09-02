"""Turns a telemetry JSONL run file (see `telemetry/recorder.py::build_record`)
into the plain-data `Plan` that `viz/scene.py`'s Manim scene animates.

Deliberately has NO dependency on `manim` (or on anything else in this
project's heavy ML dependency chain) so it can be unit-tested and reasoned
about on its own -- see `tests/test_viz_run_data.py`.
"""

from __future__ import annotations

import colorsys
import dataclasses
import json
import math
from pathlib import Path

RGB = tuple[float, float, float]

# Immigrants are tinted toward this (gold) so "new blood entering the
# population" reads as visually distinct even when an immigrant's genome
# happens to share a generation-0 seed's name.
_IMMIGRANT_TINT: RGB = (1.0, 0.85, 0.2)
_IMMIGRANT_TINT_AMOUNT = 0.55
_FALLBACK_RGB: RGB = (0.55, 0.55, 0.55)

# Golden-ratio hue stepping: the standard trick for handing out N
# maximally-spread-apart hues for an N not known in advance (a fixed
# ~20-color palette runs out fast -- a single generation-0 population can
# easily seed 25-30 distinct optimizer families, e.g. every known optimizer
# in `optisearch/library/known_optimizers.py` plus filler random genomes,
# and a fixed palette would then alias several of them onto the same color,
# which is exactly what made every circle look the same in practice).
# Saturation/lightness are nudged every 6 colors so hues don't visually
# repeat once they wrap back close to an earlier one.
_GOLDEN_RATIO_CONJUGATE = 0.6180339887498949


def _generate_family_color(index: int) -> RGB:
    hue = (index * _GOLDEN_RATIO_CONJUGATE) % 1.0
    cycle = index // 6
    saturation = 0.65 + 0.2 * (cycle % 2)
    lightness = 0.52 + 0.1 * ((cycle // 2) % 2)
    return colorsys.hls_to_rgb(hue, lightness, saturation)


# `operator_applied` (see `evolution/loop.py::_produce_offspring`) never
# distinguishes an LLM-backed crossover/immigrant operator from the random
# one -- both record plain "crossover"/"immigrant". The only place that
# distinction survives into telemetry is `genome.metadata`, which
# `LLMCrossoverOperator`/`LLMImmigrantGenerator` stamp with an
# "llm_crossover"/"llm_immigrant" key (see `evolution/crossover.py` and
# `evolution/immigrant.py`). `mechanism` below folds that back in, so the
# animation can show "Crossover (LLM)" as its own thing instead of an
# indistinguishable "Crossover".
MECHANISM_LABELS: dict[str, str] = {
    "seed": "Semente",
    "elite": "Elitismo",
    "mutation": "Mutação",
    "crossover": "Crossover",
    "llm_crossover": "Crossover (LLM)",
    "immigrant": "Imigrante",
    "llm_immigrant": "Imigrante (LLM)",
    "fallback_clone": "Clone (fallback)",
}
MECHANISM_CODES: dict[str, str] = {
    "seed": "S",
    "elite": "E",
    "mutation": "M",
    "crossover": "C",
    "llm_crossover": "LC",
    "immigrant": "I",
    "llm_immigrant": "LI",
    "fallback_clone": "F",
}
# Display order for legends/captions -- roughly "how a candidate entered
# the population", grouping the LLM variant right after its random
# counterpart.
MECHANISM_ORDER: list[str] = [
    "seed",
    "elite",
    "mutation",
    "crossover",
    "llm_crossover",
    "immigrant",
    "llm_immigrant",
    "fallback_clone",
]


@dataclasses.dataclass(frozen=True)
class CandidateRecord:
    candidate_id: str
    generation: int
    run_id: str
    task_tier: str
    name: str
    fitness: float
    parent_ids: list[str]
    operator_applied: str
    mechanism: str  # `operator_applied`, refined with the LLM variant when detectable -- see `MECHANISM_LABELS`


def _mechanism(operator_applied: str, genome: dict) -> str:
    metadata = genome.get("metadata") or {}
    if operator_applied == "crossover" and "llm_crossover" in metadata:
        return "llm_crossover"
    if operator_applied == "immigrant" and "llm_immigrant" in metadata:
        return "llm_immigrant"
    return operator_applied


def _record_from_json(obj: dict) -> CandidateRecord:
    genome = obj.get("genome") or {}
    fitness = obj.get("fitness_scalar")
    operator_applied = obj.get("operator_applied", "seed")
    return CandidateRecord(
        candidate_id=obj["candidate_id"],
        generation=obj["generation"],
        run_id=obj.get("run_id", "?"),
        task_tier=obj.get("task_tier", "?"),
        name=genome.get("name", "?"),
        fitness=float(fitness) if fitness is not None else 0.0,
        parent_ids=list(obj.get("parent_ids") or []),
        operator_applied=operator_applied,
        mechanism=_mechanism(operator_applied, genome),
    )


def load_generations(
    path: str | Path, start_gen: int | None = None, end_gen: int | None = None
) -> list[list[CandidateRecord]]:
    """Every record from the JSONL run file at `path`, grouped by
    `generation` and kept in FILE ORDER within each generation.

    File order matters: `EvolutionLoop._next_generation` builds each
    generation's population as `[elites..., immigrants..., offspring...]`,
    and `_evaluate_generation` records it in that same order -- so the order
    a generation was written in is already a stable, meaningful slot
    assignment, reused below as the animation's grid layout.

    `start_gen`/`end_gen` (both inclusive, both optional) slice which
    generations are loaded, e.g. to animate only the first 10 generations of
    a 200-generation run instead of the whole thing.
    """
    by_gen: dict[int, list[CandidateRecord]] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            gen = obj["generation"]
            if start_gen is not None and gen < start_gen:
                continue
            if end_gen is not None and gen > end_gen:
                continue
            by_gen.setdefault(gen, []).append(_record_from_json(obj))
    return [by_gen[g] for g in sorted(by_gen)]


def _blend(a: RGB, b: RGB) -> RGB:
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)


def _tint(rgb: RGB, toward: RGB, amount: float) -> RGB:
    r, g, b = rgb
    tr, tg, tb = toward
    return (r * (1 - amount) + tr * amount, g * (1 - amount) + tg * amount, b * (1 - amount) + tb * amount)


def assign_colors(generations: list[list[CandidateRecord]]) -> dict[str, RGB]:
    """One RGB color per candidate, chosen so a run's coloring reads as
    lineage, not noise:

    - `seed` (generation 0) and `immigrant` candidates found a NEW family --
      each distinct `genome.name` seen this way claims the next hue from
      `_generate_family_color` (immigrants are additionally gold-tinted,
      see `_IMMIGRANT_TINT`).
    - `crossover` children blend their two parents' colors, so two families
      mixing shows up as a visibly mixed color.
    - every other operator (`mutation`, `elite`, `fallback_clone`) has
      exactly one parent and inherits its color unchanged -- a structural
      tweak doesn't change which family a genome belongs to.

    A parent whose color is unknown (its generation wasn't loaded, e.g. cut
    off by `start_gen`) falls back to `_FALLBACK_RGB`.
    """
    colors: dict[str, RGB] = {}
    family_colors: dict[str, RGB] = {}

    def family_color(name: str) -> RGB:
        if name not in family_colors:
            family_colors[name] = _generate_family_color(len(family_colors))
        return family_colors[name]

    for gen in generations:
        for rec in gen:
            if rec.operator_applied == "seed":
                colors[rec.candidate_id] = family_color(rec.name)
            elif rec.operator_applied == "immigrant":
                colors[rec.candidate_id] = _tint(family_color(rec.name), _IMMIGRANT_TINT, _IMMIGRANT_TINT_AMOUNT)
            elif rec.operator_applied == "crossover" and len(rec.parent_ids) == 2:
                a = colors.get(rec.parent_ids[0], _FALLBACK_RGB)
                b = colors.get(rec.parent_ids[1], _FALLBACK_RGB)
                colors[rec.candidate_id] = _blend(a, b)
            elif rec.parent_ids:
                colors[rec.candidate_id] = colors.get(rec.parent_ids[0], _FALLBACK_RGB)
            else:
                colors[rec.candidate_id] = family_color(rec.name)
    return colors


@dataclasses.dataclass(frozen=True)
class Layout:
    positions: list[tuple[float, float]]  # (x, y) center, one per slot, in manim scene units
    radius: float


def _grid_positions(n: int, *, width: float, height: float, center_y: float) -> Layout:
    if n <= 0:
        return Layout([], 0.3)
    aspect = width / height
    cols = max(1, min(n, math.ceil(math.sqrt(n * aspect))))
    rows = math.ceil(n / cols)
    cell_w = width / cols
    cell_h = height / rows
    radius = max(0.10, min(0.45, min(cell_w, cell_h) * 0.38))
    top = center_y + (rows - 1) * cell_h / 2
    positions: list[tuple[float, float]] = []
    for i in range(n):
        row, col = divmod(i, cols)
        row_count = min(cols, n - row * cols)
        row_left = -(row_count - 1) * cell_w / 2
        x = row_left + col * cell_w
        y = top - row * cell_h
        positions.append((x, y))
    return Layout(positions, radius)


def top_layout(n: int) -> Layout:
    """Where a generation sits at rest (also generation 0's initial layout).

    Manim's default frame spans y in [-4, 4]; `_grid_positions` keeps every
    circle (including its radius) strictly inside `center_y +/- height/2`
    (see its docstring), so `center_y=1.5, height=2.0` keeps the whole band
    within y in [0.5, 2.5] -- clear of the header/generation-counter text
    above (which sits around y in [2.6, 4]) at any population size.
    """
    return _grid_positions(n, width=13.0, height=2.0, center_y=1.5)


def bottom_layout(n: int) -> Layout:
    """Where the next generation's children are formed during a transition,
    before the whole group rises to become the new `top_layout`. Mirrors
    `top_layout` below the midline, leaving a y in [-0.5, 0.5] gap between
    the two bands for crossover/mutation connector lines to be visible in."""
    return _grid_positions(n, width=13.0, height=2.0, center_y=-1.5)


@dataclasses.dataclass(frozen=True)
class Transition:
    from_idx: int
    to_idx: int
    from_gen: int
    to_gen: int
    crossovers: list[tuple[int, int, int]]  # (parent_a_slot, parent_b_slot, child_slot) -- slots in `from`/`to`
    single_parent: list[tuple[int, int, str]]  # (parent_slot, child_slot, operator_applied)
    immigrants: list[int]  # child_slot, entered with no visible parent
    deaths: list[int]  # slot in `from` generation that produced no offspring


def build_transitions(generations: list[list[CandidateRecord]]) -> list[Transition]:
    transitions: list[Transition] = []
    for i in range(len(generations) - 1):
        cur, nxt = generations[i], generations[i + 1]
        slot_of = {rec.candidate_id: slot for slot, rec in enumerate(cur)}
        crossovers: list[tuple[int, int, int]] = []
        single_parent: list[tuple[int, int, str]] = []
        immigrants: list[int] = []
        reproduced: set[str] = set()

        for child_slot, rec in enumerate(nxt):
            pids = rec.parent_ids
            handled = False
            if rec.operator_applied == "crossover" and len(pids) == 2:
                a, b = slot_of.get(pids[0]), slot_of.get(pids[1])
                if a is not None:
                    reproduced.add(pids[0])
                if b is not None:
                    reproduced.add(pids[1])
                if a is not None and b is not None:
                    crossovers.append((a, b, child_slot))
                    handled = True
                elif a is not None or b is not None:
                    single_parent.append((a if a is not None else b, child_slot, rec.operator_applied))
                    handled = True
            elif pids:
                p = slot_of.get(pids[0])
                if p is not None:
                    reproduced.add(pids[0])
                    single_parent.append((p, child_slot, rec.operator_applied))
                    handled = True
            if not handled:
                # No visible parent in `cur`: a genuine immigrant, or a
                # crossover/mutation child whose recorded parent fell
                # outside a `start_gen`-sliced window. Either way, animate
                # it as a fresh arrival rather than skipping it.
                immigrants.append(child_slot)

        deaths = [slot for slot, rec in enumerate(cur) if rec.candidate_id not in reproduced]
        transitions.append(
            Transition(
                from_idx=i,
                to_idx=i + 1,
                from_gen=cur[0].generation,
                to_gen=nxt[0].generation,
                crossovers=crossovers,
                single_parent=single_parent,
                immigrants=immigrants,
                deaths=deaths,
            )
        )
    return transitions


@dataclasses.dataclass(frozen=True)
class Plan:
    run_id: str
    task_tier: str
    generations: list[list[CandidateRecord]]
    colors: dict[str, RGB]
    layouts: list[Layout]  # layouts[i] == top_layout(len(generations[i]))
    transitions: list[Transition]


def build_plan(path: str | Path, start_gen: int | None = None, end_gen: int | None = None) -> Plan:
    generations = load_generations(path, start_gen=start_gen, end_gen=end_gen)
    if not generations:
        raise ValueError(
            f"no records found in {path!r} for generation range "
            f"[{start_gen if start_gen is not None else 'start'}, {end_gen if end_gen is not None else 'end'}]"
        )
    first = generations[0][0]
    return Plan(
        run_id=first.run_id,
        task_tier=first.task_tier,
        generations=generations,
        colors=assign_colors(generations),
        layouts=[top_layout(len(gen)) for gen in generations],
        transitions=build_transitions(generations),
    )


def survival_stats(plan: Plan, gen_idx: int) -> tuple[float, float | None]:
    """`(max fitness in generations[gen_idx], min fitness among that
    generation's survivors)`.

    "Survivor" means a candidate that appears as a parent of something in
    `generations[gen_idx + 1]` -- i.e. the fitness value a candidate needed
    to clear to not be one of `transitions[gen_idx].deaths`. This loop's
    selection is tournament-based, not a hard cutoff, so this is the
    generation's REALIZED threshold (what a candidate needed this time),
    not a fixed rule that predicts the next one.

    The survivor threshold is `None` for the last loaded generation, which
    has no outgoing transition (nothing culls it within the loaded range).
    """
    gen = plan.generations[gen_idx]
    max_fitness = max(r.fitness for r in gen)
    if gen_idx >= len(plan.transitions):
        return max_fitness, None
    death_slots = set(plan.transitions[gen_idx].deaths)
    survivor_fitness = [r.fitness for slot, r in enumerate(gen) if slot not in death_slots]
    min_to_survive = min(survivor_fitness) if survivor_fitness else max_fitness
    return max_fitness, min_to_survive
