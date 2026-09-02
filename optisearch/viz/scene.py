"""Manim (Community Edition) scene that animates an optisearch run as a
population of little "person" figures living on an island.

Not invoked with `manim` directly -- run `scripts/render_run_animation.py`,
which sets the `OPTISEARCH_*` environment variables this module reads and
then shells out to `manim` itself. `manim`'s own CLI has no clean way to
forward extra arguments (which run file, which generation range, ...) to a
Scene, so environment variables are the simplest thing that works across
manim versions.

Each generation is a row of person-shaped figures standing on the island
("top" layout, see `viz/run_data.py`), one per candidate, colored by lineage
and labeled above its head with its fitness AND the mechanism that created
it (a code letter -- "C" crossover, "M" mutation, "E" elitism, "I"
immigrant, "LC"/"LI" their LLM-guided variants, "F" fallback clone; decoded
once by a legend shown during generation 0's reveal, then reinforced every
generation by the full-name counts in the bottom caption -- see
`run_data.MECHANISM_CODES`/`MECHANISM_LABELS`). Between generation `g` and
`g+1`, offspring are FORMED in a "bottom" staging row (still on the island)
before the whole row rises to become the new top row:

  - Crossover: copies of the two parent figures visibly walk together to
    the child's spot and merge into a newly grown child there.
  - Mutation/elite/fallback_clone: a faint line from the one parent to the
    child (kept understated on purpose -- this is the high-volume, routine
    case, and giving it the same visual weight as crossover buried the
    crossover events that are the whole point of watching this).
  - Immigrant: fades in from just outside the island (from whichever side
    -- left or right -- its slot is closer to), as if arriving from the sea.
  - Death: the least-fit figures that produced no offspring flash red, then
    sink and fade out before the new generation is revealed.

The generation-counter line also shows the population's max fitness and the
fitness a candidate needed to clear to not be culled this generation
(`run_data.survival_stats`).
"""

from __future__ import annotations

import os

from manim import (
    BLACK,
    DOWN,
    LEFT,
    RED,
    RIGHT,
    UP,
    WHITE,
    AnimationGroup,
    Circle,
    Ellipse,
    FadeIn,
    FadeOut,
    GrowFromCenter,
    LaggedStart,
    Line,
    Polygon,
    Rectangle,
    Scene,
    Succession,
    Text,
    Transform,
    VGroup,
    config,
)

from optisearch.viz.run_data import (
    MECHANISM_CODES,
    MECHANISM_LABELS,
    MECHANISM_ORDER,
    RGB,
    Plan,
    Transition,
    bottom_layout,
    build_plan,
    survival_stats,
)

_MAX_LABEL_FONT_SIZE = 24
_MIN_LABEL_FONT_SIZE = 10
_OCEAN_COLOR = "#1f6f9c"
_ISLAND_COLOR = "#dfc17e"
_ISLAND_EDGE_COLOR = "#b89a5c"


def _env(name: str) -> str | None:
    value = os.environ.get(name, "")
    return value or None


def _env_int(name: str) -> int | None:
    value = _env(name)
    return int(value) if value is not None else None


def _env_float(name: str, default: float) -> float:
    value = _env(name)
    return float(value) if value is not None else default


def _to_hex(rgb: RGB) -> str:
    r, g, b = (max(0.0, min(1.0, c)) for c in rgb)
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


def _make_person(color_hex: str, radius: float) -> VGroup:
    """A minimal "person" pictogram (circle head + trapezoid body), the
    same idea as a restroom-sign figure -- legible even at the small sizes
    a 30+ population needs. `radius` is the same per-slot size budget
    `run_data._grid_positions` already computes (so a person here takes
    about the same footprint a circle used to)."""
    head_r = radius * 0.42
    body_h = radius * 1.15
    top_w = radius * 0.7
    bottom_w = radius * 1.05
    body = Polygon(
        [-top_w / 2, body_h / 2, 0],
        [top_w / 2, body_h / 2, 0],
        [bottom_w / 2, -body_h / 2, 0],
        [-bottom_w / 2, -body_h / 2, 0],
        fill_color=color_hex,
        fill_opacity=1,
        stroke_color=WHITE,
        stroke_width=1,
    )
    head = Circle(radius=head_r, fill_color=color_hex, fill_opacity=1, stroke_color=WHITE, stroke_width=1)
    head.move_to(body.get_top() + UP * head_r * 0.85)
    return VGroup(body, head)


class EvolutionScene(Scene):
    def construct(self) -> None:
        run_file = _env("OPTISEARCH_RUN_FILE")
        if not run_file:
            raise RuntimeError(
                "OPTISEARCH_RUN_FILE is not set. Render this scene via "
                "`python scripts/render_run_animation.py <run.jsonl>`, not `manim` directly."
            )
        plan = build_plan(run_file, start_gen=_env_int("OPTISEARCH_START_GEN"), end_gen=_env_int("OPTISEARCH_END_GEN"))
        # A multiplier on the built-in per-phase baselines in `_phase_times`,
        # not a literal generation duration -- 2.5 (the CLI default) means
        # "use the baseline as computed", since those baselines already
        # scale with how many events/individuals are on screen. Floored well
        # above 0 so a very small value can't collapse animations to
        # effectively instantaneous.
        self._pace = max(0.3, _env_float("OPTISEARCH_SECONDS_PER_GEN", 2.5) / 2.5)
        self._render_plan(plan)

    # -- scenery --------------------------------------------------------------

    def _draw_scenery(self) -> None:
        ocean = Rectangle(
            width=config.frame_width + 1,
            height=config.frame_height + 1,
            fill_color=_OCEAN_COLOR,
            fill_opacity=1,
            stroke_width=0,
        )
        island = Ellipse(
            width=13.6,
            height=6.6,
            fill_color=_ISLAND_COLOR,
            fill_opacity=1,
            stroke_color=_ISLAND_EDGE_COLOR,
            stroke_width=3,
        )
        self.add(ocean, island)

    # -- generation 0 intro -----------------------------------------------

    def _gen_line_text(self, plan: Plan, gen_idx: int) -> str:
        # One line, not two -- `top_layout`'s clearance from the header was
        # sized for a two-line header stack (title + this line); adding a
        # separate third line for the fitness stats would eat into that
        # margin and push text into the top row of figures.
        max_fitness, min_to_survive = survival_stats(plan, gen_idx)
        gen_number = plan.generations[gen_idx][0].generation
        stats = (
            f"máx {max_fitness:.3f} | mín p/ sobreviver {min_to_survive:.3f}"
            if min_to_survive is not None
            else f"máx {max_fitness:.3f}"
        )
        return f"Geração {gen_number}   —   {stats}"

    def _legend_text(self, plan: Plan) -> str:
        used = {rec.mechanism for gen in plan.generations for rec in gen}
        parts = [f"{MECHANISM_CODES[m]} = {MECHANISM_LABELS[m]}" for m in MECHANISM_ORDER if m in used]
        return "   ".join(parts)

    def _render_plan(self, plan: Plan) -> None:
        self._draw_scenery()

        header = Text(f"{plan.task_tier}  |  run {plan.run_id}", font_size=24).to_edge(UP, buff=0.15)
        gen_label = Text(self._gen_line_text(plan, 0), font_size=26)
        gen_label.next_to(header, DOWN, buff=0.12)
        # A one-time decoder for the mechanism codes ("C", "M", "E", ...)
        # printed next to every figure's fitness -- shown only for generation
        # 0's reveal, not kept on screen the whole video, since the recurring
        # per-transition caption (`_event_counts_text`) already spells the
        # same names out in full every generation after this.
        legend = Text(self._legend_text(plan), font_size=18, color=BLACK).to_edge(DOWN, buff=0.2)
        self.play(FadeIn(header), FadeIn(gen_label), FadeIn(legend))

        circles, labels = self._build_row(plan, 0, plan.layouts[0].positions, plan.layouts[0].radius)
        self.play(
            LaggedStart(*[GrowFromCenter(c) for c in circles], lag_ratio=min(0.06, 1.0 / max(1, len(circles)))),
            FadeIn(VGroup(*labels)),
            run_time=self._pace * min(3.0, 0.6 + 0.03 * len(circles)),
        )
        self.wait(1.5)
        self.play(FadeOut(legend), run_time=0.5)

        for transition in plan.transitions:
            circles, labels = self._animate_transition(plan, transition, circles, labels)

            new_gen_label = Text(self._gen_line_text(plan, transition.to_idx), font_size=26).move_to(gen_label)
            self.play(Transform(gen_label, new_gen_label), run_time=0.4)
            self.wait(0.3)

        self.wait(1.0)

    # -- mobject construction -------------------------------------------------

    def _build_row(self, plan: Plan, gen_idx: int, positions: list[tuple[float, float]], radius: float):
        people, labels = [], []
        for slot, rec in enumerate(plan.generations[gen_idx]):
            hexcolor = _to_hex(plan.colors[rec.candidate_id])
            person = _make_person(hexcolor, radius)
            x, y = positions[slot]
            person.move_to([x, y, 0])
            font_size = max(_MIN_LABEL_FONT_SIZE, min(_MAX_LABEL_FONT_SIZE, int(radius * 34)))
            code = MECHANISM_CODES.get(rec.mechanism, "?")
            label = Text(f"{rec.fitness:.2f} {code}", font_size=font_size, color=BLACK)
            label.next_to(person, UP, buff=0.05)
            people.append(person)
            labels.append(label)
        return people, labels

    # -- one generation's worth of animation ----------------------------------

    def _event_counts_text(self, plan: Plan, t: Transition) -> str:
        """Full mechanism names (not the per-figure codes) and counts for
        this transition, e.g. "Crossover: 2   Mutação: 18   Elitismo: 2
        Imigrante: 6   Mortes: 4" -- only mechanisms that actually occurred
        this generation are listed."""
        counts: dict[str, int] = {}
        for _a, _b, child_slot in t.crossovers:
            mechanism = plan.generations[t.to_idx][child_slot].mechanism
            counts[mechanism] = counts.get(mechanism, 0) + 1
        for _parent, child_slot, operator in t.single_parent:
            counts[operator] = counts.get(operator, 0) + 1
        for child_slot in t.immigrants:
            mechanism = plan.generations[t.to_idx][child_slot].mechanism
            counts[mechanism] = counts.get(mechanism, 0) + 1
        parts = [f"{MECHANISM_LABELS[m]}: {counts[m]}" for m in MECHANISM_ORDER if counts.get(m)]
        if t.deaths:
            parts.append(f"Mortes: {len(t.deaths)}")
        return "   ".join(parts)

    def _phase_times(self, t: Transition, n_alive: int) -> tuple[float, float, float]:
        """Baselines scale with how much is actually happening in this
        transition (event count / population size), not a fixed constant --
        a fixed per-generation duration meant every event got a smaller and
        smaller sliver of screen time as population size grew, which is what
        made a 32-individual generation flash by unreadably fast. `self._pace`
        (from `OPTISEARCH_SECONDS_PER_GEN`) scales all three uniformly on
        top of that."""
        n_events = len(t.crossovers) + len(t.single_parent) + len(t.immigrants)
        form_time = self._pace * max(1.5, 0.15 * n_events)
        death_time = self._pace * max(0.8, 0.05 * n_alive)
        rise_time = self._pace * max(0.8, 0.04 * n_alive)
        return form_time, death_time, rise_time

    def _animate_transition(self, plan: Plan, t: Transition, people: list, labels: list):
        # `people`/`labels` are already sitting at `plan.layouts[t.from_idx]`'s
        # positions (from the previous call's "rise" step, or from the
        # generation-0 intro) -- reuse those coordinates directly rather than
        # querying `.get_center()` on the mobjects.
        old_positions = plan.layouts[t.from_idx].positions
        bottom = bottom_layout(len(plan.generations[t.to_idx]))
        # Built at their FINAL (bottom-row) position/size/opacity already --
        # `GrowFromCenter`/`FadeIn` synthesize their own "not yet visible"
        # start state from that when `self.play` runs, so nothing needs to
        # be pre-hidden or pre-added to the scene here.
        new_people, new_labels = self._build_row(plan, t.to_idx, bottom.positions, bottom.radius)

        form_time, death_time, rise_time = self._phase_times(t, len(people))

        def line_to(p_pos, c_pos, color, width, opacity):
            return Line(
                [p_pos[0], p_pos[1], 0], [c_pos[0], c_pos[1], 0], stroke_color=color, stroke_width=width, stroke_opacity=opacity
            )

        formation_anims = []

        # Crossover is the headline event the animation is built to show:
        # copies of both parent figures visibly walk together to the
        # child's spot and merge into the newly grown child there.
        for a_slot, b_slot, child_slot in t.crossovers:
            child, label = new_people[child_slot], new_labels[child_slot]
            cx, cy = bottom.positions[child_slot]
            child_pos = [cx, cy, 0]
            parent_a_copy = people[a_slot].copy()
            parent_b_copy = people[b_slot].copy()
            converge = AnimationGroup(
                parent_a_copy.animate.move_to(child_pos).scale(0.8),
                parent_b_copy.animate.move_to(child_pos).scale(0.8),
            )
            merge = AnimationGroup(
                FadeOut(parent_a_copy, scale=0.4),
                FadeOut(parent_b_copy, scale=0.4),
                GrowFromCenter(child),
                FadeIn(label),
            )
            formation_anims.append(Succession(converge, merge))

        # Mutation/elite/fallback_clone: the routine, high-volume case --
        # a thin, faint line on purpose, so it doesn't visually compete with
        # crossover/immigrants/deaths.
        for parent_slot, child_slot, _operator in t.single_parent:
            child, label = new_people[child_slot], new_labels[child_slot]
            formation_anims.append(
                AnimationGroup(
                    FadeIn(line_to(old_positions[parent_slot], bottom.positions[child_slot], WHITE, 1, 0.3)),
                    GrowFromCenter(child),
                    FadeIn(label),
                )
            )

        for child_slot in t.immigrants:
            child, label = new_people[child_slot], new_labels[child_slot]
            # Arrives from whichever side of the island (left/right) its
            # slot is closer to, "from the sea" -- `shift=` (not a separate
            # `.animate.move_to`) so a single Transform interpolates
            # position and opacity together; stacking `FadeIn(child)` with
            # `child.animate.move_to(...)` in the same AnimationGroup would
            # have BOTH animations replay `child`'s full start/end state
            # every frame, and the plain `.animate` one (whose own
            # start/end opacity are both 1) would clobber FadeIn's opacity
            # ramp back to fully opaque immediately.
            slot_x = bottom.positions[child_slot][0]
            from_outside = RIGHT * 4 if slot_x <= 0 else LEFT * 4
            formation_anims.append(
                AnimationGroup(
                    FadeIn(child, shift=from_outside),
                    FadeIn(label, shift=from_outside),
                )
            )

        caption = Text(self._event_counts_text(plan, t), font_size=20, color=BLACK).to_edge(DOWN, buff=0.2)

        if formation_anims:
            self.play(
                LaggedStart(*formation_anims, lag_ratio=min(0.5, 3.0 / max(1, len(formation_anims)))),
                FadeIn(caption),
                run_time=form_time,
            )
        else:
            self.play(FadeIn(caption), run_time=min(0.5, form_time))
        # `line_to(...)`/parent-copy mobjects were only ever handed to
        # `FadeIn`/`.animate`/`Succession` inline (never bound to a name
        # outside this loop) -- `self.play` already added and (for the
        # `FadeOut`-ed copies) removed them, so just sweep out any stray
        # `Line`s left over rather than tracking every reference.
        self.remove(*[m for m in self.mobjects if isinstance(m, Line)])

        # Death: the figures that produced no offspring flash red, then
        # sink (shift down while shrinking) and fade -- distinct from the
        # rest of the old generation, which just fades out calmly once its
        # children exist.
        death_slots = set(t.deaths)
        if death_slots:
            self.play(
                AnimationGroup(*[people[s].animate.set_fill(RED, opacity=0.9).set_stroke(RED) for s in death_slots]),
                run_time=min(1.0, death_time * 0.4),
            )
        fade_anims = []
        for slot in range(len(people)):
            if slot in death_slots:
                fade_anims.append(FadeOut(people[slot], shift=DOWN * 0.6, scale=0.2))
            else:
                fade_anims.append(FadeOut(people[slot]))
            fade_anims.append(FadeOut(labels[slot]))
        if fade_anims:
            self.play(AnimationGroup(*fade_anims), run_time=max(0.4, death_time * 0.6))
        self.remove(*people, *labels)

        top = plan.layouts[t.to_idx]
        # `bottom.radius == top.radius` always (`_grid_positions` derives
        # radius from population size alone, and both layouts share it for
        # this generation) -- so every person/label pair keeps the exact
        # size/offset it was built with, and only needs to translate: the
        # label-above-head vertical offset is the same for every slot in a
        # row, so measure it once from slot 0 instead of re-deriving it
        # per slot.
        label_offset_y = float(new_labels[0].get_center()[1] - new_people[0].get_center()[1])
        rise_anims = []
        for slot, (person, label) in enumerate(zip(new_people, new_labels)):
            x, y = top.positions[slot]
            rise_anims.append(person.animate.move_to([x, y, 0]))
            rise_anims.append(label.animate.move_to([x, y + label_offset_y, 0]))
        self.play(AnimationGroup(*rise_anims, FadeOut(caption)), run_time=rise_time)

        return new_people, new_labels
