"""Synthetic dataset generator for Scenesmith.

Emits (natural-language description, Manim CE code) candidate pairs across 12
scene families, all conforming to one house style. Candidates are NOT trusted:
every one must pass data/verify.py (an actual `manim -ql` render) before it can
enter the training set.

Zero dependencies beyond the stdlib. Deterministic under --seed.

Usage:
    python3 data/generate.py --per-family 48 --seed 11 --out data/out/candidates.jsonl
    python3 data/generate.py --per-family 1 --seed 99 --out data/out/smoke.jsonl
"""

import argparse
import json
import random
from pathlib import Path

# ----------------------------------------------------------------------------
# House style prelude — identical in every example, so the model learns it as
# an unconditional habit. GitHub-dark palette, Menlo, no LaTeX anywhere.
# ----------------------------------------------------------------------------

PRELUDE = '''\
from manim import *

BG = "#0e1116"
INK = "#e6edf3"
MUTED = "#8b949e"
ACCENT = "#58a6ff"
GOOD = "#3fb950"
WARN = "#d29922"
BAD = "#f85149"
FONT = "Menlo"
config.background_color = BG
'''

CELL_HELPER = '''

def cell(value, color=INK):
    box = Square(side_length=0.85, stroke_color=MUTED, stroke_width=2,
                 fill_color=BG, fill_opacity=1.0)
    label = Text(str(value), font=FONT, font_size=26, color=color)
    label.move_to(box.get_center())
    return VGroup(box, label)
'''


def sub(template, **slots):
    """Fill @NAME@ tokens in a code template. No brace escaping headaches."""
    out = template
    for k, v in slots.items():
        out = out.replace(f"@{k}@", str(v))
    assert "@" not in out, f"unfilled slot in template: {out[out.index('@'):out.index('@') + 40]!r}"
    return out


def sorted_unique(rng, n, lo=1, hi=99):
    return sorted(rng.sample(range(lo, hi), n))


# ----------------------------------------------------------------------------
# Family 1: binary search
# ----------------------------------------------------------------------------

BINARY_SEARCH_CODE = PRELUDE + CELL_HELPER + '''

class BinarySearchScene(Scene):
    def construct(self):
        values = @VALUES@
        target = @TARGET@

        # layout: title, target, the array, index labels
        title = Text("Binary Search", font=FONT, font_size=40, color=INK).to_edge(UP)
        goal = Text(f"target = {target}", font=FONT, font_size=28, color=ACCENT)
        goal.next_to(title, DOWN, buff=0.35)
        cells = VGroup(*[cell(v) for v in values]).arrange(RIGHT, buff=0.15)
        cells.move_to(ORIGIN)
        indices = VGroup(*[
            Text(str(i), font=FONT, font_size=18, color=MUTED).next_to(cells[i], DOWN, buff=0.18)
            for i in range(len(values))
        ])

        self.add_subcaption("A sorted array and a target to find.", duration=2)
        self.play(Write(title), FadeIn(goal))
        self.play(LaggedStart(*[FadeIn(c, shift=0.3 * UP) for c in cells], lag_ratio=0.08),
                  FadeIn(indices))
        self.wait(0.4)

        status = Text(f"lo = 0   hi = {len(values) - 1}", font=FONT, font_size=24, color=MUTED)
        status.to_edge(DOWN, buff=0.9)
        self.play(FadeIn(status))

        # search loop: probe the middle, discard half each round
        lo, hi = 0, len(values) - 1
        found = None
        while lo <= hi:
            mid = (lo + hi) // 2
            probe = SurroundingRectangle(cells[mid], color=WARN, buff=0.08, corner_radius=0.05)
            self.add_subcaption(f"Probe the middle: index {mid}.", duration=1.5)
            self.play(Create(probe), run_time=0.4)
            if values[mid] == target:
                found = mid
                self.play(probe.animate.set_color(GOOD),
                          cells[mid][1].animate.set_color(GOOD), run_time=0.5)
                self.play(Flash(cells[mid], color=GOOD, flash_radius=0.7))
                self.add_subcaption(f"Found {target} at index {mid}.", duration=2)
                break
            if values[mid] < target:
                dropped = cells[lo:mid + 1]
                lo = mid + 1
            else:
                dropped = cells[mid:hi + 1]
                hi = mid - 1
            new_status = Text(f"lo = {lo}   hi = {hi}", font=FONT, font_size=24, color=MUTED)
            new_status.to_edge(DOWN, buff=0.9)
            self.add_subcaption("Discard the half that cannot hold the target.", duration=1.5)
            self.play(dropped.animate.set_opacity(0.2), FadeOut(probe),
                      ReplacementTransform(status, new_status), run_time=0.6)
            status = new_status
            self.wait(0.3)

        if found is None:
            verdict = Text(f"{target} is not in the array", font=FONT, font_size=26, color=BAD)
            verdict.to_edge(DOWN, buff=0.9)
            self.add_subcaption("The range is empty: the target is absent.", duration=2)
            self.play(ReplacementTransform(status, verdict))

        self.wait(1)
        self.play(*[FadeOut(m) for m in self.mobjects])
'''


def gen_binary_search(rng):
    n = rng.randint(7, 12)
    values = sorted_unique(rng, n)
    present = rng.random() < 0.65
    target = rng.choice(values) if present else rng.choice(
        [v for v in range(1, 99) if v not in values])
    code = sub(BINARY_SEARCH_CODE, VALUES=values, TARGET=target)
    desc = rng.choice([
        f"Animate binary search looking for {target} in the sorted array {values}.",
        f"Show binary search narrowing down on {target} in {values}.",
        f"Make a Manim scene of binary search on {values} with target {target}.",
        f"Visualize how binary search probes the middle and discards half the array each step. Use the array {values} and search for {target}.",
        f"binary search on a sorted array, target {'present' if present else 'missing'} — array {values}, target {target}",
        f"Animate binary search over a sorted array of {n} numbers searching for a {'value it contains' if present else 'value that is not there'}. Array: {values}, target: {target}.",
    ])
    return desc, code


# ----------------------------------------------------------------------------
# Family 2: two pointers, pair sum in sorted array
# ----------------------------------------------------------------------------

TWO_POINTERS_CODE = PRELUDE + CELL_HELPER + '''

class TwoPointersPairSum(Scene):
    def construct(self):
        values = @VALUES@
        target = @TARGET@

        title = Text("Two Pointers: Pair Sum", font=FONT, font_size=38, color=INK).to_edge(UP)
        goal = Text(f"find a + b = {target}", font=FONT, font_size=26, color=ACCENT)
        goal.next_to(title, DOWN, buff=0.3)
        cells = VGroup(*[cell(v) for v in values]).arrange(RIGHT, buff=0.15).move_to(ORIGIN)

        self.add_subcaption("Two pointers start at the ends of a sorted array.", duration=2)
        self.play(Write(title), FadeIn(goal))
        self.play(LaggedStart(*[FadeIn(c, shift=0.3 * UP) for c in cells], lag_ratio=0.08))

        left, right = 0, len(values) - 1
        lp = Text("L", font=FONT, font_size=24, color=ACCENT).next_to(cells[left], DOWN, buff=0.25)
        rp = Text("R", font=FONT, font_size=24, color=WARN).next_to(cells[right], DOWN, buff=0.25)
        total = Text(f"sum = {values[left] + values[right]}", font=FONT, font_size=26, color=MUTED)
        total.to_edge(DOWN, buff=0.9)
        self.play(FadeIn(lp), FadeIn(rp), FadeIn(total))
        self.wait(0.3)

        hit = None
        while left < right:
            s = values[left] + values[right]
            if s == target:
                hit = (left, right)
                self.add_subcaption(f"{values[left]} + {values[right]} hits the target.", duration=2)
                self.play(cells[left][1].animate.set_color(GOOD),
                          cells[right][1].animate.set_color(GOOD),
                          total.animate.set_color(GOOD))
                self.play(Flash(cells[left], color=GOOD, flash_radius=0.7),
                          Flash(cells[right], color=GOOD, flash_radius=0.7))
                break
            if s < target:
                self.add_subcaption(f"{s} is too small: move the left pointer right.", duration=1.5)
                self.play(cells[left].animate.set_opacity(0.2), run_time=0.3)
                left += 1
                move = lp.animate.next_to(cells[left], DOWN, buff=0.25)
            else:
                self.add_subcaption(f"{s} is too big: move the right pointer left.", duration=1.5)
                self.play(cells[right].animate.set_opacity(0.2), run_time=0.3)
                right -= 1
                move = rp.animate.next_to(cells[right], DOWN, buff=0.25)
            new_total = Text(f"sum = {values[left] + values[right]}", font=FONT,
                             font_size=26, color=MUTED).to_edge(DOWN, buff=0.9)
            self.play(move, ReplacementTransform(total, new_total), run_time=0.5)
            total = new_total

        if hit is None:
            verdict = Text("no pair reaches the target", font=FONT, font_size=26, color=BAD)
            verdict.to_edge(DOWN, buff=0.9)
            self.add_subcaption("The pointers met: no pair works.", duration=2)
            self.play(ReplacementTransform(total, verdict))

        self.wait(1)
        self.play(*[FadeOut(m) for m in self.mobjects])
'''


def gen_two_pointers(rng):
    n = rng.randint(7, 10)
    values = sorted_unique(rng, n, 1, 60)
    present = rng.random() < 0.7
    if present:
        i = rng.randrange(0, n - 1)
        j = rng.randrange(i + 1, n)
        target = values[i] + values[j]
    else:
        sums = {a + b for ii, a in enumerate(values) for b in values[ii + 1:]}
        target = rng.choice([t for t in range(3, 120) if t not in sums])
    code = sub(TWO_POINTERS_CODE, VALUES=values, TARGET=target)
    desc = rng.choice([
        f"Animate the two-pointer technique finding two numbers that sum to {target} in the sorted array {values}.",
        f"Show two pointers converging from both ends of {values} to find a pair summing to {target}.",
        f"Visualize the classic two-pointer pair-sum walk on a sorted array. Array {values}, target sum {target}.",
        f"two pointers pair sum, array {values}, target {target}",
        f"Make an animation of searching {values} for two values adding up to {target} using left and right pointers.",
    ])
    return desc, code


# ----------------------------------------------------------------------------
# Family 3: sliding window, max sum of size k
# ----------------------------------------------------------------------------

SLIDING_WINDOW_CODE = PRELUDE + CELL_HELPER + '''

class SlidingWindowMaxSum(Scene):
    def construct(self):
        values = @VALUES@
        k = @K@

        title = Text("Sliding Window", font=FONT, font_size=40, color=INK).to_edge(UP)
        goal = Text(f"max sum of any {k} adjacent values", font=FONT, font_size=24, color=ACCENT)
        goal.next_to(title, DOWN, buff=0.3)
        cells = VGroup(*[cell(v) for v in values]).arrange(RIGHT, buff=0.15).move_to(ORIGIN)

        self.add_subcaption(f"Slide a window of width {k} across the array.", duration=2)
        self.play(Write(title), FadeIn(goal))
        self.play(LaggedStart(*[FadeIn(c, shift=0.3 * UP) for c in cells], lag_ratio=0.08))

        window_sum = sum(values[:k])
        best = window_sum
        best_at = 0
        window = SurroundingRectangle(VGroup(*cells[0:k]), color=ACCENT, buff=0.1,
                                      corner_radius=0.06)
        readout = Text(f"sum = {window_sum}   best = {best}", font=FONT, font_size=26, color=MUTED)
        readout.to_edge(DOWN, buff=0.9)
        self.play(Create(window), FadeIn(readout))
        self.wait(0.4)

        # slide: drop the left element, take the next right one
        for i in range(1, len(values) - k + 1):
            window_sum += values[i + k - 1] - values[i - 1]
            if window_sum > best:
                best = window_sum
                best_at = i
            new_window = SurroundingRectangle(VGroup(*cells[i:i + k]), color=ACCENT, buff=0.1,
                                              corner_radius=0.06)
            new_readout = Text(f"sum = {window_sum}   best = {best}", font=FONT,
                               font_size=26, color=MUTED).to_edge(DOWN, buff=0.9)
            self.add_subcaption(f"Drop {values[i - 1]}, take {values[i + k - 1]}.", duration=1.2)
            self.play(Transform(window, new_window),
                      ReplacementTransform(readout, new_readout), run_time=0.5)
            readout = new_readout
            self.wait(0.2)

        winner = SurroundingRectangle(VGroup(*cells[best_at:best_at + k]), color=GOOD, buff=0.1,
                                      corner_radius=0.06)
        self.add_subcaption(f"The best window sums to {best}.", duration=2)
        self.play(Transform(window, winner),
                  *[cells[j][1].animate.set_color(GOOD) for j in range(best_at, best_at + k)])
        self.wait(1)
        self.play(*[FadeOut(m) for m in self.mobjects])
'''


def gen_sliding_window(rng):
    n = rng.randint(8, 10)
    values = [rng.randint(1, 9) for _ in range(n)]
    k = rng.choice([3, 4])
    code = sub(SLIDING_WINDOW_CODE, VALUES=values, K=k)
    desc = rng.choice([
        f"Animate a sliding window of size {k} finding the maximum-sum window in {values}.",
        f"Show the sliding-window technique on {values}: keep a running sum of {k} adjacent elements and track the best.",
        f"Visualize max sum of {k} consecutive elements in {values} using a sliding window.",
        f"sliding window max sum, k={k}, array {values}",
        f"Make a Manim animation of the fixed-size sliding window pattern. Window size {k}, array {values}.",
    ])
    return desc, code


# ----------------------------------------------------------------------------
# Family 4: bubble sort
# ----------------------------------------------------------------------------

BUBBLE_SORT_CODE = PRELUDE + CELL_HELPER + '''

class BubbleSortScene(Scene):
    def construct(self):
        values = @VALUES@
        n = len(values)

        title = Text("Bubble Sort", font=FONT, font_size=40, color=INK).to_edge(UP)
        items = [cell(v) for v in values]
        layout = VGroup(*items).arrange(RIGHT, buff=0.18).move_to(ORIGIN)
        slots = [c.get_center().copy() for c in items]

        self.add_subcaption("Repeatedly swap neighbours that are out of order.", duration=2.5)
        self.play(Write(title))
        self.play(LaggedStart(*[FadeIn(c, shift=0.3 * UP) for c in items], lag_ratio=0.08))
        self.wait(0.3)

        a = list(values)
        first_swap_explained = False
        for end in range(n - 1, 0, -1):
            for j in range(end):
                self.play(items[j][0].animate.set_stroke(WARN, width=3),
                          items[j + 1][0].animate.set_stroke(WARN, width=3), run_time=0.2)
                if a[j] > a[j + 1]:
                    if not first_swap_explained:
                        self.add_subcaption(f"{a[j]} > {a[j + 1]}, so they swap.", duration=1.5)
                        first_swap_explained = True
                    self.play(items[j].animate(path_arc=-PI / 2).move_to(slots[j + 1]),
                              items[j + 1].animate(path_arc=-PI / 2).move_to(slots[j]),
                              run_time=0.35)
                    a[j], a[j + 1] = a[j + 1], a[j]
                    items[j], items[j + 1] = items[j + 1], items[j]
                self.play(items[j][0].animate.set_stroke(MUTED, width=2),
                          items[j + 1][0].animate.set_stroke(MUTED, width=2), run_time=0.15)
            self.add_subcaption(f"{a[end]} has bubbled into its final place.", duration=1.2)
            self.play(items[end][1].animate.set_color(GOOD), run_time=0.3)
        self.play(items[0][1].animate.set_color(GOOD), run_time=0.3)

        done = Text("sorted", font=FONT, font_size=28, color=GOOD).to_edge(DOWN, buff=0.9)
        self.add_subcaption("Every pass locks the largest remaining value in place.", duration=2)
        self.play(FadeIn(done))
        self.wait(1)
        self.play(*[FadeOut(m) for m in self.mobjects])
'''


def gen_bubble_sort(rng):
    n = rng.choice([5, 5, 6])
    values = rng.sample(range(1, 50), n)
    if rng.random() < 0.3:  # nearly-sorted variant keeps the scene shorter
        values = sorted(values)
        i = rng.randrange(n - 1)
        values[i], values[i + 1] = values[i + 1], values[i]
    code = sub(BUBBLE_SORT_CODE, VALUES=values)
    desc = rng.choice([
        f"Animate bubble sort fully sorting the array {values}.",
        f"Show bubble sort on {values}, highlighting each comparison and swap.",
        f"Visualize how bubble sort pushes the largest element to the end on each pass. Array: {values}.",
        f"bubble sort animation, array {values}",
        f"Make a Manim video of bubble sort sorting {values} step by step.",
    ])
    return desc, code


# ----------------------------------------------------------------------------
# Family 5: stack — balanced parentheses
# ----------------------------------------------------------------------------

STACK_PARENS_CODE = PRELUDE + '''

def glyph(ch, color=INK):
    box = RoundedRectangle(corner_radius=0.08, width=0.7, height=0.7,
                           stroke_color=MUTED, stroke_width=2, fill_color=BG, fill_opacity=1.0)
    label = Text(ch, font=FONT, font_size=28, color=color)
    label.move_to(box.get_center())
    return VGroup(box, label)


class BalancedParentheses(Scene):
    def construct(self):
        s = "@STRING@"
        pairs = {")": "(", "]": "[", "}": "{"}

        title = Text("Balanced Brackets?", font=FONT, font_size=38, color=INK).to_edge(UP)
        chars = VGroup(*[glyph(ch) for ch in s]).arrange(RIGHT, buff=0.12)
        chars.next_to(title, DOWN, buff=0.7)
        base = Text("stack", font=FONT, font_size=20, color=MUTED)
        base.move_to(DOWN * 2.6 + LEFT * 4.5)

        self.add_subcaption("Scan the string, pushing openers and popping on closers.", duration=2.5)
        self.play(Write(title))
        self.play(LaggedStart(*[FadeIn(c, shift=0.2 * UP) for c in chars], lag_ratio=0.06),
                  FadeIn(base))

        stack = []
        ok = True
        for i, ch in enumerate(s):
            pointer = SurroundingRectangle(chars[i], color=WARN, buff=0.06, corner_radius=0.05)
            self.play(Create(pointer), run_time=0.3)
            if ch in pairs:
                if stack and stack[-1][0] == pairs[ch]:
                    _, top = stack.pop()
                    self.add_subcaption(f"'{ch}' matches the top: pop.", duration=1.2)
                    self.play(top.animate.set_opacity(0.0), run_time=0.35)
                    self.remove(top)
                else:
                    ok = False
                    self.add_subcaption(f"'{ch}' has nothing to match: unbalanced.", duration=2)
                    self.play(chars[i][1].animate.set_color(BAD),
                              Flash(chars[i], color=BAD, flash_radius=0.6))
                    self.play(FadeOut(pointer), run_time=0.2)
                    break
            else:
                copy = glyph(ch, color=ACCENT)
                if stack:
                    copy.next_to(stack[-1][1], UP, buff=0.1)
                else:
                    copy.next_to(base, UP, buff=0.15)
                stack.append((ch, copy))
                self.add_subcaption(f"Push '{ch}'.", duration=1)
                self.play(FadeIn(copy, shift=0.3 * DOWN), run_time=0.35)
            self.play(FadeOut(pointer), run_time=0.2)

        if ok and stack:
            ok = False
            self.add_subcaption("The stack is not empty at the end: unbalanced.", duration=2)
            self.play(*[item[1].animate.set_color(BAD) for item in stack])
        verdict_text = "balanced" if ok else "not balanced"
        verdict = Text(verdict_text, font=FONT, font_size=32, color=GOOD if ok else BAD)
        verdict.to_edge(DOWN, buff=0.6).shift(RIGHT * 3)
        if ok:
            self.add_subcaption("Every bracket found its partner: balanced.", duration=2)
        self.play(Write(verdict))
        self.wait(1)
        self.play(*[FadeOut(m) for m in self.mobjects])
'''


def gen_stack_parens(rng):
    openers = "([{"
    closers = {"(": ")", "[": "]", "{": "}"}
    # build a balanced string, then maybe break it
    s, stack = [], []
    while len(s) < rng.randint(6, 10):
        if stack and (len(stack) >= 3 or rng.random() < 0.5):
            s.append(closers[stack.pop()])
        else:
            ch = rng.choice(openers)
            stack.append(ch)
            s.append(ch)
    while stack:
        s.append(closers[stack.pop()])
    s = "".join(s)
    balanced = rng.random() < 0.55
    if not balanced:
        kind = rng.random()
        if kind < 0.4:
            s = s[:-1]                      # leftover opener
        elif kind < 0.8:
            i = rng.randrange(len(s))       # corrupt one char
            s = s[:i] + rng.choice(")]}") + s[i + 1:]
        else:
            s = s[1:]                       # orphan closer
    code = sub(STACK_PARENS_CODE, STRING=s)
    desc = rng.choice([
        f'Animate a stack checking whether the bracket string "{s}" is balanced.',
        f'Show the classic valid-parentheses stack algorithm running on "{s}".',
        f'Visualize push/pop on a stack while scanning "{s}" for balanced brackets.',
        f'balanced parentheses check with a stack, input "{s}"',
        f'Make a Manim scene that scans "{s}" and uses a stack to decide if the brackets are balanced.',
    ])
    return desc, code


# ----------------------------------------------------------------------------
# Family 6: BFS flood on a grid
# ----------------------------------------------------------------------------

BFS_GRID_CODE = PRELUDE + '''
from collections import deque


class BFSGridScene(Scene):
    def construct(self):
        ROWS, COLS = @ROWS@, @COLS@
        walls = @WALLS@
        start = @START@
        size = 0.78

        title = Text("Breadth-First Search", font=FONT, font_size=38, color=INK).to_edge(UP)
        squares = {}
        grid = VGroup()
        for r in range(ROWS):
            for c in range(COLS):
                sq = Square(side_length=size, stroke_color=MUTED, stroke_width=2,
                            fill_color="#21262d" if (r, c) in walls else BG, fill_opacity=1.0)
                sq.move_to(RIGHT * (c * size) + DOWN * (r * size))
                squares[(r, c)] = sq
                grid.add(sq)
        grid.move_to(ORIGIN).shift(0.4 * DOWN)

        self.add_subcaption("BFS explores a grid one ring of distance at a time.", duration=2.5)
        self.play(Write(title))
        self.play(FadeIn(grid))

        # BFS, collecting cells layer by layer
        dist = {start: 0}
        frontier = deque([start])
        layers = [[start]]
        while frontier:
            nxt = []
            for _ in range(len(frontier)):
                r, c = frontier.popleft()
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < ROWS and 0 <= nc < COLS \\
                            and (nr, nc) not in walls and (nr, nc) not in dist:
                        dist[(nr, nc)] = dist[(r, c)] + 1
                        nxt.append((nr, nc))
                        frontier.append((nr, nc))
            if nxt:
                layers.append(nxt)

        start_sq = squares[start]
        self.add_subcaption("Distance 0: the start cell.", duration=1.2)
        self.play(start_sq.animate.set_fill(ACCENT, opacity=0.9), run_time=0.4)
        zero = Text("0", font=FONT, font_size=22, color=BG).move_to(start_sq.get_center())
        self.add(zero)

        far = max(len(layers) - 1, 1)
        for d, layer in enumerate(layers[1:], start=1):
            tint = ManimColor(ACCENT).interpolate(ManimColor(GOOD), d / far)
            anims, labels = [], []
            for rc in layer:
                anims.append(squares[rc].animate.set_fill(tint, opacity=0.9))
                labels.append(Text(str(d), font=FONT, font_size=22, color=BG)
                              .move_to(squares[rc].get_center()))
            self.add_subcaption(f"Distance {d}: every cell {d} steps from the start.",
                                duration=1.2)
            self.play(LaggedStart(*anims, lag_ratio=0.05), run_time=0.7)
            self.add(*labels)
            self.wait(0.15)

        self.add_subcaption("Each cell is labelled with its shortest distance.", duration=2.5)
        self.wait(1.2)
        self.play(*[FadeOut(m) for m in self.mobjects])
'''


def gen_bfs_grid(rng):
    rows = rng.choice([4, 4, 5])
    cols = rng.choice([6, 7])
    n_walls = rng.randint(3, 6)
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    walls = set(rng.sample(cells, n_walls))
    open_cells = [rc for rc in cells if rc not in walls]
    start = rng.choice(open_cells)
    code = sub(BFS_GRID_CODE, ROWS=rows, COLS=cols, WALLS=walls or "set()", START=start)
    desc = rng.choice([
        f"Animate breadth-first search flooding a {rows}x{cols} grid from cell {start}, with walls at {sorted(walls)}.",
        f"Show BFS expanding ring by ring on a {rows}x{cols} grid. Start at {start}; walls block {sorted(walls)}.",
        f"Visualize BFS shortest distances spreading across a {rows}x{cols} grid from {start}.",
        f"bfs wavefront on a grid, {rows} rows {cols} cols, start {start}, walls {sorted(walls)}",
        f"Make a Manim animation of breadth-first search on a {rows}x{cols} grid maze starting at {start}.",
    ])
    return desc, code


# ----------------------------------------------------------------------------
# Family 7: linked list reversal
# ----------------------------------------------------------------------------

LINKED_LIST_CODE = PRELUDE + '''

def node(value):
    ring = Circle(radius=0.42, stroke_color=MUTED, stroke_width=2,
                  fill_color=BG, fill_opacity=1.0)
    num = Text(str(value), font=FONT, font_size=26, color=INK)
    num.move_to(ring.get_center())
    return VGroup(ring, num)


def link(src, dst):
    return Arrow(src.get_right(), dst.get_left(), buff=0.08, stroke_width=3,
                 color=ACCENT, max_tip_length_to_length_ratio=0.18)


def rlink(src, dst):
    return Arrow(src.get_left(), dst.get_right(), buff=0.08, stroke_width=3,
                 color=GOOD, max_tip_length_to_length_ratio=0.18)


class ReverseLinkedList(Scene):
    def construct(self):
        values = @VALUES@
        n = len(values)

        title = Text("Reverse a Linked List", font=FONT, font_size=38, color=INK).to_edge(UP)
        nodes = VGroup(*[node(v) for v in values]).arrange(RIGHT, buff=1.0).move_to(ORIGIN)
        arrows = [link(nodes[i], nodes[i + 1]) for i in range(n - 1)]
        null = Text("None", font=FONT, font_size=22, color=MUTED)
        null.next_to(nodes[n - 1], RIGHT, buff=0.9)
        tail_arrow = Arrow(nodes[n - 1].get_right(), null.get_left(), buff=0.08,
                           stroke_width=3, color=ACCENT, max_tip_length_to_length_ratio=0.18)

        self.add_subcaption("Reverse the list by flipping one pointer at a time.", duration=2.5)
        self.play(Write(title))
        self.play(LaggedStart(*[FadeIn(m, shift=0.3 * UP) for m in nodes], lag_ratio=0.1))
        self.play(*[GrowArrow(a) for a in arrows], GrowArrow(tail_arrow), FadeIn(null))

        prev_label = Text("prev", font=FONT, font_size=20, color=MUTED)
        curr_label = Text("curr", font=FONT, font_size=20, color=WARN)
        curr_label.next_to(nodes[0], DOWN, buff=0.3)
        none_left = Text("None", font=FONT, font_size=22, color=MUTED)
        none_left.next_to(nodes[0], LEFT, buff=0.9)
        prev_label.next_to(none_left, DOWN, buff=0.3)
        self.play(FadeIn(prev_label), FadeIn(curr_label), FadeIn(none_left))
        self.wait(0.3)

        # flip each arrow: curr.next goes from forward to backward
        self.add_subcaption("The first node now points to None: it becomes the tail.",
                            duration=2)
        flipped0 = Arrow(nodes[0].get_left(), none_left.get_right(), buff=0.08,
                         stroke_width=3, color=GOOD, max_tip_length_to_length_ratio=0.18)
        self.play(GrowArrow(flipped0), run_time=0.6)
        for i in range(1, n):
            self.add_subcaption(f"Flip the pointer of node {values[i]}.", duration=1.3)
            self.play(prev_label.animate.next_to(nodes[i - 1], DOWN, buff=0.3),
                      curr_label.animate.next_to(nodes[i], DOWN, buff=0.3), run_time=0.4)
            old = arrows[i - 1]
            new = rlink(nodes[i], nodes[i - 1])
            self.play(FadeOut(old), GrowArrow(new), run_time=0.5)

        self.add_subcaption("Every pointer is reversed: the old tail is the new head.",
                            duration=2.5)
        self.play(FadeOut(tail_arrow), null.animate.set_opacity(0.4),
                  nodes[n - 1][0].animate.set_stroke(GOOD, width=3))
        head = Text("head", font=FONT, font_size=20, color=GOOD)
        head.next_to(nodes[n - 1], UP, buff=0.3)
        self.play(FadeIn(head))
        self.wait(1)
        self.play(*[FadeOut(m) for m in self.mobjects])
'''


def gen_linked_list(rng):
    n = rng.randint(4, 5)
    values = rng.sample(range(1, 60), n)
    code = sub(LINKED_LIST_CODE, VALUES=values)
    desc = rng.choice([
        f"Animate reversing a singly linked list with nodes {values}, flipping one pointer at a time.",
        f"Show the iterative linked-list reversal on {values} with prev and curr pointers.",
        f"Visualize how reversing a linked list rewires each next pointer. Nodes: {values}.",
        f"reverse a linked list animation, nodes {values}",
        f"Make a Manim scene reversing the linked list {' -> '.join(str(v) for v in values)}.",
    ])
    return desc, code


# ----------------------------------------------------------------------------
# Family 8: two sum with a hash map
# ----------------------------------------------------------------------------

HASH_TWO_SUM_CODE = PRELUDE + CELL_HELPER + '''

class TwoSumHashMap(Scene):
    def construct(self):
        values = @VALUES@
        target = @TARGET@

        title = Text("Two Sum with a Hash Map", font=FONT, font_size=36, color=INK).to_edge(UP)
        goal = Text(f"target = {target}", font=FONT, font_size=26, color=ACCENT)
        goal.next_to(title, DOWN, buff=0.3)
        cells = VGroup(*[cell(v) for v in values]).arrange(RIGHT, buff=0.15)
        cells.next_to(goal, DOWN, buff=0.6)

        box = RoundedRectangle(corner_radius=0.12, width=4.6, height=2.7,
                               stroke_color=MUTED, stroke_width=2)
        box.to_edge(DOWN, buff=0.5).shift(LEFT * 3.2)
        box_title = Text("seen: value -> index", font=FONT, font_size=20, color=MUTED)
        box_title.next_to(box, UP, buff=0.15)
        check = Text(" ", font=FONT, font_size=24, color=WARN)
        check.to_edge(DOWN, buff=1.4).shift(RIGHT * 3.2)

        self.add_subcaption("One pass: look up the complement, then record what we saw.",
                            duration=2.5)
        self.play(Write(title), FadeIn(goal))
        self.play(LaggedStart(*[FadeIn(c, shift=0.3 * UP) for c in cells], lag_ratio=0.08),
                  Create(box), FadeIn(box_title))

        seen = {}
        entry_of = {}
        answer = None
        for i, x in enumerate(values):
            probe = SurroundingRectangle(cells[i], color=WARN, buff=0.08, corner_radius=0.05)
            need = target - x
            new_check = Text(f"need {need}", font=FONT, font_size=24, color=WARN)
            new_check.to_edge(DOWN, buff=1.4).shift(RIGHT * 3.2)
            self.add_subcaption(f"At {x}: the complement is {need}.", duration=1.4)
            self.play(Create(probe), ReplacementTransform(check, new_check), run_time=0.4)
            check = new_check
            if need in seen:
                j = seen[need]
                answer = (j, i)
                self.add_subcaption(f"{need} is already in the map: indices {j} and {i}.",
                                    duration=2)
                self.play(cells[j][1].animate.set_color(GOOD),
                          cells[i][1].animate.set_color(GOOD),
                          entry_of[need].animate.set_color(GOOD),
                          FadeOut(probe))
                self.play(Flash(cells[j], color=GOOD, flash_radius=0.7),
                          Flash(cells[i], color=GOOD, flash_radius=0.7))
                break
            entry = Text(f"{x} -> {i}", font=FONT, font_size=22, color=INK)
            if seen:
                entry.next_to(entry_of[values[i - 1]], DOWN, buff=0.16, aligned_edge=LEFT)
            else:
                entry.move_to(box.get_top() + DOWN * 0.45 + LEFT * 1.2)
            seen[x] = i
            entry_of[x] = entry
            self.add_subcaption(f"Not seen yet: store {x} at index {i}.", duration=1.2)
            self.play(FadeIn(entry, shift=0.2 * DOWN), FadeOut(probe), run_time=0.4)

        if answer is None:
            verdict = Text("no pair found", font=FONT, font_size=26, color=BAD)
            verdict.to_edge(DOWN, buff=1.4).shift(RIGHT * 3.2)
            self.add_subcaption("We scanned everything: no two values reach the target.",
                                duration=2)
            self.play(ReplacementTransform(check, verdict))
        self.wait(1)
        self.play(*[FadeOut(m) for m in self.mobjects])
'''


def gen_hash_two_sum(rng):
    n = rng.randint(5, 7)
    values = rng.sample(range(1, 40), n)
    present = rng.random() < 0.75
    if present:
        i = rng.randrange(0, n - 1)
        j = rng.randrange(i + 1, n)
        target = values[i] + values[j]
    else:
        sums = {a + b for ii, a in enumerate(values) for b in values[ii + 1:]}
        target = rng.choice([t for t in range(3, 90) if t not in sums])
    code = sub(HASH_TWO_SUM_CODE, VALUES=values, TARGET=target)
    desc = rng.choice([
        f"Animate the one-pass hash-map solution to Two Sum on {values} with target {target}.",
        f"Show Two Sum solved with a dictionary: scan {values}, looking up each complement for target {target}.",
        f"Visualize LeetCode Two Sum with a hash map. Array {values}, target {target}.",
        f"two sum hash map walkthrough, nums {values}, target {target}",
        f"Make a Manim animation of the hash-map Two Sum: for each element of {values} check if target-x = complement was seen before. Target {target}.",
    ])
    return desc, code


# ----------------------------------------------------------------------------
# Family 9: prefix sums
# ----------------------------------------------------------------------------

PREFIX_SUMS_CODE = PRELUDE + CELL_HELPER + '''

class PrefixSumsScene(Scene):
    def construct(self):
        values = @VALUES@
        ql, qr = @QL@, @QR@
        n = len(values)

        title = Text("Prefix Sums", font=FONT, font_size=40, color=INK).to_edge(UP)
        formula = Text("P[i] = P[i-1] + A[i-1]", font=FONT, font_size=24, color=MUTED)
        formula.next_to(title, DOWN, buff=0.3)

        a_cells = VGroup(*[cell(v) for v in values]).arrange(RIGHT, buff=0.15)
        a_cells.move_to(UP * 0.7)
        a_tag = Text("A", font=FONT, font_size=24, color=ACCENT).next_to(a_cells, LEFT, buff=0.4)

        prefix = [0]
        for v in values:
            prefix.append(prefix[-1] + v)
        p_cells = VGroup(*[cell(p, color=MUTED) for p in prefix]).arrange(RIGHT, buff=0.15)
        p_cells.move_to(DOWN * 1.1)
        p_tag = Text("P", font=FONT, font_size=24, color=WARN).next_to(p_cells, LEFT, buff=0.4)

        self.add_subcaption("Build a running-total array, one cell ahead of the data.",
                            duration=2.5)
        self.play(Write(title), FadeIn(formula))
        self.play(LaggedStart(*[FadeIn(c, shift=0.3 * UP) for c in a_cells], lag_ratio=0.08),
                  FadeIn(a_tag))
        self.play(FadeIn(p_cells[0]), FadeIn(p_tag))
        self.add_subcaption("P starts at zero.", duration=1.2)
        self.wait(0.2)

        for i in range(1, n + 1):
            self.add_subcaption(f"P[{i}] = {prefix[i - 1]} + {values[i - 1]} = {prefix[i]}.",
                                duration=1.2)
            self.play(a_cells[i - 1][0].animate.set_stroke(ACCENT, width=3),
                      p_cells[i - 1][0].animate.set_stroke(WARN, width=3), run_time=0.25)
            self.play(FadeIn(p_cells[i], shift=0.25 * UP), run_time=0.3)
            self.play(a_cells[i - 1][0].animate.set_stroke(MUTED, width=2),
                      p_cells[i - 1][0].animate.set_stroke(MUTED, width=2), run_time=0.2)

        seg = SurroundingRectangle(VGroup(*a_cells[ql:qr + 1]), color=GOOD, buff=0.1,
                                   corner_radius=0.06)
        seg_sum = prefix[qr + 1] - prefix[ql]
        query = Text(f"sum(A[{ql}..{qr}]) = P[{qr + 1}] - P[{ql}] = {seg_sum}",
                     font=FONT, font_size=24, color=GOOD)
        query.to_edge(DOWN, buff=0.6)
        self.add_subcaption("Any range sum is one subtraction of two prefix values.",
                            duration=2.5)
        self.play(Create(seg))
        self.play(p_cells[qr + 1][0].animate.set_stroke(GOOD, width=3),
                  p_cells[ql][0].animate.set_stroke(GOOD, width=3),
                  Write(query))
        self.wait(1.2)
        self.play(*[FadeOut(m) for m in self.mobjects])
'''


def gen_prefix_sums(rng):
    n = rng.randint(5, 7)
    values = [rng.randint(1, 9) for _ in range(n)]
    ql = rng.randrange(0, n - 1)
    qr = rng.randrange(ql + 1, n)
    code = sub(PREFIX_SUMS_CODE, VALUES=values, QL=ql, QR=qr)
    desc = rng.choice([
        f"Animate building the prefix-sum array of {values} and answering the range query sum({ql}..{qr}).",
        f"Show how prefix sums turn range-sum queries into one subtraction. Array {values}, query indices {ql} to {qr}.",
        f"Visualize prefix sums for {values}, then use them to get the sum of elements {ql} through {qr}.",
        f"prefix sum array build + range query, array {values}, query [{ql},{qr}]",
        f"Make a Manim animation that constructs prefix sums of {values} cell by cell and highlights a range-sum lookup.",
    ])
    return desc, code


# ----------------------------------------------------------------------------
# Family 10: Kadane's algorithm
# ----------------------------------------------------------------------------

KADANE_CODE = PRELUDE + CELL_HELPER + '''

class KadaneMaxSubarray(Scene):
    def construct(self):
        values = @VALUES@
        n = len(values)

        title = Text("Kadane: Max Subarray", font=FONT, font_size=38, color=INK).to_edge(UP)
        cells = VGroup(*[cell(v) for v in values]).arrange(RIGHT, buff=0.15).move_to(UP * 0.3)

        self.add_subcaption("Keep a running sum; abandon it when it goes negative.",
                            duration=2.5)
        self.play(Write(title))
        self.play(LaggedStart(*[FadeIn(c, shift=0.3 * UP) for c in cells], lag_ratio=0.08))

        cur, best = 0, values[0]
        start, best_l, best_r = 0, 0, 0
        readout = Text(f"cur = 0   best = {best}", font=FONT, font_size=26, color=MUTED)
        readout.to_edge(DOWN, buff=0.9)
        self.play(FadeIn(readout))

        for i, x in enumerate(values):
            probe = SurroundingRectangle(cells[i], color=WARN, buff=0.08, corner_radius=0.05)
            self.play(Create(probe), run_time=0.3)
            if cur <= 0 and i > 0:
                self.add_subcaption(f"The running sum {cur} only hurts: restart at {x}.",
                                    duration=1.4)
                for k in range(start, i):
                    cells[k].set_opacity(0.25)
                start = i
                cur = 0
            cur += x
            if cur > best:
                best = cur
                best_l, best_r = start, i
                cells[i][1].set_color(GOOD)
            new_readout = Text(f"cur = {cur}   best = {best}", font=FONT,
                               font_size=26, color=MUTED).to_edge(DOWN, buff=0.9)
            self.add_subcaption(f"Add {x}: running sum {cur}, best {best}.", duration=1.2)
            self.play(ReplacementTransform(readout, new_readout), FadeOut(probe), run_time=0.35)
            readout = new_readout

        for c in cells:
            c.set_opacity(1.0)
        winner = SurroundingRectangle(VGroup(*cells[best_l:best_r + 1]), color=GOOD,
                                      buff=0.1, corner_radius=0.06)
        final = Text(f"max subarray sum = {best}", font=FONT, font_size=26, color=GOOD)
        final.to_edge(DOWN, buff=0.9)
        self.add_subcaption(f"The best run sums to {best}.", duration=2)
        self.play(Create(winner), ReplacementTransform(readout, final))
        self.wait(1.2)
        self.play(*[FadeOut(m) for m in self.mobjects])
'''


def gen_kadane(rng):
    n = rng.randint(6, 8)
    values = [rng.choice([-1, 1]) * rng.randint(1, 9) for _ in range(n)]
    if all(v < 0 for v in values):  # keep at least one positive element
        values[rng.randrange(n)] = rng.randint(1, 9)
    if all(v > 0 for v in values):  # and at least one negative, so a reset happens
        values[rng.randrange(n)] = -rng.randint(1, 9)
    code = sub(KADANE_CODE, VALUES=values)
    desc = rng.choice([
        f"Animate Kadane's algorithm finding the maximum subarray sum of {values}.",
        f"Show the running-sum reset trick of Kadane's algorithm on {values}.",
        f"Visualize maximum subarray (Kadane) on {values}: extend the run while it helps, restart when the sum goes negative.",
        f"kadane max subarray animation, array {values}",
        f"Make a Manim scene of Kadane's algorithm scanning {values} and boxing the best subarray.",
    ])
    return desc, code


# ----------------------------------------------------------------------------
# Family 11: decimal -> binary representation
# ----------------------------------------------------------------------------

BINARY_REPR_CODE = PRELUDE + CELL_HELPER + '''

class DecimalToBinary(Scene):
    def construct(self):
        number = @NUMBER@

        title = Text("Decimal to Binary", font=FONT, font_size=40, color=INK).to_edge(UP)
        intro = Text(f"{number} in base 2", font=FONT, font_size=26, color=ACCENT)
        intro.next_to(title, DOWN, buff=0.3)

        powers = []
        p = 1
        while p <= number:
            powers.append(p)
            p *= 2
        powers.reverse()

        pow_cells = VGroup(*[cell(p) for p in powers]).arrange(RIGHT, buff=0.18)
        pow_cells.move_to(UP * 0.5)
        remainder = Text(f"remaining: {number}", font=FONT, font_size=26, color=WARN)
        remainder.to_edge(DOWN, buff=1.6)

        self.add_subcaption("Greedily subtract the powers of two that fit.", duration=2.5)
        self.play(Write(title), FadeIn(intro))
        self.play(LaggedStart(*[FadeIn(c, shift=0.3 * UP) for c in pow_cells], lag_ratio=0.08),
                  FadeIn(remainder))

        rem = number
        bits = []
        for i, p in enumerate(powers):
            self.play(pow_cells[i][0].animate.set_stroke(WARN, width=3), run_time=0.25)
            if p <= rem:
                rem -= p
                bits.append("1")
                bit = Text("1", font=FONT, font_size=28, color=GOOD)
                bit.next_to(pow_cells[i], DOWN, buff=0.3)
                new_rem = Text(f"remaining: {rem}", font=FONT, font_size=26, color=WARN)
                new_rem.to_edge(DOWN, buff=1.6)
                self.add_subcaption(f"{p} fits: take it, {rem} remains.", duration=1.3)
                self.play(FadeIn(bit, shift=0.2 * DOWN),
                          pow_cells[i][1].animate.set_color(GOOD),
                          ReplacementTransform(remainder, new_rem), run_time=0.45)
                remainder = new_rem
            else:
                bits.append("0")
                bit = Text("0", font=FONT, font_size=28, color=MUTED)
                bit.next_to(pow_cells[i], DOWN, buff=0.3)
                self.add_subcaption(f"{p} is too big: write 0.", duration=1.1)
                self.play(FadeIn(bit, shift=0.2 * DOWN),
                          pow_cells[i].animate.set_opacity(0.35), run_time=0.4)
            self.play(pow_cells[i][0].animate.set_stroke(MUTED, width=2), run_time=0.15)

        result = Text(f"{number} = {''.join(bits)}", font=FONT, font_size=32, color=GOOD)
        result.to_edge(DOWN, buff=0.7)
        self.add_subcaption(f"Reading the bits left to right: {''.join(bits)}.", duration=2.5)
        self.play(ReplacementTransform(remainder, result))
        self.wait(1.2)
        self.play(*[FadeOut(m) for m in self.mobjects])
'''


def gen_binary_repr(rng):
    number = rng.randint(13, 117)
    code = sub(BINARY_REPR_CODE, NUMBER=number)
    desc = rng.choice([
        f"Animate converting {number} to binary by greedily subtracting powers of two.",
        f"Show how {number} is written in base 2, bit by bit.",
        f"Visualize the decimal-to-binary conversion of {number} using the powers of two.",
        f"decimal to binary animation for {number}",
        f"Make a Manim scene that derives the binary representation of {number}.",
    ])
    return desc, code


# ----------------------------------------------------------------------------
# Family 12: function plot with a traced point
# ----------------------------------------------------------------------------

FUNCTION_PLOT_CODE = PRELUDE + '''
import math


class FunctionPlotScene(Scene):
    def construct(self):
        title = Text(@TITLE@, font=FONT, font_size=38, color=INK).to_edge(UP)
        axes = Axes(
            x_range=@XRANGE@, y_range=@YRANGE@,
            x_length=9.5, y_length=5.0,
            axis_config={"stroke_color": MUTED, "stroke_width": 2, "include_ticks": True},
        )
        axes.move_to(DOWN * 0.4)
        label = Text(@LABEL@, font=FONT, font_size=26, color=ACCENT)
        label.next_to(title, DOWN, buff=0.3)

        f = lambda x: @FX@
        graph = axes.plot(f, x_range=@PLOTRANGE@, color=ACCENT, stroke_width=4)

        self.add_subcaption(@CAPTION_INTRO@, duration=2.5)
        self.play(Write(title), FadeIn(label))
        self.play(Create(axes), run_time=1.2)
        self.play(Create(graph), run_time=2)
        self.wait(0.3)

        t = ValueTracker(@T0@)
        dot = always_redraw(lambda: Dot(axes.input_to_graph_point(t.get_value(), graph),
                                        color=WARN, radius=0.08))
        # line_func=Line, not the DashedLine default: a dashed line's dash count
        # changes with length, and always_redraw must keep a fixed topology
        drop = always_redraw(lambda: axes.get_vertical_line(
            axes.input_to_graph_point(t.get_value(), graph), line_func=Line, color=MUTED))
        self.add_subcaption("Trace a point along the curve.", duration=2)
        self.play(FadeIn(dot), Create(drop))
        self.play(t.animate.set_value(@T1@), run_time=4, rate_func=smooth)
        self.wait(0.3)
        @EXTRA@
        self.wait(1)
        self.play(*[FadeOut(m) for m in self.mobjects])
'''

AREA_EXTRA = '''area = axes.get_area(graph, x_range=@ARANGE@, color=ACCENT, opacity=0.35)
        self.add_subcaption("The shaded region is the area under the curve on this interval.", duration=2.5)
        self.play(FadeIn(area))'''

RIEMANN_EXTRA = '''rects = axes.get_riemann_rectangles(graph, x_range=@ARANGE@, dx=0.5,
                                            color=ACCENT, fill_opacity=0.45,
                                            stroke_color=BG, stroke_width=1)
        self.add_subcaption("Riemann rectangles approximate the area under the curve.", duration=2.5)
        self.play(LaggedStart(*[FadeIn(r, shift=0.2 * UP) for r in rects], lag_ratio=0.06))'''

FUNCTIONS = [
    # (python expr, pretty label, x_range, y_range, plot_range, area_range, name)
    ("0.5 * x ** 2", "y = x²/2", "[-4, 4, 1]", "[-1, 8, 2]", "[-3.8, 3.8]", "[0, 3]", "a parabola"),
    ("math.sin(x)", "y = sin(x)", "[-6, 6, 1]", "[-1.6, 1.6, 1]", "[-5.8, 5.8]", "[0, 3.14]", "the sine wave"),
    ("0.15 * x ** 3", "y = x³/7", "[-4, 4, 1]", "[-6, 6, 2]", "[-3.4, 3.4]", "[0, 3]", "a cubic"),
    ("abs(x) - 2", "y = |x| - 2", "[-5, 5, 1]", "[-3, 4, 1]", "[-4.5, 4.5]", "[-2, 2]", "an absolute-value V"),
    ("2 * math.cos(x)", "y = 2cos(x)", "[-6, 6, 1]", "[-2.6, 2.6, 1]", "[-5.8, 5.8]", "[-1.5, 1.5]", "the cosine wave"),
    ("math.exp(0.5 * x)", "y = e^(x/2)", "[-4, 4, 1]", "[-1, 8, 2]", "[-3.8, 3.9]", "[0, 3]", "exponential growth"),
]


def gen_function_plot(rng):
    expr, label, xr, yr, pr, ar, name = rng.choice(FUNCTIONS)
    extra_kind = rng.random()
    if extra_kind < 0.4:
        extra = ""
        what = "and trace a point along it"
    elif extra_kind < 0.7:
        extra = sub(AREA_EXTRA, ARANGE=ar)
        what = "then shade the area under it"
    else:
        extra = sub(RIEMANN_EXTRA, ARANGE=ar)
        what = "then approximate the area under it with Riemann rectangles"
    lo, hi = [float(v) for v in pr.strip("[]").split(",")]
    code = sub(FUNCTION_PLOT_CODE,
               TITLE='"Plotting a Function"', XRANGE=xr, YRANGE=yr,
               LABEL=f'"{label}"', FX=expr, PLOTRANGE=pr,
               CAPTION_INTRO=f'"Here is {name} on its axes."',
               T0=round(lo + 0.2, 2), T1=round(hi - 0.2, 2), EXTRA=extra)
    desc = rng.choice([
        f"Plot {label} on axes {what}.",
        f"Animate the graph of {label}: draw the axes, sweep the curve in, {what}.",
        f"Make a Manim scene graphing {name} ({label}) {what}.",
        f"plot {label} with a moving dot on the curve" if not extra else f"plot {label}, {what}",
        f"Visualize {name} in Manim {what}.",
    ])
    return desc, code


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

FAMILIES = {
    "binsearch": gen_binary_search,
    "twoptr": gen_two_pointers,
    "window": gen_sliding_window,
    "bubble": gen_bubble_sort,
    "stack": gen_stack_parens,
    "bfs": gen_bfs_grid,
    "linklist": gen_linked_list,
    "hashmap": gen_hash_two_sum,
    "prefix": gen_prefix_sums,
    "kadane": gen_kadane,
    "binary": gen_binary_repr,
    "plot": gen_function_plot,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=48)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="data/out/candidates.jsonl")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows, seen_desc = [], set()
    for family, gen in FAMILIES.items():
        made = 0
        while made < args.per_family:
            desc, code = gen(rng)
            if desc in seen_desc:
                continue
            seen_desc.add(desc)
            rows.append({"id": f"{family}-{made:04d}", "family": family,
                         "description": desc, "code": code})
            made += 1

    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} candidates ({args.per_family} x {len(FAMILIES)} families) -> {out}")


if __name__ == "__main__":
    main()
