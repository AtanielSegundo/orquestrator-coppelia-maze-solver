import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.definitions import PATHS
from src.solver.constants import (PLAN_ESCAPE_SEED, PLAN_PRUNE_SHORTCUTS,
                                  PLAN_WHOLE_PATH_ESCAPED, RL_PREMARK_KNOWN_OBSTACLES)
from src.solver.plan_prune import describe, prune, to_moves, unnecessary
from src.solver.solve_bfs import solve_bfs


def _import_rl_lib():
    """dynamic_maze_start_goal lives in the maze_impl checkout (the saecollab
    submodule predates it) and imports its siblings as top-level packages
    (env, models, ablation, StackedCollab), so that checkout has to be on
    sys.path. Imported lazily: the BFS path never pays for torch."""
    lib = PATHS.RL_LIB
    if not os.path.isfile(os.path.join(lib, "dynamic_maze_start_goal.py")):
        raise FileNotFoundError(f"dynamic_maze_start_goal.py nao encontrado em "
                                f"{lib} (ajuste PATHS.RL_LIB)")
    if lib not in sys.path:
        sys.path.insert(0, lib)
    import dynamic_maze_start_goal as dms
    # Its default is cwd-relative; keep ours out of maze_impl's own cache (same
    # tag + size there may come from a different .maze file).
    dms.TOPOLOGY_CACHE_DIR = os.path.join(PATHS.APP, "logs", "rl_topology_cache")
    return dms


def _resolve_run(path: str, maze_path: str) -> str:
    """What --rl names, as a .pth or a run directory (one with summary.json).

    Accepts a path relative to the cwd OR to the maze_impl checkout
    (PATHS.RL_LIB: "dynamic_results/<name>" works from anywhere), and a
    directory that only CONTAINS runs -- train_dynamic writes
    dynamic_results/<name>/<maze>/<seed>/. Then the run trained on this maze
    is used (summary "maze" == the .maze file's name); several of them: the
    one with the best best_eval_success."""
    if not os.path.exists(path):
        alt = os.path.join(PATHS.RL_LIB, path)
        if os.path.exists(alt):
            path = alt
    path = os.path.abspath(path)
    if not os.path.isdir(path) or os.path.isfile(os.path.join(path, "summary.json")):
        return path

    import json
    runs = []
    for root, dirs, files in os.walk(path):
        if root[len(path):].count(os.sep) >= 4:
            dirs[:] = []
            continue
        if "summary.json" in files:
            try:
                with open(os.path.join(root, "summary.json")) as f:
                    runs.append((root, json.load(f)))
            except (OSError, ValueError):
                pass
    if not runs:
        raise FileNotFoundError(f"nenhum treino (summary.json) em {path}")
    tag = os.path.splitext(os.path.basename(maze_path))[0]
    same = [r for r in runs if r[1].get("maze") == tag]
    pool = same or runs
    pool.sort(key=lambda r: r[1].get("best_eval_success") or -1.0, reverse=True)
    root, summ = pool[0]
    note = (f"treinado em '{tag}'" if same else
            f"nenhum treinado em '{tag}' -- usando um de '{summ.get('maze')}'")
    others = f" (de {len(pool)}; melhor best_eval_success)" if len(pool) > 1 else ""
    print(f"[RL] {os.path.relpath(root, path)} dentro de {path}: {note}{others}")
    return root


class RLSolver:
    """Drop-in for solve_bfs: same `(view, start, goal) -> [cells]` contract,
    start and goal included, [] when there is no route.

    The route is the greedy rollout of a goal-conditioned agent trained by
    maze_impl/dynamic_maze_start_goal.py, loaded the same way
    dynamic_maze_viewer.py does (load_trained_run). Same failure rules as the
    viewer too: repeating a (cell, observation) pair is a loop, and
    rows * cols steps is the limit. Either way this call falls back to
    solve_bfs and sets `fell_back`, so the caller knows the route on hand is
    BFS's and can retry `rollout()` later from somewhere else (the runner does
    at every cell boundary, and goes back to RL as soon as it stops looping).

    The agent sees the LIVE walls `view` reports, re-read on every call, split
    the same way the viewer splits them:
      - a live wall on a cell the .maze file leaves open (an obstacle the
        sensor discovered) is a PINNED obstacle of the env's transient
        manager. That is how training shows obstacles to the agent: the
        possible-actions sensor and, for models trained with
        --map-transient-to-one-hot / --transient-map-channel, the obstacle
        marks. A topology edit would hide it from those marks.
      - a .maze wall the live maze opened up is removed from the topology.
    Random obstacle placement is off (planning has to be deterministic), even
    for models trained with --transient.

    Models with an obstacle MAP in the observation (transient_map_channel or
    map_transient_to_one_hot, 'memory' or 'oracle') start each rollout with
    the discovered obstacles already marked in it (RL_PREMARK_KNOWN_OBSTACLES,
    maze_impl's reset_keep_marks): the kart has seen them, so the agent's map
    holds them from the first step, and its own rollout keeps it up to date
    (env.step marks/clears the neighbours it senses). The history features
    (num_last_states / num_last_actions) start empty, as at every training
    episode.

    With PLAN_WHOLE_PATH_ESCAPED the route is instead the one maze_impl's
    escape ladder walks (escape, restarts keeping the map, stochastic
    attempts), saved as steps and turns, pruned on the reversed list and only
    returned once nothing unnecessary is left (plan_prune.py); `last_plan`
    keeps both versions. Only a ladder that never reaches the goal falls back.

    `view` needs `.rows`, `.cols`, `.in_bounds(cell)` and `.is_wall(cell)`.
    """

    def __init__(self, model_path: str, maze_path: str, device: str = "cpu"):
        self._dms = _import_rl_lib()
        model_path = _resolve_run(model_path, maze_path)
        # A run directory means its model_best.pth, the viewer's default
        # (model_last.pth for older runs that never saved a best).
        if os.path.isdir(model_path):
            best = os.path.join(model_path, "model_best.pth")
            model_path = (best if os.path.isfile(best)
                          else os.path.join(model_path, "model_last.pth"))
        self.run_dir    = os.path.dirname(os.path.abspath(model_path))
        self.model_name = os.path.basename(model_path)
        self.device     = device
        self.fell_back  = False     # last __call__ returned solve_bfs's route
        self._last_fail: Optional[Tuple] = None
        self._field_key = None      # policy_field cache: (goal, live walls)
        self._field: Dict[Tuple[int, int], Tuple[int, int]] = {}
        # PLAN_WHOLE_PATH_ESCAPED: the last plan, as steps and turns (raw =
        # what the ladder walked, moves = what was submitted), and a cache by
        # (start, goal, live walls).
        self.escaped = PLAN_WHOLE_PATH_ESCAPED
        self.last_plan: Optional[dict] = None
        self._plan_cache: Dict[Tuple, Optional[List[Tuple[int, int]]]] = {}
        self._load(maze_path)

    def _load(self, maze_path: str) -> None:
        # transient=True rebuilds the obstacle-map features a model may have
        # been trained with; attach_pinned_only then turns random placement
        # off and leaves only the pinned (discovered) obstacles.
        try:
            (_, self.topo, self.env, self.agent,
             self.summary, self.model_path) = self._dms.load_trained_run(
                self.run_dir, self.model_name, maze_path, self.device,
                transient=True)
        except RuntimeError as e:
            if "state_size" not in str(e):
                raise
            raise RuntimeError(f"{e} -- a observacao do modelo depende do tamanho do "
                               f"maze do treino (encoder one_hot): rode com o mesmo "
                               f".maze do treino") from e
        import dynamic_obstacle_bench as bench                      # RL_LIB
        bench.attach_pinned_only(self.env)
        self._bench = bench
        self._reset_keep_marks = bench.reset_keep_marks
        # The obstacle map the model reads, if any ('memory' / 'oracle').
        self._map = getattr(self.env, "_t_map", None)
        self._file_walls = ~self.topo.walkable.reshape(self.topo.rows,
                                                       self.topo.cols)
        self._walls = self._file_walls.copy()

        trained = self.summary.get("maze")
        if trained and trained != self.topo.tag:
            print(f"[RL][WARN] modelo treinado em '{trained}', "
                  f"rodando em '{self.topo.tag}'")
        print(f"[RL] {self.summary.get('model', 'dense')} "
              f"({self.summary.get('encoder', '?')}) -- {self.model_path}")
        feats = [f"{k}={self.summary[k]}" for k in
                 ("map_transient_to_one_hot", "transient_map_channel")
                 if self.summary.get(k)]
        hist = [f"{self.summary[k]} {name}" for k, name in
                (("num_last_states", "estado(s)"), ("num_last_actions", "acao(oes)"))
                if self.summary.get(k)]
        if hist:
            feats.append("historico " + " + ".join(hist))
        if self._map:
            feats.append("obstaculos descobertos pre-marcados no mapa"
                         if RL_PREMARK_KNOWN_OBSTACLES else
                         "mapa comeca vazio (RL_PREMARK_KNOWN_OBSTACLES off)")
        if self.summary.get("transient"):
            feats.insert(0, "treinado com obstaculos transientes")
        if feats:
            print(f"[RL] features: {', '.join(feats)}")

    def _sync_walls(self, view) -> None:
        t = self.topo
        walls = np.array([[view.is_wall((r, c)) for c in range(t.cols)]
                          for r in range(t.rows)], dtype=bool)
        if np.array_equal(walls, self._walls):
            return
        self._walls = walls

        # .maze walls the live maze opened: real topology edit, the same
        # rebuild as the viewer's Obstacles._rebuild. topo.dist stays the file
        # maze's: the rollout never reads it.
        topo_walls = walls & self._file_walls
        if not np.array_equal(topo_walls.reshape(-1), ~t.walkable):
            t.grid     = np.where(topo_walls, self._dms.WALL, 0).astype(np.uint8)
            t.walkable = ~topo_walls.reshape(-1)
            t.nav      = np.flatnonzero(t.walkable).astype(np.int32)
            t.nbr      = t._build_neighbours()
            self.env.transient.walkable = t.walkable
            self.env.transient.nbr      = t.nbr
            if self.env._use_pa:
                self.env._pa = (t.nbr >= 0).astype(np.float32)

        # Discovered obstacles: pinned, so env.reset() keeps them and the
        # agent perceives them exactly as in training.
        self.env.transient.pinned[:] = (walls & ~self._file_walls).reshape(-1)

    def _fail(self, start, goal, reason: str, steps: int, verbose: bool) -> None:
        # The runner's holding states retry on a timer with the same inputs;
        # a greedy policy fails the same way every time, so say it once.
        key = (start, goal, reason, self._walls.tobytes())
        if verbose and key != self._last_fail:
            self._last_fail = key
            print(f"[RL] {reason} de {start} a {goal} apos {steps} passos "
                  f"-- usando o BFS")
        return None

    def _reset(self, start_idx: int, goal_idx: int):
        """env.reset, with the discovered (pinned) obstacles already in the
        agent's obstacle map when the model has one -- see the class doc."""
        if not (self._map and RL_PREMARK_KNOWN_OBSTACLES):
            return self.env.reset(start_idx, goal_idx)
        marks = self.env.transient.pinned.copy()
        return self._reset_keep_marks(self.env, start_idx, goal_idx, marks)

    def policy_field(self, view, goal: Tuple[int, int]
                     ) -> Dict[Tuple[int, int], Tuple[int, int]]:
        """The greedy action of every navigable cell for `goal`, as a (dr, dc)
        step -- the viewer's P (draw_policy): one batched forward over
        build_obs of every cell, so the history features are left empty and
        the obstacle marks are the ones a rollout starts with (the discovered
        obstacles, RL_PREMARK_KNOWN_OBSTACLES). Cached until the goal or the
        live walls change. {} when the goal is not a navigable cell or the
        maze is not the model's size."""
        if not view.in_bounds(goal) or view.is_wall(goal):
            return {}
        if (view.rows, view.cols) != (self.topo.rows, self.topo.cols):
            return {}
        self._sync_walls(view)
        key = (tuple(goal), self._walls.tobytes())
        if key == self._field_key:
            return self._field
        import torch
        t = self.topo
        g = t.idx(*goal)
        free = [int(i) for i in t.nav
                if int(i) != g and not self.env.transient.pinned[int(i)]]
        field: Dict[Tuple[int, int], Tuple[int, int]] = {}
        if free:
            self._reset(free[0], g)         # puts the obstacle marks in place
            nav = [i for i in free if not self.env.transient.active[i]]
            obs = np.stack([self.env.build_obs(i, g) for i in nav])
            with torch.no_grad():
                x = torch.from_numpy(obs).to(self.agent.device)
                acts = (self._dms.q_values(self.agent.policy_net, x)
                        .argmax(dim=1).cpu().numpy())
            for i, a in zip(nav, acts):
                r, c = t.rc(i)
                field[(int(r), int(c))] = (int(self._dms._ADR[a]),
                                           int(self._dms._ADC[a]))
        self._field_key, self._field = key, field
        return field

    def __call__(self, view, start: Tuple[int, int],
                 goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        path = self.rollout(view, start, goal)
        self.fell_back = path is None
        return solve_bfs(view, start, goal) if path is None else path

    def rollout(self, view, start: Tuple[int, int], goal: Tuple[int, int],
                verbose: bool = True) -> Optional[List[Tuple[int, int]]]:
        """The agent's own route, no fallback: the cell list, [] when start or
        goal is not a navigable cell, None when the policy loops or runs out
        of steps."""
        if not view.in_bounds(start) or not view.in_bounds(goal):
            return []
        if view.is_wall(start) or view.is_wall(goal):
            return []
        if start == goal:
            return [start]

        if (view.rows, view.cols) != (self.topo.rows, self.topo.cols):
            # Maze swapped under us (main.py's `maze` command): rebuild the
            # env for it. An encoder sized to the old maze refuses here.
            try:
                self._load(view.env.file_path)
            except Exception as e:                  # noqa: BLE001
                print(f"[RL][ERROR] modelo nao serve para "
                      f"{view.rows}x{view.cols}: {e} -- usando o BFS")
                return None
        self._sync_walls(view)
        if self.escaped:
            return self._plan_escaped(view, start, goal, verbose)

        t = self.topo
        goal_idx  = t.idx(*goal)
        state     = self._reset(t.idx(*start), goal_idx)
        path      = [tuple(start)]

        # (cell, observation): with obstacle marks the observation of a cell
        # can change, so coming back to it is not necessarily a loop. With a
        # deterministic policy, repeating the pair is.
        def key(idx):
            return int(idx), state.cpu().numpy().tobytes()

        visited   = {key(t.idx(*start))}
        max_steps = t.rows * t.cols
        for steps in range(1, max_steps + 1):
            state, _, done, info = self.env.step(self.agent.act(state, eval=True))
            nxt = int(info["next_idx"])
            if done:
                path.append(tuple(goal))
                return path
            k = key(nxt)
            if k in visited:
                return self._fail(start, goal, "LOOP", steps, verbose)
            visited.add(k)
            # A bump (wall or obstacle) leaves the kart where it is: not a leg.
            if nxt != int(info["cur_idx"]):
                path.append(t.rc(nxt))
        return self._fail(start, goal, "LIMITE", max_steps, verbose)

    # ---- PLAN_WHOLE_PATH_ESCAPED --------------------------------------------
    def _plan_escaped(self, view, start, goal, verbose: bool):
        """The escape ladder's route, pruned (see PLAN_WHOLE_PATH_ESCAPED);
        None when every level fails or the pruned plan does not check out."""
        key = (tuple(start), tuple(goal), self._walls.tobytes())
        if key in self._plan_cache:
            return self._plan_cache[key]
        raw, levels = self._ladder(start, goal)
        path = None
        if raw is None:
            if verbose:
                print(f"[RL] escada de escape sem sucesso de {start} a {goal} "
                      f"({levels}) -- usando o BFS")
        else:
            path = self._submit(view, start, goal, raw, levels, verbose)
        if len(self._plan_cache) > 64:
            self._plan_cache.clear()
        self._plan_cache[key] = path
        return path

    def _ladder(self, start, goal):
        """(cells walked from start to goal, summary of the levels used); the
        cells are None when no level reached the goal. Each attempt goes on
        from where the previous one stopped, as the viewer's E does."""
        b, env, t = self._bench, self.env, self.topo
        g, cur = t.idx(*goal), t.idx(*start)
        rng = np.random.default_rng([PLAN_ESCAPE_SEED, cur, g])
        attempts = (["escape"] * (1 + b.ESCAPE_AUTO_RESTARTS)
                    + ["estocastico"] * b.STOCH_RESTARTS)
        max_steps = t.rows * t.cols
        raw = [tuple(start)]
        used: List[str] = []
        escapes = 0
        for n, kind in enumerate(attempts):
            if n == 0 or (kind == "escape" and not b.ESCAPE_RESTART_KEEP_MARKS):
                state = self._reset(cur, g)
            else:
                state = b.reset_keep_marks(env, cur, g, b.current_marks(env))
            tried: dict = {}
            why = "LIMITE"
            for _ in range(max_steps):
                if kind == "escape":
                    a, esc = b.escape_action(env, self.agent, state, tried)
                    escapes += int(bool(esc) and a is not None)
                else:
                    a = b.sample_action(env, self.agent, state, rng, b.STOCH_TEMP)
                if a is None:
                    why = "SEM_ACAO"
                    break
                state, _, done, info = env.step(a)
                nxt = int(info["next_idx"])
                if nxt != int(info["cur_idx"]):     # a bump is not a step
                    r, c = t.rc(nxt)
                    raw.append((int(r), int(c)))
                if done:
                    if raw[-1] != tuple(goal):
                        raw.append(tuple(goal))
                    used.append(f"{kind} ok")
                    return raw, self._levels(used, escapes)
            used.append(f"{kind} {why}")
            cur = int(env.cur_idx)
        return None, self._levels(used, escapes)

    @staticmethod
    def _levels(used: List[str], escapes: int) -> str:
        txt = ", ".join(used)
        return f"{txt}; {escapes} escape(s)" if escapes else txt

    def _submit(self, view, start, goal, raw, levels: str, verbose: bool):
        """Steps and turns of `raw`, pruned on the reversed list; the cells
        to drive only when nothing unnecessary is left and every step is
        between open neighbours of the live maze."""
        path = prune(raw, PLAN_PRUNE_SHORTCUTS)
        left = unnecessary(path, PLAN_PRUNE_SHORTCUTS)
        bad = [c for c in path if not view.in_bounds(c) or view.is_wall(c)]
        if (left or bad or path[0] != tuple(start) or path[-1] != tuple(goal)):
            print(f"[RL][ERROR] plano podado de {start} a {goal} nao confere "
                  f"({'; '.join(left + [f'{c} e parede' for c in bad]) or 'pontas'})"
                  f" -- usando o BFS")
            return None
        raw_moves, moves = to_moves(raw), to_moves(path)
        self.last_plan = {"start": tuple(start), "goal": tuple(goal),
                          "levels": levels, "raw": raw_moves, "moves": moves}
        if verbose:
            cut = len(raw_moves) - len(moves)
            print(f"[RL] plano com escape de {start} a {goal} ({levels}): "
                  f"{describe(raw_moves)}")
            print(f"[RL]   podado ({cut} passo(s) a menos): {describe(moves)}"
                  if cut else "[RL]   nada a podar")
        return path
