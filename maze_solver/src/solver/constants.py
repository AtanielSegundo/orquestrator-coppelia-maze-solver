# (dlinha, dcoluna, heading em graus CCW) — heading 0 aponta para a direita
DIRECTIONS = (
    (-1,  0,  90.0),
    ( 1,  0, 270.0),
    ( 0, -1, 180.0),
    ( 0,  1,   0.0),
)

# RLSolver (solve_rl.py): models trained with an obstacle map
# (--transient-map-channel / --map-transient-to-one-hot, 'memory' or 'oracle')
# start every rollout with the obstacles the kart has already DISCOVERED
# marked in that map, instead of an empty one -- the agent then plans around
# them from the first step, instead of only "seeing" them when it gets next
# to them in its own rollout. Measured with
# rank1_100k_more_new_layer_lr_new/tcc/457 on tcc.maze (1781 pairs, one
# obstacle mid optimal path): 82.5 -> 83.0 % reached, steps/optimal
# 1.22 -> 1.09. maze_impl does the same on its escape restarts
# (dynamic_obstacle_bench.reset_keep_marks).
RL_PREMARK_KNOWN_OBSTACLES = True

# RLSolver: plan the WHOLE route up front with maze_impl's escape ladder
# (dynamic_maze_viewer's E / dynamic_obstacle_bench --ladder): greedy with
# cycle escape, ESCAPE_AUTO_RESTARTS restarts from where it got stuck keeping
# the obstacle map, then STOCH_RESTARTS stochastic attempts (softmax(Q) at
# STOCH_TEMP), each continuing from where the last one stopped. The planned
# route wanders (dead ends, loops), so it is saved as steps and turns, pruned
# on the reversed list (plan_prune.py) and sent to the kart only once nothing
# unnecessary is left. A newly seen obstacle replans, so the whole process
# runs again from the kart's cell. Off: the plain greedy rollout (LOOP /
# LIMITE fall back to BFS). Everything failing falls back to BFS either way.
PLAN_WHOLE_PATH_ESCAPED = True
# Pruning also cuts detours: two cells of the route that are neighbours but
# not consecutive (both are known open, so the kart can go straight across).
# Off: only loops and back-and-forths are removed.
PLAN_PRUNE_SHORTCUTS = True
# Seed of the stochastic attempts (with start and goal): the same request
# plans the same route.
PLAN_ESCAPE_SEED = 0
