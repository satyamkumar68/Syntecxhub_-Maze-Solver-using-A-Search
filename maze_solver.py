"""
A* Maze Solver  –  Enhanced Edition
====================================
Features:
  • Procedural maze generation via recursive backtracking
  • A* pathfinding with Manhattan / Euclidean heuristics
  • Real-time animated search visualization (watch A* explore)
  • Corridor-style rendering: thick white walls on dark background
  • Yellow start marker, red goal marker, cyan solution path
  • Stats overlay: path length & search length

Dependencies: heapq, random (stdlib), matplotlib, numpy
"""

import heapq
import math
import random

import matplotlib.pyplot as plt

import matplotlib.patches as mpatches

import matplotlib.animation as animation

import numpy as np


class Node:
    """
    A node in the A* search tree.

    Attributes
    ----------
    position : tuple[int, int]
        (row, col) in the *logical* maze grid.
    g : float
        Cost from start to this node.
    h : float
        Heuristic estimate to the goal.
    f : float
        Total estimated cost  (g + h).
    parent : Node | None
        Back-pointer for path reconstruction.
    """

    def __init__(self, position: tuple, parent=None):
        self.position = position
        self.parent = parent
        self.g = 0.0
        self.h = 0.0
        self.f = 0.0

    # Comparison for heapq  (min-heap on f, tie-break on h)
    def __lt__(self, other):
        return (self.f, self.h) < (other.f, other.h)

    def __eq__(self, other):
        return self.position == other.position

    def __hash__(self):
        return hash(self.position)

    def __repr__(self):
        return f"Node({self.position}, f={self.f:.1f})"

def manhattan_distance(a: tuple, b: tuple) -> float:
    """Manhattan (L1) distance."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean_distance(a: tuple, b: tuple) -> float:
    """Euclidean (L2) distance."""
    return math.hypot(a[0] - b[0], a[1] - b[1])



class MazeGenerator:
    """
    Generates a perfect maze using recursive backtracking.

    The internal grid uses the convention where every odd-indexed cell is a
    corridor and even-indexed cells are walls.  The resulting 2-D list has
    dimensions  (2*rows + 1)  ×  (2*cols + 1).

    Parameters
    ----------
    rows, cols : int
        Logical maze dimensions (number of corridor cells per axis).
    seed : int | None
        RNG seed for reproducibility.
    """

    # pyrefly: ignore [bad-function-definition]
    def __init__(self, rows: int, cols: int, seed: int = None):
        self.rows = rows
        self.cols = cols
        if seed is not None:
            random.seed(seed)

        # Full grid:  0 = open,  1 = wall
        self.grid_rows = 2 * rows + 1
        self.grid_cols = 2 * cols + 1
        self.grid = [[1] * self.grid_cols for _ in range(self.grid_rows)]

    # ------------------------------------------------------------------
    def generate(self) -> list:
        """Carve the maze and return the 2-D grid."""
        # Start carving from top-left logical cell (1, 1) in the grid
        self._carve(0, 0)
        return self.grid

    # ------------------------------------------------------------------
    def _carve(self, r: int, c: int):
        """Iterative DFS carving to avoid Python recursion limits."""
        stack = [(r, c)]
        visited = set()
        visited.add((r, c))
        # Open the starting cell
        self.grid[2 * r + 1][2 * c + 1] = 0

        while stack:
            cr, cc = stack[-1]
            # Shuffle neighbors
            directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
            random.shuffle(directions)

            carved = False
            for dr, dc in directions:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    # Remove the wall between current and neighbor
                    wr = 2 * cr + 1 + dr
                    wc = 2 * cc + 1 + dc
                    self.grid[wr][wc] = 0
                    # Open the neighbor cell
                    self.grid[2 * nr + 1][2 * nc + 1] = 0
                    stack.append((nr, nc))
                    carved = True
                    break

            if not carved:
                stack.pop()



class AStarSolver:
    """
    A* pathfinding on a 2-D grid (0 = open, 1 = wall).

    Parameters
    ----------
    maze : list[list[int]]
        2-D grid where 0 = passable, 1 = wall.
    start, goal : tuple[int, int]
        Start and goal positions as (row, col).
    use_euclidean : bool
        Use Euclidean heuristic instead of Manhattan (default False).
    allow_diagonal : bool
        Allow 8-directional movement (default False).
    """

    MOVES_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    MOVES_8 = MOVES_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    def __init__(self, maze, start, goal,
                 use_euclidean=False, allow_diagonal=False):
        self.maze = maze
        self.rows = len(maze)
        self.cols = len(maze[0])
        self.start = start
        self.goal = goal
        self.heuristic = euclidean_distance if use_euclidean else manhattan_distance
        self.moves = self.MOVES_8 if allow_diagonal else self.MOVES_4

        # For visualization: ordered list of explored positions
        self.explored_order: list = []
        self.search_length: int = 0

    def _is_valid(self, row: int, col: int) -> bool:
        """Check bounds and wall collision."""
        return (0 <= row < self.rows and
                0 <= col < self.cols and
                self.maze[row][col] == 0)

    def _reconstruct_path(self, node: Node) -> list:
        """Walk parent pointers back to start."""
        path = []
        while node is not None:
            path.append(node.position)
            # pyrefly: ignore [bad-assignment]
            node = node.parent
        path.reverse()
        return path

    def solve(self) -> list:
        """
        Execute A* and return the optimal path (list of positions),
        or an empty list if the goal is unreachable.
        """
        start_node = Node(self.start)
        start_node.h = self.heuristic(self.start, self.goal)
        start_node.f = start_node.h

        open_list = []
        heapq.heappush(open_list, start_node)
        best_g = {self.start: 0.0}
        closed = set()

        while open_list:
            current = heapq.heappop(open_list)

            if current.position in closed:
                continue

            closed.add(current.position)
            self.explored_order.append(current.position)
            self.search_length += 1

            if current.position == self.goal:
                return self._reconstruct_path(current)

            for dr, dc in self.moves:
                nr, nc = current.position[0] + dr, current.position[1] + dc
                if not self._is_valid(nr, nc) or (nr, nc) in closed:
                    continue

                cost = math.sqrt(2) if (dr != 0 and dc != 0) else 1.0
                tentative_g = current.g + cost

                if tentative_g < best_g.get((nr, nc), float('inf')):
                    best_g[(nr, nc)] = tentative_g
                    nb = Node((nr, nc), parent=current)
                    nb.g = tentative_g
                    nb.h = self.heuristic((nr, nc), self.goal)
                    nb.f = nb.g + nb.h
                    heapq.heappush(open_list, nb)

        print("No path found")
        return []



C_BG       = np.array([0.10, 0.10, 0.12])    
C_WALL     = np.array([0.82, 0.82, 0.82])    
C_EXPLORED = np.array([0.20, 0.24, 0.32])    
C_PATH     = np.array([0.00, 0.75, 1.00])    
C_START    = np.array([1.00, 0.90, 0.00])    
C_GOAL     = np.array([1.00, 0.10, 0.10])   


def _build_base_image(maze):
    """Create an RGB numpy image of the raw maze (walls + open cells)."""
    rows, cols = len(maze), len(maze[0])
    img = np.zeros((rows, cols, 3))
    for r in range(rows):
        for c in range(cols):
            img[r, c] = C_WALL if maze[r][c] == 1 else C_BG
    return img


def visualize_static(maze, path, explored_order, start, goal,
                     path_length, search_length):
    """
    Draw the final solved maze as a single static figure.
    Corridor-style rendering with thick walls.
    """
    rows, cols = len(maze), len(maze[0])
    img = _build_base_image(maze)

    # Paint explored cells
    for pos in explored_order:
        if maze[pos[0]][pos[1]] == 0:
            img[pos[0], pos[1]] = C_EXPLORED

    # Paint solution path
    for pos in path:
        img[pos[0], pos[1]] = C_PATH

    # Start & goal
    img[start[0], start[1]] = C_START
    img[goal[0], goal[1]] = C_GOAL

    # ── Figure ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 9))
    fig.patch.set_facecolor('#111114')
    ax.set_facecolor('#111114')

    ax.imshow(img, interpolation='nearest', aspect='equal')

    # Subtle grid lines
    for x in range(cols + 1):
        ax.axvline(x - 0.5, color='#1e1e22', linewidth=0.3)
    for y in range(rows + 1):
        ax.axhline(y - 0.5, color='#1e1e22', linewidth=0.3)

    # Start & goal markers
    ax.plot(start[1], start[0], 's', color='#ffe600', markersize=10,
            markeredgecolor='#c4b200', markeredgewidth=1.2, zorder=5)
    ax.plot(goal[1], goal[0], 'o', color='#ff2020', markersize=9,
            markeredgecolor='#b01010', markeredgewidth=1.2, zorder=5)

    # Stats boxes
    _add_stats(ax, path_length, search_length)
    _add_legend(ax)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title('A*  Maze Solver', color='white', fontsize=18,
                 fontweight='bold', pad=14, fontfamily='monospace')
    plt.tight_layout()
    plt.savefig('maze_solution.png', dpi=150, facecolor=fig.get_facecolor())
    plt.show()


def visualize_animated(maze, path, explored_order, start, goal,
                       path_length, search_length, interval_ms=15):
    """
    Animated visualization: cells light up as A* explores, then the
    solution path is drawn in cyan.

    Parameters
    ----------
    interval_ms : int
        Delay between frames in milliseconds (lower = faster).
    """
    rows, cols = len(maze), len(maze[0])
    img = _build_base_image(maze)


    img[start[0], start[1]] = C_START
    img[goal[0], goal[1]] = C_GOAL

    fig, ax = plt.subplots(figsize=(12, 9))
    fig.patch.set_facecolor('#111114')
    ax.set_facecolor('#111114')

    im = ax.imshow(img, interpolation='nearest', aspect='equal')

    for x in range(cols + 1):
        ax.axvline(x - 0.5, color='#1e1e22', linewidth=0.3)
    for y in range(rows + 1):
        ax.axhline(y - 0.5, color='#1e1e22', linewidth=0.3)


    ax.plot(start[1], start[0], 's', color='#ffe600', markersize=10,
            markeredgecolor='#c4b200', markeredgewidth=1.2, zorder=5)
    ax.plot(goal[1], goal[0], 'o', color='#ff2020', markersize=9,
            markeredgecolor='#b01010', markeredgewidth=1.2, zorder=5)

    bbox_props = dict(boxstyle='round,pad=0.4', facecolor='#111114',
                      edgecolor='#444444', alpha=0.92)
    txt_path = ax.text(0.02, 0.97, '', transform=ax.transAxes,
                       fontsize=11, fontweight='bold', color='white',
                       va='top', ha='left', bbox=bbox_props,
                       fontfamily='monospace')
    txt_search = ax.text(0.98, 0.97, '', transform=ax.transAxes,
                         fontsize=11, fontweight='bold', color='white',
                         va='top', ha='right', bbox=bbox_props,
                         fontfamily='monospace')

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title('A*  Maze Solver  –  Live Search', color='white',
                 fontsize=18, fontweight='bold', pad=14,
                 fontfamily='monospace')

    batch = max(1, len(explored_order) // 300)
    explore_frames = []
    for i in range(0, len(explored_order), batch):
        explore_frames.append(explored_order[i:i + batch])


    path_frames = [[p] for p in path]

    total_frames = len(explore_frames) + len(path_frames) + 30

    def _update(frame_idx):
        if frame_idx < len(explore_frames):
            for pos in explore_frames[frame_idx]:
                r, c = pos
                if pos != start and pos != goal:
                    img[r, c] = C_EXPLORED
            explored_so_far = min((frame_idx + 1) * batch, len(explored_order))
            txt_search.set_text(f'A Star Search Length : {explored_so_far}')
            txt_path.set_text('A Star Path Length : …')

        elif frame_idx < len(explore_frames) + len(path_frames):
            pi = frame_idx - len(explore_frames)
            pos = path_frames[pi][0]
            r, c = pos
            if pos != start and pos != goal:
                img[r, c] = C_PATH
            txt_search.set_text(f'A Star Search Length : {search_length}')
            txt_path.set_text(f'A Star Path Length : {pi + 1}')

        else:
            txt_path.set_text(f'A Star Path Length : {path_length}')
            txt_search.set_text(f'A Star Search Length : {search_length}')

        im.set_data(img.copy())
        fig.canvas.draw_idle()

    anim = animation.FuncAnimation(
        fig, _update, frames=total_frames,
        interval=interval_ms, blit=False, repeat=False,
    )

    _add_legend(ax)
    plt.tight_layout()

    plt.show()



def _add_stats(ax, path_length, search_length):
    bbox_props = dict(boxstyle='round,pad=0.4', facecolor='#111114',
                      edgecolor='#444444', alpha=0.92)
    ax.text(0.02, 0.97, f'A Star Path Length : {path_length}',
            transform=ax.transAxes, fontsize=11, fontweight='bold',
            color='white', va='top', ha='left', bbox=bbox_props,
            fontfamily='monospace')
    ax.text(0.98, 0.97, f'A Star Search Length : {search_length}',
            transform=ax.transAxes, fontsize=11, fontweight='bold',
            color='white', va='top', ha='right', bbox=bbox_props,
            fontfamily='monospace')


def _add_legend(ax):
    legend_elems = [
        mpatches.Patch(facecolor='#ffe600', edgecolor='#c4b200', label='Start'),
        mpatches.Patch(facecolor='#ff2020', edgecolor='#b01010', label='Goal'),
        mpatches.Patch(facecolor='#00bfff', edgecolor='#008fbf', label='Path'),
        mpatches.Patch(facecolor='#333a50', edgecolor='#555555', label='Explored'),
        mpatches.Patch(facecolor='#d1d1d1', edgecolor='#aaaaaa', label='Wall'),
    ]
    ax.legend(handles=legend_elems, loc='lower right', fontsize=9,
              facecolor='#111114', edgecolor='#444444',
              labelcolor='white', framealpha=0.92)


def main():
    """
    Generate a 20×30 corridor maze, solve with A*, and display
    both static and animated visualizations.
    """

    LOGICAL_ROWS = 20   
    LOGICAL_COLS = 30  
    SEED = 42           

    gen = MazeGenerator(LOGICAL_ROWS, LOGICAL_COLS, seed=SEED)
    maze = gen.generate()

    # Start = top-left corridor cell;  Goal = bottom-right corridor cell
    start = (1, 1)
    goal = (gen.grid_rows - 2, gen.grid_cols - 2)

    print(f"Maze size : {gen.grid_rows} × {gen.grid_cols}  "
          f"(logical {LOGICAL_ROWS}×{LOGICAL_COLS})")
    print(f"Start     : {start}")
    print(f"Goal      : {goal}")

    # ── Solve ─────────────────────────────────────────────────────────
    solver = AStarSolver(maze, start, goal, use_euclidean=False)
    path = solver.solve()

    if path:
        print(f"Path found  –  {len(path)} steps,  "
              f"{solver.search_length} nodes explored")
    else:
        print("No path found.")
        return

    # ── Visualize (animated) ──────────────────────────────────────────
    print("\nLaunching animated visualization …")
    visualize_animated(
        maze, path, solver.explored_order, start, goal,
        path_length=len(path),
        search_length=solver.search_length,
        interval_ms=12,
    )


if __name__ == "__main__":
    main()
