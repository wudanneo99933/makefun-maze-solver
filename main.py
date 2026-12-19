"""Fastest-maze entry: shortest S->E path length per maze, or -1.

Strategy, cheapest proof first:
1. Trivial cases (adjacent, no walls, 1-D, straight line, sealed endpoint).
2. Monotone-path DP with row bitsets: if a path using only moves toward E
   exists, its length is the Manhattan distance, which is optimal. This
   settles open grids, lattices, room grids and most low-density random
   mazes in a few milliseconds even at 300k cells.
3. Budget-capped A* (Manhattan heuristic) for low wall density, where the
   optimum is usually a small detour over Manhattan. If the expansion
   budget runs out the search is abandoned, never guessed.
4. Bidirectional BFS on a wall-padded byte grid, expanding the smaller
   frontier one level at a time. This is the exact fallback for corridor,
   perfect, dense and no-path mazes.

Input (grader): the only file in $MAKEFUN_INPUT_DIR (default /input) is
<id>.in holding one or more mazes separated by exactly one empty line, no
count line. Answers go one per line to $MAKEFUN_OUTPUT_DIR/<id>.out.
With no .in file present it reads stdin and writes stdout (local testing).
"""

import heapq
import os
import sys

# bytes.translate table: open cells ('.', 'S', 'E') -> '1', everything else '0'
_BITS = bytes(49 if c in b".SE" else 48 for c in range(256))
_WALL = 35  # '#'
_OPEN = 46  # '.'


def _monotone(seg, width, stride, sr, sc, er, ec):
    """Manhattan distance if a toward-E-only path exists, else None.

    Row reachable sets are Python ints (bit width-1-c for column c), so a
    whole row propagates in a few big-int ops. Horizontal spread inside a
    row uses Kogge-Stone style doubling against the open-cell mask.
    """
    dr = 1 if er > sr else -1
    dc = 1 if ec > sc else -1
    lo, hi = (sc, ec) if sc <= ec else (ec, sc)
    mask = ((1 << (hi - lo + 1)) - 1) << (width - 1 - hi)
    reach = 1 << (width - 1 - sc)
    r = sr
    while True:
        row = seg[r * stride:r * stride + width]
        open_mask = int(row.translate(_BITS), 2) & mask
        reach &= open_mask
        if not reach:
            return None
        x = reach
        gen = open_mask
        k = 1
        if dc > 0:  # columns increase, bit positions decrease
            while gen and k <= width:
                x |= gen & (x >> k)
                gen &= gen >> k
                k <<= 1
        else:
            while gen and k <= width:
                x |= gen & (x << k)
                gen &= gen << k
                k <<= 1
        reach = x & mask
        if r == er:
            if (reach >> (width - 1 - ec)) & 1:
                return abs(er - sr) + abs(ec - sc)
            return None
        r += dr


def _padded(seg, width, stride, s, e):
    """Byte grid with a wall row above/below; newlines guard the sides,
    so neighbour checks need no bounds tests and never wrap."""
    grid = bytearray(b"#" * width + b"\n" + seg + b"\n" + b"#" * width)
    return grid, s + stride, e + stride


def _astar(seg, width, stride, s, e, er, ec, budget):
    """A* with Manhattan heuristic. Exact answer, -1, or None if the
    expansion budget is exhausted (caller falls back to BFS)."""
    grid, s, e = _padded(seg, width, stride, s, e)
    er += 1  # padding adds one wall row above the maze
    g = [-1] * len(grid)
    g[s] = 0
    sr, sc = divmod(s, stride)
    heap = [(abs(sr - er) + abs(sc - ec), 0, s)]
    push = heapq.heappush
    pop = heapq.heappop
    pops = 0
    while heap:
        _f, neg_g, idx = pop(heap)
        gg = -neg_g
        if idx == e:
            return gg
        if gg != g[idx]:
            continue
        pops += 1
        if pops > budget:
            return None
        r, c = divmod(idx, stride)
        ng = gg + 1
        for nb, nr, nc in ((idx - 1, r, c - 1), (idx + 1, r, c + 1),
                           (idx - stride, r - 1, c), (idx + stride, r + 1, c)):
            if grid[nb] == _OPEN or nb == e:
                if g[nb] < 0 or ng < g[nb]:
                    g[nb] = ng
                    push(heap, (ng + abs(nr - er) + abs(nc - ec), -ng, nb))
    return -1


def _bidir(seg, width, stride, s, e):
    """Bidirectional BFS, smaller frontier first, one level at a time.

    Marks: 1 = reached from S, 2 = reached from E. Meeting the other
    mark while expanding level da (resp. db) proves da + db moves: the
    other cell must sit in the other frontier, because had it been
    expanded earlier it would have claimed or met this cell then.
    """
    grid, s, e = _padded(seg, width, stride, s, e)
    grid[s] = 1
    grid[e] = 2
    fa = [s]
    fb = [e]
    da = 0
    db = 0
    g = grid
    while fa and fb:
        if len(fa) <= len(fb):
            da += 1
            new = []
            ap = new.append
            for idx in fa:
                nb = idx - 1
                v = g[nb]
                if v == _OPEN:
                    g[nb] = 1
                    ap(nb)
                elif v == 2:
                    return da + db
                nb = idx + 1
                v = g[nb]
                if v == _OPEN:
                    g[nb] = 1
                    ap(nb)
                elif v == 2:
                    return da + db
                nb = idx - stride
                v = g[nb]
                if v == _OPEN:
                    g[nb] = 1
                    ap(nb)
                elif v == 2:
                    return da + db
                nb = idx + stride
                v = g[nb]
                if v == _OPEN:
                    g[nb] = 1
                    ap(nb)
                elif v == 2:
                    return da + db
            fa = new
        else:
            db += 1
            new = []
            ap = new.append
            for idx in fb:
                nb = idx - 1
                v = g[nb]
                if v == _OPEN:
                    g[nb] = 2
                    ap(nb)
                elif v == 1:
                    return da + db
                nb = idx + 1
                v = g[nb]
                if v == _OPEN:
                    g[nb] = 2
                    ap(nb)
                elif v == 1:
                    return da + db
                nb = idx - stride
                v = g[nb]
                if v == _OPEN:
                    g[nb] = 2
                    ap(nb)
                elif v == 1:
                    return da + db
                nb = idx + stride
                v = g[nb]
                if v == _OPEN:
                    g[nb] = 2
                    ap(nb)
                elif v == 1:
                    return da + db
            fb = new
    return -1


def _sealed(seg, width, stride, height, idx, r, c):
    """True when every in-grid neighbour of idx is a wall."""
    if c > 0 and seg[idx - 1] != _WALL:
        return False
    if c + 1 < width and seg[idx + 1] != _WALL:
        return False
    if r > 0 and seg[idx - stride] != _WALL:
        return False
    if r + 1 < height and seg[idx + stride] != _WALL:
        return False
    return True


def solve_maze(seg):
    """Shortest path length in moves for one maze (bytes, LF-joined rows)."""
    nl = seg.find(b"\n")
    width = nl if nl >= 0 else len(seg)
    stride = width + 1
    height = seg.count(b"\n") + 1
    s = seg.find(b"S")
    e = seg.find(b"E")
    sr, sc = divmod(s, stride)
    er, ec = divmod(e, stride)
    manhattan = abs(er - sr) + abs(ec - sc)
    if manhattan == 1:
        return 1
    walls = seg.count(b"#")
    if walls == 0:
        return manhattan
    if height == 1 or width == 1:
        lo, hi = (s, e) if s < e else (e, s)
        return manhattan if b"#" not in seg[lo:hi] else -1
    if sr == er:
        lo, hi = (s, e) if s < e else (e, s)
        if b"#" not in seg[lo:hi]:
            return manhattan
    elif sc == ec:
        step = stride if e > s else -stride
        i = s
        clear = True
        while i != e:
            i += step
            if seg[i] == _WALL:
                clear = False
                break
        if clear:
            return manhattan
    if (_sealed(seg, width, stride, height, s, sr, sc)
            or _sealed(seg, width, stride, height, e, er, ec)):
        return -1
    ans = _monotone(seg, width, stride, sr, sc, er, ec)
    if ans is not None:
        return ans
    cells = width * height
    if cells > 4000 and walls * 10 < cells * 3:
        ans = _astar(seg, width, stride, s, e, er, ec,
                     budget=min(20000, cells // 8))
        if ans is not None:
            return ans
    return _bidir(seg, width, stride, s, e)


def solve_file(data):
    """Answers text for a whole test file (mazes split by one empty line)."""
    data = data.rstrip(b"\n")
    if not data:
        return ""
    return "\n".join(str(solve_maze(seg)) for seg in data.split(b"\n\n")) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                answers = solve_file(fh.read())
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
                fh.write(answers)
    else:
        data = sys.stdin.buffer.read()
        if data:
            sys.stdout.write(solve_file(data))


if __name__ == "__main__":
    main()
