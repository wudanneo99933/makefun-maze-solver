"""Correctness fuzz + category benchmarks for main.py. Run: python3 test_maze.py"""
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import solve_file, solve_maze


def plain(seg):
    rows = seg.split(b"\n")
    R, C = len(rows), len(rows[0])
    s = e = None
    for r, row in enumerate(rows):
        if b"S" in row:
            s = (r, row.index(b"S"))
        if b"E" in row:
            e = (r, row.index(b"E"))
    dist = {s: 0}
    dq = deque([s])
    while dq:
        r, c = dq.popleft()
        if (r, c) == e:
            return dist[(r, c)]
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < R and 0 <= nc < C and rows[nr][nc] != 35 \
                    and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                dq.append((nr, nc))
    return -1


def fuzz(trials=6000, seed=7):
    rng = random.Random(seed)
    for _ in range(trials):
        R = rng.randint(1, 16)
        C = rng.randint(1, 16)
        if R * C < 2:
            continue
        p = rng.choice([0.0, 0.1, 0.25, 0.4, 0.6])
        cells = [35 if rng.random() < p else 46 for _ in range(R * C)]
        i, j = rng.sample(range(R * C), 2)
        cells[i] = 83
        cells[j] = 69
        seg = b"\n".join(bytes(cells[r * C:(r + 1) * C]) for r in range(R))
        assert solve_maze(seg) == plain(seg), seg
    print(f"fuzz {trials} ok")


def edges():
    cases = {
        b"SE": 1, b"ES": 1, b"S\nE": 1, b"S#E": -1, b"S.E": 2,
        b"S.\n.E": 2, b"S#\n#E": -1, b".S.\n###\n..E": -1,
        b"S..#\n##.#\n...E": 5,
        b"....\n.S#.\n..#E\n....": 5,
        b"S" + b"." * 1898 + b"E": 1899,
        b"\n".join([b"S"] + [b"."] * 1198 + [b"E"]): 1199,
        b"S#\n#E": -1,  # diagonal does not count
        b"..E\nS..": 3,  # no wrap from row end to next row start
    }
    for seg, want in cases.items():
        got = solve_maze(seg)
        assert got == want, (seg, want, got)
    # whole-file format: mazes split by one empty line, trailing LF
    data = b"SE\n\nS#E\n\nS..\n##.\n..E\n"
    assert solve_file(data) == "1\n-1\n4\n", solve_file(data)
    print("edges ok")


def io_test():
    with tempfile.TemporaryDirectory() as td:
        in_dir = os.path.join(td, "input")
        out_dir = os.path.join(td, "output")
        os.makedirs(in_dir)
        with open(os.path.join(in_dir, "f01.in"), "wb") as fh:
            fh.write(b"S.E\n\nS#E\n")
        env = dict(os.environ, MAKEFUN_INPUT_DIR=in_dir,
                   MAKEFUN_OUTPUT_DIR=out_dir)
        subprocess.run([sys.executable, "-P", "-s",
                        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "main.py")],
                       env=env, check=True, stdin=subprocess.DEVNULL)
        with open(os.path.join(out_dir, "f01.out")) as fh:
            assert fh.read() == "2\n-1\n"
    print("io ok")


# ---- synthetic categories mirroring the hidden-test description ----
def gen_random(R, C, p, seed):
    rng = random.Random(seed)
    grid = [bytearray(35 if rng.random() < p else 46 for _ in range(C))
            for _ in range(R)]
    grid[0][0] = 83
    grid[R - 1][C - 1] = 69
    return b"\n".join(bytes(r) for r in grid)


def gen_perfect(R, C, seed, loops=0):
    rng = random.Random(seed)
    grid = [bytearray(b"#" * C) for _ in range(R)]
    stack = [(1, 1)]
    grid[1][1] = 46
    while stack:
        r, c = stack[-1]
        nbrs = [(r + dr, c + dc) for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2))
                if 0 < r + dr < R - 1 and 0 < c + dc < C - 1
                and grid[r + dr][c + dc] == 35]
        if not nbrs:
            stack.pop()
            continue
        nr, nc = rng.choice(nbrs)
        grid[(r + nr) // 2][(c + nc) // 2] = 46
        grid[nr][nc] = 46
        stack.append((nr, nc))
    for _ in range(loops):  # knock extra walls -> looped maze
        r = rng.randrange(1, R - 1)
        c = rng.randrange(1, C - 1)
        if grid[r][c] == 35:
            grid[r][c] = 46
    grid[1][1] = 83
    grid[R - 2][C - 2] = 69
    return b"\n".join(bytes(r) for r in grid)


def gen_serpentine(R, C):
    grid = []
    for r in range(R):
        if r % 2 == 0:
            grid.append(bytearray(b"." * C))
        else:
            row = bytearray(b"#" * C)
            row[C - 1 if (r // 2) % 2 == 0 else 0] = 46
            grid.append(row)
    grid[0][0] = 83
    grid[R - 1][C - 1 if ((R - 1) // 2) % 2 == 0 else 0] = 69
    return b"\n".join(bytes(r) for r in grid)


def gen_lattice(R, C):
    grid = [bytearray(b"." * C) for _ in range(R)]
    for r in range(1, R, 2):
        for c in range(1, C, 2):
            grid[r][c] = 35
    grid[0][0] = 83
    grid[R - 1][C - 1] = 69
    return b"\n".join(bytes(r) for r in grid)


def gen_rooms(R, C, room=25, seed=3):
    rng = random.Random(seed)
    grid = [bytearray(b"." * C) for _ in range(R)]
    for r in range(room, R, room):
        for c in range(C):
            grid[r][c] = 35
        for _ in range(2):
            grid[r][rng.randrange(C)] = 46
    for c in range(room, C, room):
        for r in range(R):
            grid[r][c] = 35
        for _ in range(2):
            grid[rng.randrange(R)][c] = 46
    grid[0][0] = 83
    grid[R - 1][C - 1] = 69
    return b"\n".join(bytes(r) for r in grid)


def gen_nopath(R, C, seed):
    seg = gen_random(R, C, 0.15, seed)
    rows = [bytearray(r) for r in seg.split(b"\n")]
    for r in range(R):
        rows[r][C // 2] = 35
    rows[0][0] = 83
    rows[R - 1][C - 1] = 69
    return b"\n".join(bytes(r) for r in rows)


def bench(name, seg, reps=3):
    best = 9e9
    ans = None
    for _ in range(reps):
        t = time.perf_counter()
        ans = solve_maze(seg)
        best = min(best, time.perf_counter() - t)
    print(f"{name:34s} {best * 1000:8.1f} ms  ans={ans}")


def benchmarks():
    bench("open no walls 500x600", gen_random(500, 600, 0.0, 1))
    bench("open p=.015 500x600", gen_random(500, 600, 0.015, 2))
    bench("random p=.12 450x700", gen_random(450, 700, 0.12, 9))
    bench("random p=.25 450x700", gen_random(450, 700, 0.25, 3))
    bench("random p=.37 450x700", gen_random(450, 700, 0.37, 10))
    bench("perfect 551x551", gen_perfect(551, 551, 5), reps=2)
    bench("looped 551x551", gen_perfect(551, 551, 5, loops=8000), reps=2)
    bench("serpentine 400x800", gen_serpentine(400, 800), reps=2)
    bench("lattice 500x600", gen_lattice(500, 600))
    bench("rooms 500x600", gen_rooms(500, 600))
    bench("no-path wall line 450x700", gen_nopath(450, 700, 6))
    bench("dense p=.55 450x700", gen_random(450, 700, 0.55, 11))
    # a whole fake test file: ~320k cells mixed
    parts = [gen_random(200, 300, 0.25, 21), gen_perfect(301, 301, 22),
             gen_random(150, 400, 0.02, 23), gen_lattice(200, 250),
             gen_nopath(120, 300, 24)]
    data = b"\n\n".join(parts) + b"\n"
    t = time.perf_counter()
    out = solve_file(data)
    print(f"{'mixed file ~320k cells':34s} "
          f"{(time.perf_counter() - t) * 1000:8.1f} ms  ans={out.split()}")


if __name__ == "__main__":
    fuzz()
    edges()
    io_test()
    benchmarks()
