"""Build helium_depth and helium_search (reusing Stockfish search, no NNUE)."""
import concurrent.futures, pathlib, subprocess
H = pathlib.Path(__file__).resolve().parent
SF = H / "sf" / "src"
OUT = H / ".build_helium"
BASE = "attacks bitboard movegen position".split()
SEARCH = "benchmark main misc movepick search thread timeman tt uci ucioption tune syzygy/tbprobe nnue/nnue_accumulator nnue/features/k32h3 nnue/features/full_threats nnue/features/pp_3wide engine score memory".split()
FLAGS = "-std=c++20 -march=native -O3 -DNDEBUG -DUSE_AVX2 -DUSE_SSE41 -DUSE_SSSE3 -DUSE_SSE2 -DUSE_POPCNT -DUSE_PEXT -DNNUE_EMBEDDING_OFF -pthread -ffunction-sections -fdata-sections -fno-math-errno".split() + ["-I", str(SF), "-I", str(H)]

def main():
    OUT.mkdir(exist_ok=True)
    def build(name):
        src = (H if name.startswith("helium_") else SF) / (name + ".cpp")
        obj = OUT / (src.stem + ".o")
        stamp = max(src.stat().st_mtime, (H / "helium_eval.h").stat().st_mtime if name.startswith("helium_") else 0.0)
        if not obj.exists() or obj.stat().st_mtime < stamp:
            subprocess.run(["g++", *FLAGS, "-c", str(src), "-o", str(obj)], cwd=OUT, check=True)
        return obj
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        objs = list(pool.map(build, BASE + SEARCH))
    for name, tail, size in [("helium_depth", "helium_depth", 4), ("helium_search", "helium_bridge", len(objs))]:
        subprocess.run(["g++", "-Wl,--gc-sections", "-pthread", "-o", OUT / name, build(tail), *objs[:size]], check=True, cwd=OUT)
        print(name, (OUT / name).stat().st_size, "bytes")

if __name__ == "__main__":
    main()
