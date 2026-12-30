"""Run the resident daughter experiments. Invoke from microllm."""
import argparse
import ctypes as ct
import os
import pathlib
import subprocess

BUILD = pathlib.Path("runs/v10/build")


def load(name):
    subprocess.run(["make", "-sf", "v10/Makefile", name], check=True)
    return ct.CDLL(str(BUILD / f"{name}.so"))


def call(fn, *args):
    fn.argtypes = [ct.c_char_p if isinstance(a, str) else ct.c_int for a in args]
    fn.restype = ct.c_int
    rc = fn(*(os.fsencode(a) if isinstance(a, str) else a for a in args))
    if rc:
        raise OSError(rc, os.strerror(rc))


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=("cpu", "gpu", "swap"))
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--model", choices=("M3","S15"))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--main", type=int, default=3)
    p.add_argument("--worker", type=int, default=4)
    p.add_argument("--seed", type=int, nargs="+", default=[31337, 44321])
    p.add_argument("--prompts", type=int)
    p.add_argument("--bytes", type=int)
    p.add_argument("--repeats", type=int)
    opt = p.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE")
    allowed = os.sched_getaffinity(0)
    if not {opt.main, opt.worker} <= allowed or opt.worker == opt.main:
        p.error("choose two separate available CPU cores")
    opt.out.mkdir(parents=True, exist_ok=True)
    backend = "gpu" if opt.backend == "gpu" else "cpu"
    if backend == "gpu" and not opt.model:
        import sys
        for model in ("M3", "S15"):
            subprocess.run([sys.executable, *sys.argv, "--model", model], check=True)
        return
    lib = load(backend)
    os.sched_setaffinity(0, {opt.main})
    if opt.backend == "gpu":
        call(lib.gpu_bench, str(opt.out / f"gpu_{opt.model}.csv"), int(opt.model == "S15"),
             opt.prompts or (6 if opt.pilot else 48), opt.repeats or (1 if opt.pilot else 3), int(opt.pilot))
    if opt.backend == "cpu":
        for seed in opt.seed:
            call(lib.cpu_bench, str(opt.out / f"cpu_{seed}.csv"), f"norm_{seed}", opt.worker,
                 opt.prompts or (3 if opt.pilot else 32), opt.bytes or (2048 if opt.pilot else 8192),
                 opt.repeats or (1 if opt.pilot else 2), int(opt.pilot))


if __name__ == "__main__":
    run()
