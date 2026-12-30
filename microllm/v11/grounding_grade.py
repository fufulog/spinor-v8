"""Run only the study fixtures in separate, restricted Blood packages on Linux."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from audit_grounding import MICRO

TOOLCHAIN=Path(shutil.which("blood")).resolve().parent
PACKAGE=(MICRO/"blood_eval/sandbox/package.blood").read_text()
SUMMARY=re.compile(r"picked=(\d+) executed=(\d+) passed=(\d+) failed=(\d+) skipped=(\d+) refused=(\d+)")


def grade(job):
    source, tests = job
    n=len(re.findall(r'(?m)^test "',tests))
    assert n>0
    with tempfile.TemporaryDirectory(prefix="blood-ground-") as tmp:
        base=Path(tmp)
        (base/"package.blood").write_text(PACKAGE)
        (base/"lib.blood").write_text(source+"\n\n"+tests)
        cmd=["bwrap","--unshare-all","--die-with-parent","--clearenv","--setenv","PATH","/usr/bin",
             "--setenv","HOME","/tmp","--setenv","BLOOD_NO_VERDICT_CACHE","1",
             "--ro-bind","/usr","/usr","--symlink","usr/lib","/lib","--symlink","usr/lib","/lib64",
             "--symlink","usr/bin","/bin","--ro-bind",str(TOOLCHAIN),"/toolchain",
             "--proc","/proc","--dev","/dev","--tmpfs","/tmp","--bind",tmp,"/case","--chdir","/case",
             "/usr/bin/prlimit","--as=2147483648","--core=0","--fsize=67108864","--cpu=6","--",
             "/toolchain/blood","test","--engine","native","--timeout","1","--fail-fast"]
        try:
            p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             encoding="utf8",errors="replace",timeout=20)
        except subprocess.TimeoutExpired:
            return "limit","grader exceeded 20 seconds"
    log=p.stdout
    summary=SUMMARY.search(log)
    if not summary:
        raise RuntimeError(f"Unknown grader result {p.returncode}: {log[:500]}")
    picked,executed,passed,failed,skipped,refused=map(int,summary.groups())
    if p.returncode==0 and (picked,executed,passed,failed,skipped,refused)==(n,n,n,0,0,0):
        return "PASS",log[:1200]
    if refused or not executed: verdict="nocompile"
    elif "timed out" in log or "timeout after" in log: verdict="timeout"
    elif "blood trap" in log: verdict="trap"
    elif failed: verdict="wrong"
    else: raise RuntimeError(f"Invalid success for {n} tests: {log[:500]}")
    return verdict,log[:1200]


def run_unique(inputs, workers=8):
    unique=list(dict.fromkeys(inputs))
    with ThreadPoolExecutor(workers) as pool:
        return dict(zip(unique,pool.map(grade,unique)))
