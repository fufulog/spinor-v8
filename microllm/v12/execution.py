"""Grade the actual completions, isolated from host data, and deduplicate identical work."""
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

from cases import OUT, MICRO, SETS, digest
sys.path.insert(0, str(MICRO/"v11"))
from grounding_grade import grade, TOOLCHAIN, PACKAGE

DB=OUT/"eval"/"native.sqlite"
CACHE=hashlib.sha256((digest(TOOLCHAIN/"blood")+PACKAGE+digest(MICRO/"v11/grounding_grade.py")).encode()).digest()


def key(job):
    return hashlib.sha256(CACHE+b"\0"+job[0].encode()+b"\0"+job[1].encode()).digest()


def graded(jobs,workers=5):
    table={key(j):j for j in jobs}
    verdicts={}
    con=sqlite3.connect(DB,timeout=60)
    try:
        con.execute("create table if not exists checks (id blob primary key,label text,log text)")
        for k in table:
            r=con.execute("select label, log from checks where id=?",(k,)).fetchone()
            if r is not None:
                verdicts[table[k]]=r
        todo=[job for job in table.values() if job not in verdicts]
        print(f"Blood {len(table)} distinct jobs, {len(todo)} new",flush=True)
        with ThreadPoolExecutor(workers) as pool:
            for i,(job,result) in enumerate(zip(todo,pool.map(grade,todo))):
                label,log=result
                if label=="limit" or re.search(r"(?:out of memory|allocation failed|cannot allocate memory)",log,re.I):
                    raise RuntimeError(f"Grading resource error {log[:256]}")
                verdicts[job]=result
                con.execute("insert or replace into checks values (?,?,?)",(key(job),label,log))
                if i%24==23:
                    con.commit()
        con.commit()
    finally:
        con.close()
    return verdicts


def task(prompt,body,tests):
    # The only elided input is the fixture's non-executable documentation.
    # The full demo, declarations, generated text and tests are preserved.
    source=re.sub(r"(?m)^///[^\n]*\n","",prompt)+body
    return (source,tests)


def grade_arms(rows, streams, workers=5):
    todo={}
    for arm,outputs in streams.items():
        for r in rows:
            label=r["key"]
            pre=r["without"] if arm=="absent" else r["prompt"]
            todo[arm,label]=task(pre,outputs[label],r["tests"])
    results=graded(todo.values(),workers)
    return {arm:{r["key"]:results[todo[arm,r["key"]]][0] for r in rows} for arm in streams}
