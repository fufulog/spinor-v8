set pagination off
set confirm off
set debuginfod enabled off
set disable-randomization off
set print thread-events off
set environment OMP_WAIT_POLICY PASSIVE
break *init_smodel if $rdx==42
run
set $weights=$rsi
break GOMP_parallel
python
import hashlib,gdb
weights=int(gdb.parse_and_eval("$weights"))
out=open("trace.csv","w")
for step in range(1000):
    gdb.execute('continue',to_string=True)
    a=gdb.selected_inferior().read_memory(weights,959668)
    out.write(str(step)+","+hashlib.sha256(a).hexdigest()+"\n")
    out.flush()
out.close()
end
quit
