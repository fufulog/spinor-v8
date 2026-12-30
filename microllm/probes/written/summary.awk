# Join the structure flags to the compiler results after choosing candidates.
# Include abstentions as failures. The fallback is the first draw.
BEGIN {
    OFS=","
    split("base copy daughter",arms," ")
    if (!draws) draws=8
}
FNR==1 { next }
ARGIND==1 {
    if (NF!=7 || $1!=int(k/(3*draws)) || $2!=arms[1+int(k/draws)%3] ||
        $3!=k%draws || $5!~/^[01]$/ || $6!~/^[01]$/) exit 1
    if ($5 && !(($1,$2) in brace)) brace[$1,$2]=$3
    if ($6 && !(($1,$2) in valid)) valid[$1,$2]=$3
    balanced[$1,$2]+=$6
    k++
    next
}
{
    t=int(r/(3*draws))
    if (NF!=5 || $2!=arms[1+int(r/draws)%3] || $3!=r%draws ||
        $4!~/^[01]$/ || $5!~/^[01]$/ || $5>$4) exit 1
    if (t in task && task[t]!=$1) exit 1
    task[t]=$1
    accumulate("all",$2)
    accumulate($1~/^kernel_/?"kernel":"core",$2)
    r++
}
function accumulate(group,arm,  a) {
    a=group SUBSEP arm
    if (!$3) {
        tasks[a]++
        first_check[a]+=$4
        first_pass[a]+=$5
        count[a]+=balanced[t,arm]
    }
    if ($3==brace[t,arm]+0) brace_check[a]+=$4
    if ($3==valid[t,arm]+0) {
        filtered_check[a]+=$4
        filtered_pass[a]+=$5
    }
    if ($4 && !saw_check[t,a]++) any_check[a]++
    if ($5 && !saw_pass[t,a]++) any_pass[a]++
    checked[a]+=$4
    passed[a]+=$5
}
END {
    if (!r || r!=k || r%(3*draws)) exit 1
    print "suite","arm","tasks","draws_each","balanced","checked","passed","check_first","pass_first","check_brace","check_balanced","pass_balanced","any_check","any_pass"
    split("all core kernel",groups," ")
    for (j=1;j<=3;j++) for (i=1;i<=3;i++) {
        a=groups[j] SUBSEP arms[i]
        if (tasks[a]) print groups[j],arms[i],tasks[a],draws,count[a],checked[a],passed[a],first_check[a],first_pass[a],brace_check[a],filtered_check[a],filtered_pass[a],any_check[a]+0,any_pass[a]+0
    }
}
