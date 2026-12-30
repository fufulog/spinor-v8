# Usage: gawk -F, -f probes/episodic/completions.awk runs/episodic/completions.csv
NR == 1 { next }
{
    if (NF != 7 || $4 < 0 || $4 > $5 || $5 > 64) exit 1
    if (NR % 2 == 0) {
        if ($3 != "base" || seen[$1]++) exit 1
        file=$1; target=$2; baseline=$4; ref=$7
    } else {
        if ($3 != "gated" || $1 != file || $2 != target || $7 != ref) exit 1
        win+=($4>baseline); loss+=($4<baseline); tie+=($4==baseline)
        reference+=ref
    }
    sum[$3]+=$4
    n16[$3]+=($4>=16); n32[$3]+=($4>=32); n64[$3]+=($4==64)
    repeated[$3]+=$6
}
END {
    n=win+loss+tie
    if (n < 1 || NR != 2*n+1) exit 1
    print "arm,files,mean_prefix,at_least_16,at_least_32,exact_64,repeated_16,reference_repeated_16"
    for (i=0;i<2;i++) {
        a=i ? "gated" : "base"
        printf "%s,%d,%.6f,%d,%d,%d,%d,%d\n",a,n,sum[a]/n,n16[a],n32[a],n64[a],repeated[a],reference
    }
    printf "gated prefix wins %d, losses %d, ties %d\n",win,loss,tie > "/dev/stderr"
}
