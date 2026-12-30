BEGIN { split("base copy daughter",arms," ") }
NR==1 { next }
{
    if ($3!=arms[1+rows%3] || NF!=7) exit 1
    a=$3
    sum[a]+=$4
    exact16[a]+=($4>=16)
    exact64[a]+=($4==64)
    repeats[a]+=$6
    ref[a]+=$7
    rows++
}
END {
    if (!rows || rows%3) exit 1
    print "arm,prompts,mean_prefix,exact_first_16,exact_64,repeated_16,reference_repeated_16"
    for (i=1;i<=3;i++) {
        a=arms[i]
        printf "%s,%d,%.7f,%d,%d,%d,%d\n",a,rows/3,sum[a]/(rows/3),exact16[a],exact64[a],repeats[a],ref[a]
    }
}
