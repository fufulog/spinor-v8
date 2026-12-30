# Each group contains target and donor files. Resample whole groups.
function compare(left,right,control,candidate,  i,j,b,g,wins,size,delta,seed,draws,v) {
    seed=7281
    for (b=1;b<=20000;b++) {
        size=delta=0
        for (j=0;j<groups;j++) {
            seed=(seed*48271)%2147483647
            i=int(seed*groups/2147483647)
            size+=counts[i];delta+=losses[i,left]-losses[i,right]
        }
        draws[b]=delta/size
    }
    asort(draws,v,"@val_num_asc")
    for (i=1;i<=n;i++) wins+=(row[i,left]>row[i,right])
    printf "%s,%s,%d,%d,%s,%s,%.7f,%.7f,%.7f,%.7f,%.7f,%d\n",model,arch,n,groups,control,candidate,total[left]/n,total[right]/n,(total[left]-total[right])/n,v[501],v[19500],wins
}
BEGIN {
    print "parent,arch,files,groups,control,candidate,control_bpb,candidate_bpb,gain,low,high,files_won"
}
FNR==1 {
    delete counts;delete losses;delete total;delete row;delete seen
    groups=n=0
    next
}
{
    if (NF!=11 || $5<1 || ($4 in seen)) exit 1
    seen[$4]=1
    if (FNR==2) {model=$1;arch=$2}
    if ($1!=model || $2!=arch) exit 1
    g=$3
    if (g>=groups) groups=g+1
    counts[g]++
    n++
    for (j=6;j<=11;j++) {
        row[n,j]=$j
        losses[g,j]+=$j
        total[j]+=$j
    }
}
ENDFILE {
    if (!n) exit 1
    for (i=0;i<groups;i++) if (counts[i]<3) exit 1
    compare(6,7,"original","weights")
    compare(8,7,"other_weights","weights")
    compare(6,9,"original","table")
    compare(10,9,"other_table","table")
    compare(6,11,"original","both")
    compare(11,9,"both","table")
}
