# Usage: LC_ALL=C gawk -F, -f probes/episodic/summary.awk runs/episodic/m3.csv
# Paired file-cluster bootstrap. Reuse a deterministic sequence of indices.
NR == 1 { next }
$4 == "base" {
    if (seen[$1]++) exit 1
    files++
    count[files]=$2
    total+=$2
}
{
    if (!($4 in id)) { id[$4]=++arms; name[arms]=$4 }
    j=id[$4]
    if ($2!=count[files] || (files,j) in bits) exit 1
    bits[files,j]=$5
    sums[j]+=$5
    copies[j]+=$6
    hits[j]+=$7
    won[j]+=($5<bits[files,1])
    if (j>1) delta[files,j]=$5-bits[files,1]
}
END {
    if (files<2 || arms<2 || NR!=files*arms+1 || name[1]!="base") exit 1
    print "arm,files,targets,bpb,delta,lo95,hi95,files_improved,coverage,accuracy_on_copies"
    # 2,000 bootstrap replicates, one resampled file per original file.
    seed=9137
    reps=2000
    for (k=1;k<=reps;k++) {
        n=0
        for(j=2;j<=arms;j++) b[j]=0
        for(i=1;i<=files;i++) {
            seed=(seed*48271)%2147483647
            f=1+int(files*seed/2147483647)
            n+=count[f]
            for(j=2;j<=arms;j++) b[j]+=delta[f,j]
        }
        for(j=2;j<=arms;j++) boot[j,k]=b[j]/n
    }
    for (j=1;j<=arms;j++) {
        lo=hi=0
        if (j>1) {
            for(k=1;k<=reps;k++) v[k]=boot[j,k]
            asort(v,v,"@val_num_asc")
            lo=v[50]; hi=v[1951]
        }
        printf "%s,%d,%d,%.8f,%.8f,%.8f,%.8f,%d,%.8f,%s\n",name[j],files,total,sums[j]/total,(sums[j]-sums[1])/total,lo,hi,won[j],copies[j]/total,copies[j]?sprintf("%.8f",hits[j]/copies[j]):""
    }
}
