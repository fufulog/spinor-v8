# Filename heuristic and exact duplicate check. Use LC_ALL=C so lengths
# are byte counts. Strip the filename line before comparison.
BEGIN { RS="\0"; OFS="," }
ARGIND<=3 {
    if (FNR==1) off=0
    size=length($0)
    if (size>=4097 || (ARGIND==1 && size)) {
        src=$0
        name=substr(src,10,index(src,"\n")-10)
        if (sub(/^\/\/ file: [^\n]*\n/,"",src)!=1) exit 1
        if (ARGIND==1) train[src]=1
        else {
            splitid=ARGIND==2?"val":"test"
            long_docs[splitid]++
            dupe[splitid]+=(src in train)
            if (ARGIND==2) valid[src]=1
            else {
                from_val+=(src in valid)
                non_test[off]=(name!~/(test|tests)\.blood$/)
            }
        }
    }
    off+=size+1
    next
}
ENDFILE { if (ARGIND==3) { RS="\n"; FS="," } }
FNR==1 { next }
{
    if (!($1 in non_test)) exit 1
    a=substr(FILENAME,index(FILENAME,"test/")+5,2)
    docs[a]++
    if (non_test[$1]) {
        f[a]++
        bytes[a]+=$2
        base[a]+=$3
        copy[a]+=$4
        pred[a]+=$7
    }
    hits[a]+=$8
    targets[a]+=$2
    hit_delta[a]+=$9
    miss_delta[a]+=$10
    early[a]+=$11
    early_delta[a]+=$12
    late_delta[a]+=$13
}
END {
    if (!long_docs["test"] || !long_docs["val"]) exit 1
    print "eligible val/test files",long_docs["val"],long_docs["test"]
    print "val/test bodies duplicated in train",dupe["val"],dupe["test"]
    print "test bodies duplicated in val",from_val+0
    print "parent,non_test_files,non_test_bytes,base,copy,daughter,hit_gain,miss_gain,first_window_gain,later_gain"
    split("m3 v5",models," ")
    for (i=1;i<=2;i++) {
        a=models[i]
        if (docs[a]!=3*long_docs["test"] || !bytes[a]) exit 1
        printf "%s,%d,%d,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f\n",a,f[a]/3,bytes[a]/3,base[a]/bytes[a],copy[a]/bytes[a],pred[a]/bytes[a],-hit_delta[a]/hits[a],-miss_delta[a]/(targets[a]-hits[a]),-early_delta[a]/early[a],-late_delta[a]/(targets[a]-early[a])
    }
}
