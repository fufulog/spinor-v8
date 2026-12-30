# Hold only the evaluation documents in memory. Compare exact file bodies,
# ignoring repository/filename comments and boundary whitespace.
BEGIN { RS="\0"; OFS=","; print "corpus,docs,matched_validation,matched_test" }
{
    if (ARGIND<3 && length($0)<4097) next
    sub(/^\/\/ repo: [^\n]*\n/,"")
    sub(/^\/\/ file: [^\n]*\n/,"")
    sub(/^[ \r\t\n]+/,"")
    # Reverse scan only the actual suffix. Avoid quadratic whitespace regex matches.
    end=length($0)
    while (end>0 && substr($0,end,1)~/[ \r\t\n]/) end--
    if (!end) next
    if (end<length($0)) $0=substr($0,1,end)
    if (ARGIND==1) val[$0]++
    else if (ARGIND==2) test[$0]++
    else if ($0 in val || $0 in test) {
        if (!seen[$0]++) {v+=val[$0];t+=test[$0]}
    }
}
ENDFILE {
    if (ARGIND>=3) print FILENAME,FNR,v+0,t+0
    v=t=0
    delete seen
}
