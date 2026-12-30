#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
d=runs/loop/live
tmp=$(mktemp -d "$PWD/$d/.grade.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
sha256sum -c --quiet runs/written/code/final.sha256
tool=$(dirname "$(readlink -f "$(command -v blood)")")
grade=$PWD/runs/daughter/build/spinor_train
for arm in "$@";do
    case $arm in
        joint) paths=("$d"/joint.{42,43,44}.bin);for p in "${paths[@]}";do sha256sum -c --quiet "$p.sha256";done;;
        written)
             paths=(runs/written/code/m3.42.full.responses.bin runs/written/code/seed43/m3.43.full.responses.bin runs/written/code/seed44/m3.44.full.responses.bin);;
        *) exit 2;;
    esac
    sig() { sha256sum "${paths[@]}" "$tool/blood" "$grade" loop/grade.sh "$d/$arm.grade.csv"; }
    if [[ -s $d/$arm.grade.csv && -s $d/$arm.grade.sha256 ]] &&
        sig >"$tmp/stamp" && cmp -s "$tmp/stamp" "$d/$arm.grade.sha256";then
        echo "verified $arm";continue
    fi
    # The three columns of the archived grader hold the three seeds.
    # Keep bytes intact even for non-UTF8 frames.
    gawk 'BEGIN{RS="\0";ORS="\0"} length>180 {exit 2}
          {a[ARGIND,FNR]=$0} ENDFILE{if(FNR!=144)exit 2}
          END{for(t=0;t<18;t++)for(k=1;k<=3;k++)for(j=1;j<=8;j++)print a[k,t*8+j]}' \
        "${paths[@]}" >"$tmp/data.bin"
    box="$tmp/$arm";mkdir "$box"
    cp blood_eval/sandbox/package.blood "$box/"
    bwrap --unshare-all --die-with-parent --new-session --clearenv \
        --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib /lib64 \
        --dev /dev --proc /proc --tmpfs /tmp --dir /tmp/home \
        --ro-bind "$tool" /tool --ro-bind "$grade" /grader --ro-bind "$tmp/data.bin" /data \
        --bind "$box" /box --chdir /box --setenv HOME /tmp/home \
        --setenv PATH /tool:/usr/bin --setenv LC_ALL C --setenv BLOOD_NO_VERDICT_CACHE 1 \
        /usr/bin/prlimit --cpu=6:7 -- /grader daughter-grade /box /data 8 \
        >"$tmp/verdict" 2>"$d/$arm.grade.log" || { cat "$d/$arm.grade.log" >&2;exit 1; }
    gawk -F, -v OFS=, 'BEGIN{a["base"]=42;a["copy"]=43;a["daughter"]=44}
        NR==1{print "task","seed","draw","checked","passed";next}
        !($2 in a)||NF!=5 {exit 1}
        {print $1,a[$2],$3,$4,$5}
        END{if(NR!=433)exit 1}' "$tmp/verdict" >"$tmp/grade.csv"
    mv "$tmp/grade.csv" "$d/$arm.grade.csv"
    sig >"$tmp/stamp";mv "$tmp/stamp" "$d/$arm.grade.sha256"
    gawk -F, -v tag="$arm" 'NR>1{c+=$4;p+=$5}END{print tag,c,p,NR-1}' "$d/$arm.grade.csv"
done
