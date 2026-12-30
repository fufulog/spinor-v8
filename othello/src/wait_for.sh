#!/bin/bash
# wait_for.sh <seconds> <file> <pattern>: returns as soon as the pattern shows up in the file
for ((i = 0; i < $1; i += 3)); do grep -q "$3" "$2" 2>/dev/null && exit 0; sleep 3; done; exit 1
