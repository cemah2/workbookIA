#!/bin/bash
# Run a command under a memory watchdog: kill its process group when MemAvailable < 1.5 GB (container of 7 GB).
setsid "$@" &
pid=$!
peak=0
while kill -0 $pid 2>/dev/null; do
  avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  used=$(( 8023 - avail )); [ $used -gt $peak ] && peak=$used
  if [ "$avail" -lt 1500 ]; then echo "WATCHDOG: MemAvailable ${avail} MB, killing"; kill -9 -$pid; fi
  sleep 1
done
wait $pid; rc=$?
echo "WATCHDOG: peak used ≈ ${peak} MB (system), rc=$rc"
exit $rc
