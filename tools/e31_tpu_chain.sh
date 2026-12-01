#!/bin/bash
# E31 (3D E29/E30) on a GCE TPU v5e instance (machine image tpu-ubuntu-base-us), Julia on the host.
# Repository subset in ~/work (experiments/e12_p4est_array.jl), logs in ~/work/logs/$OUT.
# E12 runs in ~/env-poly (polyester backend: Trixi CPU references with mortars).
set -u
cd ~/work
OUT=${OUT:-tpu}
mkdir -p logs/$OUT
L=logs/$OUT
export LD_PRELOAD=   # the image preloads tcmalloc, which crashes Julia
# watchdog: a big XLA compile can use up the 47 GB and freeze the VM (2026-12-01, SSH dead for hours);
# kill Julia when less than 3 GB are available
( while sleep 5; do
    [ "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" -lt 3000000 ] &&
        { pkill -9 -x julia; echo "$(date -u +%T) watchdog killed julia" >> $L/chain.log; }
  done ) &
WATCHDOG=$!

done_ok() { [ -s $L/$1.log ] && grep -aq "^E12 done" $L/$1.log; }

e12() {  # e12 <log name> <E12_OPTS> <backend> <task args...>
    local name=$1 opts=$2 be=$3; shift 3
    done_ok $name && return
    echo "$(date -u +%T) start $name (E12_OPTS=$opts, $be): $*" >> $L/chain.log
    { E12_OPTS=$opts JULIA_PROJECT=$HOME/env-poly COLUMNS=400 LINES=2000 \
        julia -t auto experiments/e12_p4est_array.jl $be "$@"; rc=$?
      [ $rc = 0 ] && echo "E12 done"; } > $L/$name.log 2>&1
    echo "$(date -u +%T) end   $name" >> $L/chain.log
}

U1=advcube_1,advbcube_1
M1=advmlcube_1,advmlbcube_1,advlrcube_1,advlrbcube_1
# 1. rhs! in Float64 vs Trixi (CPU)
e12 e31_check_gather ""        cpu check "$U1,$M1" weak
e12 e31_check_trees  trees,dim cpu check "$U1" weak
e12 e31_check_faces  faces,dim cpu check advbcube_1 weak
# 2. whole simulations, Float32 on the TPU vs Trixi CPU Float64
e12 e31_run_gather   ""        tpu run "$U1,$M1" weak host
e12 e31_run_trees    trees,dim tpu run "$U1" weak host
# 3. timings: uniform (E29 in 3D), then the refined meshes (E30 in 3D, gather only)
e12 e31_bench_uniform_gather ""        tpu bench advcube_2,advbcube_2,advcube_3,advbcube_3,advcube_4,advbcube_4 weak
e12 e31_bench_uniform_trees  trees,dim tpu bench advcube_2,advbcube_2,advcube_3,advbcube_3,advcube_4,advbcube_4 weak
e12 e31_bench_uniform_faces  faces,dim tpu bench advbcube_2,advbcube_3,advbcube_4 weak
# one process per case from here on (memory grows over several large compiles in one process)
for c in advlrbcube_3; do   # the other 7 finished in e31_bench_refined_gather (hung on this one)
    e12 e31_bench_refined_$c "" tpu bench $c weak
done
# 4. RK steps (loop variants) at the largest sizes
for c in advcube_4 advbcube_4; do e12 e31_loops_trees_$c trees,dim tpu loops $c weak; done
for c in advcube_4 advbcube_4 advmlcube_3 advlrcube_3; do e12 e31_loops_gather_$c "" tpu loops $c weak; done

touch $L/done
kill $WATCHDOG
