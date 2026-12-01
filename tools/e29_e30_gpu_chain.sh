#!/bin/bash
# E29/E30 GPU runs (the A40 task list of logs/2026-11-30-e30/gpu plus E29's GPU part) inside the
# TrixiDocker `:latest` container, repository mounted at /work. Logs in /work/logs/$OUT.
# Uses a polyester copy of /opt/trixi-env (/root/env-poly) for E12 (Trixi CPU references with mortars);
# Trixi's own GPU baseline uses /opt/trixi-env (KernelAbstractions backend).
set -u
cd /work
OUT=${OUT:-gpu}
mkdir -p logs/$OUT
L=logs/$OUT
nvidia-smi > $L/nvidia-smi.txt 2>&1

if [ ! -f /root/env-poly/LocalPreferences.toml ]; then
    mkdir -p /root/env-poly
    cp /opt/trixi-env/{Project,Manifest,LocalPreferences}.toml /root/env-poly/
    sed -i 's/backend = "kernelabstractions"/backend = "polyester"/' /root/env-poly/LocalPreferences.toml
    JULIA_PROJECT=/root/env-poly julia -e 'using Trixi, Reactant, OrdinaryDiffEqLowStorageRK' > $L/envpoly.log 2>&1
fi

# a task whose log exists and did not lose the GPU is not run again (restart after a failure)
done_ok() { [ -s $L/$1.log ] && ! grep -aqE "NO_DEVICE|No visible GPU" $L/$1.log; }

e12() {  # e12 <log name> <E12_OPTS> <task args...>
    local name=$1 opts=$2; shift 2
    done_ok $name && return
    echo "$(date -u +%T) start $name (E12_OPTS=$opts): $*" >> $L/chain.log
    E12_OPTS=$opts JULIA_PROJECT=/root/env-poly julia -t 8 experiments/e12_p4est_array.jl gpu "$@" > $L/$name.log 2>&1
    echo "$(date -u +%T) end   $name exit=$?" >> $L/chain.log
}

ML2=advmlflag_2,advmlbflag_2
LR2=advlrflag_2,advlrbflag_2
# E30: correctness (whole simulations vs Trixi CPU and Float64), then timings
e12 e30_run_gather  ""         run "$ML2,$LR2" weak host
e12 e30_run_trees   trees,dim  run "$ML2" weak host
e12 e30_bench_gather ""        bench advmlflag_5,advmlbflag_5,advlrflag_5,advlrbflag_5,advmlflag_6,advmlbflag_6,advlrflag_6,advlrbflag_6,advmlflag_7,advmlbflag_7,advlrflag_7,advlrbflag_7 weak
e12 e30_bench_trees trees,dim  bench advmlflag_5,advmlbflag_5,advmlflag_6,advmlbflag_6,advmlflag_7,advmlbflag_7 weak
e12 e30_bench_uniform trees,dim bench advflag_6,advbflag_6,advflag_7,advbflag_7,advflag_8,advbflag_8 weak
e12 e30_loops_trees trees,dim  loops advmlflag_7,advmlbflag_7 weak
e12 e30_loops_gather ""        loops advmlflag_7,advlrflag_7 weak

# E29: Trixi's own GPU rhs!, then the E12 paths (gather, faces,dim, trees,dim) and RK steps at L = 8
if ! done_ok e29_trixi_baseline; then
    echo "$(date -u +%T) start e29_trixi_baseline" >> $L/chain.log
    julia -t 8 experiments/e29_trixi_baseline.jl gpu Float32 6 7 8 > $L/e29_trixi_baseline.log 2>&1
    echo "$(date -u +%T) end   e29_trixi_baseline exit=$?" >> $L/chain.log
fi
e12 e29_bench_gather ""         bench advflag_6,advbflag_6,advflag_7,advbflag_7,advflag_8,advbflag_8 weak
e12 e29_bench_faces  faces,dim  bench advbflag_6,advbflag_7,advbflag_8 weak
e12 e29_loops_gather ""         loops advflag_8,advbflag_8 weak
e12 e29_loops_faces  faces,dim  loops advbflag_8 weak
e12 e29_loops_trees  trees,dim  loops advflag_8,advbflag_8 weak

touch $L/done
