#!/bin/zsh
# Runs every computation of Table 5 of the paper, in an order that respects what each run reads, and writes the
# logs, the summaries and the wall-clock times to results/rig. The commands are those of the table in README.md.
#
# Usage, from code/rig:   ./run_all.sh [jobs]        (jobs: worker processes of the parallel drivers, default 4)
#
# A stage that has finished leaves a marker in results/rig/.run_all; when the script is started again it skips the
# finished stages and repeats the others from their beginning (the sweeps that can resume, see README.md, continue
# their log). Remove results/rig/.run_all to run everything again. A stage that fails stops the script.

cd ${0:A:h} || exit 1
J=${1:-4}
PY=../../.venv/bin/python
R=../../results/rig
M=$R/.run_all
mkdir -p $M
make all fptest || exit 1
./fptest > $R/fptest.log || { print 'fptest failed'; exit 1; }   # the constants of exp_ub and the MPFR functions on this machine
TIMEFMT='%J  %U user %S system %P cpu %*E total'

# stage name timefile command: runs the command with zsh, records its wall-clock time in $R/timefile
stage() {
    local name=$1 tf=$2 cmd=$3
    [[ -e $M/$name ]] && return 0
    print -r -- "$(date '+%F %T') start $name" >> $M/log
    { time (eval $cmd) } 2> $M/$name.err
    local rc=$?
    grep ' total$' $M/$name.err | tail -1 > $R/$tf
    print -r -- "$(date '+%F %T') end $name status $rc" >> $M/log
    if (( rc != 0 )); then print -r -- "stage $name failed (status $rc), see $M/$name.err"; exit 1; fi
    touch $M/$name
}
# fresh log...: removes the logs of a stage that is started from its beginning (drivers that append)
fresh() { [[ -e $M/$1 ]] || rm -f ${@:2}; }

# ---- Sections 3-7: every dimension, q <= q_1
stage q1 q1_time.txt '$PY q1_checks.py > $R/q1_checks.log'
stage rad rad_time.txt '$PY provenance.py run $R/rII_rademacher_1_1.03.log rII 1 1.03 0.64 0 1e-6'
stage ext ext_time.txt '$PY sweep_ext.py 1.01 1.37 0.64 $R/ext_1.01_1.37.log $J > $R/ext_sweep_summary.txt'
fresh rI $R/rI_1.03_1.95.log
stage rI rI_time.txt '$PY sweep_rI.py 1.03 1.95 0.02 $R/rI_1.03_1.95.log $J > $R/rI_sweep_summary.txt'
fresh rII $R/rII_1.03_1.95.log
stage rII rII_time.txt '$PY sweep_rII.py 1.03 1.95 0.01 $R/rII_1.03_1.95.log $J > $R/rII_sweep_summary.txt'
stage ng ng_time.txt '$PY ng.py 50 $J > $R/ng.log'

# ---- Sections 8-9: the dimension-free theorems
stage cvx cvx_a_time.txt '$PY cvx.py $J > $R/cvx_a.log'
stage tangent tangent_b_time.txt '$PY tangent.py $J > $R/tangent_b.log'
stage oddn oddn_time.txt '$PY oddn.py $J > $R/oddn.log'
stage consts_unif consts_unif_time.txt '$PY consts_unif.py > $R/consts_unif.log'
stage cvx_sec cvx_sec_time.txt '$PY cvx_sec.py $J > $R/cvx_sec.log'
stage tangent_sec tangent_sec_b_time.txt '$PY tangent_sec.py $J > $R/tangent_sec_b.log'
stage oddn_sec oddn_sec_time.txt '$PY oddn_sec.py $J > $R/oddn_sec.log'
stage consts_sec consts_sec_time.txt '$PY consts_sec.py > $R/consts_sec.log'

# ---- Section 10: the thresholds, and Theorem 1.5(ii) for n <= 99
stage thr_ext thr_ext_time.txt '$PY sweep_ext.py 4/3 1.34 0.64 $R/thr_ext_c2.log 2 c2 > /dev/null'
stage thr_rII thr_rII_time.txt '$PY provenance.py run $R/thr_rII_c2.log rII 4/3 1.34 0.64 0 1e-6 c2 0.64'
stage thr_rIw thr_rIw_time.txt '$PY provenance.py run $R/thr_rIw.log rIw 4/3 2.44140625 0.009 1'
stage sec_rate sec_rate_time.txt '$PY sec_rate.py $R/sec_rate.log > $R/sec_rate_out.txt'
for ab in "3 22" "23 50" "51 75" "76 99"; do
    a=${ab% *}; b=${ab#* }
    stage diag_${a}_$b diag_time_${a}_$b.txt \
        "\$PY sweep_diag.py 1.6 1.95 $a $b \$R/diag_1.6_1.95_${a}_$b.log > \$R/diag_sweep_${a}_$b.txt"
done

# ---- Section 14: n >= 26 (before Section 15: rT reads largeN_26.json and rS_26.log for n >= 20)
stage rS rS_time.txt '$PY sweep_rS.py 1.9 26 20 1.3 $R/rS_26.log $J > $R/rS_summary.txt'
stage largeN largeN_time.txt '$PY largeN.py $R/rS_26.log $R/largeN_26.json $J > $R/largeN_summary.txt'
stage large large_time.txt '$PY sweep_large.py 973/512 26 $R/large_26.log $J > $R/large_summary.txt'

# ---- Section 15: 6 <= n <= 25
stage rT rT_time.txt '$PY sweep_rT.py 683 973 6 25 $R/rT.log $J > $R/rT_summary.txt'
stage far far_time.txt '$PY sweep_far.py $R/rT.log $R/far.log $J > $R/far_summary.txt'
stage odd odd_time.txt '$PY sweep_odd.py $R/rT.log $R/odd.log $J > $R/odd_summary.txt'
stage check_mid check_mid_time.txt '$PY check_mid.py > $R/check_mid.txt'   # rT, far and odd together cover n = 6..25
fresh crossmid $R/crossmid.log
stage crossmid crossmid_time.txt '$PY sweep_crossmid.py 6 25 $R/crossmid.log $J > $R/crossmid_summary.txt'

# ---- Section 11: n = 3
stage ext3 ext3_time.txt '$PY sweep_ext3.py 1.34 1.9 $R/ext3_1.34_1.9.log $J > $R/ext3_sweep_summary.txt'
stage dball dball_time.txt '$PY dball.py $J > $R/dball.log'
stage caps_a caps_time_a.txt '$PY sweep_caps.py 1.34 1.546875 $R/caps_1.34_1.546875.log $J > $R/caps_sweep_summary_a.txt'
stage caps_b caps_time_b.txt '$PY sweep_caps.py 1.546875 1.9 $R/caps_1.546875_1.9.log $J > $R/caps_sweep_summary_b.txt'
stage caps_dump caps_dump_time.txt '$PY sweep_caps.py dump 742/512 743/512 $R/caps_cover_742.json &&
    $PY sweep_caps.py dump 818/512 819/512 $R/caps_cover_818.json'
stage cross3 cross3_time.txt '($PY sweep_cross3.py pos 1.34 1.599192 $R/cross3_pos.log &&
    $PY sweep_cross3.py neg 1.599193 1.6 $R/cross3_neg.log) > $R/cross3_summary.txt &&
    $PY sweep_cross3.py point 1.599192 1.599192985 1.59919299 1.599193 > $R/cross3_points.txt'
stage crossing crossing_time.txt '$PY crossing.py 1.599192 1.599193 > $R/crossing.log'

# ---- Section 13: n = 5
stage ext5 ext5_time.txt '$PY sweep_ext5.py 1.3359375 1.900390625 $R/ext5_1.336_1.9.log $J > $R/ext5_summary.txt'
stage dball5 dball5_time.txt '$PY dball5.py $J > $R/dball5.log'
stage simp5_a simp5_time_a.txt '$PY sweep_simp5.py 684/512 760/512 $R/simp5_a.log $J > $R/simp5_summary_a.txt'
stage simp5_b simp5_time_b.txt '$PY sweep_simp5.py 760/512 820/512 $R/simp5_b.log $J > $R/simp5_summary_b.txt'
stage rII5 rII5_time.txt '$PY sweep_rII5.py 820 973 $R/ext5_1.336_1.9.log $R/rII5.log $J > $R/rII5_summary.txt'
stage route5 route5_time.txt '$PY sweep_route5.py 820 973 $R/rII5.log $R/dball5.log $R/route5.log $J > $R/route5_summary.txt'
stage cross5 cross5_time.txt '($PY sweep_cross5.py pos 1.32 1.455041 $R/cross5_pos.log &&
    $PY sweep_cross5.py neg 1.455042 1.6 $R/cross5_neg.log) > $R/cross5_summary.txt &&
    $PY sweep_cross5.py point 1.455041 1.455041143 1.455041144 1.455042 > $R/cross5_points.txt'
stage crossing5 crossing5_time.txt '$PY crossing5.py 1.455041 1.455042 > $R/crossing5.log'

# ---- Section 12: n = 4
stage ext4 ext4_time.txt '$PY sweep_ext4.py 1.338 1.9 $R/ext4_1.338_1.9.log $J > $R/ext4_summary.txt'
stage dball4 dball4_time.txt '$PY dball4.py $J > $R/dball4.log'
for xr in "a 685/512 820/512" "b 820/512 874/512" "c 874/512 900/512" "d 900/512 916/512" "e 916/512 973/512"; do
    x=${xr%% *}; r=${xr#* }
    stage tet4_$x tet4_time_$x.txt "\$PY sweep_tet4.py $r \$R/tet4_$x.log \$J > \$R/tet4_summary_$x.txt"
done
stage cross4 cross4_time.txt '($PY sweep_cross4.py pos 1.09 1.463491 $R/cross4_pos.log &&
    $PY sweep_cross4.py neg 1.463492 1.6 $R/cross4_neg.log) > $R/cross4_summary.txt &&
    $PY sweep_cross4.py point 1.463491 1.463491398 1.463491399 1.463492 > $R/cross4_points.txt'
stage crossing4 crossing4_time.txt '$PY crossing4.py 1.463491 1.463492 > $R/crossing4.log'

# ---- Sections 16-18: sections of the balls
stage sec3 sec3_time.txt '$PY sec3_sweep.py $R/sec3.log $J > $R/sec3_summary.txt'
stage sec3_cross sec3_cross_time.txt '$PY sec3_cross.py $R/sec3_cross.log > $R/sec3_cross_out.txt'
stage sec3_cover sec3_cover_time.txt '$PY sec3_cover.py 39/8 5 $R/sec3_cover_a.json > $R/sec3_cover_a.txt &&
    $PY sec3_cover.py 8 33/4 $R/sec3_cover_b.json > $R/sec3_cover_b.txt'
stage sec4 sec4_time.txt '$PY sec4_sweep.py $R/sec4.log $J > $R/sec4_summary.txt'
stage sec4_cross sec4_cross_time.txt '$PY sec4_cross.py $R/sec4_cross.log > $R/sec4_cross_out.txt'
stage secn secn_time.txt '$PY secn_sweep.py $R/secn_sweep.jsonl $J > $R/secn_sweep.out'
stage cross_sweep cross_sweep_time.txt '$PY cross_sweep.py $R/cross_sweep.jsonl $J > $R/cross_sweep.out'

# ---- Numerical cross-checks of s4 quoted in Section 17 (double-precision quadrature; no proof uses them)
stage validate_s4 validate_s4_time.txt '(cd .. && for a in "5/2 41/16 9/10 7/10 1/2" "41/16 21/8 1 1 15/16" "15/2 31/4 1 1 1" \
    "15/2 31/4 1 0 0" "26 263/10 3/4 1/2 1/4"; do print -r -- "== $a"; ../.venv/bin/python validate_s4.py ${=a} || exit 1; done) > $R/validate_s4.txt'
stage validate_env validate_env_time.txt '(cd .. && for a in "5/2 41/16" "15/2 31/4" "26 263/10"; do
    print -r -- "== $a"; ../.venv/bin/python validate_env.py ${=a} || exit 1; done) > $R/validate_env.txt'

# ---- The logs together cover what the proofs need (check_covers.py, a checker that shares no code with the programs)
stage check_covers check_covers_time.txt '$PY check_covers.py > $R/check_covers.txt'

# ---- Last: every log was written by the present code and binaries from the present inputs (check_all.py)
stage check_all check_all_time.txt '$PY check_all.py > $R/check_all.txt'

print -r -- "$(date '+%F %T') all stages finished" >> $M/log
cp $M/log $R/run_all.log    # start, end and exit status of every stage
