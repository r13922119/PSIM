import sys, math
sys.argv = ["x", "--seeds", "20", "--n", "20000", "--K", "16"]
src = open("check_exact_ch3.py").read().split('print(f"seeds {S}')[0]
exec(src)
print("priors 0.1 (first-order theory: crossing possible at ASR 20% only if kappa > 0.74; extreme branch has kappa = 1)")
for asr_t in (0.2, 0.5):
    run(f"EXTREME branch, priors 0.1, ASR {int(100*asr_t)}%, scale 1", "extreme", 0.1, asr_t, 1.0, dir_extreme(1.0), True)
run("EXTREME branch, priors 0.1, ASR 20%, scale 0.3", "extreme", 0.1, 0.2, 0.3, dir_extreme(1.0), True)
