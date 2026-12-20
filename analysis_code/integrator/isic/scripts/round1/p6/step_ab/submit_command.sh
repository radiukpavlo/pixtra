set -euo pipefail
umask 077
cd __R1_ISIC2017_PROJECT_HOME__/records/r1_p6_visibility_20261212T232103Z
test ! -e SUBMIT_ONCE
( set -o noclobber; printf 'single submit authorized after C1\n' > SUBMIT_ONCE )
sbatch --parsable --wait --chdir="$PWD" --output="$PWD/probe.out" --error="$PWD/probe.err" p6_probe_v3a.sbatch "$PWD/p6_probe_v3.py" b29b06caffe4a183ce251a13b8464383e40f2140569457eda37ed8931f39c344 "$PWD/PRECHECK_PASS.md" 185c216c066519eb1a421d6e1d27400c38e08579055f7f66d7c66d2f29dea295 "$PWD/PI_FINAL_0059.md" "$PWD/p6_amendment_v2.md" | tee SUBMISSION.txt
