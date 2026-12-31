cd /c/Users/Berk/research/wildchat-automation-trial; export HF_HOME="C:/Users/Berk/research/wildchat-automation-trial/hf_cache" HF_HUB_OFFLINE=1; P=venv-gpu/Scripts/python.exe
until grep -q "^done" "$1"; do sleep 10; done
echo "== gen $(date +%T)"; $P -B n_gen.py > n_gen.log 2>&1 || { echo "gen retry"; $P -B n_gen.py >> n_gen.log 2>&1; } || { echo "FAILED gen"; tail -3 n_gen.log; }
for s in n_qwen n_few; do echo "== $s $(date +%T)"; $P -B $s.py > $s.log 2>&1 || { echo "FAILED $s"; tail -4 $s.log; }; done; echo "done $(date +%T)"
