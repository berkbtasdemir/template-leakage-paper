export HF_HOME="C:/Users/Berk/research/wildchat-automation-trial/hf_cache" HF_HUB_OFFLINE=1; P=venv-gpu/Scripts/python.exe
for s in n_gen n_qwen n_few n_defs; do echo "== $s $(date +%T)"; $P -B $s.py > $s.log 2>&1 || { echo "FAILED $s"; tail -4 $s.log; }; done; echo "done $(date +%T)"
