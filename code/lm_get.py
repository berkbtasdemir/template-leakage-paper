import sys; from huggingface_hub import HfApi,hf_hub_download as g
R='lmsys/lmsys-chat-1m'
for f in HfApi().list_repo_files(R,repo_type='dataset'):
    if f.endswith('.parquet') or f=='README.md': g(R,f,repo_type='dataset',local_dir=sys.argv[1])
print('downloaded')
