source ~/miniconda3/etc/profile.d/conda.sh
conda activate edgeadart
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH
cd ~/edgeadart
