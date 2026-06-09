conda create --name eh python=3.10 -y
conda activate eh
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

python -c "import torch; print(torch.cuda.is_available())" = True

cd egohumans/external/mmcv
pip install -r requirements/build.txt
MMCV_WITH_OPS=1 pip install -v -e . // THIS IS BAD leads to this error ModuleNotFoundError: No module named 'pkg_resources'


export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH
nvcc --version  # verify

DO THIS ABOVE or else you will get error RuntimeError: The detected CUDA version (11.5) mismatches the version that was used to compile PyTorch (12.8).

INSTEAD USE
MMCV_WITH_OPS=1 pip install -v --no-build-isolation -e .
