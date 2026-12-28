#!/bin/bash
# Creates the isolated Python 3.9 environment used for the PoC. No root needed. Usage: env/setup.sh TARGET_DIR
# Needs: uv, git, gcc, g++, cmake, curl, an NVIDIA driver with EGL (Ubuntu 22.04: libEGL.so.1, libOpenGL.so.0), about 15 GB of disk.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); V=$(mkdir -p "$1" && cd "$1" && pwd); cd "$V"
mkdir -p src ckpt tmp; export TMPDIR=$V/tmp UV_CACHE_DIR=$V/uvcache

pin() { # name url ref [paths...]: fetch one commit, and only the blobs that are checked out
  mkdir -p "src/$1"; ( cd "src/$1"; git init -q; git remote add origin "$2" 2>/dev/null || true
  git config remote.origin.promisor true; git config remote.origin.partialclonefilter blob:none
  git fetch -q --depth 1 --filter=blob:none origin "$3"; git update-ref HEAD FETCH_HEAD; shift 3; git checkout -q HEAD -- "${@:-.}"; echo "$(basename "$PWD") $(git rev-parse HEAD)" ); }
pin stochastic_verification https://github.com/TRI-ML/stochastic_verification 266188db72896e9600faa9c68644e666eebfb3f6 LICENSE eval.py diffusion_policy/{common,model,policy,gym_util,env/robomimic,config/task/square_image_abs.yaml}
pin robosuite https://github.com/cheng-chi/robosuite 277ab9588ad7a4f4b55cf75508b44aa67ec171f0
pin robomimic https://github.com/ARISE-Initiative/robomimic 62ed2de905caeb9133136e4d14d810a8b6baa96c  # tag v0.2.0
pin pytorch3d https://github.com/facebookresearch/pytorch3d 276c9a8acbfa715f5802f26ec9f4141bde26ecb4 LICENSE pytorch3d/__init__.py pytorch3d/transforms pytorch3d/common

uv venv -q --python 3.9 env; . env/bin/activate
uv pip install -q --no-deps -r "$HERE/requirements-torch.txt"
uv pip install -q -r "$HERE/requirements.txt" -c "$HERE/installed.txt" patchelf==0.17.2.1  # exact versions: gate1 compares them
python -m pip install -q --no-deps --no-build-isolation gym==0.21.0
CMAKE_POLICY_VERSION_MINIMUM=3.5 python -m pip install -q --no-deps --no-build-isolation egl_probe==1.0.2
python -m pip install -q --no-deps free-mujoco-py==2.1.6
SP=$(python -c "import site; print(site.getsitepackages()[0])")
printf '%s\n' "$V"/src/{robosuite,robomimic,stochastic_verification,pytorch3d} > "$SP/roboloop_pinned_src.pth"

# free-mujoco-py looks for the GL loader in /usr/lib/nvidia-NNN, which Ubuntu 22.04 does not have: name the folder instead.
M=$SP/mujoco_py; BIN=$M/binaries/linux/mujoco210/bin; L=/usr/lib/x86_64-linux-gnu
ln -sf $L/libOpenGL.so.0 $L/libEGL.so.1 "$BIN/"; ln -sf $L/libEGL.so.1 "$BIN/libEGL.so"; ln -sf $L/libOpenGL.so.0 "$BIN/libOpenGL.so"
python - "$M/builder.py" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read(); a = "def get_nvidia_lib_dir():\n"
if "MUJOCO_PY_NVIDIA_LIB_DIR" not in s:
    assert s.count(a) == 1
    open(p, "w").write(s.replace(a, a + "    if os.environ.get('MUJOCO_PY_NVIDIA_LIB_DIR'):\n        return os.environ['MUJOCO_PY_NVIDIA_LIB_DIR']\n"))
PY
# GLEW header only (GL/glew.h), unpacked locally
[ -e /usr/include/GL/glew.h ] || { mkdir -p glew; ( cd glew; apt-get download libglew-dev; dpkg -x libglew-dev*.deb x ); }
printf '. %q\nexport TMPDIR=%q LD_LIBRARY_PATH=%q MUJOCO_PY_NVIDIA_LIB_DIR=%q MUJOCO_PY_MUJOCO_PATH=%q MUJOCO_GL=egl PYTHONNOUSERSITE=1\n' \
  "$V/env/bin/activate" "$V/tmp" "$BIN" "$BIN" "$M/binaries/linux/mujoco210" > activate.sh
. ./activate.sh; CPATH=$V/glew/x/usr/include python -c "import mujoco_py, robosuite, robomimic, torch; print('ok', torch.__version__, torch.cuda.is_available())"
echo "Next: curl -fL -C - -o $V/ckpt/latest.ckpt https://diffusion-policy.cs.columbia.edu/data/experiments/image/square_ph/diffusion_policy_cnn/train_0/checkpoints/latest.ckpt"
echo "Then, before it is loaded for the first time: sha256sum -c \"$HERE/checkpoint.sha256\" in $V/ckpt"
