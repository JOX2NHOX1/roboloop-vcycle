# Third-party sources

Apart from the adapted function and the environment metadata named below, nothing is bundled here. The pictures and videos show the robosuite scene. `env/setup.sh` downloads the Git sources at the pinned commit, and installs the Python packages listed in `env/requirements*.txt` from their package index at the pinned version. Four small packages (glfw, fasteners, cloudpickle, gym-notices) are not pinned there; the versions used are in `env/installed.txt`.

| Component | Pin | Licence |
|---|---|---|
| [TRI-ML/stochastic_verification](https://github.com/TRI-ML/stochastic_verification) (contains the Diffusion Policy code) | `266188db72896e9600faa9c68644e666eebfb3f6` | MIT, (c) 2024 Toyota Research Institute - Machine Learning |
| [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) (origin of that code) | as contained above | MIT, (c) 2023 Columbia Artificial Intelligence and Robotics Lab |
| [cheng-chi/robosuite](https://github.com/cheng-chi/robosuite) | `277ab9588ad7a4f4b55cf75508b44aa67ec171f0` | MIT, (c) 2020 Stanford Vision and Learning Lab and UT-Austin Robot Perception and Learning Lab |
| [ARISE-Initiative/robomimic](https://github.com/ARISE-Initiative/robomimic) | tag `v0.2.0` | MIT, (c) 2021 Stanford Vision and Learning Lab |
| [facebookresearch/pytorch3d](https://github.com/facebookresearch/pytorch3d) (`transforms` and `common` only) | tag `v0.7.0` | BSD, (c) Meta Platforms, Inc. and affiliates |
| [Scenic](https://scenic-lang.org/) 3.1.1, only to generate new scenarios, in an environment of its own; not installed by `env/setup.sh` | PyPI | BSD-3-Clause |
| free-mujoco-py 2.1.6 with the MuJoCo 2.1.0 binaries | PyPI | MIT; MuJoCo binaries under their own terms |

`vcycle/harness.py:create_env` repeats the calls of `create_env` in TRI's `diffusion_policy/env_runner/robomimic_image_runner.py` (MIT; full text in `licenses/stochastic_verification_MIT.txt`).

**Pretrained weights.** Published by the Diffusion Policy authors at
<https://diffusion-policy.cs.columbia.edu/data/experiments/image/square_ph/diffusion_policy_cnn/train_0/checkpoints/latest.ckpt>.
We found no separate licence for the weight file, so it is linked and not redistributed. No dataset files are distributed or required to run the experiment. The original environment metadata is included as `config/env_args_square_ph_abs_source.json`.
