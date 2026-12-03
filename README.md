# On Agentic Manipulation Policies

[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://apple-aiml-research.github.io/ml-amp/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.09892-b31b1b.svg)](https://arxiv.org/abs/2611.09892)

*Omid Bagherieh&dagger;, Naveen Nikamanth Appiah Balaji&dagger;, Chen Chen&dagger;, Jesse T. Gonzalez&dagger;, Negin Heravi&dagger;, Fahad Islam&dagger;,
Xueting Li&dagger;, Jean-Baptiste Regli&dagger;, Kejia Ren&dagger;, Petr &Scaron;vec&dagger;, David J. Yoon&dagger;, Matthias M&uuml;ller and Vladlen Koltun*
(2026). &dagger; Equal contribution, in alphabetical order.

This repository contains AMP1, the agentic manipulation policy from the paper, and the code to reproduce
the paper's results on RoboLab-120, on CaP-Gym's LIBERO-PRO, robosuite and BEHAVIOR-1K suites, and on
RoboDojo.

## Setup

You need Linux on x86_64 with NVIDIA GPUs, [uv](https://docs.astral.sh/uv/) and an API key
for the model you evaluate. RoboLab, CaP-X and RoboDojo are third-party projects under their own licences: clone
them at the commits in [docs/reproducibility.md](docs/reproducibility.md). The full setup is in
[docs/quickstart.md](docs/quickstart.md).

The paper's simulation results were run on NVIDIA H100 80GB GPUs with driver 580.159.03, on Debian 13 Linux
(glibc 2.41). Results depend on the GPU, its driver and the system, so on other hardware or versions you may get
numbers slightly different from those reported in the paper.

```bash
git clone https://github.com/apple-aiml-research/ml-amp AMP && cd AMP
git clone https://github.com/NVlabs/RoboLab.git external/robolab
git -C external/robolab checkout 9db0aaf09d9fe5d4f37b168320788258c7012463   # v0.3.1; install it as docs/quickstart.md shows
git -C external/robolab lfs pull                                             # its assets (needs git-lfs; else they stay LFS pointers)
uv sync --frozen
export GEMINI_API_KEY=...   # or ANTHROPIC_API_KEY, or your own server (docs/models.md)
uv run amp doctor
```

### AWS Bedrock: refresh SSO on an SSH host

For the local Conda setup, run the following from the `VLM_Robotics` directory containing
`ml-amp/` and `mlamp_files/`. The helper selects the Conda prefixes and loads `ml-amp/.env`
without printing it; no `conda activate` is needed. Keep `.env` private and never commit it.
For other installs, see [AWS Bedrock setup](docs/models.md#opus-55-through-aws-bedrock) and
[CaP-Gym installation](docs/capgym.md).

```bash
cd ~/robotics/VLM_Robotics
source mlamp_files/robosuite-env.sh
export AWS_PROFILE=dev-bedrock-profile AWS_REGION=eu-central-1
```

If AWS says the profile could not be found, copy the matching profile and its `[sso-session ...]`
section from Windows `%USERPROFILE%\.aws\config` into `~/.aws/config` on Linux, or configure it once
with `amp_aws configure sso --profile "$AWS_PROFILE" --use-device-code --no-browser`. Don't copy
cached token JSON files or overwrite unrelated profiles.

Run these commands on the **Linux SSH host** whenever the SSO session expires:

```bash
amp_aws sso login --profile "$AWS_PROFILE" --use-device-code --no-browser
amp_aws sts get-caller-identity --profile "$AWS_PROFILE" >/dev/null
```

During login, open the verification URL printed in the SSH terminal in your **Windows browser**,
enter the displayed code if prompted, and finish enterprise sign-in. Wait for login to succeed on
Linux before running the STS check. AWS CLI caches the refreshed session on Linux for AMP's
boto3 client to use.

## Running evaluations

The command for every result in the paper is in [docs/reproducing-the-paper.md](docs/reproducing-the-paper.md).

- **RoboLab-120** ([docs/robolab.md](docs/robolab.md)):

  ```bash
  uv run amp eval robolab --harness amp1_basic --model gemini-4-argon --reasoning high \
      --task-set benchmark --gpus auto --output runs/robolab
  ```

- **CaP-Gym** ([docs/capgym.md](docs/capgym.md), section 1 to install): `--corpus libero-pro`, `robosuite`
  or `behavior-1k`; results in `<output>/summary.json`.

  ```bash
  uv run amp eval capgym --corpus libero-pro --harness amp1_basic --model gemini-4-argon \
      --reasoning high --gpus auto --output runs/capgym
  ```

- **RoboDojo** ([docs/robodojo.md](docs/robodojo.md), section 1 to install); results in `<output>/summary.json`:

  ```bash
  uv run amp eval robodojo --harness amp1_basic_rgb_only_nocal_rdrecipe_rdnotes --model opus-5.5 \
      --reasoning high --corpus robodojo-seed2 --episodes 50 --gpus auto --output runs/robodojo
  ```

### CaP-Gym robosuite rollouts on Bedrock

In the SSH shell configured above, run Opus 5.5 at medium reasoning effort. This starts paid model
calls for three episodes per task (21 total) on GPU 0 with three slots:

```bash
export AMP_BEDROCK_MODEL_ID=eu.anthropic.claude-opus-5-5
export AMP_BEDROCK_TRANSPORT=llm_providers
out="$AMP_DATA/runs/robosuite-opus-3x7-video-medium-$(date -u +%Y%m%dT%H%M%SZ)"
amp_local eval capgym --corpus robosuite --harness amp1_basic \
    --model opus-5.5 --reasoning medium --gpus 0 --slots-per-gpu 3 \
    --episodes 3 --max-retries 0 --record-video --output "$out"
```

For a one-episode check, use a fresh output directory and replace `--episodes 3` with
`--task cube_lifting --episodes 1`. Stop a foreground run with Ctrl+C. Rerun with the original
`--output` and settings to resume unfinished episodes; use a new directory for changed settings
or to record videos for episodes previously run without `--record-video`.

#### Rollout outputs

Find bundles under `<output>/<configuration>/tasks/<task>/<UTC timestamp>_<success|fail|unscored>_ep<index>_<id>/`:

| File | Contents |
| --- | --- |
| `rollout_<index>.mp4` | Primary camera video at simulator control rate, without model wait time |
| `result.json` | Outcome, token counts, estimated model cost, and missing-artifact warnings |
| `model_calls.jsonl`, `blobs/` | Full conversation prompts, referenced system prompts and tool schemas, model responses, retries, and usage |
| `tool_calls.jsonl`, `tool_trace/` | Tool arguments, Python source, output, errors, timing, and internal checkpoints |
| `images/`, `image_manifest.json` | Exact frames sent to the model, mapped to requests |

`<output>/summary.json` gives aggregate results. Canonical episode records are under
`<output>/<configuration>/agentic/units/`. Input totals include cache reads and writes; output
already includes thinking tokens. Cost estimates exclude Guardrails and are not a spending cap.

## Citation

If you find this work useful, please cite:

```bibtex
@article{2026amp,
  title   = {On Agentic Manipulation Policies},
  author  = {Bagherieh, Omid and
             Appiah Balaji, Naveen Nikamanth and
             Chen, Chen and
             Gonzalez, Jesse T. and
             Heravi, Negin and
             Islam, Fahad and
             Li, Xueting and
             Regli, Jean-Baptiste and
             Ren, Kejia and
             {\v{S}}vec, Petr and
             Yoon, David J. and
             M{\"u}ller, Matthias and
             Koltun, Vladlen},
  journal = {arXiv preprint arXiv:2611.09892},
  url     = {https://arxiv.org/abs/2611.09892},
  year    = {2026}
}
```

## License

Please check out the repository [LICENSE](LICENSE) before using the provided code. Third-party material in
this repository and its licences are listed in [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS).
