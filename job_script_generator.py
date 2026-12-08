from dataclasses import dataclass
from dataclasses import field
import itertools
from pathlib import Path
import re
import stat
import subprocess
import sys  # noqa: F401
from typing import Any

import bifurcagym
from ml_collections import ConfigDict


try:
    import tomllib
except ModuleNotFoundError:  # python < 3.11
    import tomli as tomllib


SCHEDULERS = ("sge", "slurm")

# data types with fast hardware support by minimum CUDA compute capability
DTYPE_MIN_COMPUTE_CAPABILITY = {"fp16": 7.0,
                                "bf16": 8.0,
                                "tf32": 8.0,
                                "fp8": 8.9,
                                }
FAST_FP64_COMPUTE_CAPABILITIES = (6.0, 7.0, 8.0, 9.0)  # only following (P100, V100, A100, H100)


@dataclass
class Gpu:
    memory_gb: float  # memory per card
    max_parallel: int | None = None  # max cards usable in parallel, None if unknown
    compute_capability: float | None = None  # CUDA compute capability, sets which dtypes run fast

    def supports(self, dtype: str) -> bool:

        if dtype == "fp32":
            return True

        if self.compute_capability is None:
            return False  # unknown, so don't select it for dtype-specific requests

        if dtype == "fp64":
            return self.compute_capability in FAST_FP64_COMPUTE_CAPABILITIES

        if dtype not in DTYPE_MIN_COMPUTE_CAPABILITY:
            raise ValueError(f"Unknown dtype {dtype}, use fp32, fp64 or one of {list(DTYPE_MIN_COMPUTE_CAPABILITY)}")

        return self.compute_capability >= DTYPE_MIN_COMPUTE_CAPABILITY[dtype]


@dataclass
class Cluster:
    name: str
    host: str  # ssh alias from ~/.ssh/config
    user: str
    scheduler: str  # "sge" or "slurm"
    remote_root: str  # scratch dir, project dirs are made inside it, can use {user}
    modules: list[str] = field(default_factory=list)  # `module load` before running
    mem_flag: str = "mem"  # SGE memory resource name, e.g. "tmem" on beaker
    extra_header: list[str] = field(default_factory=list)  # extra scheduler lines always added
    gpu_lines: list[str] = field(default_factory=list)  # added when gpu=True, can use {gpu_count}
    specific_gpu_line: str | None = None  # added when a GPU type is given, can use {specific_gpu}
    gold_lines: list[str] = field(default_factory=list)  # added when gold_job=True
    gpus: dict[str, Gpu] = field(default_factory=dict)  # GPU name (as used in specific_gpu) -> specs
    gpu_or_format: str = "({names})"  # how select_gpus joins several names, e.g. "(a|b)" on beaker
    gpu_or_separator: str = "|"

    def __post_init__(self):
        if self.scheduler not in SCHEDULERS:
            raise ValueError(f"Cluster {self.name}: scheduler must be one of {SCHEDULERS}, got {self.scheduler!r}")

        self.remote_root = self.remote_root.format(user=self.user)

        try:
            self.gpus = {name: Gpu(**spec) for name, spec in self.gpus.items()}

        except TypeError as e:
            raise ValueError(f"Cluster {self.name}: bad gpus entry: {e}") from e

    def project_dir(self, project: str) -> str:
        return f"{self.remote_root}/{project}"

    def check_gpu_request(self, specific_gpu: str, gpu_count: int):
        """
        Warn about GPU names not in the gpus table, or more cards than the requested types allow in parallel.
        """
        if not self.gpus:  # no table for this cluster yet, nothing to check against
            return

        if self.gpu_or_separator:
            names = re.findall(r"[A-Za-z0-9_]+", specific_gpu)  # names inside expressions like "!(a|b)"
        else:
            names = list(specific_gpu)  # names run together with no separator, e.g. myriad's "LUV"

        unknown = [n for n in names if n not in self.gpus]

        if unknown:
            print(f"WARNING: {unknown} not in the {self.name} gpus table, known: {sorted(self.gpus)}")

        if specific_gpu.startswith("!"):  # a nor, so the allowed set is everything else
            names = [n for n in self.gpus if n not in names]

        limits = [self.gpus[n].max_parallel for n in names if n in self.gpus and self.gpus[n].max_parallel]

        if limits and gpu_count > max(limits):
            print(f"WARNING: gpu_count={gpu_count} but {specific_gpu} allows at most {max(limits)} on {self.name}")


def select_gpus(cluster: Cluster, min_memory_gb: float = 0, dtypes: tuple[str, ...] = (), gpu_count: int = 1,
                exclude: tuple[str, ...] = ()) -> str:
    """
    Build a specific_gpu expression from the cluster's gpus table, e.g. select_gpus(beaker, 24, ("bf16",)).
    """
    if not cluster.gpus:
        raise ValueError(f"{cluster.name} has no [clusters.{cluster.name}.gpus] table in clusters.toml yet")

    names = [name for name, gpu in cluster.gpus.items()
             if gpu.memory_gb >= min_memory_gb
             and all(gpu.supports(d) for d in dtypes)
             and (gpu.max_parallel is None or gpu.max_parallel >= gpu_count)
             and name not in exclude]

    if not names:
        raise ValueError(f"No GPUs on {cluster.name} with >= {min_memory_gb}GB, {dtypes} and {gpu_count} in parallel")

    print(f"Selected GPUs on {cluster.name}: {names}")

    return cluster.gpu_or_format.format(names=cluster.gpu_or_separator.join(names))


@dataclass
class Resource:
    """
    A directory shared between local, the cluster's persistent storage and the job, e.g. a HF cache or checkpoints.
    """
    name: str
    remote: str  # persistent path on the cluster, can use {remote_root}, {project_dir}, {project}, {job}, {user}
    remote_by_cluster: dict[str, str] = field(default_factory=dict)  # per-cluster override of remote
    clusters: list[str] | None = None  # only exists on these clusters, None means all
    env: str | None = None  # env var set inside the container pointing at the resource
    local: str | None = None  # local path, needed for push or fetch
    read_only: bool = False  # mounted read-only, never created or written to (e.g. shared group datasets)
    push: bool = False  # rsync local -> remote before submitting
    fetch: bool = False  # include in the fetch script, remote -> local
    stage: bool = False  # use a node-local copy in $WORKDIR for fast IO, env points at the copy
    stage_in: bool = True  # with stage, copy remote contents in at job start, false starts empty (e.g. checkpoints)
    writeback: bool = False  # copy the staged copy back to remote when the job exits

    def __post_init__(self):
        if (self.push or self.fetch) and self.local is None:
            raise ValueError(f"Resource {self.name}: push/fetch need a local path")

        if self.writeback and not self.stage:
            raise ValueError(f"Resource {self.name}: writeback only makes sense with stage = true")

        if not self.stage_in and not self.stage:
            raise ValueError(f"Resource {self.name}: stage_in only makes sense with stage = true")

        if self.read_only and (self.push or self.writeback):
            raise ValueError(f"Resource {self.name}: read_only can't be combined with push or writeback")

    def available_on(self, cluster: Cluster) -> bool:
        return self.clusters is None or cluster.name in self.clusters

    def remote_path(self, cluster: Cluster, project: str, job: str) -> str:
        if not self.available_on(cluster):
            raise ValueError(f"Resource {self.name} is only on {self.clusters}, not {cluster.name}")

        template = self.remote_by_cluster.get(cluster.name, self.remote)

        return template.format(remote_root=cluster.remote_root,
                               project_dir=cluster.project_dir(project),
                               project=project,
                               job=job,
                               user=cluster.user,
                               )

    def local_path(self, project: str, job: str) -> Path | None:
        if self.local is None:
            return None

        return Path(self.local.format(project=project, job=job)).expanduser()


def _build(cls, name: str, values: dict):
    try:
        return cls(name=name, **values)
    except TypeError as e:  # unknown or missing keys in the toml
        raise ValueError(f"Bad [{cls.__name__.lower()}s.{name}] entry in config: {e}") from e


def load_config(path: str = "clusters.toml") -> tuple[dict[str, Cluster], dict[str, Resource]]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"{path} not found")

    with open(config_path, "rb") as f:
        raw = tomllib.load(f)

    clusters = {name: _build(Cluster, name, values) for name, values in raw.get("clusters", {}).items()}
    resources = {name: _build(Resource, name, values) for name, values in raw.get("resources", {}).items()}

    for resource in resources.values():  # catch typos in cluster names, which would otherwise be silently ignored
        unknown = (set(resource.remote_by_cluster) | set(resource.clusters or [])) - set(clusters)

        if unknown:
            raise ValueError(f"Resource {resource.name} mentions unknown clusters {sorted(unknown)}")

    return clusters, resources


def select_resources(resources: dict[str, Resource], names: list[str]) -> list[Resource]:
    unknown = [n for n in names if n not in resources]
    if unknown:
        raise ValueError(f"Unknown resources {unknown}, clusters.toml defines {sorted(resources)}")
    return [resources[n] for n in names]


def create_resource_commands(resources: list[Resource], cluster: Cluster, project: str,
                             job: str) -> tuple[str, str, list[str]]:
    """
    Bash for the job script: setup (mkdir / stage in), cleanup (write back), and the singularity --bind / --env args.
    """
    setup = []
    cleanup = []
    singularity_args = []

    for r in resources:
        var = "RES_" + re.sub(r"\W", "_", r.name).upper()  # e.g. RES_HF_CACHE, the path the job uses
        path = f"${{{var}}}"  # bash references, e.g. ${RES_HF_CACHE} and ${RES_HF_CACHE_REMOTE}
        remote = f"${{{var}_REMOTE}}"

        setup.append(f"# {r.name}{' (read only)' if r.read_only else ''}")
        setup.append(f'{var}_REMOTE="{r.remote_path(cluster, project, job)}"')  # raises if not on this cluster
        if not r.read_only:
            setup.append(f'mkdir -p "{remote}"')

        if r.stage:  # node-local copy, inside $WORKDIR which is already bound
            setup.append(f'{var}="$WORKDIR/resources/{r.name}"')
            setup.append(f'mkdir -p "{path}"')
            if r.stage_in:
                setup.append(f'rsync -a "{remote}"/ "{path}"/ || echo "Warning: staging {r.name} failed"')
            if r.writeback:
                cleanup.append(f'rsync -a "{path}"/ "{remote}"/ || echo "Warning: {r.name} write back failed"')
        else:
            setup.append(f'{var}="{remote}"')
            singularity_args.append(f'--bind "{remote}:{remote}:ro"' if r.read_only else f'--bind "{remote}"')

        if r.env:
            singularity_args.append(f'--env {r.env}="{path}"')
        setup.append("")

    return "\n".join(setup).rstrip("\n"), "\n".join(cleanup), singularity_args


def is_leaf(value: Any) -> bool:
    """
    Return True if this is a sweepable leaf value, not a nested ConfigDict
    """
    return not isinstance(value, ConfigDict)


def flatten_cfg(cfg: ConfigDict, prefix=""):
    out = {}
    for k, v in cfg.items():
        name = f"{prefix}.{k}" if prefix else k
        if isinstance(v, ConfigDict):
            out.update(flatten_cfg(v, name))
        else:
            out[name] = v
    return out


def format_flag(name: str, value: Any) -> list[str]:
    """
    Convert a name + value into CLI tokens.
    """
    flag = f"--{name}"

    if value is None:
        return []

    if isinstance(value, bool):
        return [flag] if value else []

    if isinstance(value, (list, tuple)):
        return [flag, *map(str, value)]

    return [flag, str(value)]


def generate_from_ml_collections(cfgs, output_path: str,):
    lines = []

    for cfg in (cfgs if isinstance(cfgs, list) else [cfgs]):  # a list of sweeps is concatenated
        flat = flatten_cfg(cfg)

        keys = []
        values = []

        for k, v in flat.items():
            if not isinstance(v, (list, tuple)):
                raise ValueError(
                    f"All sweep values must be lists/tuples, but {k}={v} is {type(v)}"
                )
            keys.append(k)
            values.append(v)

        for combo in itertools.product(*values):
            tokens = []
            for k, v in zip(keys, combo, strict=True):
                tokens.extend(format_flag(k, v))

            if tokens:
                lines.append(" ".join(tokens))

    Path(output_path).write_text("\n".join(lines))
    return lines


def find_wandb_key_file(filename="wandb_api_key.txt") -> str | None:
    if not Path(filename).exists():
        print(f"WARNING: {filename} not found. WandB logging will not work.")
        return None
    return filename


def create_job_script_header(job_name, time, mem, gpu, gpu_count, specific_gpu, gold_job, array_range,
                             cluster: Cluster) -> str:
    if cluster.scheduler == "sge":
        cmd = ["",
               f"#$ -l h_rt={time}",
               f"#$ -l {cluster.mem_flag}={mem}",
               *cluster.extra_header,
               f"#$ -o logs/{job_name}/",
               "#$ -j y",
               ]
    else:
        cmd = ["",
               f"#SBATCH --time={time}",
               f"#SBATCH --mem={mem}",
               f"#SBATCH --job-name={job_name}",
               f"#SBATCH --output=logs/{job_name}/%x_%A_%a.out",
               *cluster.extra_header,
               ]

    if gold_job:
        if not cluster.gold_lines:
            print(f"WARNING: gold_job=True but {cluster.name} has no gold_lines in clusters.toml, ignoring")
        cmd.extend(cluster.gold_lines)

    if gpu:
        cmd.extend(line.format(gpu_count=gpu_count) for line in cluster.gpu_lines)
        if specific_gpu is not None:
            if cluster.specific_gpu_line is None:
                print(f"WARNING: {cluster.name} has no specific_gpu_line in clusters.toml, ignoring {specific_gpu}")
            else:
                cluster.check_gpu_request(specific_gpu, gpu_count)
                cmd.append(cluster.specific_gpu_line.format(specific_gpu=specific_gpu))

    if array_range:
        cmd.append(f"#$ -t {array_range}" if cluster.scheduler == "sge" else f"#SBATCH --array={array_range}")

    if cluster.scheduler == "sge":
        cmd.append(f"#$ -N {job_name}")

    return "\n".join(cmd)


def create_singularity_command(module_name, image, gpu, resource_args: list[str]) -> str:
    package_dir = module_name.split(".")[0]  # on the path too, so files in the package can import each other directly
    cmd = ["singularity",
           "exec",
           '--bind "$REMOTE_PROJECT_ROOT"',
           '--bind "$WORKDIR"',
           *resource_args,  # --bind / --env per resource from clusters.toml (HF cache, datasets, checkpoints)
           f'--env PYTHONPATH="$REMOTE_PROJECT_ROOT:$REMOTE_PROJECT_ROOT/{package_dir}"',
           '--env WANDB_DIR="$WORKDIR/wandb"',
           '--env WANDB_CACHE_DIR="$WORKDIR/.cache/wandb"',
           '--env WANDB_CONFIG_DIR="$WORKDIR/.config/wandb"',  # TODO perhaps should make wandb an optional
           '--env WANDB_CONSOLE="off"',
           ]

    if gpu:
        cmd.append("--nv")
    else:
        cmd.append('--env JAX_PLATFORMS="cpu"')
        # jaxlib 0.12.1 keeps every finished XLA:CPU task with one CPU: see https://github.com/openxla/xla/pull/53837
        # TODO remove this flag once JAX fixes this error
        cmd.append('--env XLA_FLAGS="--xla_cpu_experimental_ynn_fusion_type="')

    cmd.append(f'"${{REMOTE_PROJECT_ROOT}}/{image}"')

    cmd.append(f'python3 -m {module_name}  $PARAMS > "$LOG_FILE" 2>&1')

    # cmd.append(f'--env-file="{env_file}"')  # passes a file of env vars into the container

    return " ".join(cmd)


def count_file_lines(filepath):
    if not Path(filepath).exists():
        raise FileNotFoundError(f"Parameter file not found: {filepath}")
    with open(filepath) as f:
        return sum(1 for _ in f)


def generate_job_script(project_name, job_name, file_to_run, image, cluster: Cluster, time, mem, gpu=False,
                        gpu_count=1, specific_gpu=None, gold_job=False, param_file=None,
                        output_filename="python_submit_job.sh", resources: list[Resource] | None = None):
    array_range = None
    if param_file:
        num_jobs = count_file_lines(param_file)
        array_range = f"1-{num_jobs}"
        print(f"Generate Job Script: Detected {num_jobs} lines in {param_file}. Setting array range to {array_range}")

    job_script_header = create_job_script_header(job_name, time, mem, gpu, gpu_count, specific_gpu, gold_job,
                                                 array_range, cluster)
    resource_setup, resource_cleanup, resource_args = create_resource_commands(resources or [], cluster,
                                                                               project_name, job_name)
    singularity_command = create_singularity_command(file_to_run, image, gpu, resource_args)

    if gpu:
        gpu_diagnostics = """
                          echo "================================================================"
                          echo "Current GPU status (nvidia-smi):"
                          nvidia-smi
                          echo "================================================================"
                          """
    else:
        gpu_diagnostics = ""

    job_script_template = """\
%(shebang)s
%(header)s

%(modules)s

SCHEDULER="%(scheduler)s"

if [ "$SCHEDULER" = "slurm" ]; then
  TASK_ID="${SLURM_ARRAY_TASK_ID}"
  JOB_ID_VAR="${SLURM_JOB_ID}"
  # milk sets no per-job tmp dir, so jobs on one node would share /tmp and the cleanup would delete each other's files
  WORKDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/${SLURM_JOB_ID}"
  mkdir -p "$WORKDIR"
else
  TASK_ID="${SGE_TASK_ID}"
  JOB_ID_VAR="${JOB_ID}"
  WORKDIR="${TMPDIR:-/tmp}"
fi

mkdir -p "logs/%(job_name)s"

cd "$WORKDIR"

mkdir -p "$WORKDIR/wandb" "$WORKDIR/.cache/wandb" "$WORKDIR/.config/wandb"

# resources from clusters.toml, persistent dirs bound into the container, staged ones copied to node-local $WORKDIR
%(resource_setup)s

# # New stuff
# # Create one folder per submitted job
# JOB_LOG_DIR="$REMOTE_PROJECT_ROOT/logs/%(job_name)s/${JOB_ID_VAR}"
# mkdir -p "$JOB_LOG_DIR"
#
# # Base filename for this task / job
# if [ -n "$TASK_ID" ] && [ "$TASK_ID" != "undefined" ]; then
#     LOG_BASENAME="%(job_name)s_${JOB_ID_VAR}_${TASK_ID}"
# else
#     LOG_BASENAME="%(job_name)s_${JOB_ID_VAR}"
# fi
#
# # Redirect stdout/stderr into the per-job folder
# exec > "$JOB_LOG_DIR/${LOG_BASENAME}.out" 2> "$JOB_LOG_DIR/${LOG_BASENAME}.err"
# # End of new stuff

# W&B key from the owner-only file the deploy script copied up, kept off command lines and out of the scheduler env
if [ -f "$REMOTE_PROJECT_ROOT/wandb_api_key.txt" ]; then
    export WANDB_API_KEY="$(cat "$REMOTE_PROJECT_ROOT/wandb_api_key.txt")"
else
    echo "Warning: no wandb_api_key.txt in $REMOTE_PROJECT_ROOT, W&B logging will not work"
fi

echo "Starting job on $(hostname) at $(date)"
echo "Scheduler: $SCHEDULER"
echo "Project root is: $REMOTE_PROJECT_ROOT"
echo "Running file: %(file_to_run)s"

%(gpu_diagnostics)s

LOG_FILE="txt_%(job_name)s_${JOB_ID_VAR}"
PARAMS=""

if [ -n "$TASK_ID" ] && [ "$TASK_ID" != "undefined" ]; then
    LOG_FILE="${LOG_FILE}_${TASK_ID}.txt"

    # the sweep lives in this script, the scheduler keeps its own copy at submission, so later deploys can't change it
    PARAMS=$(sed "${TASK_ID}q;d" <<'END_OF_PARAMS'
%(params)s
END_OF_PARAMS
)
    echo "Task ID: $TASK_ID"
    echo "Loaded Parameters: $PARAMS"
else
    LOG_FILE="${LOG_FILE}.txt"
fi

# run from the project root, as locally (pdm run python -m project_name.<file>), so relative paths like results/ resolve
cd "$REMOTE_PROJECT_ROOT"
%(execution)s

mkdir -p "$REMOTE_PROJECT_ROOT/logs/%(job_name)s/"
mv "$LOG_FILE" "$REMOTE_PROJECT_ROOT/logs/%(job_name)s/"

cleanup() {
  echo "[$(date)] Copying staged resources (if any) back to persistent storage..."
%(resource_cleanup)s

  rm -rf "$WORKDIR/wandb" "$WORKDIR/.cache" "$WORKDIR/.config" "$WORKDIR/resources"
}
trap cleanup EXIT

echo "Job finished at $(date)"
"""

    job_script_final = job_script_template % {"shebang": "#!/bin/bash -l",
                                              "header": job_script_header,
                                              "file_to_run": file_to_run,
                                              "job_name": job_name,
                                              "execution": singularity_command,
                                              "gpu_diagnostics": gpu_diagnostics,
                                              "params": Path(param_file).read_text().strip() if param_file else "",
                                              "scheduler": cluster.scheduler,
                                              "modules": "\n".join(f"module load {m}" for m in cluster.modules),
                                              "resource_setup": resource_setup,
                                              "resource_cleanup": "\n".join(f"  {line}" for line in
                                                                            resource_cleanup.splitlines()),
                                              }

    with open(output_filename, "w") as f:
        f.write(job_script_final)

    return


def get_rsync_exclude_flags(files_to_not_copy):
    flags = []

    for file in files_to_not_copy:
        flags.append(f"--exclude '{file}'")

    return " ".join(flags)


def bash_local_path(path: Path) -> str:
    return str(path) if path.is_absolute() else f"./{path}"


def create_push_commands(resources: list[Resource], cluster: Cluster, project: str, job: str) -> str:
    """
    rsync each push = true resource up to its remote path, --update so newer files on the cluster are kept.
    """
    lines = []

    for r in resources:

        if not r.push:
            continue

        local = bash_local_path(r.local_path(project, job))
        remote = r.remote_path(cluster, project, job)
        lines += [f'echo "Pushing {r.name}: {local} -> {cluster.host}:{remote}"',
                  f'if [ -e "{local}" ]; then',
                  f'    ssh -F "$SSH_CONFIG_FILE" {cluster.host} "mkdir -p \'{remote}\'"',
                  f'    rsync -av --update -e "ssh -F $SSH_CONFIG_FILE" "{local}/" {cluster.host}:"{remote}/"',
                  "else",
                  f'    echo "Warning: {local} not found, skipping {r.name}"',
                  "fi",
                  "",
                  ]

    return "\n".join(lines)


def generate_deploy_script(project_name, job_name, module_name, image, cluster: Cluster, files_to_exclude,
                           wandb_key_file: str | None = None, output_filename="python_deploy_and_run.sh",
                           resources: list[Resource] | None = None):

    exclude_flags = get_rsync_exclude_flags(files_to_exclude)
    local_job_script = "python_submit_job.sh"

    files_to_sync = f"./{module_name} ./{image} ./{local_job_script}"

    push_resources = create_push_commands(resources or [], cluster, project_name, job_name)

    # copied as an owner read-only file rather than passed on the command line, where other users could see it in ps
    push_wandb_key = ""
    if wandb_key_file:
        push_wandb_key = "\n".join(['echo "Copying the W&B key (owner read only)..."',
                                    f'rsync -a --chmod=F600 -e "ssh -F $SSH_CONFIG_FILE" "./{wandb_key_file}" '
                                    f'{cluster.host}:"$REMOTE_DIR/wandb_api_key.txt"',
                                    ])

    deploy_script_template = """\
%(shebang)s

SSH_CONFIG_FILE="$HOME/.ssh/config"

REMOTE_DIR="%(remote_dir)s"
JOB_LOG_DIR="$REMOTE_DIR/logs/%(job_name)s"

ssh -F "$SSH_CONFIG_FILE" %(cluster)s "mkdir -p '$REMOTE_DIR' '$JOB_LOG_DIR'"

echo "Creating remote directory if it doesn't exist and copying code module, image, and job script..."
# Uses --rsync-path to ensure the directory is created if it's missing
rsync -av --progress \\
    %(exclude_flags)s \\
    %(files_to_sync)s \\
    -e "ssh -F $SSH_CONFIG_FILE" \\
    %(cluster)s:"$REMOTE_DIR/"

%(push_resources)s

%(push_wandb_key)s

echo "Submitting job on cluster..."

SCHEDULER="%(scheduler)s"

if [ "$SCHEDULER" = "slurm" ]; then
    ssh -F "$SSH_CONFIG_FILE" %(cluster)s "cd $REMOTE_DIR && \\
        mkdir -p wandb .cache/wandb .config/wandb logs/%(job_name)s && \\
        sbatch --chdir=$REMOTE_DIR \\
            --export=ALL,REMOTE_PROJECT_ROOT=$REMOTE_DIR \\
            ./%(local_job_script)s"
else
    ssh -F "$SSH_CONFIG_FILE" %(cluster)s "cd $REMOTE_DIR && \\
        mkdir -p wandb .cache/wandb .config/wandb logs/%(job_name)s && \\
        qsub -wd $REMOTE_DIR \\
            -v REMOTE_PROJECT_ROOT=$REMOTE_DIR \\
            ./%(local_job_script)s"
fi

echo "Job submitted !! Output files will be in logs/%(job_name)s/"
"""

    deploy_script_final = deploy_script_template % {"shebang": "#!/bin/bash -l",
                                                    "remote_dir": cluster.project_dir(project_name),
                                                    "cluster": cluster.host,
                                                    "job_name": job_name,
                                                    "local_job_script": local_job_script,
                                                    "exclude_flags": exclude_flags,
                                                    "files_to_sync": files_to_sync,
                                                    "push_wandb_key": push_wandb_key,
                                                    "scheduler": cluster.scheduler,
                                                    "push_resources": push_resources,
                                                    }

    with open(output_filename, "w") as f:
        f.write(deploy_script_final)

    output_path = Path(output_filename)
    output_path.chmod(output_path.stat().st_mode | stat.S_IEXEC)

    return


def generate_fetch_script(project_name, job_name, cluster: Cluster, resources: list[Resource] | None = None,
                          extra_paths=("logs",)):
    """
    Fetch every fetch = true resource to its local path, plus extra_paths relative to the remote project dir.
    """
    output_filename = f"python_fetch_results_{cluster.name}.sh"
    remote_dir = cluster.project_dir(project_name)

    to_fetch = [(r.remote_path(cluster, project_name, job_name), bash_local_path(r.local_path(project_name, job_name)))
                for r in resources or [] if r.fetch]
    to_fetch += [(f"{remote_dir}/{path}", f"./{path}") for path in extra_paths]

    lines = ["#!/bin/bash -l", "", 'SSH_CONFIG_FILE="$HOME/.ssh/config"', ""]

    for remote, local in to_fetch:
        source = f'{cluster.host}:"{remote}/"'
        lines += [f'mkdir -p "{local}"',
                  f'rsync -av --progress -e "ssh -F $SSH_CONFIG_FILE" {source} "{local}/"']

    with open(output_filename, "w") as f:
        f.write("\n".join(lines) + "\n")

    output_path = Path(output_filename)
    output_path.chmod(output_path.stat().st_mode | stat.S_IEXEC)

    return


def run(cmd):
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def get_python_version(pyproject: str = "pyproject.toml") -> str:
    text = Path(pyproject).read_text()
    match = re.search(r'^requires-python\s*=\s*"[^"\d]*(\d+\.\d+)', text, re.MULTILINE)

    if not match:
        raise ValueError(f"Could not find an X.Y version in requires-python in {pyproject}")

    return match.group(1)


def build_docker(image_name: str, image_tag: str, dockerfile: str = "Dockerfile", no_cache: bool = False):
    python_version = get_python_version()
    print(f"Building image with Python {python_version}")
    run(["docker",
         "buildx",
         "build", "--load", *(["--no-cache"] if no_cache else []),
         "--build-arg", f"PYTHON_VERSION={python_version}",
         "--tag", f"{image_name.lower()}:{image_tag}",  # docker repository names must be lower case
         "-f", dockerfile, "."])


def build_singularity(image_name: str, image_tag: str, dockerfile: str = "Dockerfile", no_cache: bool = False):
    tar_file = "image.tar"
    sif_file = f"{image_name}-{image_tag}.sif"

    build_docker(image_name, image_tag, dockerfile, no_cache)

    try:
        run(["docker", "save", f"{image_name.lower()}:{image_tag}", "-o", tar_file])
        run(["singularity", "build", "--force", sif_file, f"docker-archive://{tar_file}"])
    finally:
        Path(tar_file).unlink(missing_ok=True)


def generate_job_and_deploy_script(project_name, job_name, module_name, file_to_run, image, cluster: Cluster,
                                   params_file, wandb_key_file, time, mem_size, gpu, gpu_count, specific_gpu, gold_job,
                                   files_to_exclude, resources=None):

    generate_job_script(project_name=project_name,
                        job_name=job_name,
                        file_to_run=f"{module_name}.{file_to_run}",
                        image=image,
                        cluster=cluster,
                        time=time,
                        mem=mem_size,
                        gpu=gpu,
                        gpu_count=gpu_count,
                        specific_gpu=specific_gpu,
                        gold_job=gold_job,
                        param_file=params_file,
                        output_filename="python_submit_job.sh",
                        resources=resources,
                        )

    generate_deploy_script(project_name=project_name,
                           job_name=job_name,
                           module_name=module_name,
                           image=image,
                           cluster=cluster,
                           files_to_exclude=files_to_exclude,
                           wandb_key_file=wandb_key_file,
                           output_filename="python_deploy_and_run.sh",
                           resources=resources)

    return


def sweep(env_names, agent_types, seeds, agent_configs=None, **fixed):
    config = ConfigDict()
    config.env_name = env_names
    config.agent_type = agent_types
    config.seed = seeds

    if agent_configs is not None:
        config.agent_config = agent_configs

    for name, value in fixed.items():
        config[name] = [value]

    return config


def get_sweep_config(smoke_test, cluster, gpu):
    if smoke_test:  # small task to check image and drivers on the cluster, float64 Lorenz with a gamma override
        return sweep(["Rossler-v0"], ["PPO"], ["GAMMA=0.9"], total_timesteps=32768,
                     env_kwargs="random_start=True")

    # can also return a list of sweep(...) calls, generate_from_ml_collections concatenates them
    # Step 5 smoke run (job deepsea_replay before it was the ERSAC / VLITE DeepSea study, see PLAN.md): random, zero
    # control, PPO and the ORACLE planner on every env, to find unlearnable rewards and termination bugs and set the
    # normalised score anchors. ORACLE plans continuous actions only, so CSCA only; RANDOM and ZERO need no training,
    # one update then their evaluation
    seeds = [0, 1, 2]
    random_starts = {"DoubleGyreFlow-v0", "Lorenz63-v0", "Rossler-v0"}  # fixed starts by default, as in the gamma study
    heavy = ["FluidicPinball-v0", "HydroGym-Kolmogorov-v0", "HydroGym-Channel-v0", "Hopper-v0", "Walker2d-v0"]
    no_lqr = {"WetChicken-v0", "KS-v0"}  # no point target, no generative step to linearise through

    if gpu:  # heavy envs on CSCA, short PPO on 4 envs, few eval episodes as results only save at the end; PETS on
        # four light envs with short episodes, one episode per update for 15 episodes
        sweeps = [sweep(heavy, ["RANDOM", "ZERO"], seeds, total_timesteps=512, num_envs=4, eval_freq=1,
                        num_eval_episodes=2),
                  sweep(heavy, ["PPO"], seeds, total_timesteps=50_000, num_envs=4, num_eval_episodes=2)]
        for env, episode_length in (("Pendulum-v0", 1000), ("CartPole-v0", 1000), ("HenonMap-v0", 1000),
                                    ("LogisticMap-v0", 300)):
            sweeps.append(sweep([env], ["PETS"], seeds, num_envs=1, num_inner_steps=episode_length,
                                total_timesteps=15 * episode_length, num_eval_episodes=4))
        return sweeps

    # agent -> smoke budget in base env steps, None for agents that only evaluate
    continuous_agents = {"RANDOM": None, "ZERO": None, "ORACLE": None, "LQR": None, "PPO": 1_000_000,
                         "PPO_RNN": 1_000_000, "SAC": 100_000, "SHAC": 200_000}
    discrete_agents = {"RANDOM": None, "ZERO": None, "PPO": 1_000_000, "DQN": 500_000, "ERSAC": 1_000_000,
                       "VLITE": 1_000_000}
    # ORACLE's best horizon depends on the task (5-10 on the maps, 20-30 for swing-up), so each is run as the interim
    # upper anchor until Optuna tunes it once the envs are frozen
    oracle_horizons = [f"HORIZON={horizon}" for horizon in (5, 10, 20, 30, 50)]
    light = [env for env in bifurcagym.registered_envs if env not in heavy and env != "DeepSea-v0"]
    sweeps = []
    for env in light:
        env_kwargs = "random_start=True" if env in random_starts else None
        # the other setting of the env's start option (swing_up, or random_start whose default differs per env) is a task
        # variant of its own, it gets the untrained anchors and ORACLE
        env_object = bifurcagym.make(env, cont_state=True, cont_action=True)[0]
        if hasattr(env_object, "swing_up"):
            variant_kwargs = [f"swing_up={not env_object.swing_up}"]
        elif hasattr(env_object, "random_start"):
            variant_kwargs = [f"random_start={not (env in random_starts or env_object.random_start)}"]
        else:
            variant_kwargs = []
        for cont_action, agents in ((True, continuous_agents), (False, discrete_agents)):
            for agent, budget in agents.items():
                if agent == "LQR" and env in no_lqr:
                    continue
                untrained = {"total_timesteps": 2048, "eval_freq": 1} if budget is None else {"total_timesteps": budget}
                agent_configs = oracle_horizons if agent == "ORACLE" else None
                for kwargs in [env_kwargs] + (variant_kwargs if budget is None else []):
                    sweeps.append(sweep([env], [agent], seeds, agent_configs, env_kwargs=kwargs,
                                        nocont_action=not cont_action, **untrained))

    return sweeps


if __name__ == "__main__":
    project_name = "Model-BasedRL"  # name of project dir on cluster
    # job_name = "gamma_study"  # name of job dir on cluster
    # job_name = "pets_gpu_test"  # name of job dir on cluster
    # job_name = "deepsea_replay"  # name of job dir on cluster
    job_name = "smoke"  # name of job dir on cluster, _cpu or _gpu added below
    module_name = "project_name"  # name of module aka highest level folder of code
    file_to_run = "main"  # which file to run from module
    image_tag = "cuda"  # extra tag for .sif file for using GPU or nada
    image = f"{project_name}-{image_tag}.sif"  # which .sif file to use inc .sif at end

    smoke_test = False  # one quick task first if True
    # smoke_test = True

    # deploy = False  # copies to the cluster and submits, False only writes the scripts
    deploy = True

    # cluster_name = "sml"
    # cluster_name = "milk"
    cluster_name = "beaker"  # the CPU smoke rerun, many free CPU slots
    # cluster_name = "myriad"

    clusters, resources = load_config("clusters.toml")  # usernames, scratch dirs, scheduler flags per cluster
    cluster = clusters[cluster_name]

    gpu = False  # the smoke run's light envs, tiny networks, CPU jobs in parallel
    # gpu = True  # the smoke run's heavy envs (FluidicPinball, HydroGym, MuJoCo) and PETS
    job_name = f"{job_name}_{'gpu' if gpu else 'cpu'}"

    if cluster_name == "milk":  # separate folder so milk's checkpoints don't overwrite beaker's when fetched
        job_name = f"{job_name}_milk"
    gpu_count = 1  # how many GPUs to use if any
    specific_gpu = None                        # GPU name
    # specific_gpu = "rtx2080ti|rtx2080"  # PETS GPU test, the milk and sml Turing cards
    # specific_gpu = "titanv|rtx2080ti|rtx2080"  # GPU names for milk
    # specific_gpu = "EF"                        # GPU names for myriad
    # specific_gpu = "(rtx3090|rtx4090)"         # GPU names for beaker
    # specific_gpu = select_gpus(cluster, min_memory_gb=24, dtypes=("bf16",), gpu_count=gpu_count)

    mem_size = "15G" if gpu else "4G"  # milk has 32G for 2 GPUs, CPU runs are small

    # which [resources.*] from clusters.toml to push / bind into the job / fetch
    use_resources = ["hf_cache",
                     "checkpoints",
                     ]
    job_resources = select_resources(resources, use_resources)

    # time = "48:00:0"  # 48hr is max for myriad and beaker I think unless requested for longer?
    time = "48:00:0" if gpu else "12:00:0"  # the heavy envs' speed on milk is unknown

    gold_job = False  # priority access for running jobs, only currently for Myriad
    # gold_job = True

    # build_singularity_bool = False  # whether to build a local singularity image or not
    build_singularity_bool = True  # rebuild for BifurcaGym 42e45c6 (NCartPole substeps and speed clip) in pdm.lock

    no_cache = False  # True forces a clean docker rebuild
    # no_cache = True

    if build_singularity_bool:
        build_singularity(project_name, image_tag=image_tag, no_cache=no_cache)

    wandb_key_file = find_wandb_key_file("wandb_api_key.txt")  # copied up owner read only, never put in scripts

    cfg = get_sweep_config(smoke_test, cluster_name, gpu)
    generate_from_ml_collections(cfg, "python_param_file.txt")
    params_file = "python_param_file.txt"

    generate_job_and_deploy_script(project_name, job_name, module_name, file_to_run, image, cluster,
                                   params_file, wandb_key_file,
                                   time=time,
                                   mem_size=mem_size,
                                   gpu=gpu,
                                   gpu_count=gpu_count,
                                   specific_gpu=specific_gpu,
                                   gold_job=gold_job,
                                   files_to_exclude=['__pycache__', '*.git', 'animations', 'envs', 'figures',
                                                     'model_params', 'models', 'OLD', 'OLD_OLD', 'wandb', 'graphing'],
                                   resources=job_resources)

    generate_fetch_script(project_name, job_name, cluster, job_resources)  # fetch = true resources and logs

    if deploy:
        subprocess.run(["./python_deploy_and_run.sh"])
