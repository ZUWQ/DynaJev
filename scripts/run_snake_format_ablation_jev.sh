#!/usr/bin/env bash
# 出错、使用未定义变量或管道执行失败时立即停止；关闭命令回显。
set -euo pipefail
set +x
# 关闭作业控制，使 setsid 启动的进程 PID 同时也是其进程组 ID。
set +m

# 显示中文帮助；查看帮助时不检查密钥，也不调用模型服务。
usage() {
  cat <<'EOF'
用法：bash scripts/run_snake_format_ablation_jev.sh [参数]

默认使用脚本内 model_profiles 选择的模型，并行运行 planning_policies 中启用的策略：
persistent、fresh、dynamic。
dynamic 使用最终版 Jev 短期风险重规划判定。
支持六种格式（含 only_jev），按 format_modes 中未注释的条目选择。
当前默认 H、seed 0～5、每局最多 30 步、only_jev、无技能。三种格式示例 × 三种策略 × 六个 seed = 54 局。
only_jev 在每种策略下独立运行，不调用 Planner、Formatter 或动态重规划判断。

  --model-profile 名称     只运行一个模型配置组，覆盖脚本内的模型列表。
  --model-profiles 名称 ... 按给定顺序运行多个模型配置组（空格分隔）。
  --model-registry 路径    模型配置索引，默认 configs/snake-format-models.yaml。
  --jev-model-config 路径  Jev 配置，默认 configs/jev.yaml。
  --planning-policy 策略    只运行上述三种策略中的一种。
  --step-tokens N           每步 Planner + Formatter 预算，覆盖脚本内 step_tokens。
                           可选 1024、2048、4096、8192、16384；带 Formatter 时按 75%/25% 分配。
  --dynamic-planner-execution stream|full
                           dynamic 的执行方式，默认 stream；full 使用原完整缓存方式。
  --planner-max-tokens N    单次慢规划的生成上限，默认读取脚本 planner_max_tokens，与每步预算独立。
  --seeds N [N ...]         指定 seed 列表，覆盖默认的 0～5；支持场景编号 0～31。
  --modes 名称 [名称 ...]   选择一种或多种格式；可仅选 fast_handoff_raw，无需包含 raw。
  --output 目录            指定新的批次根目录，结果保存到“模型名/策略名/难度/summary.json”。
                           默认目录：data/runs/snake-format-jev-policies-时间戳。
  --use-skills             加载一本固定技能库；全部 Fast 给 Jev 动作，全部 Slow 给 Planner。
  --no-skills              关闭技能；建议每次明确指定 --use-skills 或 --no-skills。
  --skillbook 路径         覆盖脚本中的 V0 路径；配合 --use-skills 使用。
  --round-index N          本次轮次编号，默认 1；与技能版本号独立。
  --resume                恢复技能轮次，须同时 --use-skills --output 原轮次目录。
                           复用完整 episode，中断单局归档后从头重跑；技能和配置须匹配。
  --dry-run               仅校验配置并保存初始状态的 prompt 预览，不连接模型服务。
  --difficulties E M H     按顺序评测多个难度，当前默认 H。
  --difficulty H           单难度兼容写法；不能与 --difficulties 同时使用。
  --max-steps N            指定每局最多执行多少个环境步骤，默认 30。
  -h, --help               显示此帮助，不连接模型服务。

Jev 决策另预留 256 token；内部总预算为 step_tokens + 256。
--total-output-budget、--formatter-budget、--decision-budget 由上述设置统一计算，冲突值会报错。
难度、seed 和步数参数必须使用上述完整名称，不接受 --diff、--seed、--max-step 等缩写。
其他参数原样传给 run_snake_format_ablation.py；最终动作始终由 Jev 决策。
按 Jev 配置设置 TYPESAFE_API_KEY 等凭证变量；需要指定 Python 环境时设置 RTR_GYM_PYTHON。
模型之间串行；每个模型按所选难度顺序运行，各难度内策略并行，seed 和格式串行。
各策略日志保存到“模型名/策略名/难度.log”；主日志记录调度状态和耗时。
任一策略最终失败会终止本批其他任务；Ctrl+C 或向主进程发送 SIGTERM 也会清理子进程。
主 PID 保存在 batch.pid，各策略难度、PID、时间和退出码记录在 processes.tsv；已有结果保留。
启动时一次性固定所选模型和 Jev 配置（包含解析后的 key），整批所有子进程使用同一份副本。
看到“本批配置已固定”后修改原始 YAML 或 .env，只影响以后启动的新批次。
临时配置仅当前用户可读，子进程全部结束后自动清理；脱敏记录保存在 config_snapshot.json。
SIGKILL（kill -9）或断电无法执行清理，可能留下临时目录。
EOF
}

# 输出错误信息并退出。
fail() {
  echo "$1" >&2
  exit 2
}

# 按下面的顺序评测模型；三个模型、三种策略、六种格式、十二个 seed 和 E/M/H 全选共 1944 局。
# 名称对应 configs/snake-format-models.yaml 中的 model_profiles。
model_profiles=(
  # qwen3_14b
  glm5_3_flash
  # glm5_3
)
model_registry=""
jev_model_config=""

# 下面启用的规划策略同时运行；数组顺序只决定启动顺序，不等待前一种完成。
# dynamic 为最终版短期风险检查。
# Bash 数组用空格或换行分隔元素，不能用逗号：逗号会成为策略名称的一部分。
planning_policies=(
  persistent  # 持续复用：逐步读取同一份慢规划，读完后重新规划。
  fresh       # 每步重规划：每个环境步骤都重新调用慢规划模型。
  dynamic  # 短期风险检查：关注继续旧规划后的下一两步是否危险。
)
# 每种方法按下面的顺序运行难度；可注释某一行，命令行可覆盖。
difficulties=(
  # E  # 简单 Easy
  # M  # 中等 Medium
  H  # 困难 Hard
)
# 数组中的数字是 seed 编号；命令行 --seeds 可以覆盖最终生效的列表。
# default_seeds=(0 1 2 3 4 5 6 7 8 9 10 11)  # 运行编号 0～11，共 12 个 seed，对应原版 --seed_num 12。
default_seeds=(0 1 2 3 4 5)  # A 组固定六个 seed；技能迭代继续在这一组运行。
# default_seeds=(3 4 5)  # A 组固定六个 seed；技能迭代继续在这一组运行。

# 保持原有评测上限；命令行 --max-steps 仍可用于指定步数。
max_steps=30
# only_jev 在每个策略下重新请求 Jev；策略名称仅作为重复实验标签。
# 每行一种格式，在行首加 # 即可禁用；任一格式均可单独运行，raw 配对基线可选。
format_modes=(
  # raw               # 原始慢规划内容。
  # prompt_handoff    # 要求慢规划在输出开头直接生成 handoff。
  # fast_handoff      # 慢规划 + 快 Formatter，仅传入 handoff。
  # fast_handoff_raw  # 慢规划 + 快 Formatter，传入 handoff 和原始规划。
  # slow_handoff      # 慢规划 + 慢 Formatter，传入 Formatter 输出。
  only_jev          # 仅由 Jev 根据当前状态决策。
)
# 每个环境步骤的 Planner + Formatter token 预算，可选下面五档。
# step_tokens：                       1024   2048   4096   8192   16384
# raw / prompt_handoff 的 Planner：   1024   2048   4096   8192   16384
# 三种 handoff 的 Planner：            768   1536   3072   6144   12288
# 三种 handoff 的 Formatter：          256    512   1024   2048    4096
# 输出不足预算也推进一个环境步骤；only_jev 不使用此预算。
step_tokens=2048

# 一次慢规划最多生成多少 token；独立于每步释放量，不按步长乘固定倍数。
# persistent / dynamic 缓存后分步读取；fresh 每步最多生成当步 Planner 额度。
planner_max_tokens=8192
# dynamic 共用流式前缀；full 可复现完整生成后再读取的调度。
dynamic_planner_execution="stream"
# Jev 固定决策预留，另加在上述预算外，不占用 Planner / Formatter 额度。
decision_budget=256

# 技能只在显式开启时加载；一次启动整批固定，期间不修订。
use_skills=false
skillbook_file="${DYNAJEV_RESOURCES_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/resources}/skills/snake-v0.json"
round_index=1
resume=false
dry_run=false
skillbook_explicit=false

output_root=""
forwarded_args=()
requested_budget_options=()
requested_budget_values=()
difficulty_option=""
# 本脚本处理模型、策略、预算和输出目录等参数，其余参数交给 Python 实验程序。
while (( $# > 0 )); do
  case "$1" in
    --use-skills) use_skills=true; shift; continue ;;
    --no-skills) use_skills=false; shift; continue ;;
    --resume) resume=true; shift; continue ;;
    --dry-run) dry_run=true; shift; continue ;;
    -h|--help)
      usage
      exit 0
      ;;
    --difficulties|--difficulties=*)
      [[ "$difficulty_option" != single ]] || fail "--difficulty 与 --difficulties 不能同时使用。"
      difficulty_option=multiple
      difficulties=()
      if [[ "$1" == --difficulties=* ]]; then
        difficulties+=("${1#*=}")
      fi
      shift
      while (( $# > 0 )) && [[ "$1" != -* ]]; do
        difficulties+=("$1")
        shift
      done
      (( ${#difficulties[@]} > 0 )) || fail "--difficulties 后面必须提供至少一个难度。"
      continue
      ;;
    --difficulty|--difficulty=*)
      [[ "$difficulty_option" != multiple ]] || fail "--difficulty 与 --difficulties 不能同时使用。"
      difficulty_option=single
      if [[ "$1" == --difficulty=* ]]; then
        difficulties=("${1#*=}")
        shift
      else
        (( $# >= 2 )) && [[ "$2" != -* ]] || fail "--difficulty 后面必须提供一个难度。"
        difficulties=("$2")
        shift 2
      fi
      continue
      ;;
    --seeds|--seeds=*)
      default_seeds=()
      if [[ "$1" == --seeds=* ]]; then
        default_seeds+=("${1#*=}")
      fi
      shift
      while (( $# > 0 )) && [[ "$1" != -* ]]; do
        default_seeds+=("$1")
        shift
      done
      (( ${#default_seeds[@]} > 0 )) || fail "--seeds 后面必须提供至少一个编号。"
      continue
      ;;
    --model-profiles)
      model_profiles=()
      shift
      while (( $# > 0 )) && [[ "$1" != -* ]]; do
        model_profiles+=("$1")
        shift
      done
      (( ${#model_profiles[@]} > 0 )) || fail "--model-profiles 后面必须提供至少一个模型名称。"
      continue
      ;;
    --modes|--modes=*)
      format_modes=()
      if [[ "$1" == --modes=* ]]; then
        format_modes+=("${1#*=}")
      fi
      shift
      while (( $# > 0 )) && [[ "$1" != -* ]]; do
        format_modes+=("$1")
        shift
      done
      (( ${#format_modes[@]} > 0 )) || fail "--modes 后面必须提供至少一种格式。"
      continue
      ;;
    --model-profile|--model-registry|--jev-model-config|--planning-policy|--output|--decision-provider|--max-steps|--step-tokens|--planner-max-tokens|--dynamic-planner-execution|--total-output-budget|--formatter-budget|--decision-budget|--skillbook|--round-index)
      if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
        fail "$1 后面必须提供参数值。"
      fi
      option="$1"
      value="$2"
      shift 2
      ;;
    --model-profile=*|--model-registry=*|--jev-model-config=*|--planning-policy=*|--output=*|--decision-provider=*|--max-steps=*|--step-tokens=*|--planner-max-tokens=*|--dynamic-planner-execution=*|--total-output-budget=*|--formatter-budget=*|--decision-budget=*|--skillbook=*|--round-index=*)
      option="${1%%=*}"
      value="${1#*=}"
      [[ -n "$value" ]] || fail "$option 必须提供参数值。"
      shift
      ;;
    *)
      # argparse 默认接受长参数缩写，不能让透传参数覆盖已校验的批次矩阵。
      if [[ "$1" == --?* ]]; then
        forwarded_option="${1%%=*}"
        case "$forwarded_option" in
          --batch-config-manifest|--skill-round-manifest) fail "$forwarded_option 由批次入口管理，不能透传。" ;;
        esac
        for matrix_option in --dynamic-planner-execution --difficulty --difficulties --seeds --max-steps --jev-model-config; do
          if [[ "$matrix_option" == "$forwarded_option"* ]]; then
            fail "参数 $forwarded_option 不支持缩写；请使用完整参数名称（如 --difficulty、--seeds、--max-steps、--jev-model-config）。"
          fi
        done
      fi
      forwarded_args+=("$1")
      shift
      continue
      ;;
  esac
  case "$option" in
    --model-profile) model_profiles=("$value") ;;
    --model-registry) model_registry="$value" ;;
    --jev-model-config) jev_model_config="$value" ;;
    --step-tokens) step_tokens="$value" ;;
    --max-steps) max_steps="$value" ;;
    --planner-max-tokens) planner_max_tokens="$value" ;;
    --dynamic-planner-execution) dynamic_planner_execution="$value" ;;
    --total-output-budget|--formatter-budget|--decision-budget)
      requested_budget_options+=("$option")
      requested_budget_values+=("$value")
      ;;
    --planning-policy)
      case "$value" in
        persistent|fresh|dynamic) planning_policies=("$value") ;;
        *) fail "未知规划策略 '$value'；请选择 persistent、fresh 或 dynamic。" ;;
      esac
      ;;
    --output) output_root="$value" ;;
    --skillbook) skillbook_file="$value"; skillbook_explicit=true ;;
    --round-index) round_index="$value" ;;
    --decision-provider)
      [[ "$value" == jev ]] || fail "此入口只支持 --decision-provider jev。"
      ;;
  esac
done
[[ "$round_index" =~ ^[1-9][0-9]*$ ]] || fail "--round-index 必须是正整数。"
if [[ "$resume" == true ]]; then
  [[ "$use_skills" == true && -n "$output_root" ]] || fail "--resume 需要 --use-skills 和 --output 原轮次目录。"
fi
if [[ "$skillbook_explicit" == true && "$use_skills" != true ]]; then
  fail "指定 --skillbook 时需要同时开启 --use-skills。"
fi
if [[ "$use_skills" == true ]]; then
  for argument in "${forwarded_args[@]}"; do
    [[ "${argument%%=*}" != --planning-instruction-file ]] || fail "技能模式不能同时指定 --planning-instruction-file。"
  done
fi

# 在检查密钥、创建目录或启动模型前验证整个难度/seed 矩阵。
(( ${#difficulties[@]} > 0 )) || fail "difficulties 至少需要一个难度。"
declare -A seen_difficulties=()
for difficulty in "${difficulties[@]}"; do
  case "$difficulty" in
    E|M|H) ;;
    *) fail "未知难度：$difficulty；请选择 E、M 或 H。" ;;
  esac
  [[ -z "${seen_difficulties[$difficulty]:-}" ]] || fail "难度重复：$difficulty"
  seen_difficulties[$difficulty]=1
done
(( ${#default_seeds[@]} > 0 )) || fail "default_seeds 至少需要一个编号。"
declare -A seen_seeds=()
for seed in "${default_seeds[@]}"; do
  [[ "$seed" =~ ^([0-9]|[12][0-9]|3[01])$ ]] || fail "Snake seed 只支持 0～31，收到：$seed"
  [[ -z "${seen_seeds[$seed]:-}" ]] || fail "seed 重复：$seed"
  seen_seeds[$seed]=1
done
[[ "$max_steps" =~ ^[1-9][0-9]*$ ]] || fail "--max-steps 必须为正整数。"

# 先校验再做整数运算；所有规划格式共用同一个步长。
case "$step_tokens" in
  1024|2048|4096|8192|16384) ;;
  *) fail "--step-tokens 只支持 1024、2048、4096、8192、16384，收到：$step_tokens" ;;
esac
[[ "$planner_max_tokens" =~ ^[1-9][0-9]*$ ]] || fail "--planner-max-tokens 必须为正整数。"
[[ "$dynamic_planner_execution" == stream || "$dynamic_planner_execution" == full ]] || fail "--dynamic-planner-execution 只支持 stream 或 full。"
formatter_budget=$((step_tokens / 4))
total_output_budget=$((step_tokens + decision_budget))
# 兼容与新设置一致的旧参数，但拒绝覆盖分配比例；参数顺序不影响检查。
for i in "${!requested_budget_options[@]}"; do
  option="${requested_budget_options[$i]}"
  case "$option" in
    --total-output-budget) expected_budget="$total_output_budget" ;;
    --formatter-budget) expected_budget="$formatter_budget" ;;
    --decision-budget) expected_budget="$decision_budget" ;;
  esac
  [[ "${requested_budget_values[$i]}" == "$expected_budget" ]] || fail \
    "$option 与 --step-tokens $step_tokens 冲突：应为 $expected_budget，收到 ${requested_budget_values[$i]}。请通过 --step-tokens 统一调整每步预算。"
done

# 仅选择 only_jev 时不检查或加载任何规划模型；其余格式可独立运行。
(( ${#format_modes[@]} > 0 )) || fail "format_modes 至少需要一种格式。"
declare -A seen_modes=()
for mode in "${format_modes[@]}"; do
  case "$mode" in
    raw|prompt_handoff|fast_handoff|fast_handoff_raw|slow_handoff|only_jev) ;;
    *) fail "未知格式：$mode" ;;
  esac
  [[ -z "${seen_modes[$mode]:-}" ]] || fail "格式重复：$mode"
  seen_modes[$mode]=1
done
only_jev_run=false
if (( ${#format_modes[@]} == 1 )) && [[ "${format_modes[0]}" == only_jev ]]; then
  only_jev_run=true
fi

# 并行任务必须使用不同的策略目录和日志文件。
(( ${#planning_policies[@]} > 0 )) || fail "planning_policies 至少需要一个策略。"
declare -A seen_policies=()
for policy in "${planning_policies[@]}"; do
  case "$policy" in
    persistent|fresh|dynamic) ;;
    *) fail "未知规划策略：$policy" ;;
  esac
  [[ -z "${seen_policies[$policy]:-}" ]] || fail "规划策略重复：$policy"
  seen_policies[$policy]=1
done

# 名称还会用作目录名；重复名称会造成结果目录冲突，启动前直接报错。
(( ${#model_profiles[@]} > 0 )) || fail "model_profiles 至少需要一个模型。"
declare -A seen_profiles=()
for profile in "${model_profiles[@]}"; do
  [[ "$profile" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || fail "无效模型配置组名称：$profile"
  [[ -z "${seen_profiles[$profile]:-}" ]] || fail "模型配置组重复：$profile"
  seen_profiles[$profile]=1
done

# 加载项目路径和缓存等环境配置；是否需要本地模型由选中的 YAML 决定。
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/local_env.sh"
skill_output_base="$DYNAJEV_NEW_RUNS_ROOT/snake-skill-iterations"


# 优先使用 RTR_GYM_PYTHON，其次当前 Conda，最后尝试项目的 .venv 环境。
python_bin="${RTR_GYM_PYTHON:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}}"
python_bin="${python_bin:-$RTR_WORKSPACE/.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
  echo "找不到实验所用的 Python，请用 RTR_GYM_PYTHON 指定解释器的可执行文件路径。" >&2
  exit 2
fi
command -v setsid >/dev/null || fail "找不到 setsid，无法为并行实验建立独立进程组。"

# Register cleanup before creating any private configuration files.
batch_config_dir=""
declare -A policy_by_pid=()
declare -A started_by_pid=()
stop_requested=0
failed_pid=""
round_ready=false

# 只有主进程写入时间表；每个策略的 stdout/stderr 独立写入其日志。
finish_policy() {
  local pid="$1" status="$2" event="$3"
  local policy="${policy_by_pid[$pid]}" ended_at elapsed label
  ended_at="$(date '+%Y-%m-%d %H:%M:%S %z')"
  elapsed=$((SECONDS - started_by_pid[$pid]))
  if (( status == 0 )); then
    label="已完成"
    event="finished"
  elif [[ "$event" == stopped ]]; then
    label="已停止"
  else
    label="运行失败"
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$event" "$profile" "$policy" "$difficulty" "$pid" "$ended_at" "$elapsed" "$status" >> "$output_root/processes.tsv"
  printf '[%s] 模型 %s 策略 %s 难度 %s %s（PID %s，退出码 %s），耗时 %s 秒；日志：%s/%s/%s/%s.log\n' \
    "$ended_at" "$profile" "$policy" "$difficulty" "$label" "$pid" "$status" "$elapsed" "$output_root" "$profile" "$policy" "$difficulty"
  unset "policy_by_pid[$pid]" "started_by_pid[$pid]"
}

check_stop() {
  if (( stop_requested != 0 )); then
    printf '收到停止信号，正在终止本批任务，已有结果保留在：%s\n' "$output_root" >&2
    exit "$stop_requested"
  fi
}

# EXIT 同时覆盖策略失败、普通中断和其他脚本错误。先 TERM，最多等待 3 秒后 KILL。
# 使用独立进程组，避免只结束入口后留下实验子进程；不影响其他批次或模型服务。
cleanup() {
  local batch_status=$? pid child_status deadline groups_alive
  trap - EXIT
  trap '' INT TERM
  set +e
  if (( ${#policy_by_pid[@]} > 0 )); then
    for pid in "${!policy_by_pid[@]}"; do
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
      kill -CONT -- "-$pid" 2>/dev/null
    done
    deadline=$((SECONDS + 3))
    while (( SECONDS < deadline )); do
      groups_alive=0
      for pid in "${!policy_by_pid[@]}"; do
        if kill -0 -- "-$pid" 2>/dev/null || kill -0 "$pid" 2>/dev/null; then
          groups_alive=1
        fi
      done
      (( groups_alive == 0 )) && break
      sleep 0.1
    done
    for pid in "${!policy_by_pid[@]}"; do
      kill -KILL -- "-$pid" 2>/dev/null
      kill -KILL "$pid" 2>/dev/null
      child_status=0
      wait "$pid" || child_status=$?
      if [[ "$pid" == "$failed_pid" ]]; then
        finish_policy "$pid" "$child_status" finished
      else
        finish_policy "$pid" "$child_status" stopped
      fi
    done
  fi
  # All workers have exited before their private configuration is removed.
  if [[ "$round_ready" == true ]]; then
    round_status=completed
    (( batch_status == 0 )) || round_status=interrupted
    [[ "$dry_run" != true || "$round_status" != completed ]] || round_status=dry_run_complete
    "$python_bin" -m realtimegym.batch_config progress --output "$output_root" --status "$round_status" || batch_status=1
  fi
  if [[ -n "$batch_config_dir" ]]; then
    if rm -rf -- "$batch_config_dir"; then
      printf '本批临时配置已清理。\n'
    else
      printf '无法清理本批临时配置目录：%s\n' "$batch_config_dir" >&2
      (( batch_status != 0 )) || batch_status=1
    fi
  fi
  exit "$batch_status"
}
trap cleanup EXIT
# 先记录信号，再在检查点退出，保证刚启动的任务也已登记 PID、可以被清理。
trap 'stop_requested=130' INT
trap 'stop_requested=143' TERM

cd "$RTR_REPO_DIR"
export PYTHONPATH="$RTR_REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
model_registry="${model_registry:-$RTR_REPO_DIR/configs/snake-format-models.yaml}"

# Resume always starts from the saved book unless an explicit matching file is supplied.
if [[ "$resume" == true ]]; then
  [[ -d "$output_root" && -f "$output_root/batch_manifest.json" ]] || fail "找不到要恢复的技能轮次：$output_root"
  if [[ "$skillbook_explicit" != true ]]; then
    skillbook_file="$output_root/skillbook.snapshot.json"
  fi
fi

# Freeze the entire batch before entering the model/difficulty loops.
# This also validates the copies without calling any model service.
jev_model_config="${jev_model_config:-$RTR_REPO_DIR/configs/jev.yaml}"
batch_config_dir="$(mktemp -d "${TMPDIR:-/tmp}/snake-batch-config.XXXXXXXXXX")"
snapshot_args=(
  --snapshot-dir "$batch_config_dir"
  --model-registry "$model_registry"
  --jev-model-config "$jev_model_config"
)
if [[ "$only_jev_run" == true ]]; then
  snapshot_args+=(--only-jev)
fi
if [[ "$use_skills" == true ]]; then
  snapshot_args+=(--skillbook "$skillbook_file")
fi
"$python_bin" -m realtimegym.batch_config \
  "${snapshot_args[@]}" --model-profiles "${model_profiles[@]}"
check_stop
model_registry="$batch_config_dir/model-registry.yaml"
jev_model_config="$batch_config_dir/jev.yaml"

# 未指定输出目录时自动添加时间戳；拒绝复用已有目录，避免覆盖实验结果。
if [[ -z "$output_root" ]]; then
  if [[ "$use_skills" == true ]]; then
    printf -v round_name 'round_%03d' "$round_index"
    output_root="$skill_output_base/$(date +%Y%m%d_%H%M%S_%N)/$round_name"
  else
    output_root="$DYNAJEV_NEW_RUNS_ROOT/snake-format-jev-policies-$(date +%Y%m%d_%H%M%S)"
  fi
fi
if [[ "$resume" != true && ( -e "$output_root" || -L "$output_root" ) ]]; then
  fail "输出根目录已经存在：$output_root。请通过 --output 指定一个新目录。"
fi
mkdir -p -- "$(dirname -- "$output_root")"
if [[ "$resume" != true ]]; then mkdir -- "$output_root"; fi
output_root="$(cd -- "$output_root" && pwd)"
worker_extra_args=()
if [[ "$dry_run" == true ]]; then worker_extra_args+=(--dry-run); fi
if [[ "$use_skills" == true ]]; then
  command -v flock >/dev/null || fail "找不到 flock，不能锁定技能轮次。"
  exec {round_lock_fd}<"$output_root"
  flock -n "$round_lock_fd" || fail "该轮次仍有进程运行，不能同时写入：$output_root"
  round_args=(--output "$output_root" --snapshot "$batch_config_dir/config_snapshot.json"
    --round-index "$round_index" --model-profiles "${model_profiles[@]}"
    --planning-policies "${planning_policies[@]}" --difficulties "${difficulties[@]}"
    --seeds "${default_seeds[@]}" --modes "${format_modes[@]}" --max-steps "$max_steps"
    --step-tokens "$step_tokens" --planner-max-tokens "$planner_max_tokens"
    --dynamic-planner-execution "$dynamic_planner_execution")
  if [[ "$resume" == true ]]; then round_args+=(--resume); worker_extra_args+=(--resume); fi
  if [[ "$dry_run" == true ]]; then round_args+=(--dry-run); fi
  "$python_bin" -m realtimegym.batch_config prepare-round "${round_args[@]}" --runner-args "${forwarded_args[@]}"
  round_ready=true
  batch_manifest="$output_root/attempts/$(basename -- "$batch_config_dir")/config_snapshot.json"
  worker_extra_args+=(--use-skills --skillbook "$batch_config_dir/skillbook.snapshot.json"
    --round-index "$round_index" --skill-round-manifest "$output_root/batch_manifest.json")
else
  cp -- "$batch_config_dir/config_snapshot.json" "$output_root/config_snapshot.json"
  batch_manifest="$output_root/config_snapshot.json"
fi

printf '模型配置组运行顺序：%s\n' "${model_profiles[*]}"
printf '并行规划策略：%s\n' "${planning_policies[*]}"
printf '难度运行顺序：%s；seed：%s；每局最多 %s 步。\n' "${difficulties[*]}" "${default_seeds[*]}" "$max_steps"
printf '评测格式：%s\n' "${format_modes[*]}"
if [[ "$only_jev_run" == true ]]; then
  printf '仅运行 only_jev：不使用 Planner / Formatter token 预算。\n'
else
  printf '每步 Planner + Formatter 预算：%s token；raw / prompt_handoff 的 Planner：%s token。\n' \
    "$step_tokens" "$step_tokens"
  printf '三种 handoff 每步 Planner：%s token，Formatter：%s token。\n' \
    "$((step_tokens - formatter_budget))" "$formatter_budget"
  printf 'Jev 决策预留：%s token；内部每步总预算：%s token；单次慢规划生成上限：%s token。\n' \
    "$decision_budget" "$total_output_budget" "$planner_max_tokens"
fi
printf '本批共 %s 局。\n' "$(( ${#model_profiles[@]} * ${#difficulties[@]} * ${#planning_policies[@]} * ${#default_seeds[@]} * ${#format_modes[@]} ))"
printf '本批实验输出目录：%s\n' "$output_root"
printf '%s\n' "$$" > "$output_root/batch.pid"
if [[ ! -f "$output_root/processes.tsv" ]]; then
  printf 'event\tmodel_profile\tplanning_policy\tdifficulty\tpid\ttime\telapsed_seconds\texit_code\n' > "$output_root/processes.tsv"
fi
printf 'dynamic 慢规划执行方式：%s（stream：流式前缀；full：完整缓存）。\n' "$dynamic_planner_execution"
printf '本批主进程 PID：%s；停止整批可执行：kill -TERM %s\n' "$$" "$$"



# 模型及难度串行；同一难度内策略并行，策略内部由 Python 串行遍历 seed 和格式。
last_progress_seconds=$SECONDS
for profile in "${model_profiles[@]}"; do
  check_stop
  mkdir -p -- "$output_root/$profile"
  model_started_seconds=$SECONDS
  printf '\n[%s] 开始运行模型：%s\n' "$(date '+%Y-%m-%d %H:%M:%S %z')" "$profile"
  for difficulty in "${difficulties[@]}"; do
    check_stop
    printf '[%s] 模型 %s 开始难度：%s\n' "$(date '+%Y-%m-%d %H:%M:%S %z')" "$profile" "$difficulty"
    for policy in "${planning_policies[@]}"; do
      check_stop
      mkdir -p -- "$output_root/$profile/$policy"
      policy_output="$output_root/$profile/$policy/$difficulty"
      policy_log="$output_root/$profile/$policy/$difficulty.log"
      started_at="$(date '+%Y-%m-%d %H:%M:%S %z')"
      # 难度、seed 和步数已由 Shell 解析；高级参数仍原样传给 Python。
      PYTHONUNBUFFERED=1 setsid "$python_bin" \
        scripts/run_snake_format_ablation.py \
        --seeds "${default_seeds[@]}" \
        --difficulty "$difficulty" \
        --max-steps "$max_steps" \
        --modes "${format_modes[@]}" \
        "${forwarded_args[@]}" \
        --model-registry "$model_registry" \
        --jev-model-config "$jev_model_config" \
        --batch-config-manifest "$batch_manifest" \
        "${worker_extra_args[@]}" \
        --model-profile "$profile" \
        --decision-provider jev \
        --planning-policy "$policy" \
        --total-output-budget "$total_output_budget" \
        --formatter-budget "$formatter_budget" \
        --decision-budget "$decision_budget" \
        --planner-max-tokens "$planner_max_tokens" \
        --dynamic-planner-execution "$dynamic_planner_execution" \
        --output "$policy_output" >> "$policy_log" 2>&1 < /dev/null &
      pid=$!
      policy_by_pid[$pid]="$policy"
      started_by_pid[$pid]=$SECONDS
      printf 'started\t%s\t%s\t%s\t%s\t%s\t0\t-\n' \
        "$profile" "$policy" "$difficulty" "$pid" "$started_at" >> "$output_root/processes.tsv"
      printf '[%s] 模型 %s 开始运行规划策略：%s，难度 %s（PID %s）；日志：%s\n' \
        "$started_at" "$profile" "$policy" "$difficulty" "$pid" "$policy_log"
      check_stop
    done

    # 轮询后按 PID wait，既能及时发现任一路失败，也能回收启动后很快退出的任务。
    # 不按数组顺序阻塞等待，避免漏掉较早失败的其他策略。
    while (( ${#policy_by_pid[@]} > 0 )); do
      check_stop
      if [[ "$round_ready" == true ]] && (( SECONDS - last_progress_seconds >= 10 )); then
        "$python_bin" -m realtimegym.batch_config progress --output "$output_root"
        last_progress_seconds=$SECONDS
      fi
      for pid in "${!policy_by_pid[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
          continue
        fi
        status=0
        wait "$pid" || status=$?
        if (( status != 0 )); then
          # 保留失败 PID，EXIT 清理还需终止它所在组中可能残留的后代进程。
          failed_pid="$pid"
          printf '策略 %s 难度 %s 失败（退出码 %s），停止本批其他任务；已有结果保留在：%s\n' \
            "${policy_by_pid[$pid]}" "$difficulty" "$status" "$output_root" >&2
          exit "$status"
        fi
        finish_policy "$pid" "$status" finished
      done
      if (( ${#policy_by_pid[@]} > 0 )); then
        sleep 0.1
      fi
    done
    check_stop
    printf '[%s] 模型 %s 难度 %s 全部策略已完成。\n' "$(date '+%Y-%m-%d %H:%M:%S %z')" "$profile" "$difficulty"
  done
  printf '[%s] 模型 %s 全部策略已完成，耗时 %s 秒。\n' \
    "$(date '+%Y-%m-%d %H:%M:%S %z')" "$profile" "$((SECONDS - model_started_seconds))"
done
