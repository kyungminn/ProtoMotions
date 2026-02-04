# Set LD_LIBRARY_PATH to include conda environment's lib directory for Isaac Gym
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:$LD_LIBRARY_PATH

# Wandb configuration - customize these as needed
WANDB_PROJECT="MotionTracking"
WANDB_GROUP="ablation"
WANDB_ENTITY="draftrec"
EXPERIMENT_NAME="maskedmimic_teacher_grounded_motion"

# Build wandb args
WANDB_ARGS="--use-wandb --wandb-project ${WANDB_PROJECT} --wandb-entity ${WANDB_ENTITY}"
if [ -n "${WANDB_GROUP}" ]; then
    WANDB_ARGS="${WANDB_ARGS} --wandb-group ${WANDB_GROUP}"
fi

python protomotions/train_agent.py \
    --robot-name g1 \
    --simulator isaaclab \
    --experiment-path examples/experiments/mimic/mlp.py \
    --experiment-name ${EXPERIMENT_NAME} \
    --motion-file data/motions/walk_45cms_grounded_motion.pt \
    --num-envs 4096 \
    --batch-size 16384 \
    --ngpu 1 \
    ${WANDB_ARGS} \
    --overrides agent.gamma=0.99

