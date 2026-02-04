# Set LD_LIBRARY_PATH to include conda environment's lib directory for Isaac Gym
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:$LD_LIBRARY_PATH

# Wandb configuration - customize these as needed
WANDB_PROJECT="MotionTracking"
WANDB_GROUP="ablation"
WANDB_ENTITY="draftrec"
EXPERIMENT_NAME="maskedmimic_teacher_with_future_motion"

# Build wandb args
WANDB_ARGS="--use-wandb --wandb-project ${WANDB_PROJECT} --wandb-entity ${WANDB_ENTITY}"
if [ -n "${WANDB_GROUP}" ]; then
    WANDB_ARGS="${WANDB_ARGS} --wandb-group ${WANDB_GROUP}"
fi

# Training with Motion Encoder
# Uses future motion targets encoded by a Conv1D encoder
# The motion embedding is concatenated with actor/critic observations
# Key bodies: elbow, wrist_yaw, knee, ankle_roll, head

python protomotions/train_agent.py \
    --robot-name g1 \
    --simulator isaaclab \
    --experiment-path examples/experiments/mimic/mlp_motion_encoder.py \
    --experiment-name ${EXPERIMENT_NAME} \
    --motion-file data/motions/g1_walk_45cms.pt \
    --num-envs 4096 \
    --batch-size 16384 \
    --ngpu 1 \
    ${WANDB_ARGS} \
    --overrides agent.gamma=0.99

