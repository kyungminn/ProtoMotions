# Set LD_LIBRARY_PATH to include conda environment's lib directory for Isaac Gym
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:$LD_LIBRARY_PATH

python protomotions/train_agent.py \
    --robot-name g1 \
    --simulator isaaclab \
    --experiment-path examples/experiments/mimic/mlp.py \
    --experiment-name g1_ue_walk_run_new \
    --motion-file data/motions/g1_rig_Skeleton_Sequence_converted.pt \
    --num-envs 4096 \
    --batch-size 16384 \
    --ngpu 1 \
    --use-wandb \
    --overrides agent.gamma=0.99

