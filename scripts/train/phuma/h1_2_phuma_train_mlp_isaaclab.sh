# Set LD_LIBRARY_PATH to include conda environment's lib directory for Isaac Gym
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:$LD_LIBRARY_PATH

python protomotions/train_agent.py \
    --robot-name h1_2 \
    --simulator isaaclab \
    --experiment-path examples/experiments/mimic/mlp.py \
    --experiment-name h1_2_mimic_mlp_check_isaaclab \
    --motion-file data/motions/h1_2_phuma_train.pt \
    --num-envs 8192 \
    --batch-size 16384 \
    --ngpu 1 \
    --use-wandb \
    --overrides agent.gamma=0.98
