# Set LD_LIBRARY_PATH to include conda environment's lib directory for Isaac Gym
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:$LD_LIBRARY_PATH

python protomotions/train_agent.py \
    --robot-name g1 \
    --simulator isaaclab \
    --experiment-path examples/experiments/mimic/mlp_domain_rand.py \
    --experiment-name g1_mimic_mlp_gamma_0.99_with_DM_isaaclab \
    --motion-file data/motions/g1_phuma_train.pt \
    --num-envs 8192 \
    --batch-size 16384 \
    --ngpu 1 \
    --use-wandb \
    --overrides agent.gamma=0.99
