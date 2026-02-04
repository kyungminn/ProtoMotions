# Set LD_LIBRARY_PATH to include conda environment's lib directory for Isaac Gym
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:$LD_LIBRARY_PATH

python protomotions/train_agent.py \
    --robot-name g1 \
    --simulator isaaclab \
    --experiment-path examples/experiments/mimic/mlp.py \
    --experiment-name g1_sk_mannequin_mimic_2ms_fixed \
    --motion-file data/motions/SK_Mannequin_Sequence_2ms_g1_fixed.pt \
    --num-envs 8192 \
    --batch-size 16384 \
    --ngpu 1 \
    --use-wandb \
    --overrides agent.gamma=0.99

