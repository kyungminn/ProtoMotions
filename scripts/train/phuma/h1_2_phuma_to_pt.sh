python data/scripts/convert_phuma_to_motionlib.py \
    /home/kyungminlee/ProtoMotions/data/PHUMA/data \
    /home/kyungminlee/ProtoMotions/data/motions \
    --humanoid-type h1_2 \
    --motion-config data/yaml_files/h1_2_phuma_train.yaml \
    --motion-config data/yaml_files/h1_2_phuma_val.yaml \
    --motion-config data/yaml_files/h1_2_phuma_unseen_video.yaml \
    --force-remake