python data/scripts/convert_phuma_to_motionlib.py \
    /home/kyungminlee/ProtoMotions/data/PHUMA/data \
    /home/kyungminlee/ProtoMotions/data/motions \
    --humanoid-type g1 \
    --motion-config data/yaml_files/g1_phuma_train.yaml \
    --motion-config data/yaml_files/g1_phuma_val.yaml \
    --motion-config data/yaml_files/g1_phuma_unseen_video.yaml \
    --force-remake