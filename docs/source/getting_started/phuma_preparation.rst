PHUMA Data Preparation
======================

This guide covers converting raw PHUMA motion data into ProtoMotions format for training.

Overview
--------

The conversion pipeline transforms PHUMA ``.npy`` files (root translations, root orientations, DOF positions, and FPS) 
into ProtoMotions ``.motion`` files containing full rigid body states (positions, rotations, 
velocities, contacts). These are then packaged into a single ``.pt`` MotionLib file for 
efficient training.

.. code-block:: text

   PHUMA .npy files
        │
        ▼ (convert_phuma_to_proto.py)
   ProtoMotions .motion files
        │
        ▼ (motion_lib.py --motion-path)
   Packaged .pt MotionLib

Prerequisites
-------------

Downloading PHUMA Dataset
~~~~~~~~~~~~~~~~~~~~~~~~~~

Download the PHUMA dataset from `DAVIAN-Robotics/PHUMA <https://huggingface.co/datasets/DAVIAN-Robotics/PHUMA>`_.

Run the following commands to download the PHUMA dataset and set up the project:
.. code-block:: bash
   cd data
   git clone https://github.com/DAVIAN-Robotics/PHUMA.git
   cd PHUMA
   bash setup_phuma.sh

The dataset is downloaded into the ``data/PHUMA/data`` folder, contains the retargeted data for 2 different humanoids: ``g1`` and ``h1_2``.

Quick Start: Convenience Script
-------------------------------

For a one-click solution, use the provided convenience script that runs the full 
conversion and packaging pipeline:

.. code-block:: bash
   python data/scripts/convert_phuma_to_proto.py <phuma_root_dir> <output_dir> \
        --humanoid-type <humanoid_type> \
        --motion-config <config1.yaml> [--motion-config <config2.yaml> ...]

**Arguments:**

* ``phuma_root_dir``: Root directory containing PHUMA subfolders with ``g1`` and ``h1_2`` folders.
* ``output_dir``: Directory for the packaged ``.pt`` MotionLib files
* ``--motion-config``: YAML file(s) containing motion configurations. Each creates a separate ``.pt`` file. Can be specified multiple times.
* ``--humanoid-type``: ``g1`` or ``h1_2``. Default: ``g1``
* ``--force-remake``: Overwrite existing ``.motion`` files
* ``--device``: Device to use for packaging (``cpu`` or ``cuda``). Default: ``cpu``


**Example:**

.. code-block:: bash
    # Use g1 humanoid
    python data/scripts/convert_phuma_to_proto.py /path/to/PHUMA/data /path/to/output \
        --humanoid-type g1 \
        --motion-config data/yaml_files/g1_phuma_train.yaml \
        --motion-config data/yaml_files/g1_phuma_val.yaml \
        --motion-config data/yaml_files/g1_phuma_unseen_video.yaml

    # Use h1_2 humanoid
    python data/scripts/convert_phuma_to_proto.py /path/to/PHUMA/data /path/to/output \
        --humanoid-type h1_2 \
        --motion-config data/yaml_files/h1_2_phuma_train.yaml \
        --motion-config data/yaml_files/h1_2_phuma_val.yaml \
        --motion-config data/yaml_files/h1_2_phuma_unseen_video.yaml

The script runs all steps automatically and outputs the final MotionLib ``.pt`` files:

.. code-block:: text

    output/
       ├── g1_phuma_train.pt
       ├── g1_phuma_val.pt
       ├── g1_phuma_unseen_video.pt
       ├── h1_2_phuma_train.pt
       ├── h1_2_phuma_val.pt
       └── h1_2_phuma_unseen_video.pt

Step-by-Step Guide
------------------

Step 1: Convert PHUMA to .motion Files
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Convert PHUMA ``.npy`` files to ProtoMotions ``.motion`` format:

.. code-block:: bash
   python data/scripts/convert_phuma_to_proto.py \
        /path/to/PHUMA/data \
        --humanoid-type g1 \
        --force-remake

**Arguments:**

* ``phuma_root_dir``: Root directory containing PHUMA subfolders with ``g1`` and ``h1_2`` folders.
* ``--output-dir``: Directory for the ``.motion`` files. Default: ``phuma_root_dir/humanoid_type``.
* ``--humanoid-type``: ``g1`` or ``h1_2``. Default: ``g1``
* ``--force-remake``: Overwrite existing ``.motion`` files


What the Script Does:

1. Load the PHUMA data: Reads ``.npy`` files containing:
   - ``root_trans``: Root translations (T, 3)
   - ``root_ori``: Root orientations (T, 4) in (x, y, z, w) format
   - ``dof_pos``: DOF positions (T, 29)
   - ``fps``: Frames per second

2. Convert the PHUMA data to ProtoMotions format:
   - Convert the quaternion from PHUMA (xyzw) to MuJoCo (wxyz) format
   - Build qpos: [root_pos(3), root_quat_wxyz(4), dof_pos(29)] = (T, 36)
   - Convert dof_pos to tensor
   - Perform forward kinematics to get rigid body positions and rotations
   - Compute dof_vel using finite differences
   - Compute contact labels based on position and velocity
   - Return the motion data

3. Save the motion data to the output directory:
   - Saves the motion data to the output directory as ``.motion`` files

Step 2: Package the .motion Files into a .pt MotionLib File
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Package the ``.motion`` files into a ``.pt`` MotionLib file:

.. code-block:: bash
   # Package the g1 humanoid motion files into a .pt MotionLib file for the training set
   python protomotions/components/motion_lib.py \
        --motion-path data/yaml_files/g1_phuma_train.yaml \
        --output-file /path/to/g1_phuma_train.pt \
        --device cpu

    # Package the g1 humanoid motion files into a .pt MotionLib file for the validation set
    python protomotions/components/motion_lib.py \
        --motion-path data/yaml_files/g1_phuma_val.yaml \
        --output-file /path/to/g1_phuma_val.pt \
        --device cpu

    # Package the g1 humanoid motion files into a .pt MotionLib file for the unseen video set
    python protomotions/components/motion_lib.py \
        --motion-path data/yaml_files/g1_phuma_unseen_video.yaml \
        --output-file /path/to/g1_phuma_unseen_video.pt \
        --device cpu

**Arguments:**

* ``--motion-path``: Path to YAML config file listing motions to package (or directory of ``.motion`` files)
* ``--output-file``: Output path for the packaged ``.pt`` file
* ``--device``: Device to use (``cpu`` or ``cuda``)
