# Adroit Hand Demos

## Generate Demos

```bash
cd /media/carl_ma/MyPassport/Riad/IPT/IPT_3d/env/adroit
TASK=door     bash generate_adroit_demos.sh
TASK=hammer   bash generate_adroit_demos.sh
TASK=pen      bash generate_adroit_demos.sh
TASK=relocate bash generate_adroit_demos.sh
```

Override number of demos:
```bash
TASK=hammer NUM_DEMOS=50 bash generate_adroit_demos.sh
```

---

## Generate Videos

```bash
# Print info about a saved HDF5 file
python render_adroit_demos.py --file demos/adroit_hammer/adroit_hammer_top_100demos.hdf5 --info

# Render one MP4 per episode
python render_adroit_demos.py --file demos/adroit_hammer/adroit_hammer_top_100demos.hdf5 --out_dir videos/

# Render a single combined video
python render_adroit_demos.py --file demos/adroit_hammer/adroit_hammer_top_100demos.hdf5 --combined

# Render specific episodes only
python render_adroit_demos.py --file demos/adroit_hammer/adroit_hammer_top_100demos.hdf5 --episodes 0 5 10
```

---

## HDF5 File Structure

```
adroit_<task>_<cam>_<N>demos.hdf5
├── meta/                              (attributes: task, env_id, cameras, img_height,
│                                       img_width, num_points, obs_dim, act_dim, seed)
└── data/
    ├── episode_0/
    │   ├── obs/
    │   │   ├── state       (T, obs_dim)    float32  full env observation
    │   │   ├── hand_joints (T, 24)         float32  24 joint angles
    │   │   └── <cam>/
    │   │       ├── rgb        (T, H, W, 3) uint8
    │   │       └── pointcloud (T, N, 6)    float32  [x,y,z,r,g,b] world-frame
    │   ├── action   (T, act_dim)  float32
    │   ├── reward   (T,)          float32
    │   └── success  (T,)          bool
    ├── episode_1/
    └── ...
```
