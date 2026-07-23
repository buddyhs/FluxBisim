# FluxBisim × Isaac Sim 5.1 适配指南

## 环境信息

| 项目 | 版本/路径 |
|------|-----------|
| Isaac Sim | 5.1 (`/home/jyq/Softwares/isaacsim/`) |
| Python | 3.11 (Isaac Sim 内置: `python.sh`) |
| GPU | NVIDIA RTX 2080 Ti (22GB) + AMD Radeon 780M (iGPU) |
| OS | Ubuntu 24.04.3 LTS |
| FluxBisim | main 分支 (原本适配 Isaac Sim 4.5.0) |

---

## 1. 环境配置

### 1.1 下载 3D 资源

```bash
cd FluxBisim
mkdir -p assets

# 安装 huggingface_hub CLI（系统没有 pip，用 uv）
uv tool install huggingface_hub

# 绕过 SOCKS 代理（如果 ALL_PROXY=socks://... 会导致 huggingface_hub 报错）
unset ALL_PROXY all_proxy
hf download limxdynamics/FluxBisimAssets --repo-type dataset --local-dir assets
```

### 1.2 安装 Python 依赖

```bash
# Isaac Sim 5.1 自带的 Python 环境缺少 rootutils 和 h5py
/home/jyq/Softwares/isaacsim/python.sh -m pip install rootutils h5py
```

### 1.3 设置别名（可选）

```bash
alias benchmark_python="/home/jyq/Softwares/isaacsim/python.sh"
```

---

## 2. Isaac Sim 4.5 → 5.1 API 变更与修复

FluxBisim 原本基于 Isaac Sim 4.5.0。Isaac Sim 5.1 中有三处 breaking changes 需要修复。

### 2.1 SingleManipulator 构造函数参数变更

**文件**: `envs/robots.py`

**错误信息**:
```
TypeError: SingleManipulator.__init__() got an unexpected keyword argument 'end_effector_prim_name'
```

**原因**: Isaac Sim 3.1.0 起移除了 `end_effector_prim_name`，改用 `end_effector_prim_path`（完整 prim 路径）。

**修复**:

```diff
  self.left_manipulator = SingleManipulator(
      prim_path=f"/World/{self.name}_left_arm",
      name=f"{self.name}_left_arm",
-     end_effector_prim_name='gripper_base',
+     end_effector_prim_path=left_eef_path,
      gripper=left_griper,
  )

  self.right_manipulator = SingleManipulator(
      prim_path=f"/World/{self.name}_right_arm",
      name=f"{self.name}_right_arm",
-     end_effector_prim_name='gripper_base',
+     end_effector_prim_path=right_eef_path,
      gripper=right_griper,
  )
```

---

### 2.2 Camera 初始化 API 变更

**文件**: `envs/isaacsim_env.py` — `init_cameras()`

**错误信息**:
```
TypeError: 'NoneType' object is not iterable
  at _set_lens_distortion_properties() → zip(coefficient_map or [], coefficients or [])
```

**原因**: 三处变化叠加：

| 项目 | Isaac Sim 4.5 | Isaac Sim 5.1 |
|------|---------------|---------------|
| 焦距/光圈单位 | cm（需 `/10.0`） | meters（直接传入） |
| 投影类型设置 | `set_projection_type('fisheyePolynomial')` + `set_rational_polynomial_properties(...)` | 废弃，改用 `set_opencv_pinhole_properties(...)` |
| f-stop 单位 | `f_number * 100` | `f_number` 直接传入 |

**修复**:

```diff
- # The sensor pixel size is fixed at 3 micrometres.
- horizontal_aperture = 3 * 1e-3 * width
- vertical_aperture = 3 * 1e-3 * height
- focal_length_x = fx * 3 * 1e-3
- focal_length_y = fy * 3 * 1e-3
+ # Isaac Sim 5.x expects focal length and apertures in meters.
+ horizontal_aperture = 3 * 1e-6 * width
+ vertical_aperture = 3 * 1e-6 * height
+ focal_length_x = fx * 3 * 1e-6
+ focal_length_y = fy * 3 * 1e-6
  focal_length = (focal_length_x + focal_length_y) / 2

- camera.set_focal_length(focal_length / 10.0)
+ camera.set_focal_length(focal_length)
  camera.set_focus_distance(0.3)
- camera.set_lens_aperture(2.0 * 100.0)
+ camera.set_lens_aperture(2.0)
- camera.set_horizontal_aperture(horizontal_aperture / 10.0)
+ camera.set_horizontal_aperture(horizontal_aperture)
- camera.set_vertical_aperture(vertical_aperture / 10.0)
+ camera.set_vertical_aperture(vertical_aperture)
  camera.set_clipping_range(0.01, 1.0e2)

- diagonal = 2 * math.sqrt(max(cx, width - cx)**2 + max(cy, height - cy)**2)
- diagonal_fov = 2 * math.atan2(diagonal, fx + fy) * 180 / math.pi
- camera.set_projection_type('fisheyePolynomial')
- camera.set_rational_polynomial_properties(width, height, cx, cy, diagonal_fov, np.zeros((8)))
+ camera.set_opencv_pinhole_properties(
+     cx=cx, cy=cy, fx=fx, fy=fy,
+     pinhole=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
```

同时删除不再使用的 `import math`。

---

### 2.3 Camera 图像获取 API 变更

**文件**: `envs/isaacsim_env.py` — `get_observation()`

**错误信息**:
```
Failed to fetch frame from camera left_cam: 'rgba'
Failed to fetch frame from camera right_cam: 'rgba'
Failed to fetch frame from camera head_cam: 'rgba'
...
AssertionError: assert array.ndim == 3 and array.shape[-1] in (3, 4)
```

**原因**: Isaac Sim 5.1 中 `get_current_frame()` 返回的字典不再包含 `'rgba'` key。应用使用 `get_rgb()` 或 `get_rgba()` 方法。因为相机数据全部变成 `None`，写到 HDF5 时断言失败崩溃。

**这是导致「运行一段时间后卡退」的真凶**——不是随机崩溃，而是每次采集完 episode 准备存盘时必崩。

**修复**:

```diff
  for cam in self.cameras:
      try:
-         obs[cam.name] = cam.get_current_frame()['rgba'][:, :, :3].copy()
+         frame = cam.get_rgb()
+         if frame is not None:
+             obs[cam.name] = frame.copy()
+         else:
+             obs[cam.name] = None
      except Exception as e:
          print(f"Failed to fetch frame from camera {cam.name}: {e}")
          obs[cam.name] = None
```

`get_rgb()` 返回 `(H, W, 3)` 的 numpy 数组，无需再做 `[:, :, :3]` 切片。

---

## 3. 运行示例

```bash
cd /home/jyq/Workspace/WBC/FluxBisim

benchmark_python data_collect/pick_place_fruit/fruit_pick_place_collect.py \
  --env kitchen \
  --config banana_pick_place_config.yaml
```

成功输出示例：

```
obj.name: banana new position: [0.55..., 0.07..., 0.75]
obj.name: plate new position: [0.27..., 0.06..., 0.75]
Current episode: 1/400
Success, states: 835 actions: 835    ← 835帧，约28秒 @30fps
Current episode: 2/400
...
```

数据保存路径: `data/kitchen/PickPlaceFruit/episode_00000.hdf5`

---

## 4. 已知问题：退出时 segfault

```
Py_FinalizeEx → libomni.syntheticdata.plugin.so → segfault (core dumped)
```

**原因**: Isaac Sim 5.1 在 AMD iGPU + NVIDIA dGPU 混合环境下，退出清理 `syntheticdata` 插件时崩溃。

**影响**: **无**。此崩溃发生在 `Py_FinalizeEx`（Python 退出阶段），此时所有数据已写入磁盘。

**缓解措施**: 暂无官方修复。可以通过以下方式减少影响：
- 采集循环中及时 `close()` HDF5 文件
- 减少 `max_demo` 数量，分批采集
- 使用 `headless: True` 可减少部分 GPU 资源占用

---

## 5. 可用任务一览

```bash
# Pick & Place 水果（6种水果）
benchmark_python data_collect/pick_place_fruit/fruit_pick_place_collect.py --env kitchen --config banana_pick_place_config.yaml
benchmark_python data_collect/pick_place_fruit/fruit_pick_place_collect.py --env kitchen --config apple_pick_place_config.yaml
# ... carrot, cucumber, mangosteen, whiteradish

# 关闭盒子
benchmark_python data_collect/close_box/box_close_collect.py --env industry

# 抽屉存取
benchmark_python data_collect/pull_push_drawer/drawer_pull_push_collect.py --env apartment

# 拧瓶盖
benchmark_python data_collect/screw_pitcher_lid/pitcher_lid_screw_collect.py --env apartmentshort

# 传递书本（双臂协作）
benchmark_python data_collect/handover_book/book_handover_collect.py --env apartment
```

---

## 6. 文件变更汇总

| 文件 | 变更内容 |
|------|----------|
| `envs/robots.py` | `end_effector_prim_name` → `end_effector_prim_path` |
| `envs/isaacsim_env.py` | 焦距/光圈单位 cm→m；`set_rational_polynomial_properties` → `set_opencv_pinhole_properties`；`get_current_frame()['rgba']` → `get_rgb()`；删除 `import math` |

---

## 参考

- Isaac Sim 5.1 Camera 示例: `isaacsim/exts/isaacsim.sensors.camera/standalone_examples/api/isaacsim.sensors.camera/camera_opencv_pinhole.py`
- Isaac Sim 5.1 Manipulator CHANGELOG: `isaacsim/exts/isaacsim.robot.manipulators/docs/CHANGELOG.md`
