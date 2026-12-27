# DeckMotion dataset format

DeckMotion pairs PN3 human motion and H30 platform measurements with H1-2 references and two-axis simulation targets. Both archives use the [Creative Commons Attribution-NonCommercial 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/). Please attribute the DeckMotion contributors and describe any changes.

## Inventory and split

| Partition | Sessions | Clips | Robot frames at 50 Hz |
| --- | ---: | ---: | ---: |
| Training | 39 | 65 | 58,168 |
| Test | 4 | 7 | 5,984 |
| Total | 43 | 72 | 64,152 |

The split unit is a recording session. There is no validation set. This protocol measures transfer to unseen recordings. It makes no claim of participant independence. Session names identify recording runs and should not be interpreted as verified action labels.

The original draw used the 34 numbered sessions listed under `split_protocol.draw_population`. For each session, compute SHA-256 over the UTF-8 encoding of the seed string `20261207`, one zero byte, and the session ID. Sort by ascending digest and hold out the first four sessions, `dynamic_5`, `dynamic_3`, `dynamic_24` and `dynamic_9`. The other 30 and the nine earlier sessions form the training set. Keep all clips of a session together.

## Layout and clocks

Each archive includes a `corpus.json` index, `skeleton.json` with 59 joint names and parent indices, `SHA256SUMS`, and `LICENSE`. Paths are relative to the containing manifest. NPZ arrays contain only numerical or Boolean data and can be loaded with `allow_pickle=False`. Indices are zero-based. Array intervals include the start and exclude the end.

The paired archive `deckmotion-v1` contains full 50 Hz session arrays in `sessions/<session_id>.npz`. Each entry in `corpus.json` maps a robot and platform clip to the same session interval, beginning at `start_frame` and spanning `length` samples. The optional archive `deckmotion-raw-v1` contains native-rate numerical measurements in `sessions/<session_id>.npz`.

Times are signed integer nanoseconds relative to the first **aligned** sample in each session. Native samples before this point have negative times. Both streams use host receive completion times with zero additional delay correction. Hardware synchronization, absolute platform translation and sensor latency were not independently calibrated.

## Native-rate numerical recordings

The optional archive preserves 77,412 PN3 skeleton frames and 258,083 H30 frames, at approximately 60 and 200 Hz respectively. It omits transport headers, network addresses, device identities and absolute clocks. Failed H30 checksums were excluded. The session index records their counts, 41 in total. Several H30 frames can arrive in a single read and share a timestamp.

| Array | Shape | Definition |
| --- | --- | --- |
| `pn3_time_ns`, `pn3_frame` | P | Relative receipt time and relative 32-bit source frame counter |
| `pn3_channels` | P × 59 × 6 | Native float32 XYZ positions followed by intrinsic YXZ Euler angles in degrees |
| `h30_time_ns`, `h30_frame` | H | Relative receipt time and relative 16-bit frame counter |
| `h30_acceleration` | H × 3 | Sensor XYZ acceleration in m/s² after scaling |
| `h30_gyro` | H × 3 | Sensor XYZ angular rate in degrees/s after scaling |
| `h30_pitch_roll_yaw` | H × 3 | Device Euler readings in degrees after scaling |
| `h30_quat_wxyz` | H × 4 | Sensor to IMU world rotation in scalar-first order |

The four native H30 measurement arrays preserve signed int32 instrument values. Multiply by 10⁻⁶ and normalize the resulting quaternion. Frame counters are relative to their respective first frames and wrap at the original modulus. PN3 translations use the capture convention of centimeters, with Y up. The root pose is in capture coordinates. Other joint transforms are relative to their parent, in the order given by the skeleton. The root parent is −1.

## Aligned sessions

All rotations in the paired archive use **XYZW** quaternions, including the PN3 data. There are 64,474 grid samples across 43 sessions, including 64,422 jointly valid samples. A valid sample may still be outside a selected clip. Each array below has a leading time dimension S.

| Array | Shape | Definition |
| --- | --- | --- |
| `time_ns` | S | Regular 20 ms grid beginning at zero |
| `pn3_position_cm`, `pn3_quat_xyzw` | S × 59 × 3, S × 59 × 4 | Aligned root and local joint poses in PN3 coordinates |
| `h30_quat_xyzw`, `h30_gyro_rad_s` | S × 4, S × 3 | Sensor to IMU world attitude and angular velocity in sensor axes |
| `pn3_bracket`, `h30_bracket` | S × 2 | Left and right source rows in the corresponding native-rate array |
| `pn3_valid`, `h30_valid`, `pair_valid` | S | Source validity and their logical conjunction |
| `continuity_barrier_before` | S | True when a window must not cross from the preceding frame |

Alignment takes the last H30 frame per read after checking continuity of the complete frame sequence. It linearly interpolates translations and angular rates and uses shortest-path spherical interpolation for rotations. A bracket spanning over 100 ms for PN3 or 50 ms for H30 is invalid. Counter discontinuities also interrupt interpolation. The paired archive retains interpolated values at invalid rows for indexing. **Apply the masks** before analysis. Do not concatenate clips across gaps. A barrier on a clip's first sample is allowed because the clip does not cross that boundary.

## Robot and platform references

For each clip, `clips/<clip_id>/manifest.json` names the H1-2 joints in order and points to `motion.h5`. The 27 joint angles were produced with HoloRetarget. The HDF5 arrays are float32 in a Z-up, meter-scale session frame. The platform center is assumed at the origin, with the person initially facing deck +Y. The capture-to-world axis map for PN3 root positions is (−X, Z, Y), followed by planar anchoring and retargeting. Body-model parameters and model assets are excluded.

| File | Array | Shape | Definition |
| --- | --- | --- | --- |
| `motion.h5` | `ref_root_pos` | T × 3 | Root XYZ position in meters |
| | `ref_root_rot` | T × 4 | Root to session orientation |
| | `ref_dof_pos` | T × 27 | Joint positions in radians |
| `platform.npz` | `time_ns` | T | Slice of the aligned session clock |
| | `deck_in_base_xyzw` | T × 4 | Measured deck orientation in the assumed base frame |
| | `residual_rad` | T | Rotation error of the two-axis projection at each 50 Hz sample |
| | `gimbal_rad` | T × 4 × 2 | Projected roll and pitch at offsets 0, 5, 10 and 15 ms |
| | `valid` | T × 4 | Valid physics samples. The final row is [true, false, false, false] |

The sensor and deck axes are assumed coincident. The session's `base_from_imu_world_xyzw` removes the initial IMU yaw. Premultiplying the aligned H30 orientation by this rotation gives `deck_in_base_xyzw`. The fixed session rotation `world_from_base_xyzw` aligns deck +Y with the horizontal forward direction inferred from the hips at `heading_frame`. These are geometric conventions. The dataset has no independent six-axis pose measurement.

The 200 Hz targets are **simulation commands**, distinct from the native H30 measurements. Interpolate the measured 50 Hz rotations at 5 ms intervals by SLERP. Factor each rotation as Rz(yaw) Rx(roll) Ry(pitch), discard yaw, and retain [roll, pitch]. The selected clips satisfy a 0.01 radian projection error limit. Each clip has 4(T − 1) + 1 valid target samples. The last three slots repeat the last known value and are masked. No interpolation extends beyond the clip.

## Training windows

The ordered `training_windows.json` lists the 229 training windows. Each row gives the clip ID, clip-local start and frame count. Of these, 165 span 300 frames and 64 are shorter. The minimum length is 50. A control decision requires five real future frames, so a window [a, b) supplies current frames [a, b − 5). Consecutive full windows begin 295 frames apart. If a remaining tail has fewer than 50 frames, move its start back to the final 50 frames. This covers every eligible current frame and can introduce additional overlap. Test evaluation can read the seven complete test clips.

The HoloMotion adapter normalizes the root and platform together. Let p be the initial root position with its vertical component set to zero, and H the rotation removing its initial yaw. Positions transform as H(x − p), so the base moves to −Hp. The base and deck orientations are premultiplied by H. Local gimbal angles stay unchanged. The adapter masks the final three substeps again at every window boundary, even inside a longer clip.
