# VIVI_BODY_SENSOR_ACTION_CONTRACT.md — Kanonischer Körper-, Sensor- und Aktionsvertrag (`vivi-contract-v2.0`)

**Geltungsbereich:** Gemeinsamer Vertrag für Simulation (`CoupledRapierBody`, zukünftige `IPhysicsEnvironment`-Backends), Lernsysteme (`RecurrentS0Policy`, `RecurrentWorldModel`, `ActiveExperimentSelector`), visuelle Repräsentation (`ViviAvatarRig`) und vorbereitete XR-/Quest-Schnittstellen.

---

## 1. Körperumfang & Wahrheitsgrenzen

- **Aktiver physikalischer Körper:** 12-DoF-Oberkörper auf fest verankertem Torso-Sockel (`torso_anchor` bei `y = 1.07 m` auf Podest `0.78 m`).
- **Keine Ganzkörper-Behauptung:** Beine, Fortbewegung (Locomotion) und stehende Gleichgewichtsbalance sind **nicht** Bestandteil dieses Vertrags.
- **Gemessene VRM-Basisproportionen (`DCs_Vivi_n_v01.vrm`):**
  - `upperArmLength = 0.1863 m`
  - `forearmLength = 0.1798 m`
  - `shoulderHalfWidth = 0.165 m`
- **Vorläufige technische Annahmen (parametrisierbar über `DomainRandomizationConfig`):**
  - Segmentmassen (`head ≈ 1.85 kg`, `upperArm ≈ 0.85 kg`, `forearm ≈ 0.58 kg`, `hand ≈ 0.24 kg`, `gimbalCarrier = 0.08 kg`)
  - Dichte/Trägheitsmomente, Gelenkdämpfung (`kd`, `angularDamping`), maximale Drehmomente (`maxTorque`) und Reibung.

---

## 2. 12-DoF-Gelenkspezifikation (Identität, Achse, Frame, Limits, Aktuator)

Alle Winkel in **Radiant (`rad`)**, Geschwindigkeiten in **`rad/s`**, Beschleunigungen in **`rad/s²`**, Drehmomente in **`N·m`**, Referenzframe = **Right-Handed Y-Up (+Z = Blickrichtung des Körpers)**.

| Index | ID | Parent-Link → Child-Link | Lokale Rotationsachse `(x, y, z)` | Min (`rad`) | Max (`rad`) | Home (`rad`) | Max Torque (`N·m`) | `kp` / `kd` |
|---:|---|---|---|---|---:|---:|---:|---:|
| 0 | `neck_yaw` | `torso` → `neck_carrier` | `(0, +1, 0)` | -1.05 | +1.05 | 0.00 | 4.5 | 16.0 / 2.2 |
| 1 | `neck_pitch` | `neck_carrier` → `head` | `(+1, 0, 0)` | -0.55 | +0.65 | 0.04 | 4.5 | 16.0 / 2.2 |
| 2 | `l_shoulder_pitch` | `torso` → `l_pitch_carrier` | `(-1, 0, 0)` | -1.45 | +1.85 | 0.18 | 11.0 | 22.0 / 3.0 |
| 3 | `l_shoulder_roll` | `l_pitch_carrier` → `l_roll_carrier` | `(0, 0, -1)` | -0.25 | +1.75 | 0.22 | 10.0 | 20.0 / 2.8 |
| 4 | `l_shoulder_yaw` | `l_roll_carrier` → `l_upper_arm` | `(0, +1, 0)` | -0.95 | +0.95 | 0.08 | 7.5 | 15.0 / 2.2 |
| 5 | `l_elbow` | `l_upper_arm` → `l_forearm` | `(-1, 0, 0)` | +0.05 | +2.15 | 0.62 | 8.5 | 18.0 / 2.5 |
| 6 | `l_wrist` | `l_forearm` → `l_hand` | `(0, 0, +1)` | -0.85 | +0.85 | 0.00 | 4.0 | 11.0 / 1.5 |
| 7 | `r_shoulder_pitch` | `torso` → `r_pitch_carrier` | `(-1, 0, 0)` | -1.45 | +1.85 | 0.18 | 11.0 | 22.0 / 3.0 |
| 8 | `r_shoulder_roll` | `r_pitch_carrier` → `r_roll_carrier` | `(0, 0, +1)` | -0.25 | +1.75 | 0.22 | 10.0 | 20.0 / 2.8 |
| 9 | `r_shoulder_yaw` | `r_roll_carrier` → `r_upper_arm` | `(0, -1, 0)` | -0.95 | +0.95 | 0.08 | 7.5 | 15.0 / 2.2 |
| 10 | `r_elbow` | `r_upper_arm` → `r_forearm` | `(-1, 0, 0)` | +0.05 | +2.15 | 0.62 | 8.5 | 18.0 / 2.5 |
| 11 | `r_wrist` | `r_forearm` → `r_hand` | `(0, 0, -1)` | -0.85 | +0.85 | 0.00 | 4.0 | 11.0 / 1.5 |

---

## 3. Strikte 4-Stufen-Aktionspipeline

Jeder Zeitschritt (`dt = 0.02 s`, `50 Hz` Kontrolltakt mit `4 × 5 ms` Rapier-Substeps) protokolliert explizit `ActionPipelineRecord`:

1. **`requestedAction[12]`:** Ungefilterte Policy-/Controller-Ausgabe (normierter Drehmomentbefehl in `[-1, 1]` oder angeforderter Sollwinkel `rad`, je nach `commandMode: 'torque_norm' | 'position_rad'`).
2. **`maskedAction[12]`:** Ergebnis nach Curriculum-/Sicherheitsmaske (`activeJointMask`). In S0 darf genau 1 Gelenk aktiv durch die Policy angesteuert werden; alle anderen 11 Gelenke halten ihre jeweilige Episoden-Startpose über den Halte-Regler oder erhalten `0` Policy-Steueranteil.
3. **`appliedActionTorqueNm[12]` & `appliedActionNorm[12]`:** Tatsächlich auf Parent-/Child-Starrkörper in Rapier aufgebrachte Aktuatordrehmomente nach Sättigung auf `[-maxTorque, +maxTorque]`, inklusive Gegendrehmoment `-tau` auf dem Parent-Segment. **Nur `appliedActionNorm` darf als Aktionseingabe an das World Model übergeben werden.**
4. **`resultingMotion`:** Gemessene physikalische Reaktion nach dem Solver-Schritt (`qpos[12]`, `qvel[12]`, `qacc[12]`).

---

## 4. Verbindlicher Sensorvertrag (`SensorPacket` + `SensorChannelSpec`)

Jeder Kanal dokumentiert Herkunft, Einheit, Koordinatenrahmen, Abtastrate, Latenz, Rauschpegel, Gültigkeit und Proxy-Status:

| Kanal | Dim | Herkunft | Einheit | Koordinatenrahmen | Freq (`Hz`) | Delay (`Steps`) | Noise (`σ`) | Proxy? | Privilegiert? |
|---|---:|---|---|---|---:|---:|---:|---|---|
| `joint_qpos` | 12 | `rapier_joint_quaternion` | `rad` | `joint_local` | 50 | 0–1 (konfig.) | `0.004` | Nein (sim. Encoder) | Nein |
| `joint_qvel` | 12 | `rapier_body_angvel_diff` | `rad/s` | `joint_local` | 50 | 0–1 | `0.015` | Nein (sim. Tachometer) | Nein |
| `last_applied_action` | 12 | `actuator_clamp_readback` | `norm [-1,1]` | `joint_local` | 50 | 0 | `0.0` | Nein (Motor-Feedback) | Nein |
| `vestibular_gravity` | 3 | `head_body_world_rotation` | `unit vec` | `head_ego` | 50 | 0–1 | `0.008` | Nein (sim. IMU) | Nein |
| `vestibular_gyro` | 3 | `head_body_angvel_ego` | `rad/s` | `head_ego` | 50 | 0–1 | `0.012` | Nein (sim. IMU) | Nein |
| `touch_real` | 6 | `rapier_contact_manifold_force` | `norm [0,1]` | `link_surface` | 50 | 0 | `0.005` | Teilweise (Zone-Aggregat) | Nein |
| `audio_ego_proxy` | 4 | `head_ego_acoustic_proxy` | `[pan, prox, onset, valid]` | `head_ego` | 50 | 1 | `0.02` | **Ja (explizit markiert)** | Nein |
| `hands_ego_pos` | 6 | `head_body_frame_kinematics` | `m` | `head_ego` | 50 | 0–1 | `0.003` | Nein (aus FK/Body-Pose) | Nein |
| `ego_vision_depth` | 32 | `rapier_head_raycast_grid_8x4` | `proximity [0,1]` | `head_ego` | 25 | 1 | `0.01` | Teilweise (Depth-Grid) | Nein |
| `interoception` | 6 | `homeostasis_and_needs_reg` | `[effort, thermal, stab, orient, rest, approach]` | `internal` | 50 | 0 | `0.0` | Funktionales Modell | Nein |

### Strikt getrennte privilegierte Diagnose-Wahrheit (`DiagnosticTruth`)
Folgende Daten werden **ausschließlich** für Evaluation, RunBundle-Logging und Visualisierung erzeugt und gelangen **niemals** in Policy- oder World-Model-Eingänge:
- `orbWorldPos`, `orbWorldVel`
- `rawContactImpulseTotalNm`
- `unmaskedGroundTruthQpos`, `unmaskedGroundTruthQvel`
- `syntheticTouchInjection[6]` (z. B. manueller `pulseContact`-Reiz, explizit als `diagnosticInjection: true` getrennt)
- `activeCurriculumGoalWorld` / `stepReward`
