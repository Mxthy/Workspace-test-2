# VIVI_EMBODIMENT_PHYSICS_SPEC.md — Physikalisch gekoppeltes 12-DoF-Embodiment (`Rapier3D`)

**Status:** Verifizierte Spezifikation für `src/physics/coupledRapierBody.ts` & `src/physics/rapierEnvironment.ts`.

---

## 1. Architekturentscheidung: Echte gekoppelte Gelenkkette in Rapier3D

Im Vorgängerstand (`physicsWorker.ts` v1) wurden die 12 Gelenke separat als entkoppelte 1D-Skalare integriert und kinematische Kugeln auf analytische FK-Punkte verschoben. Das verletzte zentrale Anforderungen an mechanische Kopplung, Kontakt-Rückwirkung und physikalische Grenzen.

Die aktuelle Architektur nutzt **`@dimforge/rapier3d-simd-compat` (`0.19.3`)** mit:
- **dynamischen Starrkörpersegmenten** (`RigidBodyDesc.dynamic()`) für alle beweglichen Körperglieder und Gelenkträger;
- **verbundenen Rotationsgelenken** über `world.createImpulseJoint(JointData.revolute(anchor1, anchor2, localAxis), parentBody, childBody, true)`;
- **Sub-Stepping (`4 × 5 ms = 20 ms`, `50 Hz` Kontrolltakt)** und erhöhter Constraint-Solver-Iteration (`numSolverIterations = 12`) für steife, verkoppelte Ketten ohne Gummiband-Effekt;
- **physikalisch wirksamen Gelenkgrenzen** direkt im Rapier-Solver (`joint.setLimits(minRad, maxRad)`);
- **Actio = Reactio Drehmomentaktuation**: Das begrenzte Aktuator-Drehmoment $\tau \in [-\tau_{\max}, +\tau_{\max}]$ wird im Weltkoordinatensystem entlang der aktuellen Eltern-Gelenkachse $\hat{u}_w = R(q_{\text{parent}}) \hat{u}_{\text{local}}$ sowohl positiv auf den `childBody` als auch negativ auf den `parentBody` aufgebracht.

---

## 2. Segment-Hierarchie & Geometriegrundlage

**Verbindlich gemessene VRM-Basisgeometrie (`DCs_Vivi_n_v01.vrm`):**
- Oberarmlänge: `0.1863 m`
- Unterarmlänge: `0.1798 m`
- Schulter-Halbbreite: `0.1650 m`

**Vorläufige technische Annahmen (voll parametrisierbar über `DomainRandomizationConfig`):**

| Segment / Body | Typ | Abmessungen / Collider | Vorläufige Dichte / Masse | Rolle |
|---|---|---|---|---|
| `torso` | Fixed (auf Sockel `y = 1.07 m`) | Cuboid `0.145 × 0.21 × 0.11 m` | Verankert | Oberkörperbasis + Touch-Zone `torso` (`1`) |
| `neck_carrier` | Dynamic (Gimbal) | Kugel `r = 0.022 m` (keine Kollision) | ~`0.08 kg` | Trägt `neck_yaw` (`0`) |
| `head` | Dynamic | Kugel `r = 0.105 m` | ~`1.85 kg` | Vestibular-IMU + Ego-Vision-Kamera + Touch `head` (`0`) |
| `l/r_pitch_carrier` | Dynamic (Gimbal) | Kugel `r = 0.020 m` (keine Kollision) | ~`0.08 kg` | Trägt `shoulder_pitch` (`2/7`) |
| `l/r_roll_carrier` | Dynamic (Gimbal) | Kugel `r = 0.020 m` (keine Kollision) | ~`0.08 kg` | Trägt `shoulder_roll` (`3/8`) |
| `l/r_upper_arm` | Dynamic | Kapsel `halfLen = 0.063 m`, `r = 0.030 m` | ~`0.85 kg` | Oberarm `0.1863 m`, verbunden via `shoulder_yaw` (`4/9`) |
| `l/r_forearm` | Dynamic | Kapsel `halfLen = 0.064 m`, `r = 0.025 m` | ~`0.58 kg` | Unterarm `0.1798 m`, verbunden via `elbow` (`5/10`), Touch `l/r_arm` (`4/5`) |
| `l/r_hand` | Dynamic | Kugel `r = 0.042 m` | ~`0.24 kg` | Handkörper, verbunden via `wrist` (`6/11`), Touch `l/r_hand` (`2/3`) |
| `stimulus_orb` | Dynamic | Kugel `r = 0.068 m` (anpassbar) | ~`0.42 kg` | Taktiles Versuchsobjekt mit `COLLISION_EVENTS \| CONTACT_FORCE_EVENTS` |

### Kollisionsgruppen (Self-Contact ohne Schulterverhaken)
- **Gruppe `0` (Gimbal-Träger):** Keine Kollisionsmaske — verhindern Verhaken an Schulter-/Nackendrehpunkten.
- **Gruppe `1` (Torso & Kopf):** Kollidiert mit Händen, Unterarmen (Selbstkontakt) und Stimulus-Orb; **nicht** mit Oberarmen/Trägern, damit Schulterabduktion frei bleibt.
- **Gruppe `2` (Oberarme):** Kollidieren mit Stimulus-Orb und externen Objekten, nicht mit Torso.
- **Gruppe `3` (Unterarme & Hände):** Kollidieren mit Torso, Kopf (Selbstkontakt), Stimulus-Orb und Boden/Podest.
- **Direkte Gelenkpaare:** `joint.setContactsEnabled(false)` deaktiviert Kontakt nur zwischen direkt benachbarten Gliedern derselben Kette.

---

## 3. Zustandsextraktion und Reproduzierbarkeit

Aus jedem verbundenen Gelenk `(parentBody, childBody, localAxis)` werden physikalisch gemessen:
- **Gelenkwinkel `qpos[i]`:** Twist-Winkel um `localAxis` aus der relativen Quaternion $q_{\text{rel}} = q_{\text{parent}}^{-1} \cdot q_{\text{child}}$, unwrapped relativ zur jeweiligen Gelenkmitte.
- **Gelenkgeschwindigkeit `qvel[i]`:** Projektion $(\boldsymbol{\omega}_{\text{child}} - \boldsymbol{\omega}_{\text{parent}}) \cdot \hat{u}_w$ auf die aktuelle Welt-Gelenkachse.
- **Kontaktkräfte (`touchReal[6]`):** Direkt aus `eventQueue.drainContactForceEvents(...)` sowie `world.contactPair(...)` (Durchdringung/Normalkraft), sodass physische Kontakte gleichzeitig reale Rückwirkungen (Impuls, Drehmoment) auf das betroffene Armsegment ausüben.

Gleiche Initialbedingungen (`seed`, `DomainRandomizationConfig`) und identische Aktionsfolgen ergeben bit-stabile bzw. innerhalb enger WASM-Toleranz (`< 1e-6 rad`) reproduzierbare Trajektorien.

---

## 4. Austauschbare Backend-Schnittstelle (`IPhysicsEnvironment`)

Um spätere Transfers nach MuJoCo, PhysX oder Quest-Runtimes nicht an Rapier-Interna zu binden, kapselt `IPhysicsEnvironment` (`src/physics/environmentInterface.ts`):
- `reset(seed, domainConfig?)`
- `step(actionCommand)` → liefert strikt getrennt `SensorPacket` (ohne Privilegien) und `DiagnosticTruth` (inkl. gekoppelter Energie/Kräfte/Weltkoordinaten)
- `cloneForIntervention()` / `stepCounterfactualBranch(...)` für gepaarte physikalische Kausalinterventionen.
