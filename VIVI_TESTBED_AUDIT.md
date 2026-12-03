# VIVI_TESTBED_AUDIT.md — Technische Bestandsaufnahme & Wahrheitsgrenzen

**Stand:** 2026-12-03  
**Untersuchter Code-Stand:** Aktueller Workspace (`/src/*`, `/package.json`, `/tsconfig.json`) sowie die eingebundenen Referenzdokumente und Notebooks unter `/public/assets/aistudio/`.

---

## 1. Bewertungsrahmen und Wahrheitsgrenzen

Diese Bestandsaufnahme trennt strikt zwischen:
- **im Quellcode tatsächlich ausführbarer Implementierung**;
- **vorbereiteten, aber nicht ausgeführten Colab-/Trainingsnotebooks**;
- **extern dokumentierten historischen G1-RunBundles**, deren Checkpoints und Rohdaten hier nicht enthalten sind.

### Befund zu eingebundenen Notebooks & Handover-Dokumenten

Alle sieben im Workspace abgelegten `.ipynb`-Dateien wurden programmatisch geprüft (`execution_count`, `outputs`):

| Datei | Code-Zellen ausgeführt | Zell-Outputs | Tatsächlicher Status |
|---|---:|---:|---|
| `Vivi_GoalBabbling_v0.3_b87c9493.ipynb` | 0 | 0 | Ausführbares Trainingsrezept, **kein** Trainingsnachweis |
| `Vivi_VDML_TrainingLab_v0.2_941adc4d.ipynb` | 0 | 0 | Ausführbares Trainingsrezept, **kein** Trainingsnachweis |
| `Vivi_A100_01_ESM_G1_WorldModel_89095451.ipynb` | 0 | 0 | Notebook-Export ohne Outputs (G1-Pfad) |
| `Vivi_A100_02_EML_G1_MotorStudent_d807917e.ipynb` | 0 | 0 | Notebook-Export ohne Outputs (G1-Pfad) |
| `Vivi_EML_G1_03_RecurrentPPO_Recovery_81365380.ipynb` | 0 | 0 | Vorbereitetes EML-1-Recovery-Rezept, nicht ausgeführt |
| `Vivi_EML_TeacherStudent_Colab_A100_v0.1_782f62f0.ipynb` | 0 | 0 | Früheres Colab-Rezept ohne Outputs |
| `Vivi_Probe_Farm_v0.2_85b816db.ipynb` | 0 | 0 | Prototyp-Exploration, nicht ausgeführt |

**Hinweis zu `VIVI_Projektuebergabe_2026-11-29_v3` und `README_VDML_v0.3`:**
- Die im Übergabedossier berichteten Ergebnisse `ESM-0` (Run `20261128T042623697007Z`, Held-out-MSE 0.46565 vs. 0.67897 Persistence, **Gate FAIL** wegen Gravitations-Ablation +0.50 %) und `EML-0` (Run `20261128T044135694824Z`, Distillation PASS, **Closed-Loop Behavior FAIL**) beziehen sich auf den 29-DoF-Unitree-G1 in MuJoCo. Ihre RunBundles und Checkpoints liegen in diesem Workspace nicht vor und dürfen weder geladen noch als Vivi-Kompetenz ausgegeben werden.
- Methodische Klarstellung zu `Vivi_GoalBabbling_v0.3`: Das Notebook implementiert eine goal-konditionierte `RecurrentPPO` (`MlpLstmPolicy`) auf einem MuJoCo-12-DoF-Oberkörper, kein klassisches analytisch-inverses Motor-Babbling-Verfahren. Das im Notebook definierte S0-Gate (`>= 80 %` gesamt, `>= 70 %` pro Gelenk, `>= 10 pp` über stärkster Baseline, `>= 10 %` Fehlerreduktion, 5 frische Holdout-Episoden pro Gelenk) wird als vorläufiges Projekt-Abnahmekriterium übernommen.

---

## 2. Bestandsaufnahme nach Modulen und Kategorien

### Übersichtstabelle

| Bereich / Datei | Aktuelle Ist-Funktion | Bewertung & Defizite | Kategorie |
|---|---|---|---|
| `src/sim/viviContract.ts` (Geometrie, 12-DoF-Definition, `computeBoundedPdTorque`) | Definiert `VIVI_ANTHROPOMETRY` (`0.1863 m` Oberarm, `0.1798 m` Unterarm), 12 Gelenke mit Limits & `maxTorque` | Gute Basisgeometrie; aber Aktionstrennung (requested vs. masked vs. applied vs. resulting motion) und Sensor-Metadaten (Herkunft, Einheit, Frame, Frequenz, Delay, Rauschen, Proxy-Status) fehlen | **Übernehmen & Erweitern** |
| `src/sim/viviContract.ts` (`computePolicyTargets`: `babbling`, `reach`, `home`, `rest`) | Regelbasierte Sinus-Zyklen (`babbling`) bzw. heuristische Zielwinkel (`reach`) | Keine gelernte Motorik; darf nur als Diagnose-/Baseline-Referenz bestehen, nicht als erworbene Fähigkeit | **Ersetzen (als Lernpfad) / Als Baseline behalten** |
| `src/sim/viviContract.ts` (`packEgoObservation57D`) | Definiert 57D-Vektor | Wird vom bisherigen `CausalWorldModel` nicht als Eingang genutzt (nur 33D-Slice + 12 Aktionen) | **Erweitern & Verbindlich verdrahten** |
| `src/workers/physicsWorker.ts` (Gelenkdynamik & Kollision) | Integriert 12 Gelenke separat per Euler (`qAcc = (tau + grav + ext - damp*v)/I`) und schiebt **kinematische Sphären** an analytische FK-Punkte; Rapier simuliert primär den Stimulus-Orb + Kontaktmanifolde | **Kein physikalisch gekoppelter Körper**: keine Gelenkreaktionskräfte zwischen Segmenten, keine dynamischen Körperketten, kein echtes Rückwirken schwerer/leichter Segmente auf Vorgängergelenke | **Ersetzen durch gekoppelte Rapier-Gelenkkette** |
| `src/workers/physicsBridge.ts` | Asynchroner `50 Hz`-Worker-Kanal + Snapshot-Queue | Gute Off-Main-Thread-Entkopplung; muss gekoppelte Aktionsprotokolle, Trainings-/Interventionskommandos und Domain-Randomization unterstützen | **Erweitern** |
| `src/sim/causalWorldModel.ts` | Linearer 46→33-Online-SGD-Prädiktor + heuristische 3D-`needs` + `Winner-Take-All`-Workspace + kontrafaktische Gewichtsdifferenz | Keine Rekurrenz (`h_t`), kein Train/Val/Holdout-Split, kein Baseline-Vergleich (Constant-Velocity), keine physischen gepaarten Interventionen, keine Serialisierung/Reload-Prüfung, kein Einfluss auf Aktionsauswahl; heuristische `needs` sind keine selbstorganisierten Bedürfnisse | **Erweiterung / Ablösung durch rekurrentes World Model + behalten für Kompatibilität** |
| `src/xr/ViviAvatarRig.ts` | Prozedurales 12+-Teil-PBR-Rig + lokales `.vrm`/`.glb`-Parsing via `ArrayBuffer` | Saubere Geometrie & sicheres lokales Parsing; jedoch unvalidierte Bone-Namenssuche und feste Euler-Vorzeichen ohne explizite VRM-Humanoid-Kalibrierung oder Fehler-/Statusbericht | **Erweitern um Kalibrierungs- & Validierungsbericht** |
| `src/xr/ViviSpatialTestbed.ts`, `SpatialAudioBeacon.ts` | XR-Blocks-Szene, greifbarer Orb, Audio-Ping, 3D-`UICard`s | Audio nutzt noch globale Koordinatendifferenz (`audioCuePos.x - kin.headPos.x`); echte Kopf-Ego-Vision fehlt völlig; Visualisierung trennt Vorhersage (`ŝ_t`) vs. Beobachtung (`s_t`) vs. Simulationswahrheit nicht | **Erweitern** |
| `src/ui/TestbedOverlay.ts` | Zugängliches Top-HUD + Parameter-Slider | Zeigt Einzelmetriken; braucht S0-Trainings-/Holdout-/Ablationssteuerung, Ego-Vision-Vorschau, Prediction-vs-Observation-Anzeige & RunBundle-Export | **Erweitern** |
| `package.json` & Test-Suite | `dev`, `build`, `lint`; 10 Unit-Tests vorhanden | Kein `"test"`-Script in `package.json`; keine gekoppelten Physik-Tests, keine Policy-Trainingspipeline, keine SHA-256-RunBundle-Erzeugung | **Neu entwickeln & ergänzen** |

---

## 3. Detaillierte Analyse der sechs kritischen Problemfelder (A–F)

### A. Physik
Im bisherigen `physicsWorker.ts` existierten die 12 Gelenke lediglich als entkoppelte 1D-Arrays `qpos[12]`, `qvel[12]`. Die drei Rapier-Bodies pro Arm (`l_hand`, `r_hand`, `l_arm`, `r_arm`) waren `RigidBodyDesc.kinematicPositionBased()`, die jede Iteration hart auf die analytische Vorwärtskinematik gesetzt wurden. Konsequenz:
- Kein Drehmomenttransfer von Armbewegung auf Schulter/Nacken.
- Keine reale Trägheitskopplung zwischen Oberarm und Unterarm (z. B. beim Beugen des Ellbogens).
- Gelenkgrenzen wurden durch `if (qpos < min)` manuell abgeschnitten statt durch einen Constraint-Solver gelöst.
- **Maßnahme:** Aufbau einer echt gekoppelten 12-DoF-Starrkörperkette in Rapier3D über `world.createImpulseJoint(JointData.revolute(...))` mit dynamischen Körpersegmenten (`torso` → `neck_yaw` → `neck_pitch/head`; `torso` → `shoulder_pitch` → `shoulder_roll` → `shoulder_yaw/upperArm` → `elbow/forearm` → `wrist/hand`), realer `setLimits`, gleichen entgegengesetzten Reaktionsdrehmomenten (Actio = Reactio), Sub-Stepping (`4 × 5 ms` pro `50 Hz`-Takt) und messbarem Impulstransfer bei Objekt- und Selbstkontakten.

### B. Motorik
`babbling` (Sinus-Sweep je 2,4 s) und `reach` (`atan2`-Heuristik) waren vollständig handcodiert. Das System konnte weder ein neues Gelenkziel selbst lernen noch anhand eigener Fehlschläge besser werden.
- **Maßnahme:** Entwicklung einer echten, aus zufälligen Gewichten lernenden S0-Policy (`RecurrentS0Policy`: GRU-Actor-Critic / Advantage-Weighted Policy Gradient), die ausschließlich auf eigenen sensorischen Beobachtungen + Zielabweichung optimiert wird, gegen `Home-Hold` und `Masked-Random` auf ungesehenen Holdout-Seeds antritt und ohne S0-Gate-Freigabe keine Folgestufen (`S1`–`S5`) entsperrt.

### C. World Model
Das bisherige `CausalWorldModel` konnte mangels Rekurrenz keine zeitlich verzögerten Dynamiken/Kontaktübergänge abbilden, prüfte Kausalität nur über Gewichtsskalare (`f(s, a) - f(s, 0)`), besaß keine Train/Validation/Holdout-Trennung und beeinflusste keine Aktionen.
- **Maßnahme:** Entwicklung eines rekurrenten `RecurrentWorldModel` (GRU-Latentzustand `h_t`, getrennte Köpfe für Propriozeption, Vestibularik, Touch und Vorhersageunsicherheit), echtem BPTT-1/AdamW-Training auf getrennten Episoden-Splits, JSON-Export/Reload-Paritätstest (`maxDiff < 1e-9`), **echten gepaarten physikalischen Interventionen** (identischer Rapier-Startzustand, unterschiedliche tatsächlich angewandte Aktionen) und einem **Model-MPC-Aktionswähler**, bei dem das Weltmodell Kandidatenaktionen bewertet.

### D. Observation & Action Contract
`packEgoObservation57D` blieb toter Code für das Training; Audio/Vision waren nur globale Proxies bzw. nicht vorhanden; Verzögerungen/Rauschen/Verfügbarkeit waren undokumentiert.
- **Maßnahme:** Verbindlicher `ViviContract v2` mit strikter Vierteilung (`requested -> masked -> applied -> physical`), dokumentierten `SensorChannelSpec`s, Ringpuffer-Latenz, Sensorrauschen, echter Head-Frame-Audio-Transformation, echt abgetasteter **Head-Ego-Depth-Vision (`8×4 = 32` Strahlen aus dem gekoppelten `headBody` in Rapier)** sowie strikter Isolation privilegierter Diagnose-Werte.

### E. VRM
`ViviAvatarRig` akzeptierte fehlende Bones stillschweigend und nutzte heuristische Achs-Vorzeichen.
- **Maßnahme:** Einführung von `VrmCalibrationReport` (Status `procedural_verified`, `vrm_calibrated`, `vrm_partial_with_warnings` oder `vrm_failed_invalid_hierarchy`), explizitem Achsen-/Proportionsabgleich gegen `0.1863 m` / `0.1798 m` und strikter Kennzeichnung als reine Visualisierungsschicht (`visualSkinOnly: true`).

### F. Evidenz & Provenienz
Es existierte kein `"test"`-Script, keine Trainingsartefakte und kein SHA-256-RunBundle.
- **Maßnahme:** `"test"` und `"experiment:s0"` in `package.json`, deterministischer CLI-Experimentrunner mit realer Rapier-Physik, vollständiges RunBundle unter `artifacts/runs/<run_id>/` mit SHA-256-Manifest sowie detaillierter Validierungsbericht (`VIVI_VALIDATION_REPORT.md`) mit ungeschönten Messwerten.
