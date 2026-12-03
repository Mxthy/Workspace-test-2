# CURRENT_STATE_AUDIT.md — Technische Bestandsaufnahme (`Mxthy/Workspace-test-2`)

**Erstellt am:** 2026-12-03  
**Untersuchter Remote-Stand (`Mxthy/Workspace-test-2`):** `HEAD = b5a4d4858a1208196d14d8da0ccc42af07b0ee0e` (*"feat: initialize Vivi Embodied XR Testbed"*)  
**Abgleich lokaler Workspace (`/app/applet`):** Quelldateien, Konfiguration, Assets und Artefakte stimmen 1:1 mit `b5a4d4858a1208196d14d8da0ccc42af07b0ee0e` überein (`dist/` existiert zusätzlich aus dem lokalen Build; `.git` fehlt im importierten Container-Workspace).  
**Abweichung in vorhandenen Artefakten:** `artifacts/runs/s0_latest/run_report.json` und `SHA256SUMS.json` tragen historisch `"gitCommit": "7f93bc3bd395388de2b4154a19991959227cf8d2"` (Vorgänger-Commit vor Neu-Initialisierung auf `Workspace-test-2`), obwohl die dort gehashten `src/`-Dateien inhaltlich dem aktuellen Codebestand entsprechen. Da `.git` im Container fehlt, liefert `readGitCommit()` in `src/experiments/runS0Cli.ts` beim Neu-Ausführen aktuell `null`.

---

## Status-Taxonomie

Jeder Modulbereich wird streng nach diesen fünf Kategorien eingeordnet:
1. **`[Vorhanden & funktionsfähig]`** — Im Code real ausgeführt, getestet und ohne bekannte täuschende Effekte lauffähig.
2. **`[Vorhanden, aber nicht ausreichend validiert]`** — Ausführbar, aber methodisch unvollständig, leckt Holdout-Daten, hat schwache Metriken oder ist OOD-/Hardware-seitig unzureichend geprüft.
3. **`[Teilweise implementiert]`** — Grundbausteine vorhanden, wesentliche Teile fehlen für den Laborbetrieb.
4. **`[Nur vorbereitet]`** — Verträge, Typen, UI-Labels oder Notebooks definiert, aber ohne reale Laufzeit-/Trainingslogik.
5. **`[Vollständig fehlend]`** — Im aktuellen Bestand nicht vorhanden.

---

## 1. Projektstruktur, Build- und Teststatus

- **Frontend-Stack:** Vite `8.3.0`, TypeScript `7.0.2` (`strict: true`, `rootDir: "src"`), Vanilla TypeScript ohne React, Three.js `~0.186.0`, XR Blocks `~0.25.0`, `@dimforge/rapier3d-simd-compat` `^0.19.3`. `[Vorhanden & funktionsfähig]`
- **Baseline-Prüfung (vor Ausbau durchgeführt):**
  - `npm run build` (`vite build`): **PASS**
  - `npm run lint` (`tsc --noEmit`): **PASS**
  - `npm test` (`node --experimental-strip-types --test src/**/*.test.ts`): **PASS** (`19/19` Tests grün)
  - Dev-Server auf Port `3000`: **HTTP 200**
- **Fehlende Infrastruktur im Ausgangszustand:**
  - Kein Express-/Node-Backend (`server.ts`), keine API-Endpunkte für Trainingsläufe, Config-Versionierung oder RunBundle-Verwaltung. `[Vollständig fehlend]`
  - Keine CI-Pipeline (`.github/workflows/ci.yml` fehlt). `[Vollständig fehlend]`
  - `bun.lock` ist vorhanden (`@dimforge/rapier3d-simd-compat`, `xrblocks`, etc.), aber kein dediziertes Provenienz-/Integritätsprüfskript für RunBundles. `[Teilweise implementiert]`

---

## 2. Körpermodell und Embodiment (`src/sim/viviContract.ts`, `src/xr/ViviAvatarRig.ts`, `src/xr/vrmCalibration.ts`)

- **Kanonischer 12-DoF-Vertrag (`VIVI_JOINTS`, `VIVI_ANTHROPOMETRY`):** Definiert exakt 12 Gelenke (`neck_yaw`, `neck_pitch`, 5× linker Arm, 5× rechter Arm) inkl. `parentLink`, `childLink`, `localAxis`, `[minRad, maxRad]`, `maxTorque`, `kp`, `kd`, `homeRad`, `provisionalMassKg` und Anthropometrie (`upperArmLength = 0.1863 m`, `forearmLength = 0.1798 m`, `shoulderY = 1.24 m`, `torsoBaseY = 0.86 m`). `[Vorhanden & funktionsfähig]`
- **Einschränkung am Körpervertrag:** `provisionalMassKg` und Segmentträgheiten sind explizit als **vorläufig (provisional)** gekennzeichnet (`DCs_Vivi_n_v01.vrm (arm lengths measured; masses/inertias provisional)`). Es fehlt eine versionierbare BodyConfig-Verwaltung mit expliziter Prüfung auf ungemappte/ungültige Verbindungen im Workbench-Labor. `[Teilweise implementiert]`
- **VRM-Skin & Hierarchiekalibrierung (`src/xr/ViviAvatarRig.ts`, `src/xr/vrmCalibration.ts`):** Trennt visuelle Hülle (`visualSkinOnly = true`) von Rapier-Dynamik; `inspectVrmHierarchyCalibration()` klassifiziert Rigs in `procedural_verified`, `vrm_calibrated`, `vrm_partial_with_warnings` und `vrm_failed_invalid_hierarchy`. `[Vorhanden & funktionsfähig]`
- **Sensor- & Aktionsspezifikation (`VIVI_SENSOR_CHANNELS`, `ActionCommand`):** 10 Kanäle (`joint_qpos` 12D, `joint_qvel` 12D, `last_applied_action` 12D, `vestibular_gravity` 3D, `vestibular_gyro` 3D, `touch_real` 6D, `audio_ego_proxy` 3D, `hands_ego_pos` 6D, `ego_vision_depth` 32D, `interoception` 6D) inkl. Delay/Noise/Proxy-Flags und 4-Stufen-Aktionstrennung (`requested` → `masked` → `applied` → `resulting motion`). `[Vorhanden & funktionsfähig]`

---

## 3. Rapier-Physik und Umwelt (`src/physics/coupledRapierBody.ts`, `src/physics/rapierEnvironment.ts`, `src/physics/environmentInterface.ts`)

- **Gekoppelte 12-DoF-Starrkörperkette:** `CoupledRapierBody` simuliert dynamische Segmente (`torso`, Carrier-Links, `head`, `upper_arm`, `forearm`, `hand`) über echte `JointData.revolute` Impulse-Joints mit `setLimits`, PD+Torque-Aktuierung, `4 × 5 ms` Sub-Stepping (`50 Hz` Policy-Takt), Gravitation und dynamischem Taktil-Orb (`RigidBodyDesc.dynamic()`) mit echten Kontaktkräften (`touchReal`). `[Vorhanden & funktionsfähig]`
- **Ego-Tiefen-Vision (`8×4 = 32` Strahlen):** Head-Ego-Raycasting aus dem dynamischen `headBody` in Rapier. `[Vorhanden & funktionsfähig]`
- **Domain Randomization (`DomainRandomizationConfig`):** Unterstützt `massScale`, `dampingScale`, `actuatorStrengthScale`, `gravityY`, `orbMassScale`, `sensorNoiseScale`, `sensorDelaySteps` — aktuell aber nicht frei über eine versionierte World & Physics Studio UI editierbar und nicht für Multi-World-Vergleiche (außer ID vs. festem OOD) ausgebaut. `[Teilweise implementiert]`
- **Umgebungs-Variabilität:** Es existieren nur Pedestal + Schwebekugel (Orb). Komplexere Hindernisse, Werkzeug-/Zielobjekt-Anordnungen, deterministische Störimpulse während Episoden und konfigurierbare Start-/Ziel-Verteilungen fehlen noch als editierbare WorldConfigs. `[Teilweise implementiert]`

---

## 4. Sensorpipeline und Wahrheitsgrenzen (`src/sim/sensorPipeline.ts`)

- **Isolation privilegierter Daten (`DiagnosticTruth`):** `SensorObservationPipeline` trennt `policySensor` strikt von `DiagnosticTruth` (`orbWorldPos`, `rawContactImpulseNm`, `touchDiagnosticInjection`). Ringpuffer-Latenz (`delaySteps`) und Gauss-Rauschen (`SeededRng`) sind sauber implementiert und durch `sensorPipeline.test.ts` geprüft. `[Vorhanden & funktionsfähig]`
- **39D-World-Model-Paket:** `packSensorPacket39D()` kodiert `[qpos(12), qvel(12), gravityEgo(3), gyroEgo(3), touchReal(6), audio(3)]`. `[Vorhanden & funktionsfähig]`

---

## 5. Motorisches Lernen (S0, S1–S5) (`src/learning/s0GoalBabblingLearner.ts`, `src/experiments/runS0Cli.ts`)

- **S0 Einzelgelenk-Lernpfad (`RecurrentS0Policy`):** Echte GRU-Actor-Critic-Policy (`1.812` Parameter, PPO-Clip + GAE + Adam), trainiert aus Zufallsgewichten über `4.320` Episoden (`181.440` Steps) auf `RapierUpperBodyEnv`. Im gespeicherten Artefakt `s0_latest`: `100 %` ID-Holdout-Erfolg (`0.0330` MAE), `81.67 %` OOD-Holdout-Erfolg (`0.0623` MAE, `minPerJointSuccessRate = 0.40`), alle Baselines (`Home-Hold 13.3 %`, `Masked-Random 15.0 %`, `Untrained 10.0 %`) geschlagen. `[Vorhanden, aber nicht ausreichend validiert]`
- **Kritischer Befund 5.1 — Holdout-Leckage bei Runtime-Seeding:** In `src/experiments/runS0Cli.ts` (Z. 651–652) wird `browserBundle.perJointSuccessRates` direkt aus `holdoutId.perJoint` befüllt. In `src/workers/physicsWorker.ts` (Z. 179–189, 543) initialisiert `loadBundle()` den `IntrinsicGoalSelector` mit `msg.bundle.perJointSuccessRates` (= **versiegelter Holdout!**). Auch wenn das Offline-S0-Training diesen Wert nicht genutzt hat, verletzt die Weitergabe versiegelter Holdout-Werte an die Laufzeit-Zielauswahl die Datentrennung und muss durch ein separates **Kalibrierungs-Set** ersetzt werden.
- **Kritischer Befund 5.2 — Schwächen bei Settling Time und Stability Score:**
  - `src/learning/s0GoalBabblingLearner.ts` (Z. 909–911) setzt `settlingSteps = t + 1` beim **ersten** Betreten von `errNow <= 0.12`, auch wenn das Gelenk danach sofort wieder herausschießt.
  - `stabilityScore` (Z. 921) ignoriert Konvergenz zum Ziel (`Home-Hold` erreicht `0.9128` Stabilität bei nur `13.3 %` Erfolg; trainierte S0 erzielt `0.8030` bei `100 %` Erfolg). Ein anhaltendes Verweil-Kriterium (`errorThreshold` + `velocityThreshold` bis zum Episodenende + Oszillations-/Divergenzstrafe) fehlt.
- **S1–S5 Status:** `S1` ist im Gate (`run_report.json`) als `"READY_NEXT_STAGE_NOT_IMPLEMENTED"` markiert; `S2–S5` sind `"LOCKED"`. Es existiert aktuell **kein** realer Mehrgelenk-Trainings- oder Evaluationspfad für `S1` (und keine Implementierung für `S2–S5`). `[Vollständig fehlend]`

---

## 6. Predictive Intelligence: World Model, Self-Model, Causal World Model, Intrinsische Selektion

- **`RecurrentWorldModel` (`src/learning/recurrentWorldModel.ts`):** GRU-basiertes Dynamikmodell (`10.713` Parameter, `hiddenDim = 40`) mit getrennten Köpfen für Propriozeption, Vestibularik, Touch und heteroskedastischer Log-Varianz-Unsicherheit. `[Vorhanden, aber nicht ausreichend validiert]`
- **Kritischer Befund 6.1 — OOD-Versagen & schlechte Unsicherheitskalibrierung des World Models:**
  - Auf `ID`-Holdout schlägt das World Model Persistence um **`+70.05 %`** (`MSE 0.00920` vs `0.03070`, Action-Ablation `+229.39 %`).
  - Auf `OOD`-Holdout (`oom_heavy_weak_delayed`) **verliert** es um **`-75.27 %`** (`MSE 0.02454` vs `0.01400`), und die vorhergesagte Unsicherheit (`meanPredictedUncertainty`) fällt sogar (`0.00606` OOD vs. `0.00668` ID), statt anzusteigen.
  - Dennoch blockiert `physicsWorker.ts` (`setControlMode('mpc_wm')`) und `ViviSpatialTestbed.ts` (`setOodMode(true)`) MPC im OOD-Modus **nicht** und warnt nicht als unvalidierte Domäne.
- **Kritischer Befund 6.2 — `IntrinsicGoalSelector` & `realSelectorAblation.ts`:**
  - In `realSelectorAblation.ts` (Z. 128–212) verwendet `evaluateRealPhysicsSelectorAblation()` **denselben `evalSpecs`-Datensatz** sowohl für das initiale Seeding (`initialEval`) als auch für die finale Evaluation (`finalEval`) — Verletzung der unabhängigen Evaluation.
  - Die Ablation prüft nur **1 Seed** (`6060`) und nur **2 Arme** (`uniform_random` vs. `intrinsic_selector`). Im gespeicherten Lauf schneidet `intrinsic_selector` um **`-22.22 pp`** schlechter ab als `uniform_random` (`30.56 %` vs. `52.78 %`), weil `episodesPerRound = 12` zu ungleichmäßiger PPO-Batch-Update-Frequenz führt. Es fehlt eine 3. Vergleichs-Baseline (z. B. `competence_weighted`), Multi-Seed-Konfidenzintervalle und die saubere A/B/C-Datensatz-Trennung (Calibration / Adaptation / Independent Eval).
- **`CausalWorldModel` (`src/sim/causalWorldModel.ts`):** Online-SGD-Prädiktor für Echtzeit-Workspace-Arbitrierung (`Explore-Body`, `Orient-Audio`, `Tactile-Reflex`, `Reach-Goal`) im Browser-Worker. `needs` (`curiosity`, `tactileLoad`, `socialContact`) sind heuristische Formeln und kein echtes Self-Model. Trennung zwischen `Body Model`, `Physics/World Model` und echtem `Self Model` (Eigen- vs. Fremdeinwirkung + kalibrierte Unsicherheit) ist bislang nur konzeptionell vorhanden. `[Teilweise implementiert]`
- **Inspektions-Pipeline (`Observed → Predicted → Actual → Error → Uncertainty → Update → Next Experiment`):** Nicht als durchgängig inspizierbare Step-by-Step-Diagnose im UI exponiert. `[Teilweise implementiert]`

---

## 7. RunBundles, Checkpoints und Data Provenance (`src/experiments/runBundle.ts`, `artifacts/runs/s0_latest/`)

- **Bundle-Format:** `vivi_run_bundle_v1` enthält `runId`, `timestampIso`, `gitCommit`, `sourceSha256`, `contract`, `seeds`, `timingsSec`, `datasetVolume`, `optimizerConfig`, `domainConfigs`, `baselines`, `trainedS0`, `worldModel`, `reloadParity`, `intrinsicSelectorRealAblation`, `checkpoints`, plus `SHA256SUMS.json`. `[Vorhanden & funktionsfähig]`
- **Defizite:** Keine Schema-/Integritätsprüfung beim Import, `gitCommit` wird im containerisierten Workspace ohne `.git` zu `null`, es existiert keine Multi-Run-Bibliothek (nur ein statischer Ordner `s0_latest` + `public/assets/vivi_s0_bundle.json`), und keine API zum Laden/Vergleichen historischer Runs. `[Teilweise implementiert]`

---

## 8. Worker, Backend und Persistenz (`src/workers/physicsWorker.ts`, `src/workers/physicsBridge.ts`)

- **Browser-WebWorker (`physicsWorker.ts`, `physicsBridge.ts`):** Steuert die 50-Hz-Rapier-Schleife off-main-thread, lädt vorab berechnete Bündel, unterstützt `s0_policy`, `mpc_wm`, `babbling`, `reach`, `home`, `rest`, `hybrid_s0_mpc` sowie geklonete Counterfactual-Branches. `[Vorhanden & funktionsfähig]`
- **Server-Backend & Persistenz:** Kein Node/Express-Server vorhanden; Training läuft bislang nur manuell per CLI (`npm run experiment:s0`), ohne API (`POST /api/runs`, `GET /api/runs/:id`, Cancel/Logs/Artifacts), ohne konfigurierbaren externen Worker-Adapter und ohne Browser-/Disk-Persistenz über Browser-Sessions hinweg. `[Vollständig fehlend]`

---

## 9. Benutzeroberfläche (`src/ui/TestbedOverlay.ts`, `src/index.css`)

- **Aktuelle UI:** Ein einklappbares Top-Right-HUD (`TestbedOverlay`) über der 3D-Canvas mit Telemetrie-Karten, 12-Gelenk-Chips, Modus-Buttons und VRM-Upload. `[Vorhanden, aber nicht ausreichend validiert]`
- **Defizite:** Keine Workbench-Struktur mit den sechs Fachbereichen (A: Projekt & Experimente, B: Body Studio, C: World & Physics Studio, D: Motor Learning Studio, E: Predictive Intelligence Studio, F: XR & Vivi Runtime), keine epistemischen Status-Klassen im UI, keine Run-Historie/Detailansicht/Evidence-Ansicht, kein Multi-World-Vergleich, kein Schritt-für-Schritt-Prädiktionsinspektor. `[Teilweise implementiert]`

---

## 10. XR-Blocks-, WebXR- und Quest-3-Integration (`src/index.ts`, `src/xr/ViviSpatialTestbed.ts`, `src/xr/SpatialAudioBeacon.ts`)

- **XR-Blocks-Integration:** `ViviSpatialTestbed` erweitert `xb.Script`, nutzt greifbare Orbs (`xb = {manipulation: true}`), `xb.UICard`-Displays im 3D-Raum, `SpatialAudioBeacon` sowie Software-WebGL-Pacing (`src/utils/softwareGl.ts`). `[Vorhanden & funktionsfähig]`
- **Quest-3-/Android-XR-Ehrlichkeit:** `QUEST_RUNTIME_ADAPTER_SPEC` setzt explizit `deviceVerified: false`. Bisher wurden nur Desktop-Browser und Headless-Software-WebGL geprüft; echte Quest-3-Hardwaretests (`immersive-ar`, Hand-Tracking-Latenz, Passthrough-Komposition) fehlen vollständig und dürfen im UI nicht als validiert ausgewiesen werden. `[Nur vorbereitet]`

---

## 11. Referenzdokumente & Notebooks (`VIVI_*.md`, `public/assets/aistudio/*.ipynb`)

- Die fünf Markdown-Dokumente im Root und unter `public/assets/` beschreiben Architektur und Vertrag; die 7 `.ipynb`-Notebooks enthalten `0` ausgeführte Codezellen (wie bereits in `VIVI_TESTBED_AUDIT.md` festgestellt) und gelten nicht als Nachweis. `[Vorhanden, aber nicht ausreichend validiert]`
- Für das Zielsystem fehlen die acht geforderten Labordokumente unter `docs/`. `[Vollständig fehlend]`

---

## 12. Priorisierte Fehler- und Ausbauliste

1. **Methodisch / Wissenschaftlich (P0):**
   - Holdout-Leckage in `runS0Cli.ts` + `physicsWorker.ts` eliminieren (separater Calibration-Split).
   - `realSelectorAblation.ts` auf strikt disjunkte Splits A (Calibration) / B (Adaptation) / C (Eval), 3. Baseline und Multi-Seed mit Mean/Std/95%-CI umstellen.
   - Anhaltende Settling-Time- und konvergenzsensitive Stabilitätsmetriken in `s0GoalBabblingLearner.ts` einführen.
   - World Model OOD-Domain-Failure in `physicsWorker.ts` & UI explizit blocken/markieren (`Experimental OOD Probe` statt stillem MPC-Betrieb) und Unsicherheitskalibrierung sauber ausweisen.
   - Provenienz-Manifest (`gitCommit` + SHA-256 + Schema-Validierung) korrigieren.
2. **Backend, Worker & Persistenz (P1):**
   - Express-Fullstack-Server (`server.ts`, Port 3000) mit Disk-Persistenz (`artifacts/lab_db/`) + Client-Offline-Fallback.
   - Worker Provider API (`POST /api/runs`, `GET /api/runs/:runId`, `POST /api/runs/:runId/cancel`, `GET /api/runs/:runId/logs`, `GET /api/runs/:runId/artifacts`, RunBundle Import/Export, Body/World-Config-Verwaltung) mit lokalem Worker-Adapter und konfigurierbarem externem Worker-Endpunkt.
3. **S1 Mehrgelenk-Lernpfad & Predictive Intelligence (P1):**
   - Echten S1 Multi-Joint-Trainer + Baselines + unabhängige Holdout-Evaluation auf `RapierUpperBodyEnv` implementieren.
   - Predictive Intelligence APIs für Body/Physics/Self-Model, kalibrierte Unsicherheit, Shared Latent State, Step-by-Step-Trace und mathematische Intrinsic Selection bereitstellen.
4. **Six-Module Lab Workbench UI & XR-Diagnose (P2):**
   - Modulares Dark-Technical-Workbench-UI (Module A–F) responsiv für Desktop & Mobile bauen, mit durchgehenden epistemischen Statuskennzeichnungen.
5. **Dokumentation, CI & Re-Run (P3):**
   - Alle 8 Dokumente in `docs/`, `.github/workflows/ci.yml`, erneuter reproduzierbarer Experiment-Lauf, Unit-/Integrationstests und echte Playwright-Browserprüfung.
