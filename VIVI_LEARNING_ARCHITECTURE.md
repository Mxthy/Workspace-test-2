# VIVI_LEARNING_ARCHITECTURE.md — Sensorimotorische Lern-, Weltmodell- & Explorationsarchitektur

**Grundschleife:**  
`Perception → Self-Model → Prediction → Action → Observation → Prediction Error → Model Update → Intrinsic Goal → Experiment`

---

## 1. Strikt getrennte Schichten

### 1.1 Sensorik & Latenz-/Rauschpipeline (`src/sim/sensorPipeline.ts`)
- Verarbeitet ausschließlich den `ViviContract`-Sensorstrom aus dem gekoppelten Physik-Backend.
- Wendet konfigurierbares Gauss-Rauschen (`noiseStd`) und Ringpuffer-Verzögerung (`delaySteps`) an.
- Berechnet echte **Head-Ego-Depth-Vision** (`8×4 = 32` Strahlen direkt aus dem gekoppelten `headBody` in Rapier via `world.castRay`), **Head-Ego-Audio-Proxy** (Stereo-Azimut & Intensität im lokalen Head-Quaternion-Frame, explizit als vereinfachter Proxy markiert) sowie getrennte **reale vs. diagnostisch injizierte Touch-Signale**.
- Privilegierte Simulationsdaten (`orbWorldPos`, `contactForceTruth`, `unmaskedGroundTruthQpos`) verlassen das Backend ausschließlich im Typ `DiagnosticTruth` und werden weder der Policy noch dem World Model zugeführt.

### 1.2 S0-Motorik-Lerner (`src/learning/s0GoalBabblingLearner.ts`)
- **Architektur:** `RecurrentS0Policy` — kompakte rekurrente Policy mit Eingabevektor `[activeJointOneHot (12), goalDeltaNorm (1), qposNorm (12), qvelNorm (12), prevAppliedAction (12)] = 49D`, GRU-ähnlichem Gated-Recurrent-Kern (`hiddenDim = 16`), linearem Aktionskopf (`tanh` → `requestedTorqueNorm`) und Value-Baseline-Kopf $V_\phi$.
- **Wichtige Abgrenzung:** Startet mit **Zufallsgewichten**. Verwendet **keine** analytischen PD-Teacher-Labels und **keine** vorprogrammierte Sinus-/IK-Regel. Eine analytische PD-Baseline wird separat nur zu Vergleichszwecken geführt.
- **Training:** Episodisches Recurrent-Actor-Critic / Advantage-Weighted Policy-Gradient-Verfahren (PPO-Clip + Entropieregularisierung) direkt in `RapierUpperBodyEnv` mit strikter S0-Aktuatormaske (`1` aktives Gelenk, `11` gehaltene Gelenke) und selbst gesampelten, nichttrivialen Zielwinkeln ($|\Delta q_{\text{norm}}| \ge 0.18$).
- **Stufen-Gating (`CurriculumGate`):** Stufen `S1`–`S5` bleiben explizit **gesperrt (`LOCKED`)**, bis `S0` alle vorläufigen Abnahmekriterien auf unabhängigen Holdout-Episoden (5 frische Episoden je Gelenk = 60 Holdouts) erfüllt.

### 1.3 Rekurrenter Prädiktiver World-Model-Kern (`src/learning/recurrentWorldModel.ts`)
Orientiert an der definierten VPIL-/MNC-1-Richtung:
- **Eingabe:** Verzögerte/verrauschte Sensorbeobachtung `obsSensor` (Propriozeption `24D` + Vestibularik `6D` + Touch `6D` + Ego-Audio `3D` = `39D`) + **tatsächlich angewandte Aktion** `appliedActionNorm (12D)` (niemals bloßer Rohbefehl!).
- **Rekurrenter Latentzustand (`h_t`, Dim `24`):** Gated-Update $z_t = \sigma(W_z [x_t, h_{t-1}])$, $\tilde{h}_t = \tanh(W_h [x_t, h_{t-1}])$, $h_t = (1-z_t) h_{t-1} + z_t \tilde{h}_t$.
- **Getrennte Vorhersageköpfe:**
  1. `headProprio` ($\Delta \hat{q}, \Delta \hat{\dot{q}}$ — `24D`, Self-Prediction)
  2. `headVestibular` ($\Delta \hat{g}_{\text{ego}}, \Delta \hat{\omega}_{\text{ego}}$ — `6D`)
  3. `headTouch` ($\Delta \hat{\text{touch}}$ — `6D`, Kontakt-/World-Prediction)
  4. `headUncertainty` (gelernte Log-Varianz $\hat{s}_{\text{unc}}$ über tatsächliche Fehlerbeträge)
- **Optimierung:** Adam-Optimierer + BPTT über Sequenzfenster mit strikter Episoden-Trennung (`Train / Validation / Holdout`).
- **Kausalität & Aktionsnutzung:**
  - Gepaarte physikalische Interventionen testen identische Rapier-Startzustände mit unterschiedlichen tatsächlich angewandten Aktionen ($a_A \ne a_B$).
  - Im geschlossenen Regelkreis bewertet ein `WorldModelActionSelector` (Rollout-MPC über $K$ Aktionskandidaten) künftige Sensorzustände, Unsicherheit und Aktuatoraufwand — das Weltmodell lenkt damit aktiv die Handlungsauswahl.
- **Serialisierung:** Vollständiger JSON-Export/Import von Gewichten, Hyperparametern und Normalisierern mit Bit-Paritätsprüfung (`maxAbsDiff === 0` bzw. `< 1e-9`).

### 1.4 Intrinsische Ziel- und Experimentauswahl (`src/learning/intrinsicSelector.ts`)
- Getrennt in vier Komponenten:
  1. `IntrinsicGoalSelector`: Berechnet pro Gelenk $j \in \{0..11\}$ einen messbaren Informations-/Lernfortschritt-Score aus Validation-Kompetenzdefizit $(1 - C_j)$, empirischem Lernfortschritt $\Delta \text{Progress}_j$, Weltmodell-Unsicherheit $U_j$ und Aktuator-/Stabilitätskosten $P_j$;
  2. Motorische Ausführung (`RecurrentS0Policy`);
  3. Sensorische Beobachtung (`SensorObservationPipeline`);
  4. Auswertung & Update der per-Joint-Statistik.
- Wird per kontrollierter **Ablation** gegen gleichverteiltes Zufallssampling (`UniformRandomSelector`) verglichen.
- Explizite Kennzeichnung: Die früheren heuristischen `needs` bleiben vereinfachte Regulationssignale und werden **nicht** als selbstorganisierte Bedürfnisse ausgegeben.
