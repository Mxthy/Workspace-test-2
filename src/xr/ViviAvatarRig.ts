import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';

import type {WorkspaceBroadcast} from '../sim/causalWorldModel';
import {
  TOUCH_DIM,
  VIVI_ANTHROPOMETRY,
  clamp,
  type EgoStateSnapshot,
} from '../sim/viviContract';
import {
  computeAvatarFitTransform,
  findMissingGltfExternalUris,
  normalizeAssetKey,
  pickPrimaryAvatarFile,
} from '../utils/gltfFileSupport';
import {
  PROCEDURAL_VRM_CALIBRATION_REPORT,
  inspectVrmHierarchyCalibration,
  type VrmBoneMeasurement,
  type VrmCalibrationReport,
} from './vrmCalibration';

const _emissiveBase = new THREE.Color(0x0f172a);
const _touchColor = new THREE.Color(0xf97316);
const _activeJointColor = new THREE.Color(0x38bdf8);
const _workspaceColors: Record<WorkspaceBroadcast, number> = {
  'Idle-Prediction': 0x38bdf8,
  'Motor-Babbling': 0x818cf8,
  'Tactile-Reflex': 0xf97316,
  'Orient-Audio': 0x2dd4bf,
  'Rest-Recovery': 0x94a3b8,
};

interface ArmJointNodes {
  shoulderPitch: THREE.Group;
  shoulderRoll: THREE.Group;
  shoulderYaw: THREE.Group;
  elbow: THREE.Group;
  wrist: THREE.Group;
  upperMesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
  forearmMesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
  handPadMesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
}

interface CustomVrmBones {
  root: THREE.Object3D;
  neck: THREE.Object3D | null;
  head: THREE.Object3D | null;
  leftUpperArm: THREE.Object3D | null;
  leftLowerArm: THREE.Object3D | null;
  leftHand: THREE.Object3D | null;
  rightUpperArm: THREE.Object3D | null;
  rightLowerArm: THREE.Object3D | null;
  rightHand: THREE.Object3D | null;
}

/**
 * 12+ part articulated procedural Vivi embodiment rig built to exact
 * DCs_Vivi_n_v01 anthropometry (0.1863 m upper arm, 0.1798 m forearm),
 * paired with a grounded lab pedestal, radial contact shadow, live
 * tactile emissive pads, optional Rapier collider ghost spheres, and
 * hot-swappable local .VRM/.GLB bone retargeting.
 */
export class ViviAvatarRig extends THREE.Group {
  private readonly proceduralRoot = new THREE.Group();
  private readonly colliderGhostsGroup = new THREE.Group();
  private readonly colliderGhostMeshes: THREE.Mesh<
    THREE.BufferGeometry,
    THREE.MeshBasicMaterial
  >[] = [];

  private readonly neckYawGroup = new THREE.Group();
  private readonly neckPitchGroup = new THREE.Group();
  private readonly torsoPadMat: THREE.MeshStandardMaterial;
  private readonly headVisorMat: THREE.MeshPhysicalMaterial;
  private readonly haloMat: THREE.MeshStandardMaterial;

  private readonly leftArm: ArmJointNodes;
  private readonly rightArm: ArmJointNodes;

  private readonly disposables: Array<{dispose: () => void}> = [];
  private customAvatar: CustomVrmBones | null = null;
  private calibrationReport: VrmCalibrationReport = PROCEDURAL_VRM_CALIBRATION_REPORT;

  constructor(isSoftwareGl: boolean) {
    super();
    this.name = 'Vivi Embodiment Rig';

    const ceramicMat = new THREE.MeshStandardMaterial({
      color: 0xe6eaf2,
      roughness: 0.72,
      metalness: 0.08,
    });
    const titaniumMat = new THREE.MeshStandardMaterial({
      color: 0x293245,
      roughness: 0.28,
      metalness: 0.82,
    });
    const accentTrimMat = new THREE.MeshStandardMaterial({
      color: 0x52617d,
      roughness: 0.35,
      metalness: 0.75,
    });
    this.torsoPadMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.45,
      metalness: 0.2,
      emissive: 0x0f172a,
      emissiveIntensity: 0.4,
    });
    this.headVisorMat = new THREE.MeshPhysicalMaterial({
      color: 0x0f172a,
      roughness: 0.14,
      metalness: 0.15,
      clearcoat: isSoftwareGl ? 0.3 : 1.0,
      clearcoatRoughness: 0.12,
      emissive: 0x0284c7,
      emissiveIntensity: 0.35,
    });
    this.haloMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      roughness: 0.3,
      metalness: 0.4,
      emissive: 0x38bdf8,
      emissiveIntensity: 0.9,
    });
    this.disposables.push(
      ceramicMat,
      titaniumMat,
      accentTrimMat,
      this.torsoPadMat,
      this.headVisorMat,
      this.haloMat,
    );

    // 1. Grounded Lab Pedestal & Contact Shadow Disc
    this.buildPedestal(ceramicMat, titaniumMat, accentTrimMat, !isSoftwareGl);

    // 2. Articulated Torso & Chest Sensor Core
    this.buildTorso(ceramicMat, titaniumMat, accentTrimMat);

    // 3. Articulated 2-DoF Neck & Sculpted Head + Visor + Halo
    this.buildHead(ceramicMat, titaniumMat, !isSoftwareGl);

    // 4. Articulated 5-DoF Left & Right Arms (0.1863 m + 0.1798 m)
    this.leftArm = this.buildArm(-1, ceramicMat, titaniumMat, !isSoftwareGl);
    this.rightArm = this.buildArm(1, ceramicMat, titaniumMat, !isSoftwareGl);

    this.add(this.proceduralRoot);

    // 5. Optional Rapier Physics Collider Ghosts
    this.buildColliderGhosts();
    this.colliderGhostsGroup.visible = false;
    this.add(this.colliderGhostsGroup);
  }

  private createContactShadowTexture(): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 128;
    const ctx = canvas.getContext('2d')!;
    const grad = ctx.createRadialGradient(64, 64, 10, 64, 64, 62);
    grad.addColorStop(0, 'rgba(3, 7, 18, 0.58)');
    grad.addColorStop(0.6, 'rgba(3, 7, 18, 0.22)');
    grad.addColorStop(1, 'rgba(3, 7, 18, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    this.disposables.push(tex);
    return tex;
  }

  private buildPedestal(
    ceramicMat: THREE.Material,
    titaniumMat: THREE.Material,
    trimMat: THREE.Material,
    shadows: boolean,
  ): void {
    const h = VIVI_ANTHROPOMETRY.pedestalHeight;
    const shadowGeo = new THREE.CircleGeometry(0.55, 32);
    const shadowMat = new THREE.MeshBasicMaterial({
      map: this.createContactShadowTexture(),
      transparent: true,
      depthWrite: false,
      opacity: 0.85,
    });
    const shadowDisc = new THREE.Mesh(shadowGeo, shadowMat);
    shadowDisc.rotation.x = -Math.PI / 2;
    shadowDisc.position.y = 0.004;
    shadowDisc.xb = {pointerEvents: 'none'};

    const basePlinthGeo = new THREE.CylinderGeometry(0.36, 0.41, 0.08, 28);
    const basePlinth = new THREE.Mesh(basePlinthGeo, titaniumMat);
    basePlinth.position.y = 0.04;
    basePlinth.receiveShadow = shadows;

    const columnGeo = new THREE.CylinderGeometry(0.11, 0.14, h - 0.16, 24);
    const column = new THREE.Mesh(columnGeo, ceramicMat);
    column.position.y = 0.08 + (h - 0.16) * 0.5;
    column.castShadow = shadows;

    const collarGeo = new THREE.CylinderGeometry(0.22, 0.18, 0.08, 24);
    const collar = new THREE.Mesh(collarGeo, trimMat);
    collar.position.y = h - 0.04;

    const mountRingGeo = new THREE.TorusGeometry(0.16, 0.014, 12, 28);
    const mountRing = new THREE.Mesh(mountRingGeo, this.haloMat);
    mountRing.rotation.x = Math.PI / 2;
    mountRing.position.y = h + 0.005;

    this.disposables.push(shadowGeo, shadowMat, basePlinthGeo, columnGeo, collarGeo, mountRingGeo);
    this.add(shadowDisc, basePlinth, column, collar, mountRing);
  }

  private buildTorso(
    ceramicMat: THREE.Material,
    titaniumMat: THREE.Material,
    trimMat: THREE.Material,
  ): void {
    const pelvisGeo = new THREE.CylinderGeometry(0.11, 0.125, 0.12, 20);
    const pelvis = new THREE.Mesh(pelvisGeo, titaniumMat);
    pelvis.position.y = VIVI_ANTHROPOMETRY.torsoBaseY + 0.02;

    const chestGeo = new THREE.CylinderGeometry(0.145, 0.108, 0.28, 20);
    const chest = new THREE.Mesh(chestGeo, ceramicMat);
    chest.position.y = VIVI_ANTHROPOMETRY.torsoBaseY + 0.24;

    const sternumGeo = new THREE.BoxGeometry(0.14, 0.14, 0.055);
    const sternum = new THREE.Mesh(sternumGeo, this.torsoPadMat);
    sternum.position.set(0, VIVI_ANTHROPOMETRY.torsoBaseY + 0.25, 0.115);

    const shoulderBridgeGeo = new THREE.CylinderGeometry(0.048, 0.048, 0.34, 16);
    const shoulderBridge = new THREE.Mesh(shoulderBridgeGeo, trimMat);
    shoulderBridge.rotation.z = Math.PI / 2;
    shoulderBridge.position.set(0, VIVI_ANTHROPOMETRY.shoulderY, 0);

    this.disposables.push(pelvisGeo, chestGeo, sternumGeo, shoulderBridgeGeo);
    this.proceduralRoot.add(pelvis, chest, sternum, shoulderBridge);
  }

  private buildHead(
    ceramicMat: THREE.Material,
    titaniumMat: THREE.Material,
    shadows: boolean,
  ): void {
    this.neckYawGroup.position.set(0, VIVI_ANTHROPOMETRY.shoulderY + 0.03, 0);
    this.proceduralRoot.add(this.neckYawGroup);

    const neckStemGeo = new THREE.CylinderGeometry(0.034, 0.042, VIVI_ANTHROPOMETRY.neckLength, 16);
    const neckStem = new THREE.Mesh(neckStemGeo, titaniumMat);
    neckStem.position.y = VIVI_ANTHROPOMETRY.neckLength * 0.5;
    this.neckYawGroup.add(neckStem);

    this.neckPitchGroup.position.y = VIVI_ANTHROPOMETRY.neckLength;
    this.neckYawGroup.add(this.neckPitchGroup);

    const craniumGeo = new THREE.SphereGeometry(VIVI_ANTHROPOMETRY.headRadius, 24, 20);
    const cranium = new THREE.Mesh(craniumGeo, ceramicMat);
    cranium.scale.set(0.92, 1.06, 0.98);
    cranium.position.y = 0.095;
    cranium.castShadow = shadows;

    const visorGeo = new THREE.SphereGeometry(0.082, 20, 16, -Math.PI * 0.42, Math.PI * 0.84, Math.PI * 0.28, Math.PI * 0.42);
    const visor = new THREE.Mesh(visorGeo, this.headVisorMat);
    visor.rotation.y = Math.PI * 0.5;
    visor.position.set(0, 0.095, 0.032);

    // Stereo ego-vision optics inside visor
    const eyeGeo = new THREE.SphereGeometry(0.012, 12, 12);
    const leftEye = new THREE.Mesh(eyeGeo, this.haloMat);
    leftEye.position.set(-0.032, 0.098, 0.095);
    const rightEye = new THREE.Mesh(eyeGeo, this.haloMat);
    rightEye.position.set(0.032, 0.098, 0.095);

    // Workspace status halo arc above head
    const haloGeo = new THREE.TorusGeometry(0.068, 0.008, 10, 28);
    const halo = new THREE.Mesh(haloGeo, this.haloMat);
    halo.rotation.x = Math.PI / 2;
    halo.position.set(0, 0.215, 0);

    this.disposables.push(neckStemGeo, craniumGeo, visorGeo, eyeGeo, haloGeo);
    this.neckPitchGroup.add(cranium, visor, leftEye, rightEye, halo);
  }

  private buildArm(
    sideSign: -1 | 1,
    ceramicMat: THREE.MeshStandardMaterial,
    titaniumMat: THREE.MeshStandardMaterial,
    shadows: boolean,
  ): ArmJointNodes {
    const {shoulderY, shoulderHalfWidth, upperArmLength, forearmLength, handRadius} =
      VIVI_ANTHROPOMETRY;

    const shoulderPitch = new THREE.Group();
    shoulderPitch.position.set(sideSign * shoulderHalfWidth, shoulderY, 0);
    const shoulderRoll = new THREE.Group();
    const shoulderYaw = new THREE.Group();
    shoulderPitch.add(shoulderRoll);
    shoulderRoll.add(shoulderYaw);

    const shoulderBallGeo = new THREE.SphereGeometry(0.044, 16, 14);
    const shoulderBall = new THREE.Mesh(shoulderBallGeo, titaniumMat);
    shoulderRoll.add(shoulderBall);

    const upperMat = ceramicMat.clone();
    const upperGeo = new THREE.CylinderGeometry(0.031, 0.027, upperArmLength, 14);
    const upperMesh = new THREE.Mesh(upperGeo, upperMat);
    upperMesh.position.y = -upperArmLength * 0.5;
    upperMesh.castShadow = shadows;
    shoulderYaw.add(upperMesh);

    const elbow = new THREE.Group();
    elbow.position.y = -upperArmLength;
    shoulderYaw.add(elbow);

    const elbowJointGeo = new THREE.SphereGeometry(0.032, 14, 12);
    const elbowJoint = new THREE.Mesh(elbowJointGeo, titaniumMat);
    elbow.add(elbowJoint);

    const forearmMat = ceramicMat.clone();
    const forearmGeo = new THREE.CylinderGeometry(0.026, 0.022, forearmLength, 14);
    const forearmMesh = new THREE.Mesh(forearmGeo, forearmMat);
    forearmMesh.position.y = -forearmLength * 0.5;
    forearmMesh.castShadow = shadows;
    elbow.add(forearmMesh);

    const wrist = new THREE.Group();
    wrist.position.y = -forearmLength;
    elbow.add(wrist);

    const handPadMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      roughness: 0.4,
      metalness: 0.35,
      emissive: 0x0f172a,
      emissiveIntensity: 0.35,
    });
    const handGeo = new THREE.SphereGeometry(handRadius, 16, 14);
    const handPadMesh = new THREE.Mesh(handGeo, handPadMat);
    handPadMesh.scale.set(0.85, 1.15, 0.7);
    handPadMesh.position.y = -handRadius * 0.55;
    wrist.add(handPadMesh);

    this.disposables.push(
      shoulderBallGeo,
      upperGeo,
      upperMat,
      elbowJointGeo,
      forearmGeo,
      forearmMat,
      handGeo,
      handPadMat,
    );
    this.proceduralRoot.add(shoulderPitch);

    return {
      shoulderPitch,
      shoulderRoll,
      shoulderYaw,
      elbow,
      wrist,
      upperMesh,
      forearmMesh,
      handPadMesh,
    };
  }

  private buildColliderGhosts(): void {
    const radii = [0.115, 0.14, 0.06, 0.06, 0.055, 0.055];
    for (let i = 0; i < TOUCH_DIM; i++) {
      const geo = new THREE.SphereGeometry(radii[i], 14, 10);
      const mat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        wireframe: true,
        transparent: true,
        opacity: 0.45,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.xb = {pointerEvents: 'none'};
      this.colliderGhostMeshes.push(mesh);
      this.colliderGhostsGroup.add(mesh);
      this.disposables.push(geo, mat);
    }
  }

  setColliderGhostsVisible(visible: boolean): void {
    this.colliderGhostsGroup.visible = visible;
  }

  getCalibrationReport(): VrmCalibrationReport {
    return this.calibrationReport;
  }

  /**
   * Loads a user-provided .VRM, .GLB, or .GLTF (+ optional companion .bin/textures)
   * directly from in-memory ArrayBuffers via GLTFLoader.parseAsync so no blob/network
   * fetch is required, calibrates/validates humanoid bones strictly as visualSkinOnly,
   * and binds arm/neck bones to the 12-DoF coupled physics state.
   */
  async loadLocalAvatarFile(
    fileInput: File | FileList | File[],
  ): Promise<{avatarName: string; calibration: VrmCalibrationReport}> {
    const fileList =
      fileInput instanceof File
        ? [fileInput]
        : Array.from(fileInput);
    const mainFile = pickPrimaryAvatarFile(fileList);
    if (!mainFile) {
      throw new Error('No .vrm, .glb, or .gltf file selected.');
    }

    const buffer = await mainFile.arrayBuffer();
    const missingUris = findMissingGltfExternalUris(
      buffer,
      fileList.map((f) => f.name),
    );
    if (missingUris.length > 0) {
      throw new Error(
        `GLTF references missing external asset (${missingUris[0]}). Export as self-contained .VRM/.GLB or select all .gltf + .bin/texture files together.`,
      );
    }

    const companionDataUrls = new Map<string, string>();
    for (const file of fileList) {
      if (file === mainFile) continue;
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(reader.error ?? new Error(`Failed reading ${file.name}`));
        reader.readAsDataURL(file);
      });
      companionDataUrls.set(normalizeAssetKey(file.name), dataUrl);
    }

    const manager = new THREE.LoadingManager();
    if (companionDataUrls.size > 0) {
      manager.setURLModifier((url) => {
        const key = normalizeAssetKey(url);
        return companionDataUrls.get(key) ?? url;
      });
    }

    const loader = new GLTFLoader(manager);
    const gltf = await loader.parseAsync(buffer, '');

    if (this.customAvatar) {
      this.remove(this.customAvatar.root);
    }

    const root = gltf.scene;
    root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(root);
    if (!box.isEmpty()) {
      const fit = computeAvatarFitTransform(
        {
          min: {x: box.min.x, y: box.min.y, z: box.min.z},
          max: {x: box.max.x, y: box.max.y, z: box.max.z},
        },
        VIVI_ANTHROPOMETRY.pedestalHeight,
      );
      root.scale.setScalar(fit.scale);
      root.position.set(fit.offset.x, fit.offset.y, fit.offset.z);
    } else {
      root.position.set(0, VIVI_ANTHROPOMETRY.pedestalHeight, 0);
    }

    const findBone = (candidates: string[]): THREE.Object3D | null => {
      for (const name of candidates) {
        const hit = root.getObjectByName(name);
        if (hit) return hit;
      }
      let fuzzy: THREE.Object3D | null = null;
      root.traverse((obj) => {
        if (fuzzy) return;
        const lower = obj.name.toLowerCase();
        if (candidates.some((c) => lower.includes(c.toLowerCase()))) {
          fuzzy = obj;
        }
      });
      return fuzzy;
    };

    const bones: CustomVrmBones = {
      root,
      neck: findBone(['J_Bip_C_Neck', 'neck', 'mixamorigNeck']),
      head: findBone(['J_Bip_C_Head', 'head', 'mixamorigHead']),
      leftUpperArm: findBone(['J_Bip_L_UpperArm', 'leftUpperArm', 'mixamorigLeftArm']),
      leftLowerArm: findBone(['J_Bip_L_LowerArm', 'leftLowerArm', 'mixamorigLeftForeArm']),
      leftHand: findBone(['J_Bip_L_Hand', 'leftHand', 'mixamorigLeftHand']),
      rightUpperArm: findBone(['J_Bip_R_UpperArm', 'rightUpperArm', 'mixamorigRightArm']),
      rightLowerArm: findBone(['J_Bip_R_LowerArm', 'rightLowerArm', 'mixamorigRightForeArm']),
      rightHand: findBone(['J_Bip_R_Hand', 'rightHand', 'mixamorigRightHand']),
    };

    root.updateMatrixWorld(true);
    const measureBone = (obj: THREE.Object3D | null): VrmBoneMeasurement => {
      if (!obj) return {present: false};
      const wp = new THREE.Vector3();
      obj.getWorldPosition(wp);
      return {present: true, worldPos: {x: wp.x, y: wp.y, z: wp.z}};
    };

    const calibration = inspectVrmHierarchyCalibration({
      avatarName: mainFile.name,
      bones: {
        neck: measureBone(bones.neck),
        head: measureBone(bones.head),
        leftUpperArm: measureBone(bones.leftUpperArm),
        leftLowerArm: measureBone(bones.leftLowerArm),
        leftHand: measureBone(bones.leftHand),
        rightUpperArm: measureBone(bones.rightUpperArm),
        rightLowerArm: measureBone(bones.rightLowerArm),
        rightHand: measureBone(bones.rightHand),
      },
    });
    this.calibrationReport = calibration;

    if (calibration.status === 'vrm_failed_invalid_hierarchy') {
      this.customAvatar = null;
      this.proceduralRoot.visible = true;
      return {avatarName: `${mainFile.name} (Invalid Hierarchy)`, calibration};
    }

    this.customAvatar = bones;
    this.add(root);
    this.proceduralRoot.visible = false;
    return {avatarName: mainFile.name, calibration};
  }

  revertToProceduralRig(): void {
    if (this.customAvatar) {
      this.remove(this.customAvatar.root);
      this.customAvatar = null;
    }
    this.calibrationReport = PROCEDURAL_VRM_CALIBRATION_REPORT;
    this.proceduralRoot.visible = true;
  }

  applyState(snapshot: EgoStateSnapshot, workspace: WorkspaceBroadcast): void {
    const q = snapshot.qpos;
    const t = snapshot.touch;

    // 1. Apply 12-DoF joint angles to procedural rig
    this.neckYawGroup.rotation.y = q[0] ?? 0;
    this.neckPitchGroup.rotation.x = q[1] ?? 0;

    this.leftArm.shoulderPitch.rotation.x = -(q[2] ?? 0);
    this.leftArm.shoulderRoll.rotation.z = -(q[3] ?? 0);
    this.leftArm.shoulderYaw.rotation.y = q[4] ?? 0;
    this.leftArm.elbow.rotation.x = -(q[5] ?? 0);
    this.leftArm.wrist.rotation.z = q[6] ?? 0;

    this.rightArm.shoulderPitch.rotation.x = -(q[7] ?? 0);
    this.rightArm.shoulderRoll.rotation.z = q[8] ?? 0;
    this.rightArm.shoulderYaw.rotation.y = -(q[9] ?? 0);
    this.rightArm.elbow.rotation.x = -(q[10] ?? 0);
    this.rightArm.wrist.rotation.z = -(q[11] ?? 0);

    // 2. Also drive bound VRM/GLB bones if a local avatar was loaded
    if (this.customAvatar) {
      if (this.customAvatar.neck) this.customAvatar.neck.rotation.set(q[1] ?? 0, q[0] ?? 0, 0);
      if (this.customAvatar.leftUpperArm) {
        this.customAvatar.leftUpperArm.rotation.set(-(q[2] ?? 0), q[4] ?? 0, 1.15 - (q[3] ?? 0));
      }
      if (this.customAvatar.leftLowerArm) {
        this.customAvatar.leftLowerArm.rotation.set(-(q[5] ?? 0), 0, 0);
      }
      if (this.customAvatar.leftHand) {
        this.customAvatar.leftHand.rotation.set(0, 0, q[6] ?? 0);
      }
      if (this.customAvatar.rightUpperArm) {
        this.customAvatar.rightUpperArm.rotation.set(-(q[7] ?? 0), -(q[9] ?? 0), -1.15 + (q[8] ?? 0));
      }
      if (this.customAvatar.rightLowerArm) {
        this.customAvatar.rightLowerArm.rotation.set(-(q[10] ?? 0), 0, 0);
      }
      if (this.customAvatar.rightHand) {
        this.customAvatar.rightHand.rotation.set(0, 0, -(q[11] ?? 0));
      }
    }

    // 3. Visual tactile emissive feedback (allocation-free)
    this.headVisorMat.emissive.copy(_emissiveBase).lerp(_touchColor, clamp(t[0] * 1.15, 0, 1));
    this.headVisorMat.emissiveIntensity = 0.4 + t[0] * 1.6;

    this.torsoPadMat.emissive.copy(_emissiveBase).lerp(_touchColor, clamp(t[1] * 1.15, 0, 1));
    this.torsoPadMat.emissiveIntensity = 0.35 + t[1] * 1.8;

    this.leftArm.handPadMesh.material.emissive
      .copy(_emissiveBase)
      .lerp(_touchColor, clamp(t[2] * 1.15, 0, 1));
    this.leftArm.handPadMesh.material.emissiveIntensity = 0.35 + t[2] * 2.0;

    this.rightArm.handPadMesh.material.emissive
      .copy(_emissiveBase)
      .lerp(_touchColor, clamp(t[3] * 1.15, 0, 1));
    this.rightArm.handPadMesh.material.emissiveIntensity = 0.35 + t[3] * 2.0;

    this.leftArm.forearmMesh.material.emissive
      .copy(_emissiveBase)
      .lerp(_activeJointColor, snapshot.activeJointIndex >= 2 && snapshot.activeJointIndex <= 6 ? 0.35 : 0)
      .lerp(_touchColor, clamp(t[4], 0, 1));

    this.rightArm.forearmMesh.material.emissive
      .copy(_emissiveBase)
      .lerp(_activeJointColor, snapshot.activeJointIndex >= 7 && snapshot.activeJointIndex <= 11 ? 0.35 : 0)
      .lerp(_touchColor, clamp(t[5], 0, 1));

    // 4. Halo workspace status color
    this.haloMat.color.setHex(_workspaceColors[workspace]);
    this.haloMat.emissive.setHex(_workspaceColors[workspace]);

    // 5. Update Rapier collider ghost positions in local rig coordinates if visible
    if (this.colliderGhostsGroup.visible) {
      const ox = this.position.x;
      const oy = this.position.y;
      const oz = this.position.z;
      this.colliderGhostMeshes[0].position.set(
        snapshot.headPos.x - ox,
        snapshot.headPos.y - oy,
        snapshot.headPos.z - oz,
      );
      this.colliderGhostMeshes[1].position.set(0, 1.07, 0);
      this.colliderGhostMeshes[2].position.set(
        snapshot.leftHandPos.x - ox,
        snapshot.leftHandPos.y - oy,
        snapshot.leftHandPos.z - oz,
      );
      this.colliderGhostMeshes[3].position.set(
        snapshot.rightHandPos.x - ox,
        snapshot.rightHandPos.y - oy,
        snapshot.rightHandPos.z - oz,
      );
      const lElb = snapshot.leftElbowPos;
      const rElb = snapshot.rightElbowPos;
      this.colliderGhostMeshes[4].position.set(
        lElb ? (lElb.x + snapshot.leftHandPos.x) * 0.5 - ox : (snapshot.leftHandPos.x - ox) * 0.72,
        lElb ? (lElb.y + snapshot.leftHandPos.y) * 0.5 - oy : (snapshot.leftHandPos.y - oy + 1.16) * 0.5,
        lElb ? (lElb.z + snapshot.leftHandPos.z) * 0.5 - oz : (snapshot.leftHandPos.z - oz) * 0.7,
      );
      this.colliderGhostMeshes[5].position.set(
        rElb ? (rElb.x + snapshot.rightHandPos.x) * 0.5 - ox : (snapshot.rightHandPos.x - ox) * 0.72,
        rElb ? (rElb.y + snapshot.rightHandPos.y) * 0.5 - oy : (snapshot.rightHandPos.y - oy + 1.16) * 0.5,
        rElb ? (rElb.z + snapshot.rightHandPos.z) * 0.5 - oz : (snapshot.rightHandPos.z - oz) * 0.7,
      );
      for (let i = 0; i < TOUCH_DIM; i++) {
        this.colliderGhostMeshes[i].material.color.setHex(t[i] > 0.15 ? 0xf97316 : 0x38bdf8);
      }
    }
  }

  dispose(): void {
    for (const item of this.disposables) {
      item.dispose();
    }
  }
}
