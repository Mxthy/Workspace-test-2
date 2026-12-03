import RAPIER from '@dimforge/rapier3d-simd-compat';
import {
  DOF_COUNT,
  EGO_VISION_COLS,
  EGO_VISION_DIM,
  EGO_VISION_ROWS,
  TOUCH_DIM,
  VIVI_ANTHROPOMETRY,
  VIVI_JOINTS,
  clamp,
  computeBoundedPdTorque,
  type ActionPipelineRecord,
  type DiagnosticTruth,
  type EgoStateSnapshot,
  type Vec3Tuple,
} from '../sim/viviContract.ts';
import type {
  DomainRandomizationConfig,
  EnvironmentStateSnapshot,
  PhysicsActionCommand,
  PhysicsBodyKinematicState,
} from './environmentInterface.ts';

const CONTROL_DT = 0.02; // 50 Hz
const SUBSTEPS = 4;
const SUBSTEP_DT = CONTROL_DT / SUBSTEPS; // 5 ms

// Collision groups packed as (memberships << 16) | filter
const GRP_CARRIER = 0x0001;
const GRP_TORSO_HEAD = 0x0002;
const GRP_UPPER_ARM = 0x0004;
const GRP_FOREARM_HAND = 0x0008;
const GRP_ORB = 0x0010;
const GRP_STATIC = 0x0020;

function packCollisionGroups(membership: number, filter: number): number {
  return ((membership & 0xffff) << 16) | (filter & 0xffff);
}

const GROUPS_CARRIER = packCollisionGroups(GRP_CARRIER, 0);
const GROUPS_TORSO_HEAD = packCollisionGroups(GRP_TORSO_HEAD, GRP_FOREARM_HAND | GRP_ORB);
const GROUPS_UPPER_ARM = packCollisionGroups(GRP_UPPER_ARM, GRP_ORB | GRP_STATIC);
const GROUPS_FOREARM_HAND = packCollisionGroups(
  GRP_FOREARM_HAND,
  GRP_TORSO_HEAD | GRP_ORB | GRP_STATIC,
);
const GROUPS_ORB = packCollisionGroups(
  GRP_ORB,
  GRP_TORSO_HEAD | GRP_UPPER_ARM | GRP_FOREARM_HAND | GRP_STATIC,
);
const GROUPS_STATIC = packCollisionGroups(
  GRP_STATIC,
  GRP_UPPER_ARM | GRP_FOREARM_HAND | GRP_ORB,
);

function rotateVecByQuat(
  v: readonly [number, number, number],
  q: {x: number; y: number; z: number; w: number},
): Vec3Tuple {
  const vx = v[0];
  const vy = v[1];
  const vz = v[2];
  const qx = q.x;
  const qy = q.y;
  const qz = q.z;
  const qw = q.w;

  const ix = qw * vx + qy * vz - qz * vy;
  const iy = qw * vy + qz * vx - qx * vz;
  const iz = qw * vz + qx * vy - qy * vx;
  const iw = -qx * vx - qy * vy - qz * vz;

  return {
    x: ix * qw + iw * -qx + iy * -qz - iz * -qy,
    y: iy * qw + iw * -qy + iz * -qx - ix * -qz,
    z: iz * qw + iw * -qz + ix * -qy - iy * -qx,
  };
}

function invRotateVecByQuat(
  v: readonly [number, number, number],
  q: {x: number; y: number; z: number; w: number},
): [number, number, number] {
  const res = rotateVecByQuat(v, {x: -q.x, y: -q.y, z: -q.z, w: q.w});
  return [res.x, res.y, res.z];
}

function extractSignedJointTwist(
  qParent: {x: number; y: number; z: number; w: number},
  qChild: {x: number; y: number; z: number; w: number},
  localAxis: readonly [number, number, number],
  rangeCenter: number,
): number {
  // q_rel = conj(qParent) * qChild
  const px = -qParent.x;
  const py = -qParent.y;
  const pz = -qParent.z;
  const pw = qParent.w;

  const rx = pw * qChild.x + px * qChild.w + py * qChild.z - pz * qChild.y;
  const ry = pw * qChild.y - px * qChild.z + py * qChild.w + pz * qChild.x;
  const rz = pw * qChild.z + px * qChild.y - py * qChild.x + pz * qChild.w;
  const rw = pw * qChild.w - px * qChild.x - py * qChild.y - pz * qChild.z;

  const proj = rx * localAxis[0] + ry * localAxis[1] + rz * localAxis[2];
  let angle = 2 * Math.atan2(proj, rw);
  while (angle - rangeCenter > Math.PI) angle -= 2 * Math.PI;
  while (angle - rangeCenter < -Math.PI) angle += 2 * Math.PI;
  return angle;
}

function axisAngleQuat(
  axis: readonly [number, number, number],
  angleRad: number,
): {x: number; y: number; z: number; w: number} {
  const half = angleRad * 0.5;
  const s = Math.sin(half);
  return {
    x: axis[0] * s,
    y: axis[1] * s,
    z: axis[2] * s,
    w: Math.cos(half),
  };
}

function mulQuat(
  a: {x: number; y: number; z: number; w: number},
  b: {x: number; y: number; z: number; w: number},
): {x: number; y: number; z: number; w: number} {
  return {
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  };
}

interface JointChainNode {
  jointIndex: number;
  parentBody: RAPIER.RigidBody;
  childBody: RAPIER.RigidBody;
  joint: RAPIER.RevoluteImpulseJoint;
  localAxis: readonly [number, number, number];
  rangeCenter: number;
}

let rapierInitialized = false;

export async function ensureRapierInitialized(): Promise<void> {
  if (!rapierInitialized && typeof RAPIER.init === 'function') {
    await RAPIER.init();
    rapierInitialized = true;
  } else {
    rapierInitialized = true;
  }
}

/**
 * True physically-coupled 12-DoF articulated upper-body Rapier3D simulation.
 * Every moving limb, carrier, and head is a dynamic rigid body coupled via
 * RevoluteImpulseJoint with physical limits, equal-opposite reaction torques,
 * real contact manifolds, and 8x4 head-ego depth raycasts.
 */
export class CoupledRapierUpperBody {
  private world!: RAPIER.World;
  private eventQueue!: RAPIER.EventQueue;

  private readonly bodies = new Map<string, RAPIER.RigidBody>();
  private readonly dynamicBodies: RAPIER.RigidBody[] = [];
  private readonly joints: JointChainNode[] = [];
  private readonly touchColliders: RAPIER.Collider[] = [];
  private readonly colliderToZone = new Map<number, number>();
  private headCollider!: RAPIER.Collider;
  private orbBody!: RAPIER.RigidBody;
  private orbCollider!: RAPIER.Collider;
  private readonly qSubScratch = new Array<number>(DOF_COUNT).fill(0);
  private readonly vSubScratch = new Array<number>(DOF_COUNT).fill(0);
  private readonly stepTorqueScratch = new Array<number>(DOF_COUNT).fill(0);

  private rigOrigin: Vec3Tuple = {x: 0, y: 0, z: -1.35};
  private domainConfig: DomainRandomizationConfig;
  private simTimeSec = 0;
  private stepCount = 0;
  private orbGrabbed = false;
  private orbTargetPos: Vec3Tuple = {x: -0.36, y: 1.14, z: -1.04};
  private audioCuePos: Vec3Tuple | null = null;
  private audioCueEnergy = 0;

  private readonly externalTorque = new Array<number>(DOF_COUNT).fill(0);
  private readonly touchSmoothed = new Array<number>(TOUCH_DIM).fill(0);
  private readonly diagnosticTouchPulse = new Array<number>(TOUCH_DIM).fill(0);
  private readonly lastAppliedAction = new Array<number>(DOF_COUNT).fill(0);
  private readonly prevQvel = new Array<number>(DOF_COUNT).fill(0);
  private readonly cachedEgoVision = new Array<number>(EGO_VISION_DIM).fill(0);
  private disableVisionRaycasts = false;

  constructor(domainConfig: DomainRandomizationConfig) {
    this.domainConfig = {...domainConfig};
  }

  build(
    rigOrigin: Vec3Tuple,
    initialQpos?: readonly number[],
    orbPos?: Vec3Tuple,
    domainConfig?: DomainRandomizationConfig,
    disableVisionRaycasts = false,
  ): void {
    this.rigOrigin = {...rigOrigin};
    if (domainConfig) {
      this.domainConfig = {...domainConfig};
    }
    this.disableVisionRaycasts = disableVisionRaycasts;
    this.cachedEgoVision.fill(0);
    this.simTimeSec = 0;
    this.stepCount = 0;
    this.orbGrabbed = false;
    this.orbTargetPos = orbPos ? {...orbPos} : {x: -0.36, y: 1.14, z: -1.04};
    this.audioCuePos = null;
    this.audioCueEnergy = 0;
    this.externalTorque.fill(0);
    this.touchSmoothed.fill(0);
    this.diagnosticTouchPulse.fill(0);
    this.lastAppliedAction.fill(0);
    this.prevQvel.fill(0);

    this.bodies.clear();
    this.dynamicBodies.length = 0;
    this.joints.length = 0;
    this.touchColliders.length = 0;
    this.colliderToZone.clear();

    this.world = new RAPIER.World({x: 0, y: this.domainConfig.gravityY, z: 0});
    this.world.integrationParameters.dt = SUBSTEP_DT;
    this.world.integrationParameters.numSolverIterations = 14;
    this.world.integrationParameters.numInternalPgsIterations = 2;
    this.eventQueue = new RAPIER.EventQueue(true);

    const {massScale, dampingScale, orbMassScale} = this.domainConfig;
    const ox = this.rigOrigin.x;
    const oy = this.rigOrigin.y;
    const oz = this.rigOrigin.z;
    const qInit = initialQpos ?? VIVI_JOINTS.map((j) => j.homeRad);

    // 1. Static environment: floor, rig pedestal, orb stand
    const floorBody = this.world.createRigidBody(
      RAPIER.RigidBodyDesc.fixed().setTranslation(0, -0.05, 0),
    );
    this.world.createCollider(
      RAPIER.ColliderDesc.cuboid(5, 0.05, 5)
        .setFriction(0.85)
        .setCollisionGroups(GROUPS_STATIC),
      floorBody,
    );

    const pedestalBody = this.world.createRigidBody(
      RAPIER.RigidBodyDesc.fixed().setTranslation(
        ox,
        oy + VIVI_ANTHROPOMETRY.pedestalHeight * 0.5,
        oz,
      ),
    );
    this.world.createCollider(
      RAPIER.ColliderDesc.cylinder(VIVI_ANTHROPOMETRY.pedestalHeight * 0.5, 0.34)
        .setFriction(0.75)
        .setCollisionGroups(GROUPS_STATIC),
      pedestalBody,
    );

    const orbStandBody = this.world.createRigidBody(
      RAPIER.RigidBodyDesc.fixed().setTranslation(-0.36, 0.52, -1.04),
    );
    this.world.createCollider(
      RAPIER.ColliderDesc.cylinder(0.52, 0.14)
        .setFriction(0.8)
        .setCollisionGroups(GROUPS_STATIC),
      orbStandBody,
    );

    // 2. Fixed Torso root
    const torsoCenterY = oy + VIVI_ANTHROPOMETRY.torsoCenterY;
    const torsoBody = this.world.createRigidBody(
      RAPIER.RigidBodyDesc.fixed().setTranslation(ox, torsoCenterY, oz),
    );
    const torsoCollider = this.world.createCollider(
      RAPIER.ColliderDesc.cuboid(0.122, 0.21, 0.105)
        .setCollisionGroups(GROUPS_TORSO_HEAD)
        .setActiveEvents(
          RAPIER.ActiveEvents.COLLISION_EVENTS | RAPIER.ActiveEvents.CONTACT_FORCE_EVENTS,
        )
        .setRestitution(0.25),
      torsoBody,
    );
    this.bodies.set('torso', torsoBody);

    // Pre-compute initial world pose along the tree so joints start completely stress-free
    const linDamp = 1.1 * dampingScale;
    const angDamp = 0.52 * dampingScale;

    const createDynamicSphereBody = (
      id: string,
      pos: Vec3Tuple,
      rot: {x: number; y: number; z: number; w: number},
      radius: number,
      targetMass: number,
      collisionGroups: number,
      trackForceEvents: boolean,
    ): {body: RAPIER.RigidBody; collider: RAPIER.Collider} => {
      const vol = (4 / 3) * Math.PI * radius * radius * radius;
      const density = Math.max(0.05, (targetMass * massScale) / vol);
      const body = this.world.createRigidBody(
        RAPIER.RigidBodyDesc.dynamic()
          .setTranslation(pos.x, pos.y, pos.z)
          .setRotation(rot)
          .setLinearDamping(linDamp)
          .setAngularDamping(angDamp)
          .setCanSleep(false),
      );
      const colDesc = RAPIER.ColliderDesc.ball(radius)
        .setDensity(density)
        .setRestitution(0.25)
        .setFriction(0.55)
        .setCollisionGroups(collisionGroups);
      if (trackForceEvents) {
        colDesc.setActiveEvents(
          RAPIER.ActiveEvents.COLLISION_EVENTS | RAPIER.ActiveEvents.CONTACT_FORCE_EVENTS,
        );
      }
      const collider = this.world.createCollider(colDesc, body);
      this.bodies.set(id, body);
      this.dynamicBodies.push(body);
      return {body, collider};
    };

    const createDynamicCapsuleBody = (
      id: string,
      pos: Vec3Tuple,
      rot: {x: number; y: number; z: number; w: number},
      halfHeight: number,
      radius: number,
      targetMass: number,
      collisionGroups: number,
      trackForceEvents: boolean,
    ): {body: RAPIER.RigidBody; collider: RAPIER.Collider} => {
      const vol =
        Math.PI * radius * radius * (2 * halfHeight) +
        (4 / 3) * Math.PI * radius * radius * radius;
      const density = Math.max(0.05, (targetMass * massScale) / vol);
      const body = this.world.createRigidBody(
        RAPIER.RigidBodyDesc.dynamic()
          .setTranslation(pos.x, pos.y, pos.z)
          .setRotation(rot)
          .setLinearDamping(linDamp)
          .setAngularDamping(angDamp)
          .setCanSleep(false),
      );
      const colDesc = RAPIER.ColliderDesc.capsule(halfHeight, radius)
        .setDensity(density)
        .setRestitution(0.25)
        .setFriction(0.55)
        .setCollisionGroups(collisionGroups);
      if (trackForceEvents) {
        colDesc.setActiveEvents(
          RAPIER.ActiveEvents.COLLISION_EVENTS | RAPIER.ActiveEvents.CONTACT_FORCE_EVENTS,
        );
      }
      const collider = this.world.createCollider(colDesc, body);
      this.bodies.set(id, body);
      this.dynamicBodies.push(body);
      return {body, collider};
    };

    const addRevolute = (
      jointIndex: number,
      parentBody: RAPIER.RigidBody,
      childBody: RAPIER.RigidBody,
      anchor1: Vec3Tuple,
      anchor2: Vec3Tuple,
    ): void => {
      const spec = VIVI_JOINTS[jointIndex];
      const axis = {x: spec.localAxis[0], y: spec.localAxis[1], z: spec.localAxis[2]};
      const jData = RAPIER.JointData.revolute(anchor1, anchor2, axis);
      const joint = this.world.createImpulseJoint(
        jData,
        parentBody,
        childBody,
        true,
      ) as RAPIER.RevoluteImpulseJoint;
      joint.setContactsEnabled(false);
      joint.setLimits(spec.minRad, spec.maxRad);
      this.joints[jointIndex] = {
        jointIndex,
        parentBody,
        childBody,
        joint,
        localAxis: spec.localAxis,
        rangeCenter: 0.5 * (spec.minRad + spec.maxRad),
      };
    };

    // 3. Neck + Head sub-chain
    const neckPivotWorld: Vec3Tuple = {
      x: ox,
      y: oy + VIVI_ANTHROPOMETRY.shoulderY + 0.03,
      z: oz,
    };
    const q0 = clamp(qInit[0] ?? 0, VIVI_JOINTS[0].minRad, VIVI_JOINTS[0].maxRad);
    const q1 = clamp(qInit[1] ?? 0, VIVI_JOINTS[1].minRad, VIVI_JOINTS[1].maxRad);
    const rotNeckYaw = axisAngleQuat(VIVI_JOINTS[0].localAxis, q0);
    const rotHead = mulQuat(rotNeckYaw, axisAngleQuat(VIVI_JOINTS[1].localAxis, q1));

    const neckBody = createDynamicSphereBody(
      'neck_carrier',
      neckPivotWorld,
      rotNeckYaw,
      0.052,
      0.24,
      GROUPS_CARRIER,
      false,
    );
    addRevolute(0, torsoBody, neckBody.body, {x: 0, y: neckPivotWorld.y - torsoCenterY, z: 0}, {x: 0, y: 0, z: 0});

    const headPivotOffsetWorld = rotateVecByQuat([0, VIVI_ANTHROPOMETRY.neckLength, 0], rotNeckYaw);
    const headPivotWorld: Vec3Tuple = {
      x: neckPivotWorld.x + headPivotOffsetWorld.x,
      y: neckPivotWorld.y + headPivotOffsetWorld.y,
      z: neckPivotWorld.z + headPivotOffsetWorld.z,
    };
    const headComOffsetWorld = rotateVecByQuat([0, 0.095, 0], rotHead);
    const headBody = createDynamicSphereBody(
      'head',
      {
        x: headPivotWorld.x + headComOffsetWorld.x,
        y: headPivotWorld.y + headComOffsetWorld.y,
        z: headPivotWorld.z + headComOffsetWorld.z,
      },
      rotHead,
      VIVI_ANTHROPOMETRY.headRadius,
      VIVI_JOINTS[1].provisionalMassKg,
      GROUPS_TORSO_HEAD,
      true,
    );
    this.headCollider = headBody.collider;
    addRevolute(
      1,
      neckBody.body,
      headBody.body,
      {x: 0, y: VIVI_ANTHROPOMETRY.neckLength, z: 0},
      {x: 0, y: -0.095, z: 0},
    );

    // 4. Left & Right 5-DoF Arm chains
    const buildArmChain = (
      side: 'l' | 'r',
      sideSign: -1 | 1,
      baseIdx: number,
    ): {forearmCol: RAPIER.Collider; handCol: RAPIER.Collider} => {
      const shoulderOffset: Vec3Tuple = {
        x: sideSign * VIVI_ANTHROPOMETRY.shoulderHalfWidth,
        y: oy + VIVI_ANTHROPOMETRY.shoulderY - torsoCenterY,
        z: 0,
      };
      const shoulderWorld: Vec3Tuple = {
        x: ox + shoulderOffset.x,
        y: oy + VIVI_ANTHROPOMETRY.shoulderY,
        z: oz,
      };

      const qa = clamp(
        qInit[baseIdx] ?? VIVI_JOINTS[baseIdx].homeRad,
        VIVI_JOINTS[baseIdx].minRad,
        VIVI_JOINTS[baseIdx].maxRad,
      );
      const qb = clamp(
        qInit[baseIdx + 1] ?? VIVI_JOINTS[baseIdx + 1].homeRad,
        VIVI_JOINTS[baseIdx + 1].minRad,
        VIVI_JOINTS[baseIdx + 1].maxRad,
      );
      const qc = clamp(
        qInit[baseIdx + 2] ?? VIVI_JOINTS[baseIdx + 2].homeRad,
        VIVI_JOINTS[baseIdx + 2].minRad,
        VIVI_JOINTS[baseIdx + 2].maxRad,
      );
      const qd = clamp(
        qInit[baseIdx + 3] ?? VIVI_JOINTS[baseIdx + 3].homeRad,
        VIVI_JOINTS[baseIdx + 3].minRad,
        VIVI_JOINTS[baseIdx + 3].maxRad,
      );
      const qe = clamp(
        qInit[baseIdx + 4] ?? VIVI_JOINTS[baseIdx + 4].homeRad,
        VIVI_JOINTS[baseIdx + 4].minRad,
        VIVI_JOINTS[baseIdx + 4].maxRad,
      );

      const rPitch = axisAngleQuat(VIVI_JOINTS[baseIdx].localAxis, qa);
      const rRoll = mulQuat(rPitch, axisAngleQuat(VIVI_JOINTS[baseIdx + 1].localAxis, qb));
      const rYaw = mulQuat(rRoll, axisAngleQuat(VIVI_JOINTS[baseIdx + 2].localAxis, qc));
      const rElbow = mulQuat(rYaw, axisAngleQuat(VIVI_JOINTS[baseIdx + 3].localAxis, qd));
      const rHand = mulQuat(rElbow, axisAngleQuat(VIVI_JOINTS[baseIdx + 4].localAxis, qe));

      const pitchCarrier = createDynamicSphereBody(
        `${side}_pitch_carrier`,
        shoulderWorld,
        rPitch,
        0.072,
        0.36,
        GROUPS_CARRIER,
        false,
      );
      addRevolute(baseIdx, torsoBody, pitchCarrier.body, shoulderOffset, {x: 0, y: 0, z: 0});

      const rollCarrier = createDynamicSphereBody(
        `${side}_roll_carrier`,
        shoulderWorld,
        rRoll,
        0.072,
        0.36,
        GROUPS_CARRIER,
        false,
      );
      addRevolute(baseIdx + 1, pitchCarrier.body, rollCarrier.body, {x: 0, y: 0, z: 0}, {x: 0, y: 0, z: 0});

      const lu = VIVI_ANTHROPOMETRY.upperArmLength;
      const upperArmHalfOffset = rotateVecByQuat([0, -lu * 0.5, 0], rYaw);
      const upperArmPos: Vec3Tuple = {
        x: shoulderWorld.x + upperArmHalfOffset.x,
        y: shoulderWorld.y + upperArmHalfOffset.y,
        z: shoulderWorld.z + upperArmHalfOffset.z,
      };
      const upperArm = createDynamicCapsuleBody(
        `${side}_upper_arm`,
        upperArmPos,
        rYaw,
        0.063,
        0.042,
        VIVI_JOINTS[baseIdx + 2].provisionalMassKg,
        GROUPS_UPPER_ARM,
        false,
      );
      addRevolute(
        baseIdx + 2,
        rollCarrier.body,
        upperArm.body,
        {x: 0, y: 0, z: 0},
        {x: 0, y: lu * 0.5, z: 0},
      );

      const elbowOffsetFromShoulder = rotateVecByQuat([0, -lu, 0], rYaw);
      const elbowWorld: Vec3Tuple = {
        x: shoulderWorld.x + elbowOffsetFromShoulder.x,
        y: shoulderWorld.y + elbowOffsetFromShoulder.y,
        z: shoulderWorld.z + elbowOffsetFromShoulder.z,
      };
      const lf = VIVI_ANTHROPOMETRY.forearmLength;
      const forearmHalfOffset = rotateVecByQuat([0, -lf * 0.5, 0], rElbow);
      const forearmPos: Vec3Tuple = {
        x: elbowWorld.x + forearmHalfOffset.x,
        y: elbowWorld.y + forearmHalfOffset.y,
        z: elbowWorld.z + forearmHalfOffset.z,
      };
      const forearm = createDynamicCapsuleBody(
        `${side}_forearm`,
        forearmPos,
        rElbow,
        0.064,
        0.035,
        VIVI_JOINTS[baseIdx + 3].provisionalMassKg,
        GROUPS_FOREARM_HAND,
        true,
      );
      addRevolute(
        baseIdx + 3,
        upperArm.body,
        forearm.body,
        {x: 0, y: -lu * 0.5, z: 0},
        {x: 0, y: lf * 0.5, z: 0},
      );

      const wristOffsetFromElbow = rotateVecByQuat([0, -lf, 0], rElbow);
      const wristWorld: Vec3Tuple = {
        x: elbowWorld.x + wristOffsetFromElbow.x,
        y: elbowWorld.y + wristOffsetFromElbow.y,
        z: elbowWorld.z + wristOffsetFromElbow.z,
      };
      const handComDrop = 0.032;
      const handComOffset = rotateVecByQuat([0, -handComDrop, 0], rHand);
      const hand = createDynamicSphereBody(
        `${side}_hand`,
        {
          x: wristWorld.x + handComOffset.x,
          y: wristWorld.y + handComOffset.y,
          z: wristWorld.z + handComOffset.z,
        },
        rHand,
        0.046,
        VIVI_JOINTS[baseIdx + 4].provisionalMassKg,
        GROUPS_FOREARM_HAND,
        true,
      );
      addRevolute(
        baseIdx + 4,
        forearm.body,
        hand.body,
        {x: 0, y: -lf * 0.5, z: 0},
        {x: 0, y: handComDrop, z: 0},
      );

      return {forearmCol: forearm.collider, handCol: hand.collider};
    };

    const leftCols = buildArmChain('l', -1, 2);
    const rightCols = buildArmChain('r', 1, 7);

    // Map touch zones 0..5 -> real body colliders:
    // 0: head, 1: torso, 2: l_hand, 3: r_hand, 4: l_arm, 5: r_arm
    const cols: RAPIER.Collider[] = [
      headBody.collider,
      torsoCollider,
      leftCols.handCol,
      rightCols.handCol,
      leftCols.forearmCol,
      rightCols.forearmCol,
    ];
    for (let z = 0; z < TOUCH_DIM; z++) {
      this.touchColliders[z] = cols[z];
      this.colliderToZone.set(cols[z].handle, z);
    }

    // 5. Dynamic Tactile Stimulus Orb
    this.orbBody = this.world.createRigidBody(
      RAPIER.RigidBodyDesc.dynamic()
        .setTranslation(this.orbTargetPos.x, this.orbTargetPos.y, this.orbTargetPos.z)
        .setLinearDamping(1.6 * dampingScale)
        .setAngularDamping(1.3 * dampingScale)
        .setCcdEnabled(true)
        .setCanSleep(false),
    );
    this.orbCollider = this.world.createCollider(
      RAPIER.ColliderDesc.ball(0.068)
        .setDensity(1.4 * orbMassScale)
        .setRestitution(0.42)
        .setFriction(0.6)
        .setCollisionGroups(GROUPS_ORB)
        .setActiveEvents(
          RAPIER.ActiveEvents.COLLISION_EVENTS | RAPIER.ActiveEvents.CONTACT_FORCE_EVENTS,
        ),
      this.orbBody,
    );
    this.bodies.set('stimulus_orb', this.orbBody);
    this.dynamicBodies.push(this.orbBody);

    // Initialize prevQvel cleanly
    this.readJointStates(undefined, this.prevQvel);
  }

  canRepose(rigOrigin: Vec3Tuple, domainConfig: DomainRandomizationConfig): boolean {
    return (
      Boolean(this.world) &&
      this.bodies.size >= 16 &&
      this.rigOrigin.x === rigOrigin.x &&
      this.rigOrigin.y === rigOrigin.y &&
      this.rigOrigin.z === rigOrigin.z &&
      this.domainConfig.massScale === domainConfig.massScale &&
      this.domainConfig.dampingScale === domainConfig.dampingScale &&
      this.domainConfig.actuatorStrengthScale === domainConfig.actuatorStrengthScale &&
      this.domainConfig.gravityY === domainConfig.gravityY &&
      this.domainConfig.orbMassScale === domainConfig.orbMassScale
    );
  }

  reposeInPlace(
    initialQpos?: readonly number[],
    orbPos?: Vec3Tuple,
    disableVisionRaycasts = false,
  ): void {
    this.disableVisionRaycasts = disableVisionRaycasts;
    this.cachedEgoVision.fill(0);
    this.simTimeSec = 0;
    this.stepCount = 0;
    this.orbGrabbed = false;
    this.orbTargetPos = orbPos ? {...orbPos} : {x: -0.36, y: 1.14, z: -1.04};
    this.audioCuePos = null;
    this.audioCueEnergy = 0;
    this.externalTorque.fill(0);
    this.touchSmoothed.fill(0);
    this.diagnosticTouchPulse.fill(0);
    this.lastAppliedAction.fill(0);
    this.prevQvel.fill(0);
    this.eventQueue.clear();

    const ox = this.rigOrigin.x;
    const oy = this.rigOrigin.y;
    const oz = this.rigOrigin.z;
    const qInit = initialQpos ?? VIVI_JOINTS.map((j) => j.homeRad);

    const setBodyPose = (
      id: string,
      pos: Vec3Tuple,
      rot: {x: number; y: number; z: number; w: number},
    ): void => {
      const b = this.bodies.get(id);
      if (!b) return;
      b.setTranslation(pos, true);
      b.setRotation(rot, true);
      if (b.isDynamic()) {
        b.setLinvel({x: 0, y: 0, z: 0}, true);
        b.setAngvel({x: 0, y: 0, z: 0}, true);
        b.resetTorques(true);
        b.resetForces(true);
      }
    };

    const q0 = clamp(qInit[0] ?? 0, VIVI_JOINTS[0].minRad, VIVI_JOINTS[0].maxRad);
    const q1 = clamp(qInit[1] ?? 0, VIVI_JOINTS[1].minRad, VIVI_JOINTS[1].maxRad);
    const rotNeckYaw = axisAngleQuat(VIVI_JOINTS[0].localAxis, q0);
    const rotHead = mulQuat(rotNeckYaw, axisAngleQuat(VIVI_JOINTS[1].localAxis, q1));
    const neckPivotWorld: Vec3Tuple = {x: ox, y: oy + VIVI_ANTHROPOMETRY.shoulderY + 0.03, z: oz};
    setBodyPose('neck_carrier', neckPivotWorld, rotNeckYaw);

    const headPivotOff = rotateVecByQuat([0, VIVI_ANTHROPOMETRY.neckLength, 0], rotNeckYaw);
    const headComOff = rotateVecByQuat([0, 0.095, 0], rotHead);
    setBodyPose(
      'head',
      {
        x: neckPivotWorld.x + headPivotOff.x + headComOff.x,
        y: neckPivotWorld.y + headPivotOff.y + headComOff.y,
        z: neckPivotWorld.z + headPivotOff.z + headComOff.z,
      },
      rotHead,
    );

    const reposeArm = (side: 'l' | 'r', sideSign: -1 | 1, baseIdx: number): void => {
      const shoulderWorld: Vec3Tuple = {
        x: ox + sideSign * VIVI_ANTHROPOMETRY.shoulderHalfWidth,
        y: oy + VIVI_ANTHROPOMETRY.shoulderY,
        z: oz,
      };
      const qa = clamp(qInit[baseIdx] ?? VIVI_JOINTS[baseIdx].homeRad, VIVI_JOINTS[baseIdx].minRad, VIVI_JOINTS[baseIdx].maxRad);
      const qb = clamp(qInit[baseIdx + 1] ?? VIVI_JOINTS[baseIdx + 1].homeRad, VIVI_JOINTS[baseIdx + 1].minRad, VIVI_JOINTS[baseIdx + 1].maxRad);
      const qc = clamp(qInit[baseIdx + 2] ?? VIVI_JOINTS[baseIdx + 2].homeRad, VIVI_JOINTS[baseIdx + 2].minRad, VIVI_JOINTS[baseIdx + 2].maxRad);
      const qd = clamp(qInit[baseIdx + 3] ?? VIVI_JOINTS[baseIdx + 3].homeRad, VIVI_JOINTS[baseIdx + 3].minRad, VIVI_JOINTS[baseIdx + 3].maxRad);
      const qe = clamp(qInit[baseIdx + 4] ?? VIVI_JOINTS[baseIdx + 4].homeRad, VIVI_JOINTS[baseIdx + 4].minRad, VIVI_JOINTS[baseIdx + 4].maxRad);

      const rPitch = axisAngleQuat(VIVI_JOINTS[baseIdx].localAxis, qa);
      const rRoll = mulQuat(rPitch, axisAngleQuat(VIVI_JOINTS[baseIdx + 1].localAxis, qb));
      const rYaw = mulQuat(rRoll, axisAngleQuat(VIVI_JOINTS[baseIdx + 2].localAxis, qc));
      const rElbow = mulQuat(rYaw, axisAngleQuat(VIVI_JOINTS[baseIdx + 3].localAxis, qd));
      const rHand = mulQuat(rElbow, axisAngleQuat(VIVI_JOINTS[baseIdx + 4].localAxis, qe));

      setBodyPose(`${side}_pitch_carrier`, shoulderWorld, rPitch);
      setBodyPose(`${side}_roll_carrier`, shoulderWorld, rRoll);

      const lu = VIVI_ANTHROPOMETRY.upperArmLength;
      const uHalf = rotateVecByQuat([0, -lu * 0.5, 0], rYaw);
      setBodyPose(
        `${side}_upper_arm`,
        {x: shoulderWorld.x + uHalf.x, y: shoulderWorld.y + uHalf.y, z: shoulderWorld.z + uHalf.z},
        rYaw,
      );

      const eOff = rotateVecByQuat([0, -lu, 0], rYaw);
      const elbowWorld = {x: shoulderWorld.x + eOff.x, y: shoulderWorld.y + eOff.y, z: shoulderWorld.z + eOff.z};
      const lf = VIVI_ANTHROPOMETRY.forearmLength;
      const fHalf = rotateVecByQuat([0, -lf * 0.5, 0], rElbow);
      setBodyPose(
        `${side}_forearm`,
        {x: elbowWorld.x + fHalf.x, y: elbowWorld.y + fHalf.y, z: elbowWorld.z + fHalf.z},
        rElbow,
      );

      const wOff = rotateVecByQuat([0, -lf, 0], rElbow);
      const hCom = rotateVecByQuat([0, -0.032, 0], rHand);
      setBodyPose(
        `${side}_hand`,
        {
          x: elbowWorld.x + wOff.x + hCom.x,
          y: elbowWorld.y + wOff.y + hCom.y,
          z: elbowWorld.z + wOff.z + hCom.z,
        },
        rHand,
      );
    };

    reposeArm('l', -1, 2);
    reposeArm('r', 1, 7);
    setBodyPose('stimulus_orb', this.orbTargetPos, {x: 0, y: 0, z: 0, w: 1});
    this.readJointStates(undefined, this.prevQvel);
  }

  readJointStates(outQpos?: number[], outQvel?: number[]): {qpos: number[]; qvel: number[]} {
    const qpos = outQpos ?? new Array<number>(DOF_COUNT).fill(0);
    const qvel = outQvel ?? new Array<number>(DOF_COUNT).fill(0);

    for (let i = 0; i < DOF_COUNT; i++) {
      const node = this.joints[i];
      const qParent = node.parentBody.rotation();
      const qChild = node.childBody.rotation();
      qpos[i] = extractSignedJointTwist(qParent, qChild, node.localAxis, node.rangeCenter);

      const wParent = node.parentBody.angvel();
      const wChild = node.childBody.angvel();
      const dwx = wChild.x - wParent.x;
      const dwy = wChild.y - wParent.y;
      const dwz = wChild.z - wParent.z;
      const uWorld = rotateVecByQuat(node.localAxis, qParent);
      qvel[i] = dwx * uWorld.x + dwy * uWorld.y + dwz * uWorld.z;
    }
    return {qpos, qvel};
  }

  private sampleHeadEgoVision(): number[] {
    const headBody = this.bodies.get('head');
    if (!headBody) return new Array<number>(EGO_VISION_DIM).fill(0);

    const headPos = headBody.translation();
    const headRot = headBody.rotation();
    const maxRange = 3.6;
    const out = new Array<number>(EGO_VISION_DIM);

    // Start ray slightly in front of head sphere surface to avoid self-hitting headCollider
    const localOrigin: readonly [number, number, number] = [0, 0.015, 0.12];
    const originOffset = rotateVecByQuat(localOrigin, headRot);
    const rayOrigin = {
      x: headPos.x + originOffset.x,
      y: headPos.y + originOffset.y,
      z: headPos.z + originOffset.z,
    };

    let idx = 0;
    for (let row = 0; row < EGO_VISION_ROWS; row++) {
      const pitchDeg = -50 + (row / (EGO_VISION_ROWS - 1)) * 65; // [-50°, +15°]
      const pitchRad = (pitchDeg * Math.PI) / 180;
      const cosP = Math.cos(pitchRad);
      const sinP = Math.sin(pitchRad);

      for (let col = 0; col < EGO_VISION_COLS; col++) {
        const yawDeg = -56 + (col / (EGO_VISION_COLS - 1)) * 112; // [-56°, +56°]
        const yawRad = (yawDeg * Math.PI) / 180;
        const localDir: readonly [number, number, number] = [
          Math.sin(yawRad) * cosP,
          sinP,
          Math.cos(yawRad) * cosP,
        ];
        const worldDir = rotateVecByQuat(localDir, headRot);
        const ray = new RAPIER.Ray(rayOrigin, worldDir);
        const hit = this.world.castRay(
          ray,
          maxRange,
          true,
          undefined,
          undefined,
          this.headCollider,
        );
        out[idx++] = hit ? clamp(1.0 - hit.timeOfImpact / maxRange, 0, 1) : 0;
      }
    }
    return out;
  }

  step(command: PhysicsActionCommand): {
    snapshot: EgoStateSnapshot;
    actionRecord: ActionPipelineRecord;
    diagnosticTruth: DiagnosticTruth;
  } {
    const startMs = performance.now();

    // Decay external impulse & audio energy
    for (let i = 0; i < DOF_COUNT; i++) {
      this.externalTorque[i] *= 0.85;
    }
    this.audioCueEnergy = Math.max(0, this.audioCueEnergy - CONTROL_DT * 0.45);
    for (let z = 0; z < TOUCH_DIM; z++) {
      this.diagnosticTouchPulse[z] *= 0.78;
      if (this.diagnosticTouchPulse[z] < 0.01) this.diagnosticTouchPulse[z] = 0;
    }

    const gainScale = command.gainScale ?? 1.0;
    const actuatorScale = this.domainConfig.actuatorStrengthScale;

    const requestedAction = new Array<number>(DOF_COUNT).fill(0);
    const maskedAction = new Array<number>(DOF_COUNT).fill(0);
    const appliedTorqueNm = new Array<number>(DOF_COUNT).fill(0);
    const appliedActionNorm = new Array<number>(DOF_COUNT).fill(0);

    for (let i = 0; i < DOF_COUNT; i++) {
      const spec = VIVI_JOINTS[i];
      const req = command.values[i] ?? (command.commandMode === 'position_rad' ? spec.homeRad : 0);
      requestedAction[i] = req;
      const enabled = command.activeJointMask ? Boolean(command.activeJointMask[i]) : true;
      if (!enabled) {
        maskedAction[i] = 0;
      } else if (command.commandMode === 'torque_norm') {
        maskedAction[i] = clamp(req, -1, 1);
      } else {
        maskedAction[i] = clamp(req, spec.minRad, spec.maxRad);
      }
    }

    // Grabbed orb spring tracking
    if (this.orbGrabbed) {
      const orbNow = this.orbBody.translation();
      this.orbBody.setLinvel(
        {
          x: clamp((this.orbTargetPos.x - orbNow.x) * 18, -5, 5),
          y: clamp((this.orbTargetPos.y - orbNow.y) * 18, -5, 5),
          z: clamp((this.orbTargetPos.z - orbNow.z) * 18, -5, 5),
        },
        true,
      );
    }

    // Sub-stepped coupled Rapier dynamics with 5ms PD/damping + Actio=Reactio torque pairs
    const instantTouchReal = new Array<number>(TOUCH_DIM).fill(0);
    let rawContactImpulseNm = 0;
    const qSub = this.qSubScratch;
    const vSub = this.vSubScratch;
    const stepTorque = this.stepTorqueScratch;

    for (let s = 0; s < SUBSTEPS; s++) {
      this.readJointStates(qSub, vSub);

      for (let b = 0; b < this.dynamicBodies.length; b++) {
        this.dynamicBodies[b].resetTorques(true);
      }

      for (let i = 0; i < DOF_COUNT; i++) {
        const spec = VIVI_JOINTS[i];
        const enabled = command.activeJointMask ? Boolean(command.activeJointMask[i]) : true;
        let torque = 0;
        let normApplied = 0;
        if (!enabled) {
          const holdTarget = command.holdReferenceRad?.[i] ?? spec.homeRad;
          const res = computeBoundedPdTorque(
            i,
            qSub[i],
            vSub[i],
            holdTarget,
            Math.max(1.2, gainScale),
            actuatorScale,
          );
          torque = res.torque;
          normApplied = res.normalizedApplied;
        } else if (command.commandMode === 'torque_norm') {
          const maxT = spec.maxTorque * actuatorScale;
          const rawT = maskedAction[i] * maxT;
          const passiveDamp = -spec.kd * 0.55 * vSub[i];
          torque = clamp(rawT + passiveDamp, -maxT, maxT);
          normApplied = maxT > 0 ? clamp(torque / spec.maxTorque, -1, 1) : 0;
        } else {
          const res = computeBoundedPdTorque(
            i,
            qSub[i],
            vSub[i],
            maskedAction[i],
            gainScale,
            actuatorScale,
          );
          torque = res.torque;
          normApplied = res.normalizedApplied;
        }
        stepTorque[i] = torque;
        appliedTorqueNm[i] += torque / SUBSTEPS;
        appliedActionNorm[i] += normApplied / SUBSTEPS;

        const node = this.joints[i];
        const totalTorque = torque + this.externalTorque[i];
        if (Math.abs(totalTorque) < 1e-7) continue;

        const qParent = node.parentBody.rotation();
        const uWorld = rotateVecByQuat(node.localAxis, qParent);
        const tx = uWorld.x * totalTorque;
        const ty = uWorld.y * totalTorque;
        const tz = uWorld.z * totalTorque;

        node.childBody.addTorque({x: tx, y: ty, z: tz}, true);
        if (node.parentBody.isDynamic()) {
          node.parentBody.addTorque({x: -tx, y: -ty, z: -tz}, true);
        }
      }

      this.world.step(this.eventQueue);

      this.eventQueue.drainContactForceEvents((ev) => {
        const z1 = this.colliderToZone.get(ev.collider1());
        const z2 = this.colliderToZone.get(ev.collider2());
        const forceMag = ev.totalForceMagnitude();
        rawContactImpulseNm += forceMag * SUBSTEP_DT;
        const scaled = clamp(forceMag / 14.0, 0, 1);
        if (z1 !== undefined && scaled > instantTouchReal[z1]) instantTouchReal[z1] = scaled;
        if (z2 !== undefined && scaled > instantTouchReal[z2]) instantTouchReal[z2] = scaled;
      });
    }

    for (let i = 0; i < DOF_COUNT; i++) {
      this.lastAppliedAction[i] = appliedActionNorm[i];
    }

    // Check resting narrow-phase manifolds against orb + self-contact between hands/torso/head
    for (let z = 0; z < TOUCH_DIM; z++) {
      this.world.contactPair(this.touchColliders[z], this.orbCollider, (manifold) => {
        if (manifold.numContacts() > 0) {
          const dist = manifold.contactDist(0);
          const p = clamp(0.28 + Math.max(0, -dist) * 14, 0.22, 1.0);
          if (p > instantTouchReal[z]) instantTouchReal[z] = p;
        }
      });
    }
    // Hand-to-head / hand-to-torso self-contact check
    for (const handZone of [2, 3]) {
      for (const bodyZone of [0, 1]) {
        this.world.contactPair(
          this.touchColliders[handZone],
          this.touchColliders[bodyZone],
          (manifold) => {
            if (manifold.numContacts() > 0) {
              const dist = manifold.contactDist(0);
              const p = clamp(0.25 + Math.max(0, -dist) * 12, 0.2, 0.9);
              if (p > instantTouchReal[handZone]) instantTouchReal[handZone] = p;
              if (p > instantTouchReal[bodyZone]) instantTouchReal[bodyZone] = p;
            }
          },
        );
      }
    }

    for (let z = 0; z < TOUCH_DIM; z++) {
      const rate = instantTouchReal[z] > this.touchSmoothed[z] ? 0.6 : 0.22;
      this.touchSmoothed[z] = clamp(
        this.touchSmoothed[z] * (1 - rate) + instantTouchReal[z] * rate,
        0,
        1,
      );
    }

    // Respawn orb if knocked far off table
    const orbAfter = this.orbBody.translation();
    if (
      orbAfter.y < -0.5 ||
      Math.hypot(orbAfter.x, orbAfter.z - this.rigOrigin.z) > 3.5
    ) {
      this.orbBody.setTranslation({x: -0.36, y: 1.14, z: -1.04}, true);
      this.orbBody.setLinvel({x: 0, y: 0, z: 0}, true);
      this.orbBody.setAngvel({x: 0, y: 0, z: 0}, true);
    }

    // Read true coupled joint angles & velocities after substeps
    const {qpos: qPost, qvel: vPost} = this.readJointStates();
    const qacc = new Array<number>(DOF_COUNT);
    let jointLimitViolations = 0;
    for (let i = 0; i < DOF_COUNT; i++) {
      qacc[i] = (vPost[i] - this.prevQvel[i]) / CONTROL_DT;
      this.prevQvel[i] = vPost[i];
      if (qPost[i] < VIVI_JOINTS[i].minRad - 0.08 || qPost[i] > VIVI_JOINTS[i].maxRad + 0.08) {
        jointLimitViolations++;
      }
    }

    // Real head IMU (from coupled headBody quaternion & angular velocity!)
    const headBody = this.bodies.get('head')!;
    const headPos = headBody.translation();
    const headQuat = headBody.rotation();
    const headAngVel = headBody.angvel();
    const gEgo = invRotateVecByQuat([0, -1, 0], headQuat);
    const gLen = Math.hypot(gEgo[0], gEgo[1], gEgo[2]) || 1;
    const gravityEgo: [number, number, number] = [
      gEgo[0] / gLen,
      gEgo[1] / gLen,
      gEgo[2] / gLen,
    ];
    const gyroEgo = invRotateVecByQuat([headAngVel.x, headAngVel.y, headAngVel.z], headQuat);

    // Real Head-Ego Audio Proxy (transformed into headQuat frame, explicitly marked proxy)
    let audioPan = 0;
    let audioProx = 0;
    if (this.audioCuePos && this.audioCueEnergy > 0.01) {
      const localAudio = invRotateVecByQuat(
        [
          this.audioCuePos.x - headPos.x,
          this.audioCuePos.y - headPos.y,
          this.audioCuePos.z - headPos.z,
        ],
        headRotFromObj(headQuat),
      );
      const dist = Math.max(0.25, Math.hypot(localAudio[0], localAudio[1], localAudio[2]));
      audioPan = clamp(localAudio[0] / dist, -1, 1);
      audioProx = clamp(1.0 / (1.0 + dist * 0.7), 0, 1);
    }

    // Coupled world link positions for renderer & kinematic summary
    const lElbowPos = this.getJointWorldAnchor('l_upper_arm', 0, -VIVI_ANTHROPOMETRY.upperArmLength * 0.5);
    const rElbowPos = this.getJointWorldAnchor('r_upper_arm', 0, -VIVI_ANTHROPOMETRY.upperArmLength * 0.5);
    const lHandPos = this.bodies.get('l_hand')!.translation();
    const rHandPos = this.bodies.get('r_hand')!.translation();
    let egoVision: number[];
    if (this.disableVisionRaycasts) {
      egoVision = [...this.cachedEgoVision];
    } else if (this.stepCount % 2 === 0) {
      egoVision = this.sampleHeadEgoVision();
      for (let i = 0; i < EGO_VISION_DIM; i++) this.cachedEgoVision[i] = egoVision[i];
    } else {
      egoVision = [...this.cachedEgoVision];
    }

    this.simTimeSec += CONTROL_DT;
    this.stepCount += 1;
    const workerStepMs = performance.now() - startMs;

    const touchRealTuple: [number, number, number, number, number, number] = [
      this.touchSmoothed[0],
      this.touchSmoothed[1],
      this.touchSmoothed[2],
      this.touchSmoothed[3],
      this.touchSmoothed[4],
      this.touchSmoothed[5],
    ];
    const touchDisplayTuple: [number, number, number, number, number, number] = [
      clamp(touchRealTuple[0] + this.diagnosticTouchPulse[0], 0, 1),
      clamp(touchRealTuple[1] + this.diagnosticTouchPulse[1], 0, 1),
      clamp(touchRealTuple[2] + this.diagnosticTouchPulse[2], 0, 1),
      clamp(touchRealTuple[3] + this.diagnosticTouchPulse[3], 0, 1),
      clamp(touchRealTuple[4] + this.diagnosticTouchPulse[4], 0, 1),
      clamp(touchRealTuple[5] + this.diagnosticTouchPulse[5], 0, 1),
    ];

    const hasDiagPulse = this.diagnosticTouchPulse.some((v) => v > 0.01);
    const diagnosticTruth: DiagnosticTruth = {
      orbWorldPos: {x: orbAfter.x, y: orbAfter.y, z: orbAfter.z},
      rawContactImpulseNm,
      touchDiagnosticInjection: [
        this.diagnosticTouchPulse[0],
        this.diagnosticTouchPulse[1],
        this.diagnosticTouchPulse[2],
        this.diagnosticTouchPulse[3],
        this.diagnosticTouchPulse[4],
        this.diagnosticTouchPulse[5],
      ],
      hasDiagnosticTouchInjection: hasDiagPulse,
      jointLimitViolations,
      coupledPhysicsEngine: 'rapier3d_coupled_revolute_v2',
    };

    const actionRecord: ActionPipelineRecord = {
      commandMode: command.commandMode,
      requestedAction,
      maskedAction,
      appliedTorqueNm,
      appliedActionNorm,
      resultingQpos: [...qPost],
      resultingQvel: [...vPost],
      resultingQacc: qacc,
    };

    const snapshot: EgoStateSnapshot = {
      simTimeSec: this.simTimeSec,
      stepCount: this.stepCount,
      workerStepMs,
      qpos: qPost,
      qvel: vPost,
      qacc,
      lastAppliedAction: [...appliedActionNorm],
      requestedAction,
      maskedAction,
      appliedTorqueNm,
      gravityEgo,
      gyroEgo,
      touch: touchDisplayTuple,
      touchReal: touchRealTuple,
      audio: [audioPan, audioProx, this.audioCueEnergy],
      egoVision,
      headPos: {x: headPos.x, y: headPos.y, z: headPos.z},
      headQuat: [headQuat.x, headQuat.y, headQuat.z, headQuat.w],
      leftElbowPos: lElbowPos,
      leftHandPos: {x: lHandPos.x, y: lHandPos.y, z: lHandPos.z},
      rightElbowPos: rElbowPos,
      rightHandPos: {x: rHandPos.x, y: rHandPos.y, z: rHandPos.z},
      orbPos: {x: orbAfter.x, y: orbAfter.y, z: orbAfter.z},
      activeJointIndex:
        command.activeJointMask
          ? command.activeJointMask.findIndex((m) => m)
          : -1,
      diagnosticTruth,
    };

    return {snapshot, actionRecord, diagnosticTruth};
  }

  private getJointWorldAnchor(bodyId: string, lx: number, ly: number): Vec3Tuple {
    const body = this.bodies.get(bodyId);
    if (!body) return {...this.rigOrigin};
    const pos = body.translation();
    const rot = body.rotation();
    const off = rotateVecByQuat([lx, ly, 0], rot);
    return {x: pos.x + off.x, y: pos.y + off.y, z: pos.z + off.z};
  }

  setOrbTarget(pos: Vec3Tuple, grabbed: boolean): void {
    this.orbTargetPos = {...pos};
    this.orbGrabbed = grabbed;
  }

  pulseContactDiagnostic(zoneIndex: number): void {
    const z = clamp(Math.round(zoneIndex), 0, TOUCH_DIM - 1);
    this.diagnosticTouchPulse[z] = 0.85;
    if (z === 2 && this.orbBody) {
      const lh = this.bodies.get('l_hand')?.translation();
      if (lh) {
        this.orbBody.setTranslation({x: lh.x, y: lh.y + 0.085, z: lh.z}, true);
        this.orbBody.setLinvel({x: 0, y: -1.3, z: 0}, true);
      }
    }
  }

  perturbArm(side: 'left' | 'right'): void {
    const base = side === 'left' ? 2 : 7;
    this.externalTorque[base] += 6.2;
    this.externalTorque[base + 1] += 3.8;
    this.externalTorque[base + 3] -= 4.8;
  }

  triggerAudioCue(pos: Vec3Tuple): void {
    this.audioCuePos = {...pos};
    this.audioCueEnergy = 1.0;
  }

  exportBodyStates(): Record<string, PhysicsBodyKinematicState> {
    const out: Record<string, PhysicsBodyKinematicState> = {};
    for (const [id, body] of this.bodies.entries()) {
      const t = body.translation();
      const r = body.rotation();
      const lv = body.linvel();
      const av = body.angvel();
      out[id] = {
        translation: {x: t.x, y: t.y, z: t.z},
        rotation: [r.x, r.y, r.z, r.w],
        linvel: {x: lv.x, y: lv.y, z: lv.z},
        angvel: {x: av.x, y: av.y, z: av.z},
      };
    }
    return out;
  }

  restoreFromSnapshot(state: EnvironmentStateSnapshot): void {
    this.build(state.rigOrigin, undefined, undefined, state.domainConfig);
    this.simTimeSec = state.simTimeSec;
    this.stepCount = state.stepCount;
    for (const [id, bState] of Object.entries(state.bodies)) {
      const body = this.bodies.get(id);
      if (!body) continue;
      body.setTranslation(bState.translation, true);
      body.setRotation(
        {
          x: bState.rotation[0],
          y: bState.rotation[1],
          z: bState.rotation[2],
          w: bState.rotation[3],
        },
        true,
      );
      if (body.isDynamic()) {
        body.setLinvel(bState.linvel, true);
        body.setAngvel(bState.angvel, true);
      }
    }
    for (let z = 0; z < TOUCH_DIM; z++) {
      this.touchSmoothed[z] = state.touchSmoothed[z] ?? 0;
    }
    this.audioCuePos = state.audioCuePos ? {...state.audioCuePos} : null;
    this.audioCueEnergy = state.audioCueEnergy;
    for (let i = 0; i < DOF_COUNT; i++) {
      this.lastAppliedAction[i] = state.lastAppliedAction[i] ?? 0;
      this.prevQvel[i] = state.qvelPrev[i] ?? 0;
    }
  }

  getMeta(): {
    simTimeSec: number;
    stepCount: number;
    rigOrigin: Vec3Tuple;
    touchSmoothed: number[];
    audioCuePos: Vec3Tuple | null;
    audioCueEnergy: number;
    lastAppliedAction: number[];
    qvelPrev: number[];
    domainConfig: DomainRandomizationConfig;
  } {
    return {
      simTimeSec: this.simTimeSec,
      stepCount: this.stepCount,
      rigOrigin: {...this.rigOrigin},
      touchSmoothed: [...this.touchSmoothed],
      audioCuePos: this.audioCuePos ? {...this.audioCuePos} : null,
      audioCueEnergy: this.audioCueEnergy,
      lastAppliedAction: [...this.lastAppliedAction],
      qvelPrev: [...this.prevQvel],
      domainConfig: {...this.domainConfig},
    };
  }

  dispose(): void {
    if (this.eventQueue) {
      this.eventQueue.free();
    }
    if (this.world) {
      this.world.free();
    }
    this.bodies.clear();
    this.joints.length = 0;
  }
}

function headRotFromObj(q: {x: number; y: number; z: number; w: number}): {
  x: number;
  y: number;
  z: number;
  w: number;
} {
  return q;
}
