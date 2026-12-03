import test from 'node:test';
import assert from 'node:assert/strict';

import {VIVI_ANTHROPOMETRY} from '../sim/viviContract.ts';
import {
  PROCEDURAL_VRM_CALIBRATION_REPORT,
  QUEST_RUNTIME_ADAPTER_SPEC,
  inspectVrmHierarchyCalibration,
} from './vrmCalibration.ts';

test('inspectVrmHierarchyCalibration classifies exact, partial, and invalid rigs honestly', () => {
  assert.equal(PROCEDURAL_VRM_CALIBRATION_REPORT.status, 'procedural_verified');
  assert.equal(PROCEDURAL_VRM_CALIBRATION_REPORT.visualSkinOnly, true);
  assert.equal(QUEST_RUNTIME_ADAPTER_SPEC.deviceVerified, false);

  const good = inspectVrmHierarchyCalibration({
    avatarName: 'Vivi_Test.vrm',
    bones: {
      neck: {present: true},
      head: {present: true},
      leftUpperArm: {present: true, worldPos: {x: -0.165, y: 1.24, z: 0}},
      leftLowerArm: {
        present: true,
        worldPos: {x: -0.165, y: 1.24 - VIVI_ANTHROPOMETRY.upperArmLength, z: 0},
      },
      leftHand: {
        present: true,
        worldPos: {
          x: -0.165,
          y: 1.24 - VIVI_ANTHROPOMETRY.upperArmLength - VIVI_ANTHROPOMETRY.forearmLength,
          z: 0,
        },
      },
      rightUpperArm: {present: true, worldPos: {x: 0.165, y: 1.24, z: 0}},
      rightLowerArm: {
        present: true,
        worldPos: {x: 0.165, y: 1.24 - VIVI_ANTHROPOMETRY.upperArmLength, z: 0},
      },
      rightHand: {
        present: true,
        worldPos: {
          x: 0.165,
          y: 1.24 - VIVI_ANTHROPOMETRY.upperArmLength - VIVI_ANTHROPOMETRY.forearmLength,
          z: 0,
        },
      },
    },
  });
  assert.equal(good.status, 'vrm_calibrated');
  assert.equal(good.visualSkinOnly, true);
  assert.ok((good.maxSegmentDeviationPct ?? 99) < 1.0);

  const partial = inspectVrmHierarchyCalibration({
    avatarName: 'Partial.glb',
    bones: {
      neck: {present: true},
      head: {present: true},
      leftUpperArm: {present: true, worldPos: {x: -0.2, y: 1.2, z: 0}},
      leftLowerArm: {present: true, worldPos: {x: -0.2, y: 0.85, z: 0}},
      leftHand: {present: false},
      rightUpperArm: {present: true},
      rightLowerArm: {present: false},
      rightHand: {present: false},
    },
  });
  assert.equal(partial.status, 'vrm_partial_with_warnings');

  const invalid = inspectVrmHierarchyCalibration({
    avatarName: 'Box.glb',
    bones: {
      neck: {present: false},
      head: {present: false},
      leftUpperArm: {present: false},
      leftLowerArm: {present: false},
      leftHand: {present: false},
      rightUpperArm: {present: false},
      rightLowerArm: {present: false},
      rightHand: {present: false},
    },
  });
  assert.equal(invalid.status, 'vrm_failed_invalid_hierarchy');
});
