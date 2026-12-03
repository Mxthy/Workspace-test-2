import assert from 'node:assert/strict';
import test from 'node:test';

import {
  computeAvatarFitTransform,
  findMissingGltfExternalUris,
  isGlbBinary,
  pickPrimaryAvatarFile,
} from './gltfFileSupport.ts';

test('isGlbBinary detects GLB/VRM magic header and rejects plain JSON GLTF', () => {
  const glb = new ArrayBuffer(12);
  new DataView(glb).setUint32(0, 0x46546c67, true);
  assert.equal(isGlbBinary(glb), true);

  const jsonBytes = new TextEncoder().encode('{"asset":{"version":"2.0"}}').buffer;
  assert.equal(isGlbBinary(jsonBytes), false);
});

test('pickPrimaryAvatarFile prioritizes .vrm over .glb and .gltf', () => {
  const selected = pickPrimaryAvatarFile([
    {name: 'model.bin'},
    {name: 'scene.gltf'},
    {name: 'vivi.vrm'},
  ]);
  assert.equal(selected?.name, 'vivi.vrm');
});

test('findMissingGltfExternalUris flags external .bin/.png unless supplied in companion files', () => {
  const gltfJson = JSON.stringify({
    asset: {version: '2.0'},
    buffers: [{uri: 'vivi_data.bin', byteLength: 64}],
    images: [{uri: 'textures/albedo.png'}, {uri: 'data:image/png;base64,AA=='}],
  });
  const buf = new TextEncoder().encode(gltfJson).buffer;

  assert.deepEqual(findMissingGltfExternalUris(buf, ['vivi.gltf']), [
    'vivi_data.bin',
    'textures/albedo.png',
  ]);
  assert.deepEqual(
    findMissingGltfExternalUris(buf, ['vivi.gltf', 'vivi_data.bin', 'albedo.png']),
    [],
  );
});

test('computeAvatarFitTransform normalizes arbitrary mesh bounds onto pedestal height', () => {
  const fit = computeAvatarFitTransform(
    {min: {x: -1, y: 0, z: -0.5}, max: {x: 1, y: 2, z: 0.5}},
    0.85,
    0.8,
  );
  assert.ok(Math.abs(fit.scale - 0.4) < 1e-6);
  assert.ok(Math.abs(fit.offset.y - 0.85) < 1e-6);
  assert.ok(Math.abs(fit.offset.x) < 1e-6);
  assert.ok(Math.abs(fit.offset.z) < 1e-6);
});
