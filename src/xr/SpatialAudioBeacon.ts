import * as THREE from 'three';

import {clamp, type Vec3Tuple} from '../sim/viviContract';

/**
 * Synthesizes non-linguistic contingent spatial audio cues (post-gesture safe)
 * paired with a 3D expanding wavefront ring for closed-loop orient testing.
 */
export class SpatialAudioBeacon extends THREE.Group {
  private audioCtx: AudioContext | null = null;
  private readonly ringMesh: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  private readonly innerRingMesh: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  private pulseAge = 10;
  private readonly pulseDuration = 1.6;

  constructor() {
    super();
    this.name = 'Spatial Audio Beacon';

    const ringGeo = new THREE.RingGeometry(0.055, 0.072, 32);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.ringMesh = new THREE.Mesh(ringGeo, ringMat);
    this.ringMesh.xb = {pointerEvents: 'none'};

    const innerGeo = new THREE.RingGeometry(0.02, 0.032, 24);
    const innerMat = new THREE.MeshBasicMaterial({
      color: 0xa5f3fc,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.innerRingMesh = new THREE.Mesh(innerGeo, innerMat);
    this.innerRingMesh.xb = {pointerEvents: 'none'};

    this.add(this.ringMesh, this.innerRingMesh);
    this.visible = false;
  }

  trigger(pos: Vec3Tuple, rigOrigin: Vec3Tuple): void {
    this.position.set(pos.x, pos.y, pos.z);
    this.lookAt(rigOrigin.x, pos.y, rigOrigin.z);
    this.pulseAge = 0;
    this.visible = true;
    this.ringMesh.scale.setScalar(1);
    this.innerRingMesh.scale.setScalar(1);
    this.playProceduralTone(clamp((pos.x - rigOrigin.x) * 1.4, -1, 1));
  }

  update(dtSec: number): void {
    if (!this.visible) return;
    this.pulseAge += dtSec;
    if (this.pulseAge >= this.pulseDuration) {
      this.visible = false;
      return;
    }
    const u = this.pulseAge / this.pulseDuration;
    const expand = 1 + u * 3.4;
    this.ringMesh.scale.setScalar(expand);
    this.ringMesh.material.opacity = (1 - u) * 0.78;
    this.innerRingMesh.scale.setScalar(1 + u * 2.1);
    this.innerRingMesh.material.opacity = (1 - u) * 0.92;
  }

  private playProceduralTone(stereoPan: number): void {
    if (typeof window === 'undefined') return;
    try {
      const AudioCtor =
        window.AudioContext ||
        (window as unknown as {webkitAudioContext?: typeof AudioContext})
          .webkitAudioContext;
      if (!AudioCtor) return;
      this.audioCtx ??= new AudioCtor();
      if (this.audioCtx.state === 'suspended') {
        void this.audioCtx.resume();
      }
      const now = this.audioCtx.currentTime;
      const osc = this.audioCtx.createOscillator();
      const sub = this.audioCtx.createOscillator();
      const gain = this.audioCtx.createGain();
      const panner = this.audioCtx.createStereoPanner();

      osc.type = 'sine';
      osc.frequency.setValueAtTime(520, now);
      osc.frequency.exponentialRampToValueAtTime(780, now + 0.14);

      sub.type = 'triangle';
      sub.frequency.setValueAtTime(260, now);

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.exponentialRampToValueAtTime(0.11, now + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.34);

      panner.pan.setValueAtTime(clamp(stereoPan, -1, 1), now);

      osc.connect(gain);
      sub.connect(gain);
      gain.connect(panner);
      panner.connect(this.audioCtx.destination);

      osc.start(now);
      sub.start(now);
      osc.stop(now + 0.36);
      sub.stop(now + 0.36);
    } catch {
      // Ignore audio errors when autoplay/context is unavailable in headless shells
    }
  }

  dispose(): void {
    this.ringMesh.geometry.dispose();
    this.ringMesh.material.dispose();
    this.innerRingMesh.geometry.dispose();
    this.innerRingMesh.material.dispose();
    void this.audioCtx?.close();
    this.audioCtx = null;
  }
}
