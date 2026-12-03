import type {Vec3Tuple} from '../sim/viviContract';

const GLTF_MAGIC = 0x46546c67; // 'glTF' little-endian

export function isGlbBinary(buffer: ArrayBuffer): boolean {
  if (buffer.byteLength < 12) return false;
  const view = new DataView(buffer);
  return view.getUint32(0, true) === GLTF_MAGIC;
}

export function normalizeAssetKey(nameOrUri: string): string {
  const clean = decodeURIComponent(nameOrUri.split(/[?#]/)[0]).replace(/\\/g, '/');
  const slash = clean.lastIndexOf('/');
  return (slash >= 0 ? clean.slice(slash + 1) : clean).toLowerCase();
}

export function pickPrimaryAvatarFile<T extends {name: string}>(files: readonly T[]): T | null {
  const priority = ['.vrm', '.glb', '.gltf'];
  for (const ext of priority) {
    const match = files.find((f) => f.name.toLowerCase().endsWith(ext));
    if (match) return match;
  }
  return files[0] ?? null;
}

export function findMissingGltfExternalUris(
  buffer: ArrayBuffer,
  availableFileNames: Iterable<string>,
): string[] {
  if (isGlbBinary(buffer)) return [];

  const available = new Set<string>();
  for (const name of availableFileNames) {
    available.add(normalizeAssetKey(name));
  }

  let parsed: {
    buffers?: Array<{uri?: string}>;
    images?: Array<{uri?: string}>;
  };
  try {
    const text = new TextDecoder().decode(new Uint8Array(buffer));
    parsed = JSON.parse(text) as {
      buffers?: Array<{uri?: string}>;
      images?: Array<{uri?: string}>;
    };
  } catch {
    return [];
  }

  const missing: string[] = [];
  const checkList = [...(parsed.buffers ?? []), ...(parsed.images ?? [])];
  for (const entry of checkList) {
    const uri = entry?.uri?.trim();
    if (!uri || uri.startsWith('data:') || uri.startsWith('http://') || uri.startsWith('https://')) {
      continue;
    }
    const key = normalizeAssetKey(uri);
    if (!available.has(key)) {
      missing.push(uri);
    }
  }
  return missing;
}

export function computeAvatarFitTransform(
  box: {min: Vec3Tuple; max: Vec3Tuple},
  targetBaseY: number,
  targetHeight = 0.78,
): {scale: number; offset: Vec3Tuple} {
  const sizeX = box.max.x - box.min.x;
  const sizeY = box.max.y - box.min.y;
  const sizeZ = box.max.z - box.min.z;
  const maxDim = Math.max(sizeX, sizeY, sizeZ);

  const scale = sizeY > 1e-4 ? targetHeight / sizeY : maxDim > 1e-4 ? targetHeight / maxDim : 1;
  const centerX = (box.min.x + box.max.x) * 0.5;
  const centerZ = (box.min.z + box.max.z) * 0.5;

  return {
    scale,
    offset: {
      x: -centerX * scale,
      y: targetBaseY - box.min.y * scale,
      z: -centerZ * scale,
    },
  };
}
