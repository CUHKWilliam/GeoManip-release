import * as THREE from "three";

const smooth = (amount) => amount * amount * (3 - 2 * amount);

function setPose(node, pose) {
  node.position.fromArray(pose);
  node.quaternion.fromArray(pose, 3);
}

export function createFanucScene(root, scene, coordinates) {
  root.position.fromArray(coordinates.coordinateOffset);
  root.scale.setScalar(coordinates.coordinateScale);
  const base = new THREE.Group();
  setPose(base, scene.base);
  root.add(base);
  const nodes = { base, static: root };
  let wrist = base;
  const arm = scene.joints.map(({ offset, axis }, index) => {
    const link = new THREE.Group();
    link.position.fromArray(offset);
    wrist.add(link);
    wrist = nodes[`link${index + 1}`] = link;
    return { link, axis: new THREE.Vector3(...axis) };
  });
  const jaws = scene.jaws.map(({ rest, axis, contactTravel }, index) => {
    const jaw = new THREE.Group();
    setPose(jaw, rest);
    nodes[`jaw${index}`] = jaw;
    wrist.add(jaw);
    return { jaw, rest: jaw.position.clone(), axis: new THREE.Vector3(...axis), contactTravel };
  });
  const cup = new THREE.Group();
  setPose(cup, scene.cup.rest);
  root.add(cup);
  nodes.cup = cup;
  const materials = new Map(Object.entries(scene.materials).map(([key, values]) => {
    const { color, opacity, ...surface } = values;
    return [key, new THREE.MeshStandardMaterial({ ...surface, color: new THREE.Color(...color),
      opacity, transparent: opacity < 1, depthWrite: opacity === 1 })];
  }));
  for (const { node, material, positions, indices } of scene.meshes) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    nodes[node].add(new THREE.Mesh(geometry, materials.get(material)));
  }

  const home = [0, 0, 0, 0, 0, 0];
  const up = new THREE.Vector3(0, 0, 1);
  const cupAxis = new THREE.Vector3();
  const rotation = new THREE.Quaternion();
  return ({ stage, elapsed }) => {
    const motion = scene.stages[stage];
    const next = motion?.times.findIndex(time => elapsed < time) ?? -1;
    const previous = next < 0 ? motion?.angles.at(-1) : motion.angles[next - 1];
    const first = previous ?? motion?.start ?? home;
    const last = next >= 0 ? motion.angles[next] : first;
    const startTime = motion?.times[next - 1] ?? motion?.delay ?? 0;
    const mix = next < 0 ? 0 : smooth(THREE.MathUtils.clamp((elapsed - startTime) / (motion.times[next] - startTime), 0, 1));
    for (const [index, { link, axis }] of arm.entries()) {
      link.quaternion.setFromAxisAngle(axis, THREE.MathUtils.lerp(first[index], last[index], mix));
    }
    const clamp = motion?.close;
    const release = motion?.open;
    const releasing = release && elapsed >= release[0];
    const closure = clamp ? THREE.MathUtils.clamp((elapsed - clamp[0]) / clamp[1], 0, 1) :
      Number(Boolean(motion?.startsGrasped));
    const jawCommand = releasing ? 1 - THREE.MathUtils.clamp((elapsed - release[0]) / release[1], 0, 1) : closure;
    for (const { jaw, rest, axis, contactTravel } of jaws) {
      jaw.position.copy(rest).addScaledVector(axis, Math.min(contactTravel, .034 * smooth(jawCommand)));
    }
    const placed = releasing || motion?.startsPlaced;
    const grasped = !placed && closure === 1;
    const parent = grasped ? wrist : root;
    if (cup.parent !== parent) {
      parent.add(cup);
      setPose(cup, grasped ? scene.cup.held : scene.cup.rest);
    }
    if (placed) return jawCommand > 0 ? "Cup on table · gripper opening" : "Cup on table · gripper open";
    if (!grasped) return closure > 0 ? "Gripper closing" : "Gripper open";
    cup.getWorldQuaternion(rotation);
    const cosTilt = cupAxis.copy(up).applyQuaternion(rotation).dot(up);
    const tilt = THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(cosTilt, -1, 1)));
    return `Cup grasped · tilt ${Math.round(tilt)}°`;
  };
}
