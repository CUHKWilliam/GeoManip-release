import * as THREE from "three";
import { createFanucScene } from "./fanuc-scene.js?v=2";
import { OrbitControls } from "../vendor/three/OrbitControls.js";
import { STLLoader } from "../vendor/three/STLLoader.js";

const up = new THREE.Vector3(0, 0, 1);
const cylinderAxis = new THREE.Vector3(0, 1, 0);
const viewPosition = new THREE.Vector3(1.54, 1.51, 1.59);
const viewTarget = new THREE.Vector3(.30, .03, .39);
const orientationOffset = new THREE.Quaternion().setFromAxisAngle(up, -Math.PI / 2);
// Roll the Fetch mesh around its approach axis to close across a tool's shaft.
const crossGripRoll = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2);
const crossGripOffset = orientationOffset.clone().multiply(crossGripRoll);
const innerPadOffset = .001425;
const sceneColors = { hinge: 0xf7ae73, trial: 0x91beff, planned: 0x69784f, solution: 0xc7fb6f };

function box(parent, size, center, material) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), material);
  mesh.position.set(...center);
  parent.add(mesh);
  return mesh;
}

function angleBetweenAxes(a, b) {
  return THREE.MathUtils.radToDeg(Math.acos(Math.min(1, Math.abs(a.dot(b)))));
}

function cabinet(scene) {
  const shell = new THREE.MeshStandardMaterial({ color: 0x334958, roughness: .55, metalness: .12 });
  const rim = new THREE.MeshStandardMaterial({ color: 0x7b9ca9, roughness: .42, metalness: .20 });
  const panel = new THREE.MeshStandardMaterial({ color: 0x89b6c3, emissive: 0x184760, roughness: .34, transparent: true, opacity: .43, depthWrite: false });
  const handle = new THREE.MeshStandardMaterial({ color: 0xa9e870, emissive: 0x487c20, roughness: .32 });
  for (const x of [0, .55]) box(scene, [.021, .26, .80], [x, -.151, .40], shell);
  for (const z of [0, .26, .52, .80]) box(scene, [.55, .25, .016], [.275, -.151, z], shell);
  box(scene, [.55, .016, .80], [.275, -.278, .40], shell);

  const hinge = new THREE.Mesh(new THREE.CylinderGeometry(.009, .009, .84, 16), new THREE.MeshBasicMaterial({ color: sceneColors.hinge, depthTest: false }));
  hinge.quaternion.setFromUnitVectors(cylinderAxis, up);
  hinge.position.z = .42;
  hinge.renderOrder = 3;
  scene.add(hinge);
  const door = new THREE.Group();
  scene.add(door);
  box(door, [.55, .015, .80], [.275, 0, .40], panel);
  for (const z of [.012, .788]) box(door, [.55, .023, .023], [.275, .001, z], rim);
  for (const x of [.013, .537]) box(door, [.021, .023, .78], [x, .001, .40], rim);
  box(door, [.018, .018, .20], [.52, .05, .45], handle);
  for (const z of [.35, .55]) box(door, [.018, .050, .018], [.52, .026, z], handle);
  return { door, hinge, panel, handle };
}

function createGripper(scene, render) {
  const pose = new THREE.Group();
  const body = new THREE.Group();
  const left = new THREE.Group();
  const right = new THREE.Group();
  body.position.x = -.025;
  body.add(left, right);
  pose.add(body);
  scene.add(pose);
  pose.visible = false;
  const metal = new THREE.MeshStandardMaterial({ color: 0x91c2d2, roughness: .38, metalness: .25 });
  const pad = new THREE.MeshStandardMaterial({ color: 0xf1f7fa, roughness: .52 });
  const fallback = [
    box(body, [.095, .084, .046], [-.035, 0, 0], metal),
    box(left, [.060, .0103, .0223], [.001, .008575, 0], pad),
    box(right, [.060, .0103, .0223], [.001, -.008575, 0], pad),
  ];
  function fingertip(mesh) {
    mesh.geometry.computeBoundingBox();
    const front = mesh.geometry.boundingBox.max.x;
    const positions = mesh.geometry.getAttribute("position");
    const points = [];
    for (let i = 0; i < positions.count; i++) {
      if (positions.getX(i) >= front - .0001) {
        points.push(new THREE.Vector3().fromBufferAttribute(positions, i));
      }
    }
    return { mesh, points };
  }

  let fingertips = fallback.slice(1).map(fingertip);
  const worldPoint = new THREE.Vector3();
  const loader = new STLLoader();
  const load = (file, group, material, y = 0) => loader.loadAsync(`assets/fridge/fetch/${file}.STL`).then((geometry) => {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.y = y;
    return { group, mesh };
  });
  Promise.all([load("gripper_link", body, metal), load("l_gripper_finger_link", left, pad, -.101425),
    load("r_gripper_finger_link", right, pad, .101425)]).then((meshes) => {
    for (const mesh of fallback) {
      mesh.removeFromParent();
      mesh.geometry.dispose();
    }
    for (const { group, mesh } of meshes) group.add(mesh);
    fingertips = meshes.slice(1).map(({ mesh }) => fingertip(mesh));
    render();
  }).catch((error) => {
    console.warn("Fetch gripper assets could not load", error);
  });
  return {
    pose,
    setGap(closure = 0, closedCenter = .018425) {
      const jawCenter = THREE.MathUtils.lerp(.065425, closedCenter, closure);
      left.position.y = -jawCenter;
      right.position.y = jawCenter;
    },
    tipHeightOver(x, y, halfWidth, halfDepth) {
      pose.updateMatrixWorld(true);
      let height = Infinity;
      for (const { mesh, points } of fingertips) {
        for (const point of points) {
          worldPoint.copy(point).applyMatrix4(mesh.matrixWorld);
          if (Math.abs(worldPoint.x - x) <= halfWidth && Math.abs(worldPoint.y - y) <= halfDepth) {
            height = Math.min(height, worldPoint.z);
          }
        }
      }
      return height;
    },
    closingDirection: (direction) => direction.set(0, 1, 0).applyQuaternion(pose.quaternion),
  };
}

function polyline(points, radius, material, cylinder) {
  const group = new THREE.Group();
  for (let i = 1; i < points.length; i++) {
    const a = new THREE.Vector3().fromArray(points[i - 1]);
    const b = new THREE.Vector3().fromArray(points[i]);
    const direction = b.clone().sub(a);
    if (direction.lengthSq() < 1e-10) continue;
    const segment = new THREE.Mesh(cylinder, material);
    segment.userData.waypoint = i;
    segment.position.copy(a.lerp(b, .5));
    segment.scale.set(radius, direction.length(), radius);
    segment.quaternion.setFromUnitVectors(cylinderAxis, direction.normalize());
    group.add(segment);
  }
  return group;
}

function candidateOutline(scene) {
  const points = [[0, 0, .02], [.55, 0, .02], [.55, 0, .78], [0, 0, .78]];
  const material = new THREE.LineBasicMaterial({ color: sceneColors.trial, transparent: true, opacity: .65 });
  const outline = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(points.map((p) => new THREE.Vector3(...p))), material);
  scene.add(outline);
  return outline;
}

function createCarrotKnife(fixture, handleWidth) {
  const knife = new THREE.Group();
  knife.quaternion.copy(crossGripRoll).invert();

  // The knife mesh is drawn flat. After mounting it in the grip frame,
  // its edge vertex matches the point used by the cutting constraints.
  const [edgeX, , edgeDepth] = fixture.local["cutting edge"];
  const blade = new THREE.Shape();
  blade.moveTo(-.028, .005);
  blade.quadraticCurveTo(-.069, .003, -.119, -.010);
  blade.quadraticCurveTo(-.160, -.021, -.177, -.029);
  blade.quadraticCurveTo(-.177, -.034, -.162, -.036);
  blade.quadraticCurveTo(-.143, -edgeDepth, edgeX, -edgeDepth);
  blade.quadraticCurveTo(-.078, -edgeDepth, -.047, -.028);
  blade.quadraticCurveTo(-.037, -.022, -.033, -.008);
  blade.lineTo(-.028, -.006);
  blade.closePath();
  const bladeGeometry = new THREE.ExtrudeGeometry(blade, { depth: .003, bevelEnabled: false, curveSegments: 6 });
  bladeGeometry.translate(0, 0, -.0015);
  knife.add(new THREE.Mesh(bladeGeometry,
    new THREE.MeshStandardMaterial({ color: 0x27292c, metalness: .12, roughness: .58 })));

  const bevel = .002;
  const halfWidth = handleWidth / 2 - bevel;
  const handle = new THREE.Shape();
  handle.moveTo(-.044, .005);
  handle.quadraticCurveTo(-.034, halfWidth, -.015, halfWidth);
  handle.lineTo(.028, halfWidth);
  handle.quadraticCurveTo(.044, halfWidth, .044, 0);
  handle.quadraticCurveTo(.044, -halfWidth, .028, -halfWidth);
  handle.lineTo(-.015, -halfWidth);
  handle.quadraticCurveTo(-.034, -halfWidth, -.044, -.005);
  handle.closePath();
  const handleGeometry = new THREE.ExtrudeGeometry(handle, {
    depth: .015, bevelSize: bevel, bevelThickness: bevel, bevelSegments: 3, curveSegments: 6,
  });
  handleGeometry.translate(0, 0, -.0075);
  knife.add(new THREE.Mesh(handleGeometry,
    new THREE.MeshStandardMaterial({ color: 0x111214, roughness: .78 })));

  return knife;
}

function workbenchGeometry(scene, fixture) {
  const root = new THREE.Group();
  const moving = new THREE.Group();
  const material = (color) => new THREE.MeshStandardMaterial({ color, roughness: .7 });
  scene.add(root);
  if (fixture.fanucScene) {
    const showFanucPose = createFanucScene(root, fixture.fanucScene, fixture.coordinates);
    showFanucPose({});
    return { root, pivot: fixture.pivot, sensor: true, showFanucPose };
  }
  if (fixture.cloud) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(fixture.cloud.flat(), 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(fixture.colors.flat().map(value => value / 255), 3));
    root.add(new THREE.Points(geometry, new THREE.PointsMaterial({ size: .009, vertexColors: true })));
    return { root, moving, pivot: [0, .65, .2], sensor: true };
  }
  box(root, [.75, .60, .035], [.3, .23, .26], material(0x574239));
  const bright = material(0xc7fb6f);
  let rest;
  let restOrientation;
  let handleWidth;
  let openingGuide;
  let penAxis;
  let keycaps;
  if (fixture.id === "typing") {
    box(root, [.43, .20, .022], [.32, .20, .286], material(0x485463));
    const size = fixture.keycap.size;
    keycaps = [["H", 0x6ad6eb], ["I", 0xf7ae73]].map(([label, color]) => {
      const [x, y, top] = fixture.fixed[`${label} key`];
      const restZ = top - size[2] / 2;
      const mesh = box(root, size, [x, y, restZ], material(color));
      return { label, mesh, top, restZ };
    });
    const keyMaterial = material(0x242b32);
    for (let column = 0; column < 13; column++) {
      for (let row = 0; row < 5; row++) {
        const x = .137 + column * .029;
        const y = .126 + row * .038;
        if (keycaps.some(({ mesh }) => Math.abs(x - mesh.position.x) < (size[0] + .023) / 2 &&
            Math.abs(y - mesh.position.y) < (size[1] + .024) / 2)) continue;
        box(root, [.023, .024, .011], [x, y, .299], keyMaterial);
      }
    }
  } else {
    const pen = fixture.id === "pen";
    if (pen) {
      const geometry = new THREE.CylinderGeometry(.048, .045, .108, 32, 1, true);
      const cup = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: 0x536675, side: THREE.DoubleSide }));
      cup.quaternion.setFromUnitVectors(cylinderAxis, up);
      const center = fixture.fixed["cup opening"];
      cup.position.set(center[0], center[1], center[2] - .054);
      root.add(cup);
      openingGuide = new THREE.Group();
      openingGuide.position.fromArray(center);
      const opening = new THREE.Mesh(new THREE.CircleGeometry(.047, 32), new THREE.MeshBasicMaterial({
        color: 0xf7ae73, transparent: true, opacity: .24, depthWrite: false, side: THREE.DoubleSide,
      }));
      const normal = new THREE.ArrowHelper(up, new THREE.Vector3(), .115, 0xf7ae73, .026, .014);
      openingGuide.add(opening, normal);
      root.add(openingGuide);
      penAxis = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), .19, 0x42d4f6, .027, .014);
      root.add(penAxis);
      box(moving, [.155, .014, .014], [-.045, 0, 0], bright);
      rest = fixture.fixed["pen grasp"];
      handleWidth = .014;
    } else {
      handleWidth = fixture["knife handle width"];
      // Closing at the downward grasp pose preserves the flat resting blade.
      restOrientation = crossGripRoll;
      moving.add(createCarrotKnife(fixture, handleWidth));
      const food = new THREE.Mesh(new THREE.CapsuleGeometry(.027, .14, 6, 12), material(0xf48a36));
      food.rotation.z = Math.PI / 2;
      food.position.set(...fixture.fixed["cut point"]);
      food.position.z -= .025;
      root.add(food);
      rest = fixture.fixed["knife handle"];
    }
    root.add(moving);
  }
  return { root, moving, rest, restOrientation, handleWidth, openingGuide, penAxis, keycaps, pivot: [.32, .20, .31] };
}

function disposeFixture(group) {
  const geometries = new Set();
  const materials = new Set();
  group.traverse((node) => {
    if (node.geometry) geometries.add(node.geometry);
    if (node.material) materials.add(node.material);
  });
  group.removeFromParent();
  for (const geometry of geometries) geometry.dispose();
  for (const material of materials) material.dispose();
}

export function createOptimizerView(viewport) {
  const touch = matchMedia("(pointer: coarse)").matches;
  const limitedGraphics = touch || (navigator.deviceMemory ?? 8) <= 4;
  const geometryState = viewport.parentElement.querySelector("#fridge-geometry-state");
  const renderer = new THREE.WebGLRenderer({ alpha: false, antialias: !limitedGraphics, powerPreference: "low-power" });
  renderer.setClearColor(0x101a25);
  renderer.domElement.setAttribute("aria-label", "Interactive three-dimensional trajectory. Drag to orbit, scroll to zoom.");
  renderer.domElement.setAttribute("role", "img");
  viewport.append(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(39, 1, .01, 15);
  camera.up.copy(up);
  const controls = new OrbitControls(camera, renderer.domElement);
  if (touch) renderer.domElement.style.touchAction = "pan-y";
  controls.minDistance = .52;
  controls.maxDistance = 4;
  controls.maxPolarAngle = Math.PI * .53;
  const ambient = new THREE.HemisphereLight(0xc8ebff, 0x475364, 2.25);
  const light = new THREE.DirectionalLight(0xffffff, 2.3);
  light.position.set(1.5, 2.2, 3.0);
  scene.add(ambient, light);
  const grid = new THREE.GridHelper(2.4, 24, 0x416173, 0x2a3d49);
  grid.rotation.x = Math.PI / 2;
  grid.position.set(.25, .15, -.016);
  scene.add(grid);
  const { door, hinge, panel, handle } = cabinet(scene);
  const candidateDoor = candidateOutline(scene);
  const cabinetNodes = scene.children.filter((child) => child.isMesh || child === door);
  const route = new THREE.Group();
  scene.add(route);
  const cylinder = new THREE.CylinderGeometry(1, 1, 1, 10);
  const point = new THREE.SphereGeometry(1, 12, 8);
  const paints = Object.fromEntries(["trial", "planned", "solution"].map((key) => [key, new THREE.MeshBasicMaterial({ color: sceneColors[key] })]));
  const render = () => renderer.render(scene, camera);
  const gripper = createGripper(scene, render);
  let fixtureId = "fridge";
  let workbench;
  const resize = () => {
    if (!viewport.clientWidth || !viewport.clientHeight) return;
    camera.aspect = viewport.clientWidth / viewport.clientHeight;
    camera.updateProjectionMatrix();
    const pixelBudget = Math.sqrt(1000000 / (viewport.clientWidth * viewport.clientHeight));
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, limitedGraphics ? 1.25 : 2, pixelBudget));
    renderer.setSize(viewport.clientWidth, viewport.clientHeight, false);
    render();
  };
  const reset = () => {
    const target = workbench ? new THREE.Vector3(...workbench.pivot) : viewTarget;
    // Show the blade face from the knife side of the gripper.
    const orbitOffset = workbench?.showFanucPose ? new THREE.Vector3(-1.06, -.92, .90) :
      fixtureId === "carrot" ? new THREE.Vector3(-1.08, -.78, 1.42) : viewPosition.clone().sub(viewTarget);
    if (workbench && !workbench.sensor) orbitOffset.multiplyScalar(.72);
    camera.position.copy(target).add(orbitOffset);
    controls.target.copy(target);
    controls.update();
    render();
  };
  controls.addEventListener("change", render);
  const observer = new ResizeObserver(resize);
  observer.observe(viewport);
  reset();
  resize();

  let previousRoute;
  const positionFrom = new THREE.Vector3();
  const positionTo = new THREE.Vector3();
  const orientationFrom = new THREE.Quaternion();
  const orientationTo = new THREE.Quaternion();
  const hand = new THREE.Mesh(point, new THREE.MeshBasicMaterial({ color: 0xd1f3fb }));
  hand.scale.setScalar(.025);
  hand.visible = false;
  scene.add(hand);
  return { reset, show: ({ trial, solution, cursor, pose, closing, penPlacement, fanucPose, angle, candidateAngle, followHinge, focus, fixture, orientationGuide }) => {
    const nextFixture = fixture?.id ?? "fridge";
    if (nextFixture !== fixtureId) {
      fixtureId = nextFixture;
      if (workbench) disposeFixture(workbench.root);
      for (const child of cabinetNodes) child.visible = !fixture;
      workbench = fixture ? workbenchGeometry(scene, fixture) : undefined;
      reset();
    }
    const record = trial ?? solution;
    if (record !== previousRoute) {
      previousRoute = record;
      route.clear();
    }
    if (record && !route.children.length) {
      const paint = trial ? paints.trial : paints.solution;
      const position = trial ? trial.xyz : solution.solution;
      const waypoints = trial ? trial.waypoints : solution.solution;
      route.add(polyline(position, trial ? .004 : .0055, paint, cylinder));
      for (const [index, waypoint] of waypoints.entries()) {
        const marker = new THREE.Mesh(point, paint);
        marker.position.fromArray(waypoint);
        marker.scale.setScalar(trial ? .0105 : .008);
        marker.userData.waypoint = index;
        route.add(marker);
      }
    }
    if (solution && !trial && route.children.length) {
      const reached = Math.floor((cursor ?? 1) * (solution.solution.length - 1));
      route.traverse((node) => {
        if (node.isMesh) node.material = node.userData.waypoint <= reached ? paints.solution : paints.planned;
      });
    }
    panel.emissiveIntensity = focus === "door" ? 1.6 : .1;
    handle.emissiveIntensity = focus === "handle" ? 1.8 : .25;
    hinge.scale.set(focus === "hinge" ? 1.5 : 1, 1, focus === "hinge" ? 1.5 : 1);
    candidateDoor.visible = !fixture && Number.isFinite(candidateAngle);
    if (candidateDoor.visible) candidateDoor.rotation.z = THREE.MathUtils.degToRad(candidateAngle);
    const poses = solution?.solution;
    const doorStart = THREE.MathUtils.degToRad(angle ?? 0);
    door.rotation.z = doorStart;
    const penGrip = Boolean(workbench?.penAxis);
    const handleWidth = workbench?.handleWidth;
    const gripperOffset = handleWidth ? crossGripOffset : orientationOffset;
    gripper.pose.visible = Boolean(pose) && !workbench?.sensor;
    if (poses?.length && cursor !== undefined) {
      const index = cursor * (poses.length - 1);
      const first = poses[Math.floor(index)];
      const second = poses[Math.ceil(index)];
      const mix = index - Math.floor(index);
      gripper.pose.position.copy(positionFrom.fromArray(first).lerp(positionTo.fromArray(second), mix));
      orientationFrom.fromArray(first, 3).slerp(orientationTo.fromArray(second, 3), mix);
      gripper.pose.quaternion.copy(orientationFrom).multiply(gripperOffset);
      if (followHinge) {
        const handleAngle = Math.atan2(gripper.pose.position.y, gripper.pose.position.x);
        const reference = Math.atan2(poses[0][1], poses[0][0]);
        door.rotation.z += THREE.MathUtils.euclideanModulo(handleAngle - reference + Math.PI, Math.PI * 2) - Math.PI;
      }
    } else if (pose) {
      gripper.pose.position.fromArray(pose);
      orientationFrom.fromArray(pose, 3);
      gripper.pose.quaternion.copy(orientationFrom).multiply(gripperOffset);
    }
    gripper.setGap(closing, handleWidth ? handleWidth / 2 + innerPadOffset : undefined);
    hand.visible = Boolean(pose && workbench?.sensor && !workbench.showFanucPose);
    if (hand.visible) hand.position.copy(gripper.pose.position);
    if (workbench?.rest) {
      if (penPlacement) {
        workbench.moving.position.fromArray(penPlacement);
        workbench.moving.quaternion.fromArray(penPlacement, 3);
      } else if (closing > .5) {
        workbench.moving.position.copy(gripper.pose.position);
        workbench.moving.quaternion.copy(orientationFrom);
      } else {
        workbench.moving.position.set(...workbench.rest);
        if (workbench.restOrientation) workbench.moving.quaternion.copy(workbench.restOrientation);
        else workbench.moving.quaternion.identity();
      }
    }
    if (workbench?.penAxis) {
      workbench.openingGuide.visible = orientationGuide;
      workbench.penAxis.visible = orientationGuide;
      workbench.penAxis.position.set(-.115, 0, 0)
        .applyQuaternion(workbench.moving.quaternion).add(workbench.moving.position);
      workbench.penAxis.setDirection(positionTo.fromArray(fixture.directions["pen axis"])
        .applyQuaternion(workbench.moving.quaternion));
    }
    let geometryLabel = workbench?.showFanucPose?.(fanucPose ?? {}) ?? "";
    if (fixture?.id === "typing") {
      geometryLabel = closing >= .99 ? "Gripper closed" : closing > 0 ? "Gripper closing" : "Gripper open";
      const { size, travel } = fixture.keycap;
      for (const { label, mesh, top, restZ } of workbench.keycaps) {
        const tipHeight = gripper.pose.visible && closing >= .99 ?
          gripper.tipHeightOver(mesh.position.x, mesh.position.y, size[0] / 2, size[1] / 2) : Infinity;
        const depth = THREE.MathUtils.clamp(top - tipHeight, 0, travel);
        mesh.position.z = restZ - depth;
        if (depth >= .0001) geometryLabel += ` · ${label} pressed ${(depth * 1000).toFixed(1)} mm`;
      }
    } else if (penPlacement) {
      geometryLabel = closing > 0 ? "Opening gripper · pen in cup" : "Gripper open · pen in cup";
    } else if (penGrip && (orientationGuide || closing > .5)) {
      const penDirection = positionTo.fromArray(fixture.directions["pen axis"])
        .applyQuaternion(workbench.moving.quaternion);
      const tilt = THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(penDirection.dot(up), -1, 1)));
      const jawAngle = angleBetweenAxes(penDirection, gripper.closingDirection(positionFrom));
      geometryLabel = `Pen tilt from vertical: ${tilt.toFixed(1)}°`;
      if (closing > .5) geometryLabel += ` · jaw motion to pen axis: ${jawAngle.toFixed(1)}°`;
    } else if (fixture?.id === "carrot" && (orientationGuide || closing > .5)) {
      const direction = positionTo.fromArray(fixture.directions["blade axis"]).applyQuaternion(workbench.moving.quaternion);
      if (closing > .5) {
        const jawAngle = angleBetweenAxes(direction, gripper.closingDirection(positionFrom));
        geometryLabel = `Jaw motion to knife axis: ${jawAngle.toFixed(1)}°`;
      }
      if (orientationGuide) {
        const angle = angleBetweenAxes(direction, positionFrom.fromArray(fixture.fixed["carrot axis"]));
        const normalDot = positionTo.fromArray(fixture.directions["blade normal"])
          .applyQuaternion(workbench.moving.quaternion).dot(up);
        const tilt = THREE.MathUtils.radToDeg(Math.asin(Math.min(1, Math.abs(normalDot))));
        geometryLabel += `${geometryLabel ? " · " : ""}Blade tilt from vertical: ${tilt.toFixed(1)}° · blade to carrot axis: ${angle.toFixed(1)}°`;
      }
    }
    geometryState.hidden = !geometryLabel;
    if (geometryState.textContent !== geometryLabel) geometryState.textContent = geometryLabel;
    render();
  } };
}
