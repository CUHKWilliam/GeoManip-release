export const repository = "https://github.com/CUHKWilliam/GeoManip-release/blob/release/geomanip-demo/";
export const releaseRepository = "https://github.com/CUHKWilliam/GeoManip-release/tree/release/geomanip-demo/";
export const omniTasks = [
  {
    id: "fridge", title: "Open the fridge",
    cache: "vlm_query/fridge", scene: "configs/og_scene_file_fridge.json",
    phases: [
      { at: 0, title: "Reach the handle", geometry: "grasp", frame: "closed", parts: ["Handle", "Door panel", "Gripper"],
        note: "Score pre-grasp poses at the handle, solve the path from the current gripper pose, then move along it with the fingers open.",
        code: ["fridge_grasp", "grasp_score", "grasp", "hinge_mask", "parser", "path_solver", "queue"] },
      { at: 1.1, title: "Grip the handle", geometry: "grasp", close: true, frame: "grip", parts: ["Handle", "Gripper fingers"],
        note: "At the pre-grasp pose, GeoManip advances along the gripper’s approach axis and sends the close command. The fingers close across the handle.",
        code: ["grasp_action", "fridge_grasp", "grasp_score", "queue"] },
      { at: 2.75, title: "Rotate around the hinge", geometry: "hinge", frame: "open", parts: ["Door point cloud", "Hinge axis", "Handle"],
        note: "The door and handle move on a hinge arc. The published prompt estimates the hinge axis with PCA, rotates reference door points with Rodrigues’ formula and sums the pointwise residuals.",
        code: ["door", "fridge_hinge_path", "hinge_mask", "path_solver", "path_obj", "interpolation", "queue", "safe"] },
      { at: 4.2, title: "Hold the door open", geometry: "hinge", frame: "hold", hold: true, codeStage: 3, parts: ["Door panel", "Hinge axis"],
        note: "The footage holds the hinge-rotation subgoal. The paper evaluates success at an opening of at least 45°.",
        code: ["door", "fridge_hinge_path", "execute"] },
    ],
  },
  {
    id: "pen", title: "Insert the pen",
    cache: "vlm_query/pen-4", scene: "configs/og_scene_file_pen.json",
    phases: [
      { at: 0, title: "Locate and grasp the pen", gripAt: .90, parts: ["Pen body", "Cup opening", "Gripper fingers"],
        note: "Approach the horizontal pen and close the gripper. The released pipeline grounds object parts and selects a grasp candidate.",
        code: ["grasp_action", "grasp", "segment", "parser"] },
      { at: 2.45, title: "Lift and turn upright", parts: ["Pen axis", "Gripper", "Cup opening"],
        note: "Lift the pen clear of the table and reorient it so its axis approaches the cup opening normal.",
        code: ["pose", "path", "task"] },
      { at: 6.10, title: "Align over the opening", parts: ["Pen tip", "Pen axis", "Cup rim"],
        note: "Bring the upright pen toward the opening center. The shared path solver refines the motion toward the stage subgoal.",
        code: ["path", "pose", "interpolation", "segment"] },
      { at: 10.10, title: "Lower into the cup and release", gripAt: 11.05, gripDuration: .15, action: "release",
        parts: ["Pen tip", "Cup opening plane", "Gripper fingers"],
        note: "Lower the pen through the opening, then open the gripper and leave the pen in the cup.",
        code: ["execute", "release", "interpolation"] },
    ],
  },
  {
    id: "typing", title: "Type “hi”",
    cache: "vlm_query/computer-keyboard-2", scene: "configs/og_scene_file_computer-keyboard.json",
    phases: [
      { at: 0, title: "Close the gripper and orient above the keyboard", parts: ["Gripper tip", "Keyboard plane"],
        note: "Close the gripper first. Point the closed fingers down before pressing H and I.",
        code: ["segment", "parser", "pose"] },
      { at: 2.55, title: "Press the first key", parts: ["Gripper tip", "H key"],
        note: "The paper’s task specifies H first. The first downward tap is visible here.",
        code: ["pose", "path", "execute"] },
      { at: 4.45, title: "Lift and move to the next key", parts: ["Gripper tip", "Keyboard plane", "I key"],
        note: "Lift off before moving laterally to the next key. The paper identifies this lift as important for typing.",
        code: ["path", "interpolation", "pose"] },
      { at: 5.35, title: "Press the second key", parts: ["Gripper tip", "I key"],
        note: "The second downward tap completes the H-then-I sequence described in the paper.",
        code: ["execute", "pose", "path"] },
    ],
  },
  {
    id: "carrot", title: "Cut the carrot",
    cache: "vlm_query/carrot-6", scene: "configs/og_scene_file_carrot.json",
    phases: [
      { at: 0, title: "Approach and grasp the knife", gripAt: 1.10, gripDuration: .65,
        parts: ["Knife handle", "Gripper fingers"],
        note: "Approach the handle and establish the grasp before moving the knife.",
        code: ["grasp_action", "segment", "parser", "grasp"] },
      { at: 3.60, title: "Lift and turn the blade upright", parts: ["Knife heading", "Carrot axis", "Table plane"],
        note: "Lift the knife straight up from the table, then turn the edge downward at clearance.",
        code: ["blade", "pose", "path", "generator"] },
      { at: 4.70, title: "Position above the carrot", parts: ["Blade", "Carrot center"],
        note: "Move the blade over the carrot. The shared planner passes the selected subgoal to the path solver.",
        code: ["above", "path", "interpolation", "pose"] },
      { at: 6.10, title: "Lower the blade to cut", pathEndAt: 8.60, parts: ["Blade", "Carrot", "Table"],
        note: "Lower the blade from above the carrot to the cut point, then hold the final pose.",
        code: ["execute", "path", "pose"] },
    ],
  },
];

export const metaTasks = [
  { id: "shelf-place", title: "Shelf placement" },
  { id: "button-top", title: "Top-down button press" },
  { id: "button-side", title: "Side button press" },
  { id: "handle-press", title: "Handle press" },
];
export const fridgeConstraints = {
  grasp: [
    ["Approach ∥ door normal", "Meet the door face head-on.", "5 × (1 − |approach · normal|)"],
    ["Binormal ⟂ handle axis", "Close the fingers across the handle.", "5 × |binormal · handle axis|"],
  ],
  hinge: [
    ["Rotate the door about its hinge", "Fit the hinge axis and rotate the reference door points.", "Σᵢ ‖candidateᵢ − rotatedᵢ‖₂"],
    ["Keep the handle on the hinge arc", "Preserve the handle center’s distance to the hinge axis along the path.", "|radius_now − radius_at_grasp|"],
  ],
};
