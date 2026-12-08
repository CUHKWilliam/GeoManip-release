"""Execute cached GeoManip stage programs through Meta-World."""

import json
import os

import numpy as np

from utils import (
    get_config,
    print_opt_debug_dict,
)
import utils
from subgoal_solver import SubgoalSolver
from geomanip.programs import load_stage_constraints
from .geometry import get_point_cloud

def release():
    pass


class CachedTaskRunner:
    def __init__(self, config_path):
        global_config = get_config(config_path=str(config_path))
        self.part_to_pts_dict = []
        self.path_constraint_state = {}
        self.global_config = global_config
        self.config = global_config['main']
        self.grasp_state = 0
        self._grasp_center = None

    def _grasp_candidate(self, name):
        if not name.strip():
            position = self.env.get_endeff_pos()
        else:
            points = self.env.get_part_to_pts_dict()[-1][name]
            self._grasp_center = points.mean(axis=0)
            position = self._grasp_center + np.array([0., 0., 0.1])
        return {"subgoal_pos": np.r_[position, 0., 0., 0., 1.]}

    def move(self, from_xyz, to_xyz, p):
        error = to_xyz - from_xyz
        response = p * error
        return response

    def _execute_grasp_action(self, grasping_object_part):
        if self.env.is_grasping:
            return
        if self._grasp_center is None:
            grasp_pos = self.env.get_endeff_pos()
        else:
            grasp_pos = self._grasp_center + np.array([0.0, 0.0, -0.1])
        cnt = 0
        while True:
            prev_pos = self.env.get_endeff_pos()
            next_action2 = self.move(prev_pos, to_xyz=grasp_pos[:3], p=5.)
            next_action2 = np.append(next_action2, np.array([-1]))
            obs, reward, done, info = self.env.step(next_action2, self.camera, self.resolution)
            print("error:", np.linalg.norm(prev_pos - grasp_pos[:3]))
            if np.linalg.norm(prev_pos - grasp_pos[:3]) < .01 or cnt > 50:
                break
            cnt += 1
        for _ in range(10):
            obs, reward, done, info = self.env.step(np.r_[np.zeros(3), 1], self.camera, self.resolution)
        self.env.is_grasping = True
        self.env.grasping_object_part = grasping_object_part
        return

    def execute(self, program_dir, seed=None):
        self._grasp_center = None
        init_pos = np.array([-0.11897422,  0.47456859,  0.5744534])
        for _ in range(30):
            prev_pos = self.env.get_endeff_pos()
            next_action2 = self.move(prev_pos, to_xyz=init_pos, p=5)
            gripper = np.array([-1])
            next_action2 = np.append(next_action2, gripper)
            self.env.step(next_action2, self.camera, self.resolution)
        self.subgoal_solver = SubgoalSolver(self.global_config['subgoal_solver'], self.env.reset_joint_pos)

        with open(os.path.join(program_dir, 'metadata.json'), 'r') as f:
            self.program_info = json.load(f)
        utils.ENV = self.env
        self.env.register_keypoints(self.program_info['object_to_segment'], program_dir, self.camera, self.resolution, seed=seed)
        functions_dict = {
            "grasp": self._grasp_candidate,
            "release": release,
            "env": self.env,
            "np": np,
            "segment": get_point_cloud,
            "get_point_cloud": get_point_cloud
        }
        self.constraint_fns, self.constraint_fns_code = load_stage_constraints(
            program_dir, self.program_info["num_stage"], functions_dict, include_target=True
        )
        self.path_constraint_state = {
            str(constraint): 0
            for stage in self.constraint_fns.values()
            for constraint in stage["path"]
        }

        # main loop
        self.last_sim_step_counter = -np.inf
        self._update_stage(1)
        done = False
        while True:
            self.curr_ee_pose = np.concatenate([self.env.get_endeff_pos(), np.array([0,0,0,1])])
            self.curr_joint_pos = self.env.get_env_state()[0].qpos
            if self.stage > 1:
                path_constraints = self.constraint_fns[self.stage]['path']
                for constraints in path_constraints:
                    if self.path_constraint_state[str(constraints)] == 0:
                        continue
                    violation = constraints()
                    if violation > self.config['constraint_tolerance']:
                        backtrack = True
                        break

            next_subgoal = self._get_next_subgoal(from_scratch=self.first_iter)
            if next_subgoal is None:
                ## release gripper
                pass
            else:
                prev_ee_pos = self.env.get_endeff_pos()
                next_path = np.array([next_subgoal])
                self.first_iter = False
                self.action_queue = next_path.tolist()
                # determine if we proceed to the next stage
                count = 0
                while len(self.action_queue) > 0: #  and count < self.config['action_steps_per_iter']:
                    next_action = self.action_queue.pop(0)
                    precise = len(self.action_queue) == 0
                    cnt = 0
                    while True:
                        prev_pos = self.env.get_endeff_pos()
                        next_action2 = self.move(prev_pos, to_xyz=next_action[:3], p=5)
                        if self.env.is_grasping:
                            gripper = np.array([1])
                        else:
                            gripper = np.array([-1])
                        next_action2 = np.append(next_action2, gripper)
                        try:
                            obs, reward, done, info = self.env.step(next_action2, self.camera, self.resolution)
                        except ValueError as error:
                            if "Maximum path length" not in str(error):
                                raise
                            return False, True
                        done = info['success']
                        if done:
                            break
                        if np.linalg.norm(prev_pos - next_action[:3]) < 0.01 or cnt > 50:
                            break
                        cnt += 1
                    count += 1

            if len(self.action_queue) == 0 or done:
                if self.grasp_state == 1:
                    self._execute_grasp_action(self.grasping_object_part)
                else:
                    self._execute_release_action()
                # if completed, save video and return
                if self.stage == self.program_info['num_stage']:
                    return done, False
                # progress to next stage
                self._update_stage(self.stage + 1)


    def _get_next_subgoal(self, from_scratch):
        subgoal_constraints = self.constraint_fns[self.stage]['subgoal']
        path_constraints = []
        code = self.constraint_fns_code[self.stage]['subgoal']
        self.env.update_moving_part_names()
        result = subgoal_constraints[0]()
        if isinstance(result, dict):
            ## grasping
            subgoal_pose = result['subgoal_pos']
            debug_dict = {}
            self.grasp_state = 1
            self.grasping_object_part = code.split('grasp("')[1].split('")')[0]
        elif result is None:
            self.grasp_state = 0
            subgoal_pose = None
            debug_dict = {}
        else:
            subgoal_pose, debug_dict = self.subgoal_solver.solve(
                                                    self.curr_ee_pose,
                                                    self.env.get_part_to_pts_dict(),
                                                    self.env.get_moving_part_names(),
                                                    subgoal_constraints,
                                                    path_constraints,
                                                    False,
                                                    self.curr_joint_pos,
                                                    from_scratch=from_scratch,
                                                    pos_only=True)
        debug_dict['stage'] = self.stage
        print_opt_debug_dict(debug_dict)
        return subgoal_pose

    def _update_stage(self, stage):
        # update stage
        self.stage = stage
        self.env.replay_stage = stage
        # clear action queue
        self.action_queue = []
        # update keypoint movable mask
        self.first_iter = True

    def _execute_release_action(self):
        if not self.env.is_grasping:
            return
        done2 = False
        for _ in range(30):
            obs, reward, done, info = self.env.step(np.r_[np.zeros(3), -1], self.camera, self.resolution)
            if done:
                done2 = True
        self.env.is_grasping = False
        return done2
