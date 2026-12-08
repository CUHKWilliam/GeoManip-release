"""Generate GeoManip task and stage programs from the released prompt templates."""

import base64
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from geomanip.programs import load_stage_constraints, write_generated_constraints
from geomanip.vlm import query_vlm_model


def encode_image(image_path):
    return base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")


def parse_and_save_cost_fns(output, save_dir):
    return write_generated_constraints(output, save_dir)


class GeometricAndCodeGenerator:
    def __init__(self, config, prompt_template_path=None):
        self.config = config
        self.base_dir = str(Path(__file__).resolve().parent / "vlm_query")
        self.vlm_model = config.get("model", "chatgpt-4o-latest")
        self.temperature = config["temperature"]
        self.top_p = config["top_p"]
        self.client = None
        self.task_dir = None
        self.program_info = None
        template = prompt_template_path or Path(self.base_dir) / "prompt_template.txt"
        self.prompt_template = Path(template).read_text()
        self.query_history = [{
            "role": "system",
            "content": (
                "You are a helpful assistant that breaks down task, write geometric constraints, "
                "and write Python code for robot manipulation. Please learn from the knowledge as much "
                "as possible. Think carefully and reason step by step."
            ),
        }]

    def build_prompt_cost_functions(self, stage_num=None, prompt_text_only=False):
        template = self.prompt_template.split("<STEP SPLITTER>")[1]
        if stage_num is not None:
            template = template.replace("for each stage", f"for ONLY the {stage_num} stage")
        knowledge = (Path(self.base_dir) / "geometry_knowledge.txt").read_text()
        prompt = template.format(knowledge)
        if prompt_text_only:
            return prompt
        return {"role": "user", "content": [{"type": "text", "text": prompt}]}

    def build_prompt_geometry_constraints(self, img, instruction, task_dir, hint="", prompt_text_only=False):
        template = self.prompt_template.split("<STEP SPLITTER>")[0]
        knowledge = (Path(self.base_dir) / "geometry_constraints_prompt.txt").read_text()
        if hint:
            instruction = f"{instruction}. DETAILS: {hint}."
        prompt = template.format(instruction, knowledge)
        if prompt_text_only:
            return prompt

        image_path = Path(task_dir) / "query_img.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(image_path), img[..., ::-1]):
            raise OSError(f"Could not save the RGB observation to {image_path}")
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encode_image(image_path)}"}},
            ],
        }

    def _read_or_generate(self, prompt, cache):
        self.query_history.append(prompt)
        if cache.is_file():
            output = cache.read_text()
        else:
            if self.client is None:
                from openai import OpenAI

                self.client = OpenAI()
            stream = query_vlm_model(
                self.client, self.vlm_model, self.query_history, self.temperature, self.top_p, stream=True
            )
            content = []
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    content.append(chunk.choices[0].delta.content)
            output = "".join(content)
            if not output.strip():
                raise ValueError(f"The model returned an empty response for {cache.name}")
            cache.write_text(output)
        self.query_history.append({"role": "assistant", "content": output})
        return output

    def get_object_to_segment(self, output, save_dir):
        self.task_dir = Path(save_dir)
        self.program_info = parse_and_save_cost_fns(output, self.task_dir)
        self._save_metadata(self.program_info)
        return self.program_info["object_to_segment"]

    def _save_metadata(self, metadata):
        serializable = {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in metadata.items()
        }
        (Path(self.task_dir) / "metadata.json").write_text(json.dumps(serializable) + "\n")

    def task_decomposition_and_geometric_constraint_generation(self, img, instruction, task_dir=None, hint="", seed=None):
        if task_dir is None:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            task = instruction.lower().replace(" ", "_")
            task_dir = Path(self.base_dir) / f"{timestamp}_{task}"
        self.task_dir = Path(task_dir)
        prompt = self.build_prompt_geometry_constraints(img, instruction, self.task_dir, hint=hint)
        return self._read_or_generate(prompt, self.task_dir / "output_constraints.txt")

    def cost_fns_generation(self, fns_dict, task_dir=None):
        directory = task_dir if task_dir is not None else self.task_dir
        if directory is None:
            raise ValueError("A task directory is required to generate or load stage constraints.")
        self.task_dir = Path(directory)
        self.task_dir.mkdir(parents=True, exist_ok=True)
        metadata_file = self.task_dir / "metadata.json"
        if metadata_file.is_file() and any(self.task_dir.glob("stage_*_constraints.txt")):
            self.program_info = json.loads(metadata_file.read_text())
        else:
            prompt = self.build_prompt_cost_functions()
            output = self._read_or_generate(prompt, self.task_dir / "output_geometric_constraints.txt")
            self.get_object_to_segment(output, self.task_dir)
        return load_stage_constraints(self.task_dir, self.program_info["num_stage"], fns_dict, include_target=True)
