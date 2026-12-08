"""Build multimodal prompts and query the configured VLM client."""

import base64
from pathlib import Path


def encode_image(image_path):
    """Encode the small PNG image used by the segmentation prompts."""
    import cv2

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read prompt image {image_path}")
    width, height = max(1, image.shape[1] // 2), max(1, image.shape[0] // 2)
    image = cv2.resize(image, (width, height))
    scale = 100 / max(width, height)
    dims = max(1, int(width * scale)), max(1, int(height * scale))
    image = cv2.resize(image, dims)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Could not encode prompt image {image_path}")
    return base64.b64encode(encoded).decode("utf-8")


def parse_prompt(prompt_path, prompt):
    content = []
    for index, part in enumerate(prompt.split("<IMAGE>")):
        image_name, separator, caption = part.partition("</IMAGE>")
        if index and separator:
            image_path = Path(prompt_path) / image_name
            if image_path.is_file():
                image = encode_image(image_path)
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}})
        content.append({"type": "text", "text": caption if separator else part})
    return content


def query_vlm_model(client, model, messages, temperature, top_p, stream=False):
    sampling = {} if "o1" in model else {"temperature": temperature, "top_p": top_p}
    completion = client.chat.completions.create(model=model, messages=messages, stream=stream, **sampling)
    return completion if stream else completion.choices[0].message.content
