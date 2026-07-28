"""Prompt definitions for FLUX.2 Klein edits.

Kept separate from config.yaml because prompts are content, not deployment
config — editors/designers should be able to change them without touching
model/server settings.
"""

DEFAULT_PROMPT = "turn the framed person into a superhero in a dynamic comic book style"

# Named presets a client/UI can offer the user to pick from instead of typing free text.
PROMPT_PRESETS: dict[str, str] = {
    "superman": "turn the framed person into Superman, wearing a blue suit with a red cape and the S emblem",
    "comic_hero": "turn the framed person into a dynamic superhero in a comic book illustration style, bold outlines and vivid colors",
    "caped_hero": "turn the framed person into a caped superhero flying through the sky, dramatic lighting",
    "armored_hero": "turn the framed person into a futuristic armored superhero, glowing energy accents",
    "watercolor": "repaint the framed person as a soft watercolor portrait painting",
}

DEFAULT_NEGATIVE_PROMPT = "blurry, low quality, distorted, artifacts"
