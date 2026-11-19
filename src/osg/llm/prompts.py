"""Prompt templates for room labeling, frontier scoring and target
verification. All prompts demand a strict JSON response.
"""
from __future__ import annotations

ROOM_TYPES = [
    "bedroom", "living room", "kitchen", "bathroom", "dining room",
    "hallway", "office", "closet", "laundry room", "garage", "other",
]

ROOM_LABEL_SYSTEM = (
    "You classify indoor rooms from the objects observed in them. "
    "Answer with JSON only."
)

ROOM_LABEL_USER = """Objects observed in this room: {objects}
Choose the most likely room type from: {room_types}
Respond as JSON: {{"room_type": "<type>"}}"""


FRONTIER_SCORE_SYSTEM = (
    "You are guiding a robot searching an unseen house for a target object. "
    "Given the rooms and objects mapped so far, rate how promising each "
    "unexplored frontier is for finding the target. Use typical house layouts "
    "and object co-occurrence. Answer with JSON only."
)

FRONTIER_SCORE_USER = """Target object: {target}

Scene mapped so far:
{scene_text}

Unexplored frontiers (with nearby mapped objects):
{frontier_text}

{image_note}Rate each frontier with a probability in [0, 1] that exploring it leads
toward the target. Respond as JSON: {{"scores": {{"<frontier_id>": <prob>, ...}}}}"""

VERIFY_SYSTEM = (
    "You help a robot double-check its object detector. You are shown the full "
    "camera image with ONE candidate object outlined by a red bounding box. "
    "Judge only the object inside the red box, using the rest of the scene as "
    "context. Reject only clearly mislabeled objects; partial views or unusual "
    "angles of the right category count as correct. Answer with JSON only."
)

# Describe-then-decide: making the model describe the boxed object first grounds
# the decision (direct yes/no flipped on borderline cases in prompt-lab tests;
# the description-anchored variant was correct on all references). The full
# image + red box gives the VLM scene context a bare crop loses.
VERIFY_USER = """The image has one object outlined by a red bounding box. First describe the
object inside the red box, then decide: is the object inside the red box a {target},
even partially or occluded?
Respond as JSON: {{"description": "<short>", "is_target": true/false, "confidence": <0-1>}}"""


# Forced-choice variant: rather than confirm one label (which the VLM tends to
# agree with), show the full category list and make it commit to the single best
# match -- a detector mislabel (table called a chair) then gets named correctly
# and rejected. The candidate categories are the HM3D ObjectNav goal set; "none"
# lets the VLM reject an object that matches nothing in the list.
OBJECTNAV_CATEGORIES = ["chair", "bed", "sofa", "toilet", "plant", "tv monitor"]

VERIFY_CHOICE_SYSTEM = (
    "You help a robot identify an object. You are shown the full camera image "
    "with ONE object outlined by a red bounding box. From the given list of "
    "categories, choose the SINGLE category that best matches the object inside "
    "the red box; if it clearly matches none of them, answer \"none\". Judge only "
    "the boxed object, using the rest of the scene as context. Answer with JSON only."
)

VERIFY_CHOICE_USER = """Categories: {categories}.
First describe the object inside the red bounding box, then choose the single
best-matching category from the list above (or "none" if it fits none).
Respond as JSON: {{"description": "<short>", "category": "<one category or none>", "confidence": <0-1>}}"""


# ASCENT's forced-choice prompts.
ASCENT_RANK_SYSTEM = (
    "You are an AI assistant with advanced spatial reasoning capabilities. "
    "Your task is to choose the optimal option to find the target object."
)
ASCENT_RANK_EXAMPLE = """Example Input:
{
    "Goal": "toilet",
    "Prior Probabilities between Room Type and Goal Object": [
        "Bathroom": 90.0%,
        "Bedroom": 10.0%
    ],
    "Area Descriptions": [
        "Area 1": "a bathroom containing objects: shower, towel",
        "Area 2": "a bedroom containing objects: bed, nightstand",
        "Area 3": "a garage containing objects: car"
    ]
}
Example Response:
{"Index": "1", "Reason": "Shower and towel in Bathroom indicate toilet location, with high probability (90.0%)."}"""
ASCENT_RANK_USER = """You need to select the optimal area based on prior probabilistic data and environmental context.
You need to answer the question in the following JSON format:
{example}
Now answer question:
Input:
{{
    "Goal": "{target}",
    "Prior Probabilities between Room Type and Goal Object": [
{priors}
    ],
    "Area Descriptions": [
{areas}
    ]
}}"""

FLOOR_DECISION_SYSTEM = ASCENT_RANK_SYSTEM
FLOOR_DECISION_EXAMPLE = """Example Input: {"Goal": "bed", "Floor Descriptions": ["Floor 1", "Floor 2"]}
Example Response: {"Index": "2", "Reason": "The bedroom is most likely upstairs."}"""
FLOOR_DECISION_USER = """You need to select the optimal floor based on prior probabilistic data and environmental context.
You need to answer the question in the following JSON format:
{example}
Now answer question:
Input:
{{
    "Goal": "{target}",
    "Prior Probabilities between Floor and Goal Object": [
{floor_priors}
    ],
    "Prior Probabilities between Room Type and Goal Object": [
{room_priors}
    ],
    "Floor Descriptions": [
{floors}
    ]
}}"""

