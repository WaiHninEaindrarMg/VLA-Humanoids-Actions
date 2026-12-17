"""Paraphrased natural-language prompts for training and held-out evaluation.

Training on multiple paraphrases teaches the VLA to understand the *meaning*
of each command instead of memorizing one exact string. We hold out 1 unseen
paraphrase per action to test true language generalization!
"""

TRAIN_PROMPTS = {
    "sit": [
        "sit down on the chair",
        "take a seat behind you",
        "lower yourself onto the chair",
        "sit on the wooden chair",
        "bend your knees and sit down",
        "have a seat on the chair",
    ],
    "fight": [
        "fight the red robot",
        "throw punches forward",
        "box with the sparring partner",
        "raise your guard and punch",
        "start fighting",
        "do a left-right boxing combo",
    ],
    "fall": [
        "fall down to the floor",
        "lose your balance and collapse",
        "tumble sideways onto the ground",
        "fall over onto the floor",
        "collapse onto the ground",
        "drop to the ground",
    ],
    "pick_phone": [
        "green humanoid sees the phone on the ground, picks it up, and gives it to red",
        "pick up the phone from the ground and hand it to the red robot",
        "crouch down to pick the smartphone off the floor for red",
        "grab the phone on the ground and pass it to red",
        "green robot picks up the fallen phone and hands it to red",
        "retrieve the smartphone from the floor and deliver it to red",
    ],
}

# Never seen during training! Explicit robot names so viewers know exactly who acts.
TEST_PROMPTS = {
    "sit": "blue humanoid sit on the chair",
    "fight": "blue humanoid fight with the red humanoid",
    "fall": "blue humanoid fall onto the ground",
    "pick_phone": "green humanoid pick up the phone on the ground and give it to red humanoid",
}
