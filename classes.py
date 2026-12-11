"""Object classes shared by scene.py, collect_server.py and label_server.py.

2026-11-27 (user): GENERIC type + pose, not product names, so a policy / detector trained on our objects can
handle Test 2 (another team's objects of the same categories). The rule recognizer in scene.py still uses our
product cues internally (RULE names below); they map onto these generic classes.
"""

CLASSES = ["paper_ball", "carton_standing", "carton_lying", "snack_bag", "vinyl_bundle",
           "bottle_standing", "bottle_lying", "cup_standing", "cup_lying"]          # YOLO class ids = index

KO = {"paper_ball": "종이공", "carton_standing": "종이팩 세움", "carton_lying": "종이팩 누움",
      "snack_bag": "과자봉지", "vinyl_bundle": "묶은 비닐",
      "bottle_standing": "플라스틱병 세움", "bottle_lying": "플라스틱병 누움",
      "cup_standing": "플라스틱컵 세움", "cup_lying": "플라스틱컵 누움"}

COLOUR = {"paper_ball": "blue", "carton_standing": "blue", "carton_lying": "blue",
          "snack_bag": "green", "vinyl_bundle": "green",
          "bottle_standing": "red", "bottle_lying": "red", "cup_standing": "red", "cup_lying": "red"}

NOUN = {"paper_ball": "paper ball", "carton_standing": "paper carton", "carton_lying": "paper carton",
        "snack_bag": "snack bag", "vinyl_bundle": "vinyl bundle",
        "bottle_standing": "plastic bottle", "bottle_lying": "plastic bottle",
        "cup_standing": "plastic cup", "cup_lying": "plastic cup"}

# rule-recognizer name -> (generic class, variant). The variant only picks the grasp rule (chocopie front/back).
FROM_RULE = {"paper": ("paper_ball", None), "picnic_standing": ("carton_standing", None),
             "picnic_lying": ("carton_lying", None), "chocopie_front": ("snack_bag", "front"),
             "chocopie_back": ("snack_bag", "back"), "vinyl": ("vinyl_bundle", None),
             "yakult_standing": ("bottle_standing", None), "yakult_lying": ("bottle_lying", None),
             "yoplait_standing": ("cup_standing", None), "yoplait_lying": ("cup_lying", None)}

# the class ids used before 2026-11-27 (product names), for migrating old labels
OLD_CLASSES = ["paper", "picnic_standing", "picnic_lying", "chocopie_front", "chocopie_back", "vinyl",
               "yakult_standing", "yakult_lying", "yoplait_standing", "yoplait_lying"]

# kind (type without pose) of each class, its Korean name, and the dimensions used to guess the pose from the
# image when only the kind is known (CLIP): footprint (cm across when standing) and height
KIND = {c: c.replace("_standing", "").replace("_lying", "") for c in CLASSES}
KIND_KO = {"paper_ball": "종이공", "carton": "종이팩", "snack_bag": "과자봉지", "vinyl_bundle": "묶은 비닐",
           "bottle": "플라스틱병", "cup": "플라스틱컵"}
POSED = {"carton": (4.8, 11.9), "bottle": (3.5, 7.5), "cup": (6.2, 5.5)}
