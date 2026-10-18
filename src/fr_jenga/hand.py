"""The real Franka Hand (Menagerie's ``franka_emika_panda/hand.xml``, same hardware) on the FR3 flange.

The hand is spliced into the survey world with every name prefixed ``fh_``: visual and collision meshes, the
two sliding fingers (``fh_finger_joint1/2``, 0-0.04 m each, so total opening = sum), fingertip pads and the
contact excludes. It is mounted where the real hand is: 0.107 m beyond link 7 (the flange) and turned
-45 degrees about z, the rotation of libfranka's default ``F_T_EE`` (the TCP is 0.1034 m beyond the flange).
Actuators, tendon and equality are not imported: the survey world is kinematic and sets the fingers directly.
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

PREFIX = "fh_"
HAND_XML = Path(__file__).resolve().parents[2] / "vendor" / "mujoco_menagerie" / "franka_emika_panda" / "hand.xml"
FINGER_JOINTS = (PREFIX + "finger_joint1", PREFIX + "finger_joint2")
MAX_OPENING = 0.08  # m, both fingers together
# From the collision hull of hand.xml in the hand frame (origin at the flange, z toward the fingers, y the finger axis):
HAND_TOP_X = 0.0317  # broad faces of the plastic body at x = +-31.7 mm
HAND_END_Z = 0.0709  # the plastic body ends here; the fingers start at 0.0584 and reach 0.113


def attach_franka_hand(world: ET.Element, link7: ET.Element, hand_path: Path = HAND_XML) -> None:
    """Splice the hand into ``world`` as a child of ``link7`` (flange at link 7 + 0.107 m along z)."""
    if not hand_path.exists():
        raise FileNotFoundError(f"Franka Hand model not found: {hand_path}. Run scripts/setup.sh (sparse-checks out franka_emika_panda).")
    hand = ET.parse(hand_path).getroot()
    assets = hand_path.parent / "assets"
    for node in hand.iter():
        for key in ("class", "childclass", "material", "mesh", "joint", "body1", "body2", "joint1", "joint2", "tendon"):
            if node.get(key):
                node.set(key, PREFIX + node.get(key))
        if node.tag == "default" and node.get("class"):
            pass  # handled above through the "class" attribute
        if node.get("name"):
            node.set("name", PREFIX + node.get("name"))
        if node.tag == "mesh" and node.get("file"):
            node.set("name", PREFIX + (node.get("name", "").removeprefix(PREFIX) or Path(node.get("file")).stem))
            node.set("file", str((assets / node.get("file")).resolve()))
        if node.tag == "joint":
            node.set("frictionloss", "0")
    for section_name in ("default", "asset"):
        imported = hand.find(section_name)
        section = world.find(section_name)
        if section is None:
            section = ET.SubElement(world, section_name)
        section.extend(copy.deepcopy(list(imported)))
    contact = world.find("contact")
    if contact is None:
        contact = ET.SubElement(world, "contact")
    for exclude in hand.findall("contact/exclude"):
        contact.append(copy.deepcopy(exclude))
    body = hand.find("worldbody/body")
    assert body is not None
    body.set("pos", "0 0 0.107")
    body.set("quat", "0.9238795 0 0 -0.3826834")  # F_T_EE rotation of the default hand: -45 deg about z
    link7.append(copy.deepcopy(body))
