"""Every robot in a MuJoCo Menagerie checkout, one after the other: learn it, reach with it, one line each.

    python bench/zoo.py path/to/mujoco_menagerie [names...] [workers=6] [stereo] [out=folder]

The collection is not in this repo: https://github.com/google-deepmind/mujoco_menagerie
A model with no joints, or one driven by muscles, is not in the list.
"""
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

ZOO = {
    # arms
    "agilex_piper": "agilex_piper/piper.xml",
    "arx_l5": "arx_l5/arx_l5.xml",
    "dynamixel_2r": "dynamixel_2r/dynamixel_2r.xml",
    "fanuc_crx5ia": "fanuc_crx5ia/crx5ia.xml",
    "flexiv_rizon4": "flexiv_rizon4/flexiv_rizon4.xml",
    "franka_panda": "franka_emika_panda/panda.xml",
    "franka_fr3": "franka_fr3/fr3.xml",
    "google_robot": "google_robot/robot.xml",
    "i2rt_yam": "i2rt_yam/yam.xml",
    "kinova_gen3": "kinova_gen3/gen3.xml",
    "kuka_iiwa_14": "kuka_iiwa_14/iiwa14.xml",
    "low_cost_arm": "low_cost_robot_arm/low_cost_robot_arm.xml",
    "sawyer": "rethink_robotics_sawyer/sawyer.xml",
    "robotis_omy": "robotis_omy_3m/omy_3m.xml",
    "so101": "robotstudio_so101/so101.xml",
    "seeed_rebot": "seeed_rebot_devarm/seeed_rebot_devarm.xml",
    "trossen_vx300s": "trossen_vx300s/vx300s.xml",
    "trossen_wx250s": "trossen_wx250s/wx250s.xml",
    "trossen_wxai": "trossen_wxai/wxai_follower.xml",
    "so_arm100": "trs_so_arm100/so_arm100.xml",
    "ufactory_lite6": "ufactory_lite6/lite6_gripper_narrow.xml",
    "ufactory_xarm7": "ufactory_xarm7/xarm7.xml",
    "unitree_z1": "unitree_z1/z1_gripper.xml",
    "ur5e": "universal_robots_ur5e/ur5e.xml",
    "ur10e": "universal_robots_ur10e/ur10e.xml",
    # two arms
    "aloha": "aloha/aloha.xml",
    "franka_fr3_duo": "franka_fr3_duo/fr3_duo.xml",
    # hands and grippers
    "leap_hand": "leap_hand/right_hand.xml",
    "robotiq_2f85": "robotiq_2f85/2f85.xml",
    "shadow_dexee": "shadow_dexee/shadow_dexee.xml",
    "shadow_hand": "shadow_hand/right_hand.xml",
    "sharpa_wave": "sharpa_wave/right_hand.xml",
    "aero_hand": "tetheria_aero_hand_open/right_hand.xml",
    "umi_gripper": "umi_gripper/umi_gripper.xml",
    "allegro_hand": "wonik_allegro/right_hand.xml",
    # four legs
    "anymal_b": "anybotics_anymal_b/anymal_b.xml",
    "anymal_c": "anybotics_anymal_c/anymal_c.xml",
    "barkour_v0": "google_barkour_v0/barkour_v0.xml",
    "barkour_vb": "google_barkour_vb/barkour_vb.xml",
    "spot": "boston_dynamics_spot/spot.xml",
    "spot_arm": "boston_dynamics_spot/spot_arm.xml",
    "unitree_a1": "unitree_a1/a1.xml",
    "unitree_go1": "unitree_go1/go1.xml",
    "unitree_go2": "unitree_go2/go2.xml",
    # two legs
    "cassie": "agility_cassie/cassie.xml",
    "apollo": "apptronik_apollo/apptronik_apollo.xml",
    "berkeley_humanoid": "berkeley_humanoid/berkeley_humanoid.xml",
    "booster_t1": "booster_t1/t1.xml",
    "dyna_taku": "dyna_taku/taku.xml",
    "fourier_n1": "fourier_n1/n1.xml",
    "talos": "pal_talos/talos.xml",
    "adam_lite": "pndbotics_adam_lite/adam_lite.xml",
    "robotis_op3": "robotis_op3/op3.xml",
    "toddlerbot": "toddlerbot_2xc/toddlerbot_2xc.xml",
    "unitree_g1": "unitree_g1/g1.xml",
    "unitree_g1_hands": "unitree_g1/g1_with_hands.xml",
    "unitree_h1": "unitree_h1/h1.xml",
    # on wheels
    "stretch_3": "hello_robot_stretch_3/stretch.xml",
    "tiago": "pal_tiago/tiago.xml",
    "tiago_dual": "pal_tiago_dual/tiago_dual.xml",
    "rby1": "rainbow_robotics_rby1/rby1a_1.2.xml",
    "tidybot": "stanford_tidybot/tidybot.xml",
    # not a robot
    "fruit_fly": "flybody/fruitfly.xml",
}


def _hidden(path, truth, unseen) -> list:
    """Of the parts that were not found, the ones nobody could have: moving them changes nothing a camera can see.

    A bare wrist flange is round. It turns, and looks the same. The whole
    view is asked, and then a close one around the joint, since a small part
    can be plain close up and lost from afar: that one was missed, not hidden.
    """
    from scipy.spatial import cKDTree

    from lamportos.sim import SimBody

    if not unseen:
        return []
    body, out = SimBody(path), []
    home, size = body.read(), float(np.ptp(body.see(), 0).max())
    motor = dict(zip(truth["name"], range(len(truth["name"])), strict=True))
    motor.update({a["name"]: a["motor"] for a in truth.get("also", [])})
    spot = dict(zip(truth["name"], truth["point"], strict=True))
    spot.update({a["name"]: a["point"] for a in truth.get("also", [])})

    def changes(where) -> int:
        first = body.see(*where)
        if len(first) < 50:
            return 0
        grain, most = float(np.percentile(cKDTree(body.see(*where)).query(first)[0], 99)), 0
        for sign in (1, -1):
            want = home.copy()
            want[motor[name]] += sign * 1e7
            body.command(want)
            now = body.see(*where)
            most = max(most, int((cKDTree(now).query(first)[0] > 1.5 * grain).sum()) if len(now) else len(first))
            body.command(home)
        return most

    for name in unseen:
        if changes(()) < 40 and changes((np.asarray(spot[name], float), 0.12 * size)) < 40:
            out.append(name)
    return out


def one(name, path, camera=None, per_limb=3, keep=None, tries=3):
    from bench.reach import trial
    from bench.score import score
    from lamportos import discover
    from lamportos.model import Model
    from lamportos.sim import CAMERAS, SimBody

    start = time.time()
    try:
        body = SimBody(path, camera=CAMERAS.get(camera))
        said = []
        skeleton = discover(body, say=said.append)
        s = score(skeleton, body.truth())
        out = {k: v for k, v in s.items() if k != "rows"}
        out["wrong"] = [r["name"] for r in s["rows"] if r["seen"] and not (r["kind"] and r["parent"] and r["axis_deg"] < 3)]
        out["unseen"] = [r["name"] for r in s["rows"] if not r["seen"]]
        out["left"] = [j.motor for j in skeleton.joints if j.why]
        out["learn_s"], out["said"] = time.time() - start, said
        model = Model(skeleton)
        if keep:  # the skeleton as it came out and the model built from it, so nothing has to be learned twice
            import pickle

            pickle.dump(skeleton, open(f"{keep}/{name}.pkl", "wb"))
            model.save(f"{keep}/{name}.npz")
        out["minutes"] = skeleton.clock["minutes"]
        out["hidden"] = _hidden(path, body.truth(), out["unseen"])
        rows = trial(body, model, per_limb)
        out["limbs"] = len({r["link"] for r in rows})
        out["reach"] = [r["miss"][min(1, len(r["miss"]) - 1)] for r in rows]
        out["blind"] = [r["miss"][0] for r in rows]
        from bench.carry import carry
        from lamportos.robot import Robot

        out["hands"] = [len(h.fingers) for h in Robot(None, model).hands]
        out["carry"] = [r for r in (carry(path, model, seed) for seed in range(tries)) if r]
    except Exception:
        out = {"error": traceback.format_exc(limit=4).strip().splitlines()[-1][:200], "trace": traceback.format_exc(limit=6)}
    out["name"], out["took"] = name, time.time() - start
    return out


def line(r) -> str:
    if "error" in r and "motors" not in r:
        return f"{r['name']:18s} FAILED after {r['took']:.0f} s: {r['error']}"
    parts = r.get("parts", r["motors"])
    text = (
        f"{r['name']:18s} {r['motors']:3d} motors" + (f" moving {parts} parts" if parts != r["motors"] else "") + f", {r['seen']:3d} reported, "
        f"{r['parent']:3d} on the right part, {len(r['wrong']) + r.get('extra', 0):2d} wrong, "
        f"axis {r['axis_deg']:.2f} deg ({r['axis_deg_worst']:.2f}), units {r['scale_pct']:.2f} %, travel right for {r['range']}, {r['looks']} looks"
    )
    if r.get("hidden"):
        text += f", {len(r['hidden'])} of the missing cannot be seen to move"
    if "minutes" in r:
        text += f", {r['minutes']:.0f} min of robot time"
    if r.get("reach"):
        miss = np.array(r["reach"]) * 1e3
        text += f"; {r['limbs']} limbs, reach {np.median(miss):.2f} mm ({miss.max():.2f})"
    if r.get("carry"):
        text += f"; carried {sum(bool(c.get('done')) for c in r['carry'])} of {len(r['carry'])}"
    if "error" in r:
        text += f"; then FAILED: {r['error']}"
    return text + f"; {r['took']:.0f} s"


if __name__ == "__main__":
    args = [a for a in sys.argv[2:] if "=" not in a and a not in ("stereo", "handheld")]
    workers = next((int(a.split("=")[1]) for a in sys.argv[2:] if a.startswith("workers=")), 6)
    camera = next((a for a in sys.argv[2:] if a in ("stereo", "handheld")), None)
    root, names = Path(sys.argv[1]), args or list(ZOO)
    out = Path(next((a.split("=")[1] for a in sys.argv[2:] if a.startswith("out=")), "bench/out/zoo" + (f"_{camera}" if camera else "")))
    out.mkdir(parents=True, exist_ok=True)
    done = []
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(one, name, str(root / ZOO[name]), camera, 3, str(out)) for name in names]
        for job in as_completed(jobs):
            r = job.result()
            done.append(r)
            print(line(r), flush=True)
            (out / f"{r['name']}.json").write_text(json.dumps(r, default=float))
    whole = [r for r in done if "motors" in r and not r["wrong"] and not r.get("extra") and not set(r["unseen"]) - set(r.get("hidden", []))]
    print(f"{len(done)} robots, {sum('motors' in r for r in done)} learned, every joint that can be seen to move reported and right in {len(whole)}")
