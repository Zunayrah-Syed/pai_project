"""
dual_cam_calibrate_autosave.py
--------------------------------
Teaches the computer where the FLOOR is for ONE camera (autosave version).

    python dual_cam_calibrate_autosave.py LEFT
    python dual_cam_calibrate_autosave.py RIGHT
    python dual_cam_calibrate_autosave.py LEFT --finish     (no window: use the saved points)

Run it from the folder that contains dual_cam_common.py.

HOW TO USE IT
  1. A live picture appears. Press SPACE (picture window selected) OR type  s  in the
     terminal to freeze it.
  2. Click the centre of a floor marker. The terminal asks for its real position:
     type   x y   in metres (for example  -0.6 2.0)  and press Enter.
     x = sideways from the spot under the cameras (right = +), y = forward.
  3. Repeat for 6 to 8 markers SPREAD OVER THE WHOLE AREA (near, far, left, right).
  4. Type  f  in the terminal to finish.

EVERYTHING CAN BE TYPED IN THE TERMINAL (the picture window never has to be selected):
     s = freeze the picture      f = finish      u = undo last point
     l = list the points         c = cancel the click you just made
     clear = delete the saved draft points of this camera      q = quit
  (the keys f / u / q also work when the picture window is selected)

AUTOSAVE
  * Every point is written to  dual_cam_calibration_draft.json  the moment you enter it.
    Starting the script again for the same camera RESUMES from those points.
  * From 4 points on, dual_cam_calibration.json is updated after every point, so a usable
    calibration exists even if the window is closed or the program is stopped.
  * Before the first overwrite of an existing calibration a backup copy is made
    (dual_cam_calibration.json.<time>.bak).
"""

import json
import os
import queue
import shutil
import sys
import threading
import time

import cv2
import numpy as np

from dual_cam_common import (
    CALIB_FILE,
    FRAME_H,
    FRAME_W,
    LEFT_INDEX,
    RIGHT_INDEX,
    CameraThread,
    pixel_to_world,
)

WINDOW = "Calibration - click the floor markers"
DRAFT_FILE = "dual_cam_calibration_draft.json"

cmd_q = queue.Queue()                      # lines typed in the terminal
frame_size = [FRAME_W, FRAME_H]            # replaced by the real picture size once frozen
_backup_done = set()                       # cameras whose old calibration was already backed up


# ----------------------------- helpers -----------------------------

def put_text(img, text, org, color=(255, 255, 255), scale=0.55):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def load_json_safe(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def parse_coords(text):
    """'-0.6 2.0' or '-0.6, 2.0' -> (-0.6, 2.0), or None if it cannot be read."""
    try:
        parts = text.replace(",", " ").split()
        if len(parts) != 2:
            return None
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def load_draft(name):
    """Points saved earlier for this camera (so a new run RESUMES instead of starting over)."""
    entry = load_json_safe(DRAFT_FILE).get("points", {}).get(name)
    if not entry:
        return [], []
    try:
        return ([[float(a), float(b)] for a, b in entry["pixel"]],
                [[float(a), float(b)] for a, b in entry["world"]])
    except Exception:
        return [], []


def save_draft(name, px_pts, world_pts):
    data = load_json_safe(DRAFT_FILE)
    data.setdefault("points", {})
    data["points"][name] = {
        "pixel": px_pts,
        "world": world_pts,
        "frame_size": list(frame_size),
    }
    with open(DRAFT_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[autosave] {len(px_pts)} point(s) saved to {DRAFT_FILE}")


def compute_homography(px_pts, world_pts):
    if len(px_pts) < 4:
        return None
    src = np.array(px_pts, dtype=np.float32)
    dst = np.array(world_pts, dtype=np.float32)
    # RANSAC throws points away, so only use it when there are plenty of spare points
    method = cv2.RANSAC if len(px_pts) >= 8 else 0
    H, _ = cv2.findHomography(src, dst, method, 0.05)
    if H is None or not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-12:
        return None
    return H


def backup_existing(name):
    """Before the FIRST overwrite in this run, keep a copy of the calibration that was there."""
    if name in _backup_done:
        return
    _backup_done.add(name)
    old = load_json_safe(CALIB_FILE)
    if name in old.get("homographies", {}):
        path = f"{CALIB_FILE}.{time.strftime('%Y%m%d-%H%M%S')}.bak"
        try:
            shutil.copyfile(CALIB_FILE, path)
            print(f"[backup] the existing {name} calibration was copied to {path}")
        except OSError as e:
            print(f"[backup] could not copy the old calibration: {e}")


def save_final(name, H, px_pts, world_pts):
    if H is None:
        return False
    backup_existing(name)
    data = load_json_safe(CALIB_FILE)
    data.setdefault("homographies", {})
    data.setdefault("points", {})
    data["homographies"][name] = H.tolist()
    data["points"][name] = {
        "pixel": px_pts,
        "world": world_pts,
        "frame_size": list(frame_size),
    }
    with open(CALIB_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[autosave] usable {name} calibration saved to {os.path.abspath(CALIB_FILE)}")
    return True


def quality_warnings(px_pts, world_pts):
    notes = []
    n = len(px_pts)
    if n == 4:
        notes.append("With exactly 4 points the map always fits them perfectly, so the error "
                     "above proves nothing. Use 6 to 8 points to be able to check it.")
    if n >= 2:
        xs = [w[0] for w in world_pts]
        ys = [w[1] for w in world_pts]
        if (max(xs) - min(xs)) < 1.5 or (max(ys) - min(ys)) < 2.5:
            notes.append(f"The points only cover x {min(xs):+.2f}..{max(xs):+.2f} m and "
                         f"y {min(ys):.2f}..{max(ys):.2f} m. Spots far from them will be "
                         "INACCURATE. Add markers near, far, left and right.")
    return notes


def show_errors(H, px_pts, world_pts):
    if H is None:
        return
    print("\nCurrent calibration error:")
    worst = 0.0
    for i, (p, w) in enumerate(zip(px_pts, world_pts)):
        ex, ey = pixel_to_world(H, p[0], p[1])
        err = float(np.hypot(ex - w[0], ey - w[1]))
        worst = max(worst, err)
        print(
            f"point {i+1}: real ({w[0]:+.2f}, {w[1]:.2f})  "
            f"computed ({ex:+.2f}, {ey:.2f})  error {err:.3f} m"
        )
    print(f"Worst error: {worst:.3f} m  "
          f"({'good' if worst < 0.10 else 'high - re-measure the markers or add more points'})")
    for note in quality_warnings(px_pts, world_pts):
        print("WARNING:", note)


def autosave_all(name, px_pts, world_pts):
    save_draft(name, px_pts, world_pts)
    H = compute_homography(px_pts, world_pts)
    if H is not None:
        save_final(name, H, px_pts, world_pts)
    elif len(px_pts) < 4:
        print(f"[autosave] {4 - len(px_pts)} more point(s) needed before the calibration file is written")
    else:
        print("[autosave] could not compute the map - are the points in a straight line? "
              "Spread them out.")
    return H


def print_points(px_pts, world_pts):
    if not px_pts:
        print("  (no points yet)")
    for i, (p, w) in enumerate(zip(px_pts, world_pts)):
        print(f"  {i + 1}: pixel ({p[0]:.0f},{p[1]:.0f})  ->  x={w[0]:+.2f}  y={w[1]:.2f}")


def start_terminal_reader():
    """Reads what you type in the terminal, so the picture window never has to be selected."""
    def reader():
        while True:
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if line == "":
                break
            cmd_q.put(line.strip())
    threading.Thread(target=reader, daemon=True).start()


# ----------------------------- main -----------------------------

def main():
    global frame_size

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    if not args or args[0].upper() not in ("LEFT", "RIGHT"):
        print("Usage: python dual_cam_calibrate_autosave.py LEFT")
        print("   or: python dual_cam_calibrate_autosave.py RIGHT")
        print("   or: python dual_cam_calibrate_autosave.py LEFT --finish   (no window)")
        return

    name = args[0].upper()

    px_pts, world_pts = load_draft(name)

    # ---- no-window mode: build the calibration from the saved draft points ----
    if "--finish" in flags:
        print(f"{name}: using {len(px_pts)} saved point(s) from {DRAFT_FILE}")
        print_points(px_pts, world_pts)
        H = autosave_all(name, px_pts, world_pts)
        if H is not None:
            show_errors(H, px_pts, world_pts)
        return

    index = LEFT_INDEX if name == "LEFT" else RIGHT_INDEX
    cam = CameraThread(index, name)

    still = None
    pending = []
    awaiting = None            # pixel that was clicked and is waiting for its x y
    H = None

    try:
        start_terminal_reader()

        # ---- 1. live preview until SPACE (or  s  in the terminal) ----
        print(f"\n{name}: select the picture window and press SPACE, or type  s  here, to freeze it "
              "(q = quit).")
        while still is None:
            frame, _, _ = cam.read()
            if frame is not None:
                vis = frame.copy()
                put_text(vis, f"{name} camera - SPACE or 's' in terminal = freeze  Q=quit", (10, 25))
                cv2.imshow(WINDOW, vis)

            key = cv2.waitKey(30) & 0xFF

            if key == ord("q"):
                return

            typed = None
            while not cmd_q.empty():
                text = cmd_q.get().lower()
                if text in ("s", "freeze", "space"):
                    typed = "freeze"
                elif text in ("q", "quit", "exit"):
                    return
                elif text:
                    print("  type  s  to freeze the picture (or q to quit)")

            if (key == 32 or typed == "freeze") and frame is not None:
                still = frame.copy()

        cam.stop()
        frame_size = [int(still.shape[1]), int(still.shape[0])]     # the REAL picture size

        # ---- 2. click markers, type their real positions in the terminal ----
        def on_click(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                pending.append((x, y))

        cv2.setMouseCallback(WINDOW, on_click)

        print(f"\n{name}: click a floor marker, then type its  x y  (metres) here.")
        print("Every valid point is autosaved immediately.")
        print("Commands any time:  f = finish | u = undo | l = list | c = cancel click | clear | q = quit")
        if px_pts:
            print(f"\nResumed {len(px_pts)} saved point(s) for {name} "
                  "(type 'clear' to delete them; the camera must not have moved since):")
            print_points(px_pts, world_pts)
        print()

        while True:
            vis = still.copy()

            for i, (p, w) in enumerate(zip(px_pts, world_pts)):
                cv2.circle(vis, (int(p[0]), int(p[1])), 5, (0, 0, 255), -1)
                put_text(
                    vis,
                    f"{i+1}: ({w[0]:+.2f}, {w[1]:.2f})",
                    (int(p[0]) + 8, int(p[1]) - 6),
                    (0, 255, 255),
                    0.45,
                )

            if awaiting:
                cv2.circle(vis, (int(awaiting[0]), int(awaiting[1])), 8, (0, 255, 255), 2)
                put_text(vis, "type x y in the TERMINAL", (10, 50), (0, 255, 255))

            put_text(
                vis,
                f"{len(px_pts)} pts | click marker | type f in the terminal to finish",
                (10, 25),
            )

            cv2.imshow(WINDOW, vis)
            key = cv2.waitKey(30) & 0xFF

            action = None
            if key == ord("f"):
                action = "f"
            elif key == ord("u"):
                action = "u"
            elif key == ord("q"):
                action = "q"

            # window closed with the X button -> keep the points and leave
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    action = "q"
            except cv2.error:
                pass

            # a click on the picture
            if pending:
                awaiting = pending[-1]
                pending.clear()
                print(f"pixel ({awaiting[0]},{awaiting[1]}) -> type its real  x y  in metres "
                      "(e.g. -0.6 2.0), or c to cancel:")

            # lines typed in the terminal
            while not cmd_q.empty():
                text = cmd_q.get()
                low = text.lower()
                if low in ("f", "finish", "done"):
                    action = "f"
                elif low in ("u", "undo"):
                    action = "u"
                elif low in ("q", "quit", "exit"):
                    action = "q"
                elif low in ("l", "list"):
                    print_points(px_pts, world_pts)
                elif low in ("c", "cancel"):
                    awaiting = None
                    print("click cancelled")
                elif low == "clear":
                    px_pts.clear()
                    world_pts.clear()
                    save_draft(name, px_pts, world_pts)
                    print("all saved draft points deleted (the calibration file was not touched)")
                elif low == "":
                    continue
                elif awaiting is not None:
                    xy = parse_coords(text)
                    if xy is None:
                        print("Invalid input - type two numbers like  -0.6 2.0  (or c to cancel).")
                    else:
                        px_pts.append([float(awaiting[0]), float(awaiting[1])])
                        world_pts.append([xy[0], xy[1]])
                        print(f"point {len(px_pts)} saved  "
                              f"(pixel {awaiting[0]},{awaiting[1]} -> x={xy[0]:+.2f} y={xy[1]:.2f})")
                        awaiting = None
                        H = autosave_all(name, px_pts, world_pts)
                else:
                    print("click a marker on the picture first (or type f / u / l / q)")

            if action == "u":
                if px_pts:
                    px_pts.pop()
                    world_pts.pop()
                    print("last point removed")
                    H = autosave_all(name, px_pts, world_pts)

            elif action == "q":
                print("Q pressed. Latest entered points are already saved.")
                H = autosave_all(name, px_pts, world_pts)
                if H is not None:
                    show_errors(H, px_pts, world_pts)
                break

            elif action == "f":
                if len(px_pts) < 4:
                    print("Need at least 4 points.")
                    continue

                H = autosave_all(name, px_pts, world_pts)

                if H is None:
                    print("Could not compute homography.")
                    continue

                show_errors(H, px_pts, world_pts)
                print(f"Finished. Calibration saved in {os.path.abspath(CALIB_FILE)}")
                break

    except KeyboardInterrupt:
        print("\nCtrl+C received. Saving points entered so far...")
        try:
            H = autosave_all(name, px_pts, world_pts)
        except Exception as e:
            print(f"Autosave error: {e}")

    finally:
        try:
            cam.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
