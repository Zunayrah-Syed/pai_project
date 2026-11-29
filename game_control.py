"""
dual_cam_full_game_with_rfid_audio.py
---------------------------------------
Red Light / Green Light - full game controller (laptop side).
  LEFT camera  looks after the left half of the field  (players 1 and 2)
  RIGHT camera looks after the right half of the field (players 3 and 4)

ONE ROUND, EXACTLY AS THE REAL GAME  (the GAME ESP32 sends the messages)
  STATE:GREEN   doll faces AWAY from the field, the SONG plays.  Detection OFF.
  STATE:RED     song stops, red LED on, the doll head STARTS turning 180 deg
                to face the field.                                Detection OFF.
  DOLL:FACING   the head has turned the whole 180 deg, stopped and settled.
                ONLY NOW does the laptop take the reference picture and arm
                motion detection.   (This is what prevents false positives.)
  ROUND:END     red time is over: detection is switched OFF immediately and
                the head turns 180 deg back, away from the field.
  STATE:GREEN   head is back, green LED on, song starts again.

HOW DETECTION WORKS (after DOLL:FACING)
  1. Once, with the field EMPTY, press  e  : each camera stores an "empty field" picture.
     (This also resets the RFID ESP and starts the game on the GAME ESP.)
  2. When detection is armed each camera takes ONE reference picture.
  3. From that picture the script finds every player's full-body silhouette
     (reference minus empty field) and works out where their FEET are on the
     floor in real metres.
  4. For the rest of the red window every new frame is compared with the reference.
     Movement that shows in HIT_NEEDED of the last HIT_WINDOW camera frames is a violation.
  5. The moving blob only decides WHICH player moved. The pan angle of that
     player's stored feet position is sent to the GUN ESP as  AIM:<pan>,
     the RFID ESP and the GAME ESP are told  ELIM:<player>.

KEYS
  e = store the EMPTY-field pictures (field must be empty!) + START the game
  s = camera driver settings (switch auto exposure / white balance / focus OFF)
  m = show / hide the motion masks
  q = quit
  click on a picture = prints the real-world position of that floor spot

Needs dual_cam_common.py and dual_cam_calibration.json (made by
dual_cam_calibrate.py for LEFT and RIGHT), music.mp3 and player_eliminated.mp3
in the same folder.

PLAYER MAPPING (fixed):  Lane n = Player n = RFID reader n  (n = 1..4)
Music plays during GREEN (doll facing away) and stops when RED starts.
"""

import csv
import math
import os
import time
import socket
import queue
import threading
from collections import deque

import cv2
import numpy as np

try:
    import pygame
except ImportError:
    pygame = None

# ============================ LAPTOP AUDIO ============================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MUSIC_FILE = os.path.join(SCRIPT_DIR, "music.mp3")
ELIMINATED_FILE = os.path.join(SCRIPT_DIR, "player_eliminated.mp3")

AUDIO_OK = False
eliminated_sound = None
song_playing = False

if pygame is None:
    print("WARNING: pygame is not installed - no sound. Run:  pip install pygame")
else:
    try:
        # Uses the Windows default output device (set the Bluetooth speaker BEFORE running).
        pygame.mixer.init()
        AUDIO_OK = True
    except Exception as e:
        print(f"WARNING: audio disabled, could not open the audio device: {e}")

if AUDIO_OK:
    if not os.path.exists(MUSIC_FILE):
        print(f"WARNING: music.mp3 not found at: {MUSIC_FILE}")

    if not os.path.exists(ELIMINATED_FILE):
        print(f"WARNING: player_eliminated.mp3 not found at: {ELIMINATED_FILE}")
    else:
        try:
            eliminated_sound = pygame.mixer.Sound(ELIMINATED_FILE)
        except Exception as e:
            print(f"WARNING: Could not load player_eliminated.mp3: {e}")


def start_song():
    """GREEN light: loop music.mp3 (does nothing if it is already playing)."""
    global song_playing
    if not AUDIO_OK or song_playing or not os.path.exists(MUSIC_FILE):
        return
    try:
        pygame.mixer.music.load(MUSIC_FILE)
        pygame.mixer.music.play(-1)
        song_playing = True
        print("[AUDIO] song started (GREEN light)")
    except Exception as e:
        print(f"[AUDIO ERROR] Could not play music.mp3: {e}")


def stop_song():
    """RED light / game over / quit: stop music.mp3."""
    global song_playing
    if not AUDIO_OK:
        return
    try:
        pygame.mixer.music.stop()
        if song_playing:
            print("[AUDIO] song stopped")
        song_playing = False
    except Exception as e:
        print(f"[AUDIO ERROR] Could not stop music: {e}")


def play_eliminated_audio():
    if not AUDIO_OK or eliminated_sound is None:
        return
    try:
        eliminated_sound.play()
        print("[AUDIO] player_eliminated.mp3")
    except Exception as e:
        print(f"[AUDIO ERROR] Could not play player_eliminated.mp3: {e}")
# ====================================================================

from dual_cam_common import (CALIB_FILE, DEBOUNCE_FRAMES, DIFF_THRESHOLD,
                             FIELD_HALF_WIDTH, FRAME_H, FRAME_W, GRACE_SECONDS,
                             LEFT_INDEX, MIN_BLOB_AREA, NUM_LANES, RIGHT_INDEX, CameraThread,
                             find_blobs, load_calibration, motion_mask,
                             pixel_to_world, prep_gray, lane_of)

# ============================ EDIT THESE ============================
# --- Wi-Fi UDP integration: GAME ESP + GUN ESP + RFID ESP ---
LAPTOP_PORT = 5000
GAME_PORT = 5001
GUN_PORT = 5002
RFID_PORT = 5003

# --- doll head synchronisation ---
# Detection is NEVER armed by STATE:RED (the head is still turning then).
# It is armed only after the GAME ESP sends DOLL:FACING (head fully turned and settled).
# Small extra wait after DOLL:FACING before the reference picture is taken.
RED_ARM_DELAY = 0.25
# Safety net: if DOLL:FACING never arrives (both Wi-Fi packets lost), arm anyway this many
# seconds after STATE:RED. Keep it LONGER than TURN_TO_FIELD_MS + DOLL_SETTLE_MS in game_esp.ino.
FACING_TIMEOUT = 3.0
# The ESP sends important messages twice; a repeat of the same message within this time is ignored.
MSG_DEDUPE_S = 0.5
DEDUPED_MESSAGES = ("STATE:RED", "STATE:GREEN", "DOLL:FACING", "ROUND:END")
# How long the gun stays busy after AIM (SERVO_SETTLE_MS + FIRE_DURATION_MS in gun_esp.ino + margin).
# SAFE_OFF at game over waits for this, so the last shot is not cut short.
GUN_FIRE_TOTAL_S = 6.0

# --- gun and target geometry, in metres, same coordinate system as calibration ---
GUN_X = 0.0               # sideways position of the gun (right = positive)
GUN_Y = 0.0               # forward position of the gun
GUN_HEIGHT_M = 1.2        # height of the gun barrel above the floor
TARGET_HEIGHT_M = 1.2     # height you want to hit (chest of an average player)
DROP_COMP_DEG_PER_M = 0.0 # aim this many degrees higher per metre (dart drop) - tune by testing
PAN_SIGN = -1              # set to -1 if the gun turns the wrong way sideways
TILT_SIGN = 1             # set to -1 if the gun tilts the wrong way up/down
AIM_PAN_LIMIT_DEG = 60.0
AIM_TILT_MIN_DEG = -5.0   # tilt: positive = downward
AIM_TILT_MAX_DEG = 30.0

# --- how the two cameras share the field ---
OWN_MARGIN_M = 0.25       # LEFT keeps players with x <= +this, RIGHT keeps x >= -this
MERGE_RADIUS_M = 0.45     # a player seen by BOTH cameras closer than this counts once
EXPECTED_PLAYERS = None   # set to 4 (or your test number) to get a warning if the count differs

# --- ignore people outside the field (spectators). Turn off if you test elsewhere ---
USE_FIELD_FILTER = True
FIELD_X_PAD_M = 0.30
FIELD_Y_MIN_M = 0.30
FIELD_Y_MAX_M = 5.30

# --- silhouette and association tuning (values are for 640x480, scaled automatically) ---
SIL_DIFF_THRESHOLD = 22   # how different from the empty field a pixel must be (colour, 0-255)
SIL_MIN_AREA = 1500       # smallest region (pixels) that counts as a person
ASSOC_MAX_PX = 120        # a moving blob farther than this from every silhouette is "unassigned"

# --- motion tuning (these REPLACE DIFF_THRESHOLD / MIN_BLOB_AREA / DEBOUNCE_FRAMES from
#     dual_cam_common.py, which were 50 / 1000 / 3-in-a-row and too strict) ---
MOTION_DIFF_THRESHOLD = 28   # how much a pixel's colour must change to count as movement
MOTION_MIN_BLOB_AREA = 350   # smallest moving region (pixels at 640x480); a hand is ~400+
HIT_WINDOW = 6               # look at the last N camera frames ...
HIT_NEEDED = 3               # ... movement must appear in at least this many of them

# --- two players standing side by side can merge into ONE silhouette near the camera.
#     A silhouette wider than SPLIT_RATIO x one person is cut into separate players. ---
SPLIT_MERGED = True
PERSON_WIDTH_M = 0.55        # shoulder width of one player, metres
SPLIT_RATIO = 1.7
LIGHTING_WARN_FRACTION = 0.5   # if this much of the picture changed, lighting probably changed
STALE_SECONDS = 0.5       # a camera with no new frame for this long is flagged

DISPLAY_SCALE = 0.8
LOG_FILE = "tracker_log.csv"
WINDOW = "Dual camera coordinate tracker"
# ====================================================================


# ----------------------------- helpers -----------------------------

def put_text(img, text, org, color=(255, 255, 255), scale=0.55):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def size_scale(shape):
    h, w = shape[:2]
    return (w * h) / (640.0 * 480.0)


def in_responsibility(name, wx, wy, check_field=True):
    """Is this floor position this camera's job?  Returns (ok, reason).
    check_field=False only checks which camera owns the side (used for loose blobs,
    whose floor projection is stretched because the moving part is above the floor)."""
    if name == "LEFT" and wx > OWN_MARGIN_M:
        return False, "belongs to the RIGHT camera"
    if name == "RIGHT" and wx < -OWN_MARGIN_M:
        return False, "belongs to the LEFT camera"
    if USE_FIELD_FILTER and check_field:
        if abs(wx) > FIELD_HALF_WIDTH + FIELD_X_PAD_M:
            return False, "outside the field (sideways)"
        if wy < FIELD_Y_MIN_M or wy > FIELD_Y_MAX_M:
            return False, "outside the field (distance)"
    return True, ""


def prep_color(frame):
    """Blurred COLOUR picture. Using colour (not only brightness) means a player whose
    clothes have the same grey level as the floor is still seen."""
    return cv2.GaussianBlur(frame, (5, 5), 0)


def color_diff(a, b):
    """Per-pixel change = the biggest change in any of the B, G, R channels."""
    return np.max(cv2.absdiff(a, b), axis=2)


def motion_mask_color(img, ref, threshold):
    """White = pixels whose colour changed since the reference picture."""
    _, mask = cv2.threshold(color_diff(img, ref), threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # remove specks
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=1)          # join nearby parts
    return mask


def person_width_px(H_inv, wx, wy):
    """How many pixels wide one player is at floor spot (wx, wy)."""
    try:
        half = PERSON_WIDTH_M / 2.0
        a = H_inv @ np.array([wx - half, wy, 1.0])
        b = H_inv @ np.array([wx + half, wy, 1.0])
        if abs(a[2]) < 1e-9 or abs(b[2]) < 1e-9:
            return None
        return abs(b[0] / b[2] - a[0] / a[2])
    except Exception:
        return None


def extract_silhouettes(round_img, empty_img, name, H):
    """Finds every person standing in the picture (reference minus empty field).
    Each silhouette gets its FEET position on the floor in metres.
    A silhouette that is clearly several players wide is split into one per player."""
    diff = color_diff(round_img, empty_img)
    _, mask = cv2.threshold(diff, SIL_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    changed_fraction = cv2.countNonZero(mask) / float(mask.size)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        H_inv = None

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = round_img.shape[:2]
    min_area = SIL_MIN_AREA * size_scale(round_img.shape)
    sils = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        wx0, wy0 = pixel_to_world(H, x + w / 2.0, float(y + h))

        parts = 1
        if SPLIT_MERGED and H_inv is not None:
            pw = person_width_px(H_inv, wx0, wy0)
            if pw and pw > 5 and (w / pw) >= SPLIT_RATIO:
                parts = int(min(NUM_LANES, max(2, round(w / pw))))

        for i in range(parts):
            px0 = x + int(round(i * w / parts))
            px1 = x + int(round((i + 1) * w / parts))
            if parts > 1:
                # this person's feet = lowest changed row inside their slice
                rows = np.flatnonzero(mask[y:y + h, px0:px1].any(axis=1))
                bottom = y + (int(rows[-1]) + 1 if len(rows) else h)
            else:
                bottom = y + h
            feet_px, feet_py = (px0 + px1) / 2.0, float(bottom)
            wx, wy = pixel_to_world(H, feet_px, feet_py)
            keep, why = in_responsibility(name, wx, wy)
            sils.append({
                "bbox": (px0, y, px1 - px0, bottom - y), "feet_px": (feet_px, feet_py),
                "wx": wx, "wy": wy, "keep": keep, "why": why,
                "split": parts > 1,
                "clipped_bottom": bottom >= h_img - 3,        # feet cut off by the picture edge
                "clipped_side": px0 <= 2 or px1 >= w_img - 2,
            })
    sils.sort(key=lambda s: s["wx"])
    return sils, changed_fraction


def build_players(sils_by_cam):
    """Merge silhouettes and assign permanent player IDs from physical lanes."""
    items = []

    for cam, sils in sils_by_cam.items():
        for i, s in enumerate(sils):
            if s["keep"]:
                items.append((cam, i, s))

    items.sort(key=lambda t: t[2]["wx"])

    used = [False] * len(items)
    players = []
    owner = {}

    for a, (cam, i, s) in enumerate(items):
        if used[a]:
            continue

        group = [(cam, i, s)]
        used[a] = True

        for b in range(a + 1, len(items)):
            if used[b]:
                continue

            c2, i2, s2 = items[b]

            if c2 in [g[0] for g in group]:
                continue

            if math.hypot(
                s2["wx"] - s["wx"],
                s2["wy"] - s["wy"]
            ) <= MERGE_RADIUS_M:
                group.append(items[b])
                used[b] = True

        good = [
            g for g in group
            if not g[2]["clipped_bottom"]
        ] or group

        wx = float(np.mean([g[2]["wx"] for g in good]))
        wy = float(np.mean([g[2]["wy"] for g in good]))

        # lane_of() returns 0..3
        pid = lane_of(wx) + 1

        players.append({
            "id": pid,
            "wx": wx,
            "wy": wy,
            "cams": sorted(set(g[0] for g in group)),
            "clipped": all(g[2]["clipped_bottom"] for g in group),
        })

        for g in group:
            owner[(g[0], g[1])] = pid

    players.sort(key=lambda p: p["id"])

    return players, owner

def associate(blob, sils, max_px):
    """Which silhouette does this moving blob belong to? (nearest in the picture)"""
    bx, by, bw, bh, _ = blob
    cx, cy = bx + bw / 2.0, by + bh / 2.0
    best, best_d = None, 1e9
    for i, s in enumerate(sils):
        sx, sy, sw, sh = s["bbox"]
        dx = max(sx - cx, 0.0, cx - (sx + sw))
        dy = max(sy - cy, 0.0, cy - (sy + sh))
        # sideways distance matters most: a raised arm can be far ABOVE the body box
        d = math.hypot(dx, 0.35 * dy)
        if d < best_d:
            best, best_d = i, d
    return best if (best is not None and best_d <= max_px) else None


def compute_aim(wx, wy):
    """Pan (degrees, + = right) and tilt (degrees, + = downward) for a floor position."""
    dx, dy = wx - GUN_X, wy - GUN_Y
    dist = math.hypot(dx, dy)
    pan = math.degrees(math.atan2(dx, dy))
    tilt = math.degrees(math.atan2(GUN_HEIGHT_M - TARGET_HEIGHT_M, max(dist, 0.1)))
    tilt -= DROP_COMP_DEG_PER_M * dist
    pan, tilt = pan * PAN_SIGN, tilt * TILT_SIGN
    clamped = False
    if abs(pan) > AIM_PAN_LIMIT_DEG:
        pan, clamped = math.copysign(AIM_PAN_LIMIT_DEG, pan), True
    if tilt < AIM_TILT_MIN_DEG or tilt > AIM_TILT_MAX_DEG:
        tilt, clamped = min(max(tilt, AIM_TILT_MIN_DEG), AIM_TILT_MAX_DEG), True
    return pan, tilt, dist, clamped


def request_safe_off(S, network):
    """SAFE_OFF to the gun - but let a shot that is still running finish first."""
    wait = S["last_fire"] + GUN_FIRE_TOTAL_S - time.time()
    if wait > 0:
        S["safe_off_at"] = time.time() + wait
        print(f"[GUN] last shot still running - SAFE_OFF in {wait:.1f}s")
    else:
        S["safe_off_at"] = None
        network.send("GUN", "SAFE_OFF")


def log_shot(row):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "round", "player", "cameras", "x_m", "y_m", "pan_deg",
                        "tilt_deg", "motion_area", "feet_clipped", "fallback"])
        w.writerow(row)


class ESPNetwork:
    """Discover and communicate with GAME, GUN and RFID ESP32s over Wi-Fi UDP."""

    def __init__(self):
        self.sock = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        )

        self.sock.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_BROADCAST,
            1
        )

        self.sock.bind(("", LAPTOP_PORT))
        self.sock.setblocking(False)

        self.devices = {}

        self.ports = {
            "GAME": GAME_PORT,
            "GUN": GUN_PORT,
            "RFID": RFID_PORT,
        }

    def ping(self):
        """Ask all ESPs to reply with their role again (refreshes their IPs)."""
        for port in self.ports.values():
            try:
                self.sock.sendto(b"DISCOVER", ("255.255.255.255", port))
            except OSError:
                pass

    def discover(self, timeout=8.0):
        print("Searching for GAME, GUN and RFID ESP32s...")

        end_time = time.time() + timeout

        while time.time() < end_time:

            self.ping()

            time.sleep(0.25)

            for role, message, addr in self.receive():
                if role:
                    self.devices[role] = addr[0]

            if all(role in self.devices for role in self.ports):
                break

        print()
        print("ESP discovery:")

        for role in ("GAME", "GUN", "RFID"):
            print(
                f"  {role:4s}: "
                f"{self.devices.get(role, 'NOT FOUND')}"
            )

        return all(
            role in self.devices
            for role in self.ports
        )

    def send(self, role, message):
        ip = self.devices.get(role)

        if not ip:
            print(
                f"WARNING: {role} ESP unavailable; "
                f"could not send {message}"
            )
            return False

        try:
            self.sock.sendto(
                message.encode(),
                (ip, self.ports[role])
            )
        except OSError as e:
            print(f"WARNING: could not send {message} to {role}: {e}")
            return False

        return True

    def receive(self):
        messages = []

        while True:
            try:
                data, addr = self.sock.recvfrom(512)

            except BlockingIOError:
                break

            except ConnectionResetError:
                # Windows reports this when an ESP was unreachable; ignore it
                continue

            message = data.decode(
                errors="ignore"
            ).strip()

            role = None
            ip = addr[0]

            if message.startswith("ROLE:"):
                candidate = message.split(
                    ":",
                    1
                )[1].strip().upper()

                if candidate in self.ports:
                    role = candidate
                    self.devices[role] = ip

            else:
                for known_role, known_ip in self.devices.items():
                    if known_ip == ip:
                        role = known_role
                        break

            messages.append(
                (role, message, addr)
            )

        return messages

    def close(self):
        self.sock.close()

def check_calibration_size():
    try:
        import json
        with open(CALIB_FILE) as f:
            pts = json.load(f).get("points", {})
        for name, d in pts.items():
            fs = d.get("frame_size")
            if fs and (fs[0] != FRAME_W or fs[1] != FRAME_H):
                print(f"WARNING: {name} was calibrated at {fs[0]}x{fs[1]} but FRAME_W/FRAME_H "
                      f"are now {FRAME_W}x{FRAME_H}. Recalibrate or restore the old size!")
    except Exception:
        pass


# ----------------------------- round control -----------------------------

def _clear_views(S):
    S.update(blobs={"LEFT": [], "RIGHT": []}, masks={"LEFT": None, "RIGHT": None})


def start_red(S):
    """STATE:RED - the head STARTS turning. Detection stays OFF until DOLL:FACING."""
    if "LEFT" not in S["empty"] or "RIGHT" not in S["empty"]:
        print("Press  e  first (with the field EMPTY) to store the empty-field pictures.")
        return
    S.update(red=True, facing=False, ending=False, armed=False, fired=False,
             red_start=time.time(), face_time=0.0, aim_text="")
    _clear_views(S)
    S["round"] += 1
    print(f"\n[round {S['round']}] RED LIGHT - doll is turning to face the field, detection OFF")


def doll_facing(S):
    """DOLL:FACING - the head has turned the whole 180 deg and settled. Arming may begin."""
    if not S["red"] or S["facing"]:
        return
    S["facing"] = True
    S["face_time"] = time.time()
    print(f"[round {S['round']}] doll is facing the field - taking reference in {RED_ARM_DELAY:.2f}s")


def disarm(S, ending=False):
    """Switch motion detection OFF at once (round end, game over, game start)."""
    S.update(red=False, facing=False, armed=False, ending=ending)
    _clear_views(S)


def end_round(S):
    """ROUND:END - red time is over. Detection OFF immediately, head turns back."""
    disarm(S, ending=True)
    print("ROUND END - detection OFF, doll turning away from the field")


def go_green(S):
    """STATE:GREEN - the head is back, the doll faces away."""
    S.update(red=False, facing=False, ending=False, armed=False, fired=False)
    _clear_views(S)
    print("GREEN LIGHT - doll facing away, detection OFF")


def arm_round(S, cams, Hs):
    """Takes the reference pictures and finds the players. Returns True when done."""
    refs = {}
    for name, cam in cams.items():
        frame, stamp, _ = cam.read()
        # the picture must have been captured AFTER the doll stopped turning
        if frame is None or stamp < S["face_time"]:
            return False
        refs[name] = prep_color(frame)

    sils_all, lighting_bad = {}, False
    for name in cams:
        sils, changed = extract_silhouettes(refs[name], S["empty"][name], name, Hs[name])
        sils_all[name] = sils
        if changed > LIGHTING_WARN_FRACTION:
            lighting_bad = True
            print(f"WARNING: {int(changed * 100)}% of the {name} picture differs from the empty "
                  f"field - lighting/exposure probably changed. Press e again with the field empty.")
        for s in sils:
            if not s["keep"]:
                print(f"  ({name}) ignored a silhouette at x={s['wx']:+.2f} y={s['wy']:.2f}: {s['why']}")

    players, owner = build_players(sils_all)
    S.update(ref=refs, sils=sils_all, players=players, owner=owner, hits={}, last_count={},
             last_blob={}, loose={}, armed=True, fired=False)
    print(f"[round {S['round']}] ARMED - {len(players)} player(s) found:")
    for p in players:
        note = "  (FEET CUT OFF by the picture edge - position is approximate)" if p["clipped"] else ""
        print(f"   player {p['id']}: x={p['wx']:+.2f} m, y={p['wy']:.2f} m, seen by {p['cams']}{note}")
    for name in sils_all:
        if any(s.get("split") for s in sils_all[name]):
            print(f"   ({name}) a wide silhouette was split into several players (they stand side by side)")
    if EXPECTED_PLAYERS is not None and len(players) != EXPECTED_PLAYERS:
        print(f"WARNING: expected {EXPECTED_PLAYERS} players but found {len(players)}. "
              "Players standing very close can merge into one silhouette.")
    if not players:
        print("WARNING: no players found - nothing can be aimed at this round.")
    return True


def watch_for_movement(S, name, frame, count, Hs):
    """Compares a new frame with the reference and updates the per-player hit windows."""
    S["last_count"][name] = count
    scale = size_scale(frame.shape)
    mask = motion_mask_color(prep_color(frame), S["ref"][name], MOTION_DIFF_THRESHOLD)
    S["masks"][name] = mask
    blobs = find_blobs(mask, MOTION_MIN_BLOB_AREA * scale)
    assoc_px = ASSOC_MAX_PX * math.sqrt(scale)

    seen, view = set(), []
    for b in blobs:
        idx = associate(b, S["sils"][name], assoc_px)
        key = (name, idx)
        if idx is not None and not S["sils"][name][idx]["keep"]:
            view.append((b, idx, "foreign"))    # belongs to the other camera: ignore
            continue
        if idx is None:
            # no silhouette nearby (e.g. the player was not found at arming time).
            # Only trust it if it is on this camera's side of the field, and remember
            # where it was so decide_violation() can still work out the lane.
            fx, fy = b[0] + b[2] / 2.0, b[1] + b[3]
            wx, wy = pixel_to_world(Hs[name], fx, fy)
            if not in_responsibility(name, wx, wy, check_field=False)[0]:
                view.append((b, idx, "foreign"))
                continue
            S["loose"][key] = (wx, wy)
        seen.add(key)
        if key not in S["last_blob"] or b[4] > S["last_blob"][key][4]:
            S["last_blob"][key] = b
        view.append((b, idx, "own"))

    # sliding window: one True/False per camera frame for every tracked player
    for key in list(S["hits"]):
        if key[0] == name and key not in seen:
            S["hits"][key].append(False)
    for key in seen:
        if key not in S["hits"]:
            S["hits"][key] = deque(maxlen=HIT_WINDOW)
        S["hits"][key].append(True)
    S["blobs"][name] = view


def decide_violation(S, Hs, network):
    """Pick one confirmed moving player and send its pan angle to the GUN ESP."""
    confirmed = [
        k for k, h in S["hits"].items()
        if sum(h) >= HIT_NEEDED
    ]

    if not confirmed:
        return

    candidates = {}

    for cam, idx in confirmed:

        blob = S["last_blob"].get((cam, idx))
        area = blob[4] if blob else 0

        if idx is None:
            # moving blob that was not tied to a silhouette: use the lane it is in
            pos = S["loose"].get((cam, None))
            if pos is None:
                continue
            pid = lane_of(pos[0]) + 1
            if pid in S["eliminated"]:
                continue
            player = next((p for p in S["players"] if p["id"] == pid), None)
            if player is not None:
                wx, wy, clipped = player["wx"], player["wy"], player["clipped"]
            else:
                wx, wy, clipped = pos[0], pos[1], True
        else:
            pid = S["owner"].get((cam, idx))

            if pid is None or pid in S["eliminated"]:
                continue

            player = next((p for p in S["players"] if p["id"] == pid), None)

            if player is None:
                continue

            wx, wy, clipped = player["wx"], player["wy"], player["clipped"]

        candidate = {
            "pid": pid,
            "wx": wx,
            "wy": wy,
            "area": area,
            "clipped": clipped,
        }

        if (
            pid not in candidates
            or area > candidates[pid]["area"]
        ):
            candidates[pid] = candidate

    if not candidates:
        return

    target = max(
        candidates.values(),
        key=lambda c: c["area"]
    )

    pid = target["pid"]

    pan, tilt, dist, clamped = compute_aim(
        target["wx"],
        target["wy"]
    )

    print()
    print("*** MOTION DETECTED ***")
    print(f"Player {pid}")
    print(
        f"Position: x={target['wx']:+.2f} m, "
        f"y={target['wy']:.2f} m"
    )
    print(
        f"Sending servo aim to GUN ESP: "
        f"{pan:+.1f} degrees"
    )

    # Automatic response = servo positioning + laser indication.
    network.send(
        "GUN",
        f"AIM:{pan:.1f}"
    )

    # Module 3 (RFID): this player is no longer eligible to win.
    network.send(
        "RFID",
        f"ELIM:{pid}"
    )

    # GAME ESP keeps its own alive-count and ends the game when nobody is left.
    network.send(
        "GAME",
        f"ELIM:{pid}"
    )

    S["eliminated"].add(pid)

    # Common elimination sound for any player.
    play_eliminated_audio()

    S["fired"] = True
    S["last_fire"] = time.time()

    S["aim_text"] = (
        f"P{pid} motion, "
        f"pan {pan:+.1f}"
    )

    log_shot([
        time.strftime("%H:%M:%S"),
        S["round"],
        f"player {pid}",
        "",
        f"{target['wx']:.2f}",
        f"{target['wy']:.2f}",
        f"{pan:.1f}",
        f"{tilt:.1f}",
        f"{target['area']:.0f}",
        target["clipped"],
        False,
    ])




# ------------------------ terminal controls ------------------------

class TerminalCommandReader:
    """
    Reads commands from the terminal in a background thread.

    This deliberately avoids using OpenCV window focus for E/S/M/Q.
    Type a command in the terminal and press Enter:

        e = capture empty field + start game
        s = open camera settings
        m = toggle motion-mask window
        q = quit safely
        h = show help
    """

    def __init__(self):
        self.commands = queue.Queue()
        self.running = True
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

    def _reader_loop(self):
        print()
        print("============================================================")
        print("TERMINAL CONTROLS")
        print("  e + Enter = capture EMPTY field and START game")
        print("  s + Enter = camera settings")
        print("  m + Enter = show/hide motion masks")
        print("  q + Enter = safe stop and quit")
        print("  h + Enter = show this help")
        print("============================================================")
        print()

        while self.running:
            try:
                cmd = input("COMMAND [e/s/m/q/h]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                cmd = "q"

            if not self.running:
                break

            if cmd:
                self.commands.put(cmd[0])

            if cmd.startswith("q"):
                break

    def get_all(self):
        out = []
        while True:
            try:
                out.append(self.commands.get_nowait())
            except queue.Empty:
                break
        return out

    def stop(self):
        self.running = False


# ----------------------------- main -----------------------------

def main():
    Hs = load_calibration()
    missing = [n for n in ("LEFT", "RIGHT") if n not in Hs]
    if missing:
        print(f"No calibration for {missing}. Run:  python dual_cam_calibrate.py LEFT   and   RIGHT")
        return
    check_calibration_size()

    cams = {"LEFT": CameraThread(LEFT_INDEX, "LEFT"), "RIGHT": CameraThread(RIGHT_INDEX, "RIGHT")}
    network = ESPNetwork()

    if not network.discover():
        print()
        print(
            "ERROR: GAME, GUN and RFID ESP32s must all be powered "
            "and connected to the same Wi-Fi/hotspot as this laptop."
        )
        for cam in cams.values():
            cam.stop()
        network.close()
        return

    S = {"empty": {}, "red": False, "armed": False, "fired": False, "red_start": 0.0,
         "round": 0, "aim_text": "", "ref": {}, "sils": {"LEFT": [], "RIGHT": []},
         "players": [], "owner": {}, "hits": {}, "last_count": {}, "last_blob": {}, "loose": {},
         "blobs": {"LEFT": [], "RIGHT": []}, "masks": {"LEFT": None, "RIGHT": None},
         "eliminated": set(), "game_over": False,
         "facing": False, "ending": False, "face_time": 0.0,
         "last_fire": -999.0, "safe_off_at": None, "last_seen": {}}
    info = {"w": FRAME_W}
    show_masks = True
    terminal = TerminalCommandReader()
    quit_requested = False

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        x, y = int(x / DISPLAY_SCALE), int(y / DISPLAY_SCALE)
        w = info["w"]
        name = "LEFT" if x < w else "RIGHT"
        px = x if x < w else x - w
        wx, wy = pixel_to_world(Hs[name], px, y)
        print(f"click {name} pixel ({px},{y}) -> floor x={wx:+.2f} m, y={wy:.2f} m "
              "(only valid for spots ON the floor)")

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print("Controls are in the TERMINAL now. The OpenCV windows do not need keyboard focus.")

    try:
        while True:
            now = time.time()

            # ---- Wi-Fi messages from GAME and GUN ESP32s ----
            for role, line, addr in network.receive():

                if role is None:
                    print(f"[UNKNOWN {addr[0]}] {line}")
                    continue

                if role == "GAME":

                    # Important ESP messages are sent twice - ignore the repeat.
                    if line in DEDUPED_MESSAGES:
                        last = S["last_seen"].get(line, -999.0)
                        S["last_seen"][line] = now
                        if now - last < MSG_DEDUPE_S:
                            continue

                    if line.startswith("ACTIVATING RED LIGHT IN"):
                        print(line)

                    elif line == "STATE:RED":
                        print(">>> RED LIGHT - song stops, doll starts turning to the field")

                        # The song plays only during GREEN.
                        stop_song()

                        if S["game_over"]:
                            continue

                        network.ping()      # refresh the ESP addresses every round

                        # Head is still turning: detection stays OFF.
                        start_red(S)

                    elif line == "DOLL:FACING":
                        print(">>> DOLL FACING THE FIELD (head fully turned)")

                        # Only now may the reference picture be taken.
                        doll_facing(S)

                    elif line == "ROUND:END":
                        print(">>> ROUND END")

                        # Detection OFF before the head moves away.
                        end_round(S)

                    elif line == "STATE:GREEN":
                        print(">>> GREEN LIGHT - doll facing away, song starts")

                        start_song()

                        go_green(S)

                    elif line == "GAME:START":
                        print(">>> GAME STARTED")

                        disarm(S)
                        S["game_over"] = False

                    elif line == "GAME:OVER":
                        print(">>> GAME OVER")

                        S["game_over"] = True

                        disarm(S)

                        stop_song()

                        request_safe_off(S, network)

                    else:
                        print(f"[GAME?] {line}")

                elif role == "GUN":
                    print(
                        "[GUN]",
                        line
                    )

                elif role == "RFID":
                    print(
                        "[RFID]",
                        line
                    )

                    if line.startswith("WINNER:") and not S["game_over"]:
                        try:
                            winner = int(line.split(":")[1])
                        except Exception:
                            winner = 0

                        if (
                            1 <= winner <= 4
                            and winner not in S["eliminated"]
                        ):
                            print()
                            print(f"******** PLAYER {winner} WINS ********")

                            S["game_over"] = True

                            disarm(S)

                            stop_song()

                            request_safe_off(S, network)

                            network.send(
                                "GAME",
                                "STOP"
                            )

            # ---- scheduled gun SAFE_OFF (lets the last shot finish) ----
            if S["safe_off_at"] is not None and now >= S["safe_off_at"]:
                S["safe_off_at"] = None
                network.send("GUN", "SAFE_OFF")

            # ---- safety net: DOLL:FACING lost on Wi-Fi ----
            if S["red"] and not S["facing"] and now - S["red_start"] >= FACING_TIMEOUT:
                print(f"WARNING: DOLL:FACING not received {FACING_TIMEOUT:.1f}s after STATE:RED - "
                      "assuming the head has stopped. Check the Wi-Fi / FACING_TIMEOUT.")
                S["facing"] = True
                S["face_time"] = now

            # ---- take the reference ONLY after the doll has stopped turning ----
            if S["red"] and S["facing"] and not S["armed"] and now - S["face_time"] >= RED_ARM_DELAY:
                arm_round(S, cams, Hs)

            # ---- read frames, look for movement ----
            frames, stale = {}, {}
            for name, cam in cams.items():
                frame, stamp, count = cam.read()
                if frame is None:
                    continue
                frames[name] = frame
                stale[name] = (now - stamp) > STALE_SECONDS
                if S["armed"] and not S["fired"] and count != S["last_count"].get(name):
                    watch_for_movement(S, name, frame, count, Hs)
            if S["armed"] and not S["fired"]:
                for name in cams:
                    if stale.get(name):
                        print(f"WARNING: {name} camera has not sent a new frame for {STALE_SECONDS}s")
                decide_violation(S, Hs, network)

            # ---- draw ----
            views = []
            for name in ("LEFT", "RIGHT"):
                f = frames.get(name)
                vis = f.copy() if f is not None else np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
                if S["armed"]:
                    for i, s in enumerate(S["sils"][name]):
                        x, y, w, h = s["bbox"]
                        colour = (255, 120, 0) if s["keep"] else (140, 140, 140)
                        cv2.rectangle(vis, (x, y), (x + w, y + h), colour, 1)
                        cv2.circle(vis, (int(s["feet_px"][0]), int(s["feet_px"][1])), 5, (0, 255, 255), -1)
                        pid = S["owner"].get((name, i))
                        label = f"P{pid} ({s['wx']:+.2f},{s['wy']:.2f})" if pid else "ignored"
                        put_text(vis, label, (x, max(15, y - 5)), colour, 0.45)
                    for (b, idx, kind) in S["blobs"][name]:
                        x, y, w, h = b[:4]
                        colour = (140, 140, 140) if kind == "foreign" else ((0, 0, 255) if S["fired"] else (0, 255, 0))
                        cv2.rectangle(vis, (x, y), (x + w, y + h), colour, 2)
                label = f"{name}  {cams[name].fps:.0f} fps"
                if stale.get(name):
                    label += "  STALE!"
                put_text(vis, label, (10, 25), (0, 0, 255) if stale.get(name) else (255, 255, 255))
                views.append(vis)
            h0, w0 = views[0].shape[:2]
            views = [v if v.shape[:2] == (h0, w0) else cv2.resize(v, (w0, h0)) for v in views]
            info["w"] = w0
            combined = np.hstack(views)

            if S["game_over"]:
                status, colour = "GAME OVER", (255, 255, 255)
            elif S["ending"]:
                status, colour = "ROUND END - detection OFF, doll turning away", (0, 165, 255)
            elif not S["red"]:
                status, colour = "GREEN LIGHT - song playing, detection OFF", (0, 255, 0)
            elif not S["facing"]:
                status, colour = "RED - doll turning to the field, detection OFF", (0, 255, 255)
            elif not S["armed"]:
                left = max(0.0, RED_ARM_DELAY - (now - S["face_time"]))
                status, colour = f"RED - doll facing, arming in {left:.1f}s", (0, 255, 255)
            elif S["fired"]:
                status, colour = f"MOTION HANDLED: {S['aim_text']}", (0, 0, 255)
            else:
                status, colour = f"RED - ARMED, {len(S['players'])} player(s) tracked", (0, 0, 255)
            put_text(combined, status, (10, combined.shape[0] - 15), colour, 0.7)
            cv2.imshow(WINDOW, cv2.resize(combined, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE))

            if show_masks:
                mv = [S["masks"][n] if S["masks"][n] is not None else np.zeros((h0, w0), np.uint8)
                      for n in ("LEFT", "RIGHT")]
                mv = [m if m.shape[:2] == (h0, w0) else cv2.resize(m, (w0, h0)) for m in mv]
                cv2.imshow("Motion masks (white = changed)",
                           cv2.resize(np.hstack(mv), None, fx=DISPLAY_SCALE * 0.6, fy=DISPLAY_SCALE * 0.6))
            else:
                try:
                    cv2.destroyWindow("Motion masks (white = changed)")
                except cv2.error:
                    pass

            # ---- terminal commands ----
            # cv2.waitKey is kept ONLY to let OpenCV refresh its windows.
            # Game controls no longer depend on OpenCV window focus.
            cv2.waitKey(1)

            for command in terminal.get_all():

                if command == "q":
                    print("Quit requested from terminal.")
                    quit_requested = True
                    break

                elif command == "e":
                    print("Capturing empty-field references...")

                    got = {}

                    for name, cam in cams.items():
                        frame, _, _ = cam.read()

                        if frame is not None:
                            got[name] = prep_color(frame)

                    if len(got) == 2:
                        S["empty"] = got

                        print("Empty-field pictures stored for LEFT and RIGHT.")
                        print("Resetting RFID state and starting randomized game...")

                        S["eliminated"].clear()
                        S["game_over"] = False
                        S["safe_off_at"] = None

                        disarm(S)

                        network.send(
                            "RFID",
                            "RESET"
                        )

                        time.sleep(0.1)

                        network.ping()

                        network.send(
                            "GAME",
                            "START"
                        )

                        print("START command sent to GAME ESP.")

                    else:
                        print("Could not read both cameras - try 'e' again.")

                elif command == "s":
                    print("Opening camera settings...")

                    for cam in cams.values():
                        cam.open_settings()

                elif command == "m":
                    show_masks = not show_masks

                    print(
                        "Motion masks:",
                        "ON" if show_masks else "OFF"
                    )

                elif command == "h":
                    print()
                    print("TERMINAL CONTROLS:")
                    print("  e + Enter = capture empty field + start")
                    print("  s + Enter = camera settings")
                    print("  m + Enter = toggle masks")
                    print("  q + Enter = safe quit")
                    print("  h + Enter = help")
                    print()

                else:
                    print(
                        f"Unknown command '{command}'. "
                        "Use e, s, m, q, or h."
                    )

            if quit_requested:
                break

    finally:
        terminal.stop()
        for cam in cams.values():
            cam.stop()
        stop_song()

        network.send(
            "GUN",
            "SAFE_OFF"
        )

        network.send(
            "GAME",
            "STOP"
        )

        network.close()

        if AUDIO_OK:
            try:
                pygame.mixer.quit()
            except Exception:
                pass

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
