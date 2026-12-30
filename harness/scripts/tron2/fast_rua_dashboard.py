"""Read-only Streamlit viewer for Fast-RUA real robot episode records."""

from __future__ import annotations

import ast
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from io import BytesIO
import json
import math
import os
import time
import sys
from pathlib import Path
import re
from html import escape

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]


DATA = ROOT / "output/fast_rua"
MIRROR = os.environ.get("FAST_RUA_MIRROR") == "1"
sys.path.insert(0, str(ROOT / "harness/src"))
from rua_harness.real.tron2 import deployment

_, WORKER = deployment.defaults(*deployment.load())
HOST = WORKER["worker_host"]
EPISODES, STATUS = deployment.mirror_paths(DATA, WORKER)
if not MIRROR:
    EPISODES = ROOT / WORKER["out"]


def movie_for(episode):
    local = DATA / "tron2_recordings" / episode.name / "recording.mp4"
    return local if MIRROR and local.is_file() else episode / "recording.mp4"


@st.fragment(run_every=5)
def sync_badge():
    last = read_json(STATUS).get("time", 0)
    if time.time() - last < 45:
        st.caption(f"●  {HOST} 已连接 · 本地录像优先")
    else:
        st.caption(f"{HOST} 同步连接中 · 显示本地记录")


@st.fragment(run_every=3)
def wait_movie(episode):
    if movie_for(episode).is_file():
        st.rerun()
    st.info("等待录像。使用 --record 启动时，任务结束后会自动显示。")

CONTEXT_ENV = "FAST_RUA_CONTEXT_TOKENS"
DEFAULT_CONTEXT_TOKENS = 32_768
CAMERAS = ("head", "left_wrist", "right_wrist")
FEEDBACK_EVENTS = {
    "lift_check", "measure", "ik_preview", "ik_refused", "ik_solution", "sdk_motion", "sdk_pose_verification",
}
PICTURE_NAME = re.compile(r"(\d+)_(.+)\.(?:jpg|jpeg|png)$")
# Pinned rua_harness keeps only the last eight new pictures after each model reply.
PICTURES_PER_TURN = 8


@dataclass(frozen=True)
class Picture:
    number: int
    kind: str
    path: Path
    turn: int | None
    overlay: str = ""
    camera: str = ""

    @property
    def caption(self) -> str:
        if self.kind == "lift_check":
            return f"#{self.number:03d} · 试抬前后对照 · 左列抬前，右列抬后"
        name = self.camera or self.kind.removeprefix("start_")
        return f"#{self.number:03d} · {name}" + (f" · {self.overlay}" if self.overlay else "")


@dataclass
class Turn:
    reply: dict = field(default_factory=dict)
    requests: list[dict] = field(default_factory=list)
    cells: list[dict] = field(default_factory=list)
    feedback: list[dict] = field(default_factory=list)
    dropped: set[int] = field(default_factory=set)
    pictures: list[Picture] = field(default_factory=list)
    new_pictures: list[Picture] = field(default_factory=list)
    tool_seconds: list[float] = field(default_factory=list)


@dataclass
class Motion:
    turn: int
    kind: str
    side: str
    target: tuple | list | None
    accepted: bool
    requested_opening: int | None = None
    actual_opening: int | None = None
    verification: dict = field(default_factory=dict)
    reference_point: str = "sdk_tcp"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        with path.open("rb") as log:
            for line in log:
                if not line.endswith(b"\n"):
                    break
                try:
                    item = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(item, dict):
                    rows.append(item)
    except OSError:
        pass
    return rows


def read_json(path: Path) -> dict:
    try:
        item = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return item if isinstance(item, dict) else {}


def list_dir(path: Path) -> list[Path]:
    try:
        return list(path.iterdir())
    except OSError:
        return []


def episode_names() -> list[str]:
    names = [
        path.name for path in list_dir(EPISODES)
        if path.is_dir() and (
            (path / "events.jsonl").is_file() or (path / "result.json").is_file()
            or (path / "pictures").is_dir()
        )
    ]

    def start(name: str) -> tuple[str, int, str]:
        # Harness appends a numeric suffix if two episodes start in the same second.
        match = re.search(r"-(\d{8}T\d{6})(?:-(\d+))?$", name)
        return (match[1], int(match[2] or 0), name) if match else ("", 0, name)

    return sorted(names, key=start, reverse=True)


def newest_episode() -> Path | None:
    names = episode_names()
    return EPISODES / names[0] if names else None


def number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def recording_start(path: Path, events: list[dict]) -> float | None:
    first = next((event for event in events if event.get("kind") == "start"), {})
    try:
        # Harness writes prompt.md immediately before it logs "start" with elapsed time.
        return (path / "prompt.md").stat().st_mtime - first["t"]
    except (OSError, KeyError, TypeError):
        return None


def look_arguments(args: str) -> tuple[list[str], str]:
    # Recorder stores display strings, not evaluated Python arguments.
    camera_arg = re.split(r",\s*(?:grid|tile|marks|masks|crop|zoom|note)\s*=", args, maxsplit=1)[0]
    camera_arg = re.sub(r"^\s*cams?\s*=\s*", "", camera_arg)
    try:
        cameras = ast.literal_eval(camera_arg)
    except (SyntaxError, ValueError):
        cameras = re.findall(r"\b(?:head|left_wrist|right_wrist|all)\b", camera_arg)
    if cameras is None or cameras == "all" or cameras == ["all"]:
        names = list(CAMERAS)
    elif isinstance(cameras, str):
        names = [cameras] if cameras in CAMERAS else []
    elif isinstance(cameras, (tuple, list)):
        names = [name for name in cameras if name in CAMERAS]
    else:
        names = []
    marks = []
    if re.search(r"\bgrid=True\b", args):
        marks.append("网格")
    if re.search(r"\bmasks=(?!None\b|False\b)\S", args):
        marks.append("掩码")
    if len(names) > 1 and re.search(r"\btile=True\b", args):
        names = [" + ".join(names)]
    return names, " / ".join(marks)


def picture_records(path: Path, events: list[dict], start: float | None) -> list[Picture]:
    replies = [
        (row["t"], row["turn"]) for row in events if row.get("kind") == "reply"
        and number(row.get("t")) and type(row.get("turn")) is int
    ]
    look_by_capture = {}
    capture_time = None
    for row in events:
        if row.get("kind") == "camera_capture" and number(row.get("t")):
            capture_time = row["t"]
            look_by_capture[capture_time] = ([], "")
        elif (row.get("kind") == "robot_call_timing" and row.get("name") == "look"
              and capture_time is not None):
            look_by_capture[capture_time] = look_arguments(str(row.get("args", "")))
            capture_time = None

    reply_times = [stamp for stamp, _ in replies]
    capture_times = sorted(look_by_capture)
    files = []
    for file in list_dir(path / "pictures"):
        match = PICTURE_NAME.fullmatch(file.name)
        if match:
            files.append((int(match[1]), match[2], file))
    picture_indices: dict[int, int] = defaultdict(int)
    pictures = []
    for index, kind, file in sorted(files):
        if kind.startswith("start_"):
            pictures.append(Picture(index, kind, file, 0))
            continue
        if start is None:
            pictures.append(Picture(index, kind, file, None))
            continue
        try:
            elapsed = file.stat().st_mtime - start
        except OSError:
            continue
        reply_index = bisect_right(reply_times, elapsed + 0.002) - 1
        capture_index = bisect_right(capture_times, elapsed + 0.002) - 1
        producer = replies[reply_index][1] if reply_index >= 0 else None
        overlay = camera = ""
        if capture_index >= 0 and kind == "look":
            cameras, overlay = look_by_capture[capture_times[capture_index]]
            look_index = picture_indices[capture_index]
            picture_indices[capture_index] += 1
            if look_index < len(cameras):
                camera = cameras[look_index]
        pictures.append(Picture(index, kind, file, producer, overlay, camera))
    return pictures


def build_timeline(events: list[dict], cells: list[dict], pictures: list[Picture]) -> dict[int, Turn]:
    turns: dict[int, Turn] = defaultdict(Turn)
    latest_reply = 0
    for row in events:
        kind = row.get("kind")
        if kind == "reply" and type(row.get("turn")) is int:
            latest_reply = row["turn"]
            turns[latest_reply].reply = row
        elif kind == "request":
            turns[latest_reply + 1].requests.append(row)
        elif kind == "pictures_dropped":
            turns[latest_reply + 1].dropped.update(row.get("numbers") or ())
        elif kind == "tool_call_timing" and number(row.get("s")):
            turn = row.get("turn", latest_reply)
            if type(turn) is int and turn > 0:
                turns[turn].tool_seconds.append(row["s"])
        elif kind in FEEDBACK_EVENTS and latest_reply:
            turns[latest_reply].feedback.append(row)
    for cell in cells:
        if type(cell.get("turn")) is int and cell["turn"] > 0:
            turns[cell["turn"]].cells.append(cell)

    produced = defaultdict(list)
    for picture in pictures:
        produced[picture.turn].append(picture)
    visible = []
    for n in range(1, max(turns, default=0) + 1):
        previous = produced[n - 1]
        visible.extend(previous if n == 1 else previous[-PICTURES_PER_TURN:])
        if n in turns:
            turn = turns[n]
            visible = [picture for picture in visible if picture.number not in turn.dropped]
            turn.pictures = visible.copy()
            turn.new_pictures = [picture for picture in produced[n] if picture.kind in ("look", "lift_check")]
    return dict(turns)


@st.cache_data(show_spinner=False, max_entries=512)
def read_image(path: Path, mtime_ns: int) -> bytes | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    # The JPEG recorder writes directly to the filename, so a poll may see a partial file.
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        return data if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9") else None
    return data if data.endswith(b"IEND\xaeB\x60\x82") else None


def image_data(path: Path) -> bytes | None:
    try:
        return read_image(path, path.stat().st_mtime_ns)
    except OSError:
        return None


def show_image(path: Path, caption: str) -> None:
    data = image_data(path)
    if data is None:
        st.caption(f"{caption} · 等待图片")
    else:
        st.image(BytesIO(data), caption=caption, width="stretch")


@st.dialog("本轮模型输入图片", width="large")
def enlarge_images(pictures: list[Picture]) -> None:
    for index in range(0, len(pictures), 2):
        for column, picture in zip(st.columns(2), pictures[index:index + 2]):
            with column:
                show_image(picture.path, picture.caption)


def tool_angles(wxyz) -> tuple[float, float, float] | None:
    """Convert SDK WXYZ to the displayed Fast-RUA pitch, yaw and roll in degrees."""
    if not isinstance(wxyz, list) or len(wxyz) != 4 or not all(map(number, wxyz)):
        return None
    norm = math.hypot(*wxyz)
    if norm == 0:
        return None
    w, x, y, z = (part / norm for part in wxyz)
    # Fast-RUA's approach axis is SDK -Z. The jaw axis is SDK +Y.
    forward_x = -2 * (x * z + w * y)
    forward_y = -2 * (y * z - w * x)
    forward_z = -(1 - 2 * (x * x + y * y))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -forward_z))))
    if math.hypot(forward_x, forward_y) < math.sin(math.radians(1)):
        yaw = math.degrees(math.atan2(-2 * (x * y - w * z), 1 - 2 * (x * x + z * z)))
        return pitch, yaw, 0.0
    yaw = math.degrees(math.atan2(forward_y, forward_x))
    roll = math.degrees(math.atan2(2 * (y * z + w * x), 2 * (x * z - w * y)))
    if abs(pitch) >= 80:
        yaw = (yaw - math.copysign(1, pitch) * roll + 180) % 360 - 180
        roll = 0.0
    return pitch, yaw, roll


def latest_prompt(requests: list[dict]) -> int | None:
    for request in reversed(requests):
        prompt = (request.get("usage") or {}).get("prompt")
        if number(prompt):
            return int(prompt)
    return None


def context_default() -> int:
    try:
        value = int(os.environ.get(CONTEXT_ENV, ""))
    except ValueError:
        return DEFAULT_CONTEXT_TOKENS
    return value if value >= 1024 else DEFAULT_CONTEXT_TOKENS


def real_views(path: Path, states: list[dict], turns: dict[int, Turn]) -> None:
    st.subheader("实时画面与机器人状态")
    snapshot_dirs = [child for child in list_dir(path / "snapshots") if child.is_dir() and child.name.isdecimal()]
    latest = max(snapshot_dirs, key=lambda child: int(child.name), default=None)
    columns = st.columns(4)
    for column, camera in zip(columns, CAMERAS):
        with column:
            if latest is None:
                st.caption(f"{camera} · 等待实拍")
            else:
                show_image(latest / f"{camera}.png", f"{camera} · {latest.name}")
    sent = [picture for turn in turns.values() if turn.reply for picture in turn.pictures]
    annotated = max((pic for pic in sent if pic.overlay), key=lambda pic: pic.number, default=None)
    with columns[3]:
        if annotated:
            show_image(annotated.path, f"最近模型标注图 · {annotated.caption}")
        else:
            st.caption("最近模型标注图 · 等待网格或掩码图")

    if not states:
        st.caption("等待 SDK 状态反馈")
        return
    state = states[-1]
    grippers = state.get("grippers") or {}
    rows = []
    for side, label in (("left", "左臂"), ("right", "右臂")):
        pose = state.get(side) or {}
        xyz = pose.get("xyz_m", ())
        angles = tool_angles(pose.get("wxyz"))
        opening = grippers.get(f"{side}_opening")
        rows.append({
            "手臂": label,
            "SDK TCP X / Y / Z (m)": " / ".join(f"{x:.4f}" for x in xyz) if xyz else "—",
            "Pitch / Yaw / Roll (°)": " / ".join(f"{a:.2f}" for a in angles) if angles else "—",
            "夹爪开度": f"{opening:g}%" if number(opening) else "—",
        })
    st.table(rows)


def request_error(request: dict) -> str:
    text = str(request.get("error") or "")
    try:
        parsed = json.loads(text)
        message = parsed["error"]["message"]
    except (json.JSONDecodeError, KeyError, TypeError):
        message = text
    status = request.get("status")
    return f"HTTP {status} · {message}" if status else message


def motion_records(turns: dict[int, Turn], states: list[dict]) -> list[Motion]:
    readbacks = {}
    for state in states:
        readbacks.setdefault(state.get("command"), state)

    motions = []
    command = 0
    for turn_id in sorted(turns):
        solution = {}
        last_motion = None
        for event in turns[turn_id].feedback:
            kind = event.get("kind")
            if kind == "ik_solution":
                solution = event
                continue
            if kind == "sdk_pose_verification" and last_motion and event.get("arm") == last_motion.side:
                last_motion.verification = event
                last_motion.target = event.get("target_m", last_motion.target)
                last_motion.reference_point = event.get("reference_point", last_motion.reference_point)
                continue
            if kind != "sdk_motion":
                continue
            request = event.get("request") or {}
            response = event.get("response") or {}
            accepted = response.get("result") == "success" and response.get("success") is not False
            if accepted:
                command += 1
            operation = event.get("operation")
            if operation == "/gripper":
                side = request.get("side", "")
                actual = (readbacks.get(command, {}).get("grippers") or {}).get(f"{side}_opening") if accepted else None
                motions.append(Motion(turn_id, "夹爪", side, None, accepted, request.get("opening"), actual))
                last_motion = None
            elif operation in {"/move-j", "/move-p"}:
                side = request.get("side") or next((name for name in ("left", "right") if name in request), "")
                reference_point = "sdk_tcp"
                if operation == "/move-j":
                    matching_solution = solution if solution.get("arm") == side else {}
                    target = matching_solution.get("target_m")
                    reference_point = matching_solution.get("reference_point", reference_point)
                else:
                    target = (request.get(side) or {}).get("xyz_m")
                last_motion = Motion(
                    turn_id, "MoveJ" if operation == "/move-j" else "MoveP", side, target, accepted,
                    reference_point=reference_point,
                )
                motions.append(last_motion)
                solution = {}
    return motions


def arm_label(side: str) -> str:
    return {"left": "左臂", "right": "右臂"}.get(side, "未知手臂")


def point_text(values) -> str:
    if isinstance(values, (tuple, list)) and len(values) == 3 and all(map(number, values)):
        return f"({values[0]:.3f}, {values[1]:.3f}, {values[2]:.3f})"
    return "—"


def target_point_label(motion: Motion) -> str:
    return "抓取点" if motion.reference_point == "grasp_point" else "SDK TCP"


def opening_text(value) -> str:
    return f"{value:g}%" if number(value) else "—"


def motion_status(motion: Motion) -> tuple[str, str]:
    if not motion.accepted:
        return "🔴", "SDK 拒绝"
    if motion.kind == "夹爪":
        return ("🤏", "已读回") if number(motion.actual_opening) else ("🤏", "待反馈")
    reached = motion.verification.get("reached")
    if reached is True:
        return "🟢", "到位"
    if reached is False:
        return "🟡", "未到目标"
    return "🟡", "待反馈"


def error_text(verification: dict) -> str:
    pos, angle = verification.get("error_m"), verification.get("error_deg")
    if number(pos) and number(angle):
        return f"{pos * 1000:.1f} mm / {angle:.2f}°"
    return "—"


def motion_overview(motions: list[Motion]) -> None:
    st.subheader("真机动作总览")
    if not motions:
        st.caption("本回合暂无 SDK 下发记录")
        return
    table = []
    for motion in motions:
        icon, state = motion_status(motion)
        table.append({
            "轮次": motion.turn,
            "手臂": arm_label(motion.side),
            "动作": motion.kind,
            "目标 XYZ (m)": (f"{target_point_label(motion)} {point_text(motion.target)}"
                           if motion.target is not None else "—"),
            "状态": f"{icon} {state}",
            "实测误差": error_text(motion.verification),
            "夹爪请求 → 首次实测": (f"{opening_text(motion.requested_opening)} → {opening_text(motion.actual_opening)}"
                        if motion.kind == "夹爪" else "—"),
        })
    st.dataframe(table, hide_index=True, width="stretch", height=min(600, 35 * (len(table) + 1)))


def turn_summaries(turn: Turn, motions: list[Motion]) -> list[str]:
    labels = []
    for motion in motions:
        icon, status = motion_status(motion)
        side = arm_label(motion.side)
        if motion.kind == "夹爪":
            opening = motion.requested_opening
            verb = "闭合" if opening == 0 else "打开" if opening == 100 else "调节"
            readout = f"{opening_text(opening)} → 首次实测 {opening_text(motion.actual_opening)}"
            labels.append(f"{icon} {side[0]}夹爪{verb} · {status} · 请求 {readout}")
        else:
            err = error_text(motion.verification)
            error = f" · 实测误差 {err}" if err != "—" else ""
            point = point_text(motion.target)
            target = f" · {target_point_label(motion)}目标 {point} m" if point != "—" else ""
            labels.append(f"{icon} {side} {motion.kind} {status}{target}{error}")

    viable = rejected = 0
    for event in turn.feedback:
        kind = event.get("kind")
        if kind == "ik_preview":
            viable += 1
        elif kind == "ik_refused":
            if event.get("dry_run"):
                rejected += 1
                continue
            residual = re.search(r"([0-9.]+) mm and ([0-9.]+) deg", str(event.get("message", "")))
            detail = f"残差 {residual[1]} mm / {residual[2]}°" if residual else event.get("message", "")
            labels.append(f"🔴 {arm_label(event.get('arm', ''))} IK 拒动 · 该目标未下发 · {detail}")
        elif kind == "measure":
            target = str(event.get("target", "")).strip("'\"")
            center = point_text(event.get("center"))
            detail = f"中心 {center} m" if event.get("found") and center != "—" else "未获得有效坐标"
            labels.append(f"🎯 SAM3 测量 {target} · {detail}")
    if viable or rejected:
        title = "IK 预览" if motions else "仅 IK 预览"
        labels.append(f"🔍 {title} · {viable + rejected} 个候选 · {viable} 可达 / {rejected} 不可达")
    return labels


def cell_output(output: str) -> None:
    concise = []
    states = []
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("{") and "joints_rad" in stripped:
            try:
                record = ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                record = None
            if isinstance(record, dict) and all(isinstance(record.get(arm), dict) for arm in ("left", "right")):
                states.append(record)
                continue
        concise.append(line)
    if any(line.strip() for line in concise):
        st.code("\n".join(concise), language=None, wrap_lines=True)
    if states:
        with st.expander("robot.state() 实测状态"):
            for state in states:
                st.code(json.dumps(state, ensure_ascii=False, indent=2), language="json", wrap_lines=True)



FOLDERS = {"tron2": "tron2", "tron2-mobile": "tron2-mobile", "v1": "tron2_v1", "v2": "tron2_v2", "v2-a": "tron2_v2_a"}
FILES = {"01_rules.md": "任务规则", "02_world.md": "坐标 · 42 mm", "02_world.grasp30.md": "坐标 · 30 mm",
         "02_yaw.md": "偏航采样", "03_api.md": "机器人 API", "04_seeing.md": "视觉测量",
         "05_acting.md": "抓取与搬运", "06_checking.md": "检查与结束"}
SECTION = re.compile(r"(?m)^(?:# ([1-6])\. |### (Top-down yaw from OpenPI Prepare)|# (Task card)[ \t]*$)")


def read_text(path):
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def split_prompt(source, offset):
    docs = {}
    matches = list(SECTION.finditer(source))
    for i, match in enumerate(matches):
        if match[2]:
            key = "02_yaw.md"
        elif match[3]:
            docs["Task card"] = source[match.start():].strip()
            break
        else:
            key = next(f for f in FILES if f.startswith("0" + match[1]))
            if match[1] == "2" and ("+30 mm)" in source or (offset == 30 and "+42 mm)" not in source)):
                key = "02_world.grasp30.md"
        end = matches[i + 1].start() if i + 1 < len(matches) else len(source)
        docs[key] = source[match.start():end].strip()
    if source:
        docs["prompt.md"] = source
    return docs


def translate(source):
    glossary = read_json(Path(__file__).with_name("fast_rua_zh.json"))
    out, missing = [], 0
    for block in re.split(r"\n\s*\n|\n(?=- |\d+\. )", source.strip()):
        block = block.strip()
        if block.startswith("|"):
            for a, b in (("Opening", "开度"), ("Pad center", "指垫中心"), ("Tip", "指尖"),
                         ("Pitch", "俯仰"), ("yaw", "偏航"), ("Yaw", "偏航"), ("Arm", "手臂"),
                         ("Left", "左"), ("Right", "右")):
                block = block.replace(a, b)
        elif block in glossary:
            block = glossary[block]
        elif block and not block.startswith(("<!--", "#### Z", "# Task card")):
            missing += 1
        out.append(block)
    return "\n\n".join(out), missing


def library(source, mode):
    origin = st.segmented_control("资料来源", ["本局快照", *[f"当前 {k}" for k in FOLDERS]], required=True,
                                  default="本局快照" if source else "当前 tron2", label_visibility="collapsed")
    if origin == "本局快照":
        docs = split_prompt(source, mode.get("grasp_offset_mm"))
        note = "从本局 prompt.md 提取，保留当时参数"
    else:
        folder = ROOT / "harness/prompts" / FOLDERS[origin.split()[-1]]
        docs = {name: read_text(folder / name) for name in FILES if (folder / name).is_file()}
        note = f"当前目录 {folder.name} · 仅供对照，不代表本局输入"
    if not docs:
        st.info("本局没有保存 prompt.md。可切换到当前文件查看。")
        return
    nav, body = st.columns([1, 3.4], gap="large")
    labels = {**FILES, "Task card": "本局任务卡", "prompt.md": "完整原文"}
    if origin in ("当前 tron2", "当前 tron2-mobile"):
        labels["02_world.md"] = "坐标 · 30 mm"
    with nav:
        st.caption("文件目录")
        name = st.radio("文件", list(docs), format_func=lambda x: labels[x], captions=list(docs),
                        label_visibility="collapsed", key="docs-"+origin)
    with body:
        a, b = st.columns([1, 1.2])
        a.markdown(f"**{name}**")
        lang = b.segmented_control("阅读方式", ["原文", "中文", "双语", "源码"], default="原文",
                                   required=True, key="language", label_visibility="collapsed")
        text = docs[name]
        st.caption(note)
        if not text:
            st.info("未找到文件")
            return
        if lang == "源码":
            st.code(text, language="markdown", wrap_lines=True)
        else:
            zh, count = translate(text)
            if count and lang != "原文":
                st.caption(f"有 {count} 段任务内容或历史版本未匹配译文，保留原文。")
            cols = st.columns(2) if lang == "双语" else [st.container()]
            for col, value in zip(cols, [zh if lang == "中文" else text, zh]):
                col.markdown(re.sub(r"<!--.*?-->", "", value, flags=re.S).replace("![", r"\!["))
        st.download_button("下载原文", text, name if name.endswith(".md") else "task.md",
                           "text/markdown", on_click="ignore")


def assistant_messages(path, turns):
    try:
        records = json.loads((path / "transcript.json").read_bytes())
    except (OSError, ValueError):
        return {}
    if not isinstance(records, list):
        return {}
    replies = [m for m in records if isinstance(m, dict) and m.get("role") == "assistant"]
    ids = sorted(n for n, t in turns.items() if t.reply)
    if ids and ids != list(range(1, len(replies) + 1)):
        return {}
    return dict(enumerate(replies, 1))


def model_output(t, msg):
    raw = msg or t.reply
    text = (msg or {}).get("content") or t.reply.get("text")
    reason = (msg or {}).get("reasoning_content") or t.reply.get("reasoning")
    if text:
        st.text(text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, indent=2))
    if reason:
        with st.expander("模型返回的 reasoning 字段"):
            st.code(str(reason), language=None, wrap_lines=True)
    calls = (msg or {}).get("tool_calls") or []
    if not text and (calls or t.cells or t.reply.get("calls")):
        st.caption("本轮仅返回工具调用，没有文字回复。")
    for call in calls:
        fn = call.get("function") or {}
        args = fn.get("arguments")
        try:
            parsed = json.loads(args) if isinstance(args, str) else args
        except ValueError:
            parsed = args
        if fn.get("name") == "python" and isinstance(parsed, dict) and "code" in parsed:
            st.code(parsed["code"], language="python", wrap_lines=True)
        else:
            st.caption(str(fn.get("name") or "工具调用"))
            st.code(json.dumps(parsed, ensure_ascii=False, indent=2), language="json", wrap_lines=True)
    if not calls:
        if t.reply.get("calls"):
            st.caption("调用记录 · " + " / ".join(map(str, t.reply["calls"])))
        if t.cells:
            st.caption("以下为执行记录，未匹配到原始工具参数。")
            for cell in t.cells:
                st.code(cell.get("code") or "", language="python", wrap_lines=True)
    if raw:
        with st.expander("原始 assistant JSON" if msg else "原始 reply 事件"):
            st.code(json.dumps(raw, ensure_ascii=False, indent=2), language="json", wrap_lines=True)
    else:
        st.caption("没有记录到模型回复")
    if t.cells and calls:
        with st.expander("实际执行的 Python"):
            for cell in t.cells:
                st.code(cell.get("code") or "", language="python", wrap_lines=True)


def turn_key(episode):
    return "turn-" + episode.name


def review(episode, turns, motions, messages):
    ids = sorted(turns, reverse=True)
    if not ids:
        st.info("尚无轮次记录")
        return
    key = turn_key(episode)
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get("remember-"+key, 0)
    if st.session_state[key] not in [0, *ids]:
        st.session_state[key] = 0

    def label(n):
        if not n:
            return "跟随最新轮"
        t = turns[n]
        code = "\n".join(c.get("code") or "" for c in t.cells)
        tools = list(dict.fromkeys(re.findall(r"robot\.(\w+)\s*\(", code)))
        tag = " · ".join(tools[:3]) or " / ".join(map(str, t.reply.get("calls") or []))
        if any(c.get("error") for c in t.cells):
            tag += " · 执行异常"
        return f"第 {n:02} 轮   {tag}"

    def jump(n):
        st.session_state[key] = n

    with st.container(horizontal=True, vertical_alignment="center"):
        pos = ids.index(st.session_state[key] or ids[0])
        st.button("← 上一轮", on_click=jump, args=(ids[min(pos+1,len(ids)-1)],), disabled=pos==len(ids)-1)
        pick = st.selectbox("轮次", [0, *ids], key=key, format_func=label, width=225, label_visibility="collapsed")
        st.button("下一轮 →", on_click=jump, args=(ids[max(pos-1,0)],), disabled=pos==0)
        st.session_state["remember-"+key] = pick
        n = pick or ids[0]
        t = turns[n]
        usage = t.reply.get("usage") or {}
        details = [f"第 {n} 轮"]
        if number(t.reply.get("seconds")):
            details.append(f'推理 {t.reply["seconds"]:.2f} s')
        if t.tool_seconds:
            details.append(f"工具 {sum(t.tool_seconds):.2f} s")
        if number(usage.get("completion")):
            details.append(f'输出 {usage["completion"]:,} tokens')
        if number(usage.get("prompt")):
            details.append(f'输入 {usage["prompt"]:,}')
        st.caption("　·　".join(details))
    left, right = st.columns(2, gap="medium")
    with left.container(border=True):
        st.markdown("**Qwen 输出**　·　assistant")
        model_output(t, messages.get(n))
    with right.container(border=True):
        st.markdown("**执行反馈**　·　tool")
        summaries = turn_summaries(t, [m for m in motions if m.turn == n])
        for summary in summaries:
            st.markdown(summary)
        for request in t.requests:
            if request.get("error") or (number(request.get("status")) and request["status"] >= 400):
                st.error(request_error(request))
        for cell in t.cells:
            if cell.get("error"):
                st.error(cell["error"])
            if cell.get("output"):
                cell_output(cell["output"])
        if not t.cells:
            st.caption("未记录完整的 Python 执行结果" if summaries else "本轮没有执行记录")
        if t.feedback:
            with st.expander(f"底层事件 · {len(t.feedback)}"):
                st.json(t.feedback, expanded=False)
    if t.new_pictures:
        st.markdown("**本轮返回的图片**")
        for i in range(0, len(t.new_pictures), 2):
            for col, pic in zip(st.columns(2), t.new_pictures[i:i+2]):
                with col:
                    show_image(pic.path, pic.caption)
    with st.expander(f"模型输入图窗 · {len(t.pictures)} 张"):
        images = [(p, data) for p in t.pictures if (data := image_data(p.path))]
        if images:
            st.image([BytesIO(data) for _, data in images], caption=[p.caption for p, _ in images], width=110)
            if st.button("放大输入图"):
                enlarge_images([p for p, _ in images])
        else:
            st.caption("没有可用图片")


def signature(path, page):
    if not path:
        return ()
    names = ["result.json", "prompt.md", "events.jsonl", "cells.jsonl", "transcript.json"]
    if page == "画面与状态":
        names += ["snapshots", "states.jsonl"]
    else:
        names += ["pictures"]
    stamps = []
    for name in names:
        try:
            stat = (path / name).stat()
            stamps.append((stat.st_mtime_ns, stat.st_size))
        except OSError:
            stamps.append(None)
    return (path.name, *stamps)


def watch(episode, page, version, follow):
    # Only this tiny fragment runs on the timer. Static views stay pinned.
    @st.fragment(run_every=2)
    def poll():
        target = newest_episode() if follow else episode
        if signature(target, page) != version:
            st.rerun()
    poll()


def heading(events, result, mode, turns, motions, context):
    config = next((r.get("settings") for r in events if r.get("kind") == "start"), {}) or {}
    config = result.get("settings") or config
    end = result.get("end")
    status = {"interrupted": "已中断", "error": "报错", "gateway_error": "网关错误",
              "finish": "已结束", "max_turns": "达到轮次上限"}.get(end, end or "记录中")
    prompt = latest_prompt([r for r in events if r.get("kind") == "request"])
    if prompt is None and turns:
        prompt = (turns[max(turns)].reply.get("usage") or {}).get("prompt")
    seconds = result.get("seconds") or max((r["t"] for r in events if number(r.get("t"))), default=0)
    grip = sum(m.kind == "夹爪" for m in motions)
    rows = [("回合", status), ("轮次", f"{max(turns, default=0)} / {config.get('max_turns','—')}"),
            ("耗时", f"{int(seconds)//60:02}:{int(seconds)%60:02}"),
            ("手臂 / 夹爪请求", f"{len(motions)-grip} / {grip}"),
            ("上下文", f"{prompt:,} / {context:,}" if number(prompt) else "—")]
    cells = "".join(f"<div><small>{title}</small><strong>{escape(str(value))}</strong></div>" for title,value in rows)
    st.html(f'<div class="rua-stats">{cells}</div>')
    info = [config.get("model"), mode.get("prompt_version")]
    if mode.get("grasp_offset_mm") is not None:
        info.append(f'{mode["grasp_offset_mm"]} mm')
    if "thinking_requested" in mode:
        info.append("已请求思考" if mode["thinking_requested"] else "未请求思考")
    st.sidebar.caption("  ·  ".join(str(x) for x in info if x))
    if number(prompt):
        st.progress(min(1., max(0., prompt/context)))
    for error in result.get("errors") or []:
        st.error(str(error))


def main():
    st.set_page_config(page_title="Fast-RUA 真机闭环", layout="wide")
    st.html("""<style>
    .stMainBlockContainer{padding:4.35rem 3.3vw 4rem;max-width:1660px}
    [data-testid=stAppDeployButton]{display:none}
    [data-testid=stButtonGroup] button[aria-pressed=true], [data-testid=stButtonGroup] button[aria-pressed=true]:hover {
      background:#116c65; color:white; border-color:#116c65}
    .stMain [data-testid=stCode] code{font-size:14px}
    .stMain [data-testid=stMarkdownContainer] table{font-size:14px}
    .stMain [data-testid=stMarkdownContainer] td{padding:.4em .55em}
    .stMain [data-testid=stExpander] details summary{font-size:.9rem}
    .stMain [data-testid=stVerticalBlockBorderWrapper]{border-radius:12px}
    .rua-stats{display:grid;grid-template-columns:repeat(4,1fr) 1.4fr;background:#122c36;
    color:#effaf9;border-radius:14px;padding:15px 0; font-variant-numeric:tabular-nums}
    .rua-stats div{padding:0 1.4vw;border-left:1px solid #ffffff21}
    .rua-stats small{display:block;color:#a5c3c9;font-size:13px;margin-bottom:4px}
    .rua-stats strong{font-size:clamp(16px,1.45vw,24px);letter-spacing:.02em}
    .rua-stats div:first-child strong{color:#86e4ce}
    .rua-title{display:flex;align-items:center;gap:12px;font-size:24px;font-weight:700}
    .rua-title span{color:#128676;font-size:12px;letter-spacing:2px}
    .rua-task{line-height:1.6;display:-webkit-box;-webkit-line-clamp:2;
    -webkit-box-orient:vertical;overflow:hidden;font-size:15px}
    .stMain [data-testid=stMarkdownContainer] h1{font-size:1.45rem}
    .stMain [data-testid=stMarkdownContainer] h3{font-size:1.15rem}
    .stMain [data-testid=stCode] pre{max-height:330px;overflow:auto}
    </style>""")
    welcome = st.empty()
    with st.sidebar:
        st.markdown("### TRON2　/　实验记录")
        if MIRROR:
            sync_badge()
        follow = st.toggle("跟随新回合", True)
        names = episode_names()
        if not names:
            st.info("等待新回合")
            with welcome.container():
                st.title("Fast-RUA 真机看板")
                st.write("启动任务后，这里会自动显示模型回复、相机画面与动作记录。")
            watch(None, "", (), True)
            return
        if follow:
            selected = st.session_state.get("shown", names[0])
            if selected not in names:
                selected = names[0]
        else:
            selected = st.selectbox("历史回合", names, key="history")
        auto = st.toggle("实时更新", True, help="仅在数据变化时更新。翻阅旧轮次、提示词或录像会暂停跟随。")
        manual = st.button("刷新记录", width="stretch")
        with st.expander("显示设置"):
            context = st.number_input("上下文上限 (token)", min_value=1024, value=context_default(), step=4096)
    st.html('<div class="rua-title">Fast-RUA 真机闭环 <span>TRON2　/　READ ONLY</span></div>')
    page = st.segmented_control("视图", ["模型与反馈", "画面与状态", "动作记录", "提示词", "回合录像"],
                                required=True, default="模型与反馈", label_visibility="collapsed", key="view")
    pinned = page in ("提示词", "回合录像") or (
        page == "模型与反馈" and st.session_state.get("turn-"+selected, st.session_state.get("remember-turn-"+selected)))
    if follow and (manual or (auto and not pinned)):
        selected = names[0]
    st.session_state.shown = selected
    episode = EPISODES / selected
    st.sidebar.code(selected, language=None, wrap_lines=True)
    version = signature(episode, page)
    source = read_text(episode / "prompt.md")
    result = read_json(episode / "result.json")
    events = read_jsonl(episode / "events.jsonl")
    mode = next((e for e in events if e.get("kind") == "inference_mode"), {})
    instruction = result.get("instruction") or source.partition("# Task card")[2].strip().split("\n\n")[0]
    if instruction:
        st.html(f'<div class="rua-task">{escape(instruction)}</div>')
        with st.sidebar.expander("完整任务指令"):
            st.text(instruction)
    if page == "提示词":
        library(source, mode)
    elif page == "回合录像":
        movie = movie_for(episode)
        if movie.is_file():
            st.video(str(movie))
        else:
            wait_movie(episode)
    else:
        states = read_jsonl(episode / "states.jsonl")
        pictures = picture_records(episode, events, recording_start(episode, events))
        turns = build_timeline(events, read_jsonl(episode / "cells.jsonl"), pictures)
        messages = assistant_messages(episode, turns) if page == "模型与反馈" else {}
        for n in messages:
            turns.setdefault(n, Turn())
        motions = motion_records(turns, states)
        heading(events, result, mode, turns, motions, context)
        if page == "模型与反馈":
            review(episode, turns, motions, messages)
        elif page == "画面与状态":
            real_views(episode, states, turns)
        else:
            motion_overview(motions)
        if result.get("agent_report"):
            with st.expander("模型结束报告"):
                st.write(result["agent_report"])
    if page == "模型与反馈":
        pinned = st.session_state.get("turn-"+selected, 0)
    if auto and not pinned and (follow or not result.get("end")):
        st.sidebar.caption("●  监听新记录 · 有变化才更新")
        watch(episode, page, version, follow)
    else:
        st.sidebar.caption("当前内容已固定 · 不会自动跳转")


if __name__ == "__main__":
    main()
