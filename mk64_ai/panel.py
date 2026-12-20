"""Local presentation controls; Tk stays on the main thread, inference on a worker."""
import ctypes
from ctypes import wintypes
import json
import os
import queue
import threading
import tkinter as tk
from tkinter import ttk

from .evaluation import summarize
from .live import run_trial


class Panel:
    def __init__(self, root, project, seconds=300, start_state=None, policy="path", rl_model=None):
        self.root, self.project = root, project
        self.policy, self.rl_model = policy, rl_model
        self.seconds, self.start_state = seconds, start_state
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.worker = None
        self.closing = False
        self.hotkey = False
        self.hotkey_stop = threading.Event()
        root.title("Mario Kart 64 · AI 제어")
        root.geometry("500x320")
        root.minsize(460, 310)
        root.configure(bg="#142035")
        self.status = tk.Label(root, text="● AI 꺼짐 · 대기", font=("Malgun Gothic", 23, "bold"),
                               bg="#142035", fg="#cbd5e1")
        self.status.pack(pady=(22, 10))
        self.detail = tk.StringVar(value="BizHawk에서 live.lua를 실행하고 레이스를 준비하세요.")
        tk.Label(root, textvariable=self.detail, bg="#142035", fg="white",
                 wraplength=455, font=("Malgun Gothic", 11)).pack(pady=8)
        self.button = ttk.Button(root, text="AI 켜기  ·  F8", command=self.toggle)
        self.button.pack(ipadx=55, ipady=12, pady=12)
        self.hint = tk.StringVar(value="F8: 켜기/끄기 · 끄면 게임도 일시정지합니다.")
        tk.Label(root, textvariable=self.hint, bg="#142035", fg="#a9bad3", wraplength=455).pack()
        self.topmost = tk.BooleanVar(value=True)
        ttk.Checkbutton(root, text="항상 위에 표시", variable=self.topmost,
                        command=lambda: root.attributes("-topmost", self.topmost.get())).pack(pady=12)
        root.attributes("-topmost", True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        threading.Thread(target=self.watch_hotkey, daemon=True).start()
        root.after(50, self.poll)

    def watch_hotkey(self):
        registered = os.name == "nt" and bool(ctypes.windll.user32.RegisterHotKey(None, 0x4D64, 0x4000, 0x77))
        self.events.put(("hotkey_ready", registered))
        if not registered:
            return
        try:
            message = wintypes.MSG()
            while not self.hotkey_stop.wait(.03):
                while ctypes.windll.user32.PeekMessageW(ctypes.byref(message), None, 0x312, 0x312, 1):
                    if message.wParam == 0x4D64:
                        self.events.put(("toggle", None))
        finally:
            ctypes.windll.user32.UnregisterHotKey(None, 0x4D64)

    def toggle(self):
        if self.closing:
            return
        if self.worker and self.worker.is_alive():
            self.stop.set()
            self.status.config(text="● AI 중지 중", fg="#fbbf24")
            self.button.config(state="disabled")
            return
        self.stop = threading.Event()
        self.status.config(text="● 연결 확인 중", fg="#fbbf24")
        self.detail.set("게임의 새 관측을 기다리고 있습니다…")
        self.button.config(text="AI 끄기  ·  F8")
        self.worker = threading.Thread(target=self.run, daemon=False)
        self.worker.start()

    def run(self):
        try:
            result = run_trial(self.project / "models/luigi_vs_v2/model.npz",
                               self.project / "runtime/live", blocks=self.seconds*10,
                               item_policy="pulse", steering_policy=self.policy, start_state=self.start_state,
                               rl_model=self.rl_model,
                               stop_event=self.stop,
                               on_progress=lambda row: self.events.put(("progress", row)))
            self.start_state = None  # A restored test is only loaded on the first successful start.
            trial = self.project / "runtime/live/trials" / result["run_id"]
            report = summarize(trial)
            (trial / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            self.events.put(("done", result))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def poll(self):
        while not self.events.empty():
            kind, value = self.events.get_nowait()
            if kind == "toggle":
                self.toggle()
            elif kind == "hotkey_ready":
                self.hotkey = value
                if not value:
                    self.hint.set("F8 등록 불가: 화면 버튼을 사용하세요. 끄면 게임도 일시정지합니다.")
            elif kind == "progress" and not self.stop.is_set():
                self.status.config(text="● AI 주행 중", fg="#4ade80")
                t = value.get("telemetry") or {}
                seconds = value["sequence"] / 10
                self.detail.set(f"2P  ·  {min(3, max(1,t.get('lap',0)+1))} / 3 랩  ·  {seconds:.1f}초\n"
                                f"주행 상태: {value.get('steering',{}).get('mode','path')}")
            elif kind in {"done", "error"}:
                label = {"FINISHED":"완주", "USER_STOPPED":"사용자 중지", "DONE":"제한 시간 종료",
                         "RECOVERY_FAILED":"복구 실패"}.get(value.get("state"), "종료") if kind == "done" else "오류"
                self.status.config(text=f"● AI 꺼짐 · {label}", fg="#cbd5e1" if kind == "done" else "#f87171")
                self.detail.set("F8을 누르면 현재 위치에서 다시 시작합니다." if kind == "done" else value)
                self.button.config(text="AI 켜기  ·  F8", state="normal")
        if self.closing and (not self.worker or not self.worker.is_alive()):
            self.hotkey_stop.set()
            self.root.destroy()
            return
        self.root.after(50, self.poll)

    def close(self):
        self.closing = True
        self.stop.set()
        self.button.config(state="disabled")
        self.status.config(text="● 종료 중", fg="#fbbf24")


def launch(project, seconds=300, start_state=None, policy="path", rl_model=None):
    root = tk.Tk()
    Panel(root, project, seconds, start_state, policy, rl_model)
    root.mainloop()
