from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Callable

import customtkinter as ctk
from tkinter import filedialog

from analyzer.factory import get_analyzer
from config import Config, get_config, set_hw_encoder
from ffmpeg import detect_hw_encoder
from models import ClipResult, OutputDocument
from parser import parse as parse_xml
from pipeline import process_all

logger = logging.getLogger(__name__)


class GuiLogHandler(logging.Handler):
    def __init__(self, callback: Callable[[str], None]):
        super().__init__()
        self.callback = callback

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        self.callback(msg)


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Visual Transcripter")
        self.geometry("700x600")
        self.resizable(True, True)

        self.config = get_config()
        self._results: list[ClipResult] | None = None
        self._stop_event = threading.Event()
        self._analysis_thread: threading.Thread | None = None
        self._progress_total = 0
        self._timer_running = False
        self._start_time = 0.0

        self._build_ui()
        self.key_frame.pack_forget()
        self._setup_logging()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        ctk.CTkLabel(self, text="Visual Transcripter", font=ctk.CTkFont(size=20, weight="bold")).pack(pady=(15, 10))

        file_frame = ctk.CTkFrame(self)
        file_frame.pack(fill="x", padx=20, pady=(0, 10))
        ctk.CTkLabel(file_frame, text="XML File:").pack(side="left", padx=(10, 5))
        self.file_entry = ctk.CTkEntry(file_frame, width=350)
        self.file_entry.pack(side="left", padx=5)
        ctk.CTkButton(file_frame, text="Browse...", width=80, command=self._browse_file).pack(side="left", padx=5)

        backend_frame = ctk.CTkFrame(self)
        backend_frame.pack(fill="x", padx=20, pady=(0, 10))
        ctk.CTkLabel(backend_frame, text="Backend:").pack(side="left", padx=(10, 5))
        self.backend_var = ctk.StringVar(value="Qwen2.5-VL 7B (HF)")
        self.backend_menu = ctk.CTkOptionMenu(
            backend_frame,
            values=["Gemini Flash 2.5", "Qwen2.5-VL 7B (HF)"],
            variable=self.backend_var,
            command=self._on_backend_change,
            width=200,
        )
        self.backend_menu.pack(side="left", padx=5)

        self.strat_frame = ctk.CTkFrame(self)
        ctk.CTkLabel(self.strat_frame, text="Preset:").pack(side="left", padx=(10, 5))
        self.strat_var = ctk.StringVar(value="balanced")
        self.strat_menu = ctk.CTkOptionMenu(
            self.strat_frame,
            values=["speed", "balanced", "quality"],
            variable=self.strat_var,
            width=120,
        )
        self.strat_menu.pack(side="left", padx=5)

        self.key_frame = ctk.CTkFrame(self)
        self.key_frame.pack(fill="x", padx=20, pady=(0, 10))
        ctk.CTkLabel(self.key_frame, text="API Key:").pack(side="left", padx=(10, 5))
        self.key_entry = ctk.CTkEntry(self.key_frame, show="*", width=350)
        self.key_entry.pack(side="left", padx=5)

        button_frame = ctk.CTkFrame(self)
        button_frame.pack(fill="x", padx=20, pady=(0, 10))
        self.start_btn = ctk.CTkButton(button_frame, text="Start Analysis", command=self._start_analysis)
        self.start_btn.pack(side="left", padx=10)
        self.save_btn = ctk.CTkButton(button_frame, text="Save Results", command=self._save_results, state="disabled")
        self.save_btn.pack(side="left", padx=10)

        self.progress_bar = ctk.CTkProgressBar(self)
        self.progress_bar.pack(fill="x", padx=20, pady=(0, 5))
        self.progress_bar.set(0)

        self.progress_label = ctk.CTkLabel(self, text="0/0 clips")
        self.progress_label.pack(pady=(0, 5))

        self.timer_label = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=14))
        self.timer_label.pack(pady=(0, 5))

        log_label = ctk.CTkLabel(self, text="Log", anchor="w")
        log_label.pack(fill="x", padx=20)

        self.log_text = ctk.CTkTextbox(self, height=200, wrap="word")
        self.log_text.pack(fill="both", expand=True, padx=20, pady=(0, 15))

    def _setup_logging(self):
        handler = GuiLogHandler(self._log_message)
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S"))
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO)

    def _log_message(self, msg: str):
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")

    def _browse_file(self):
        path = filedialog.askopenfilename(
            title="Select FCPXML file",
            filetypes=[("XML files", "*.xml"), ("All files", "*.*")],
        )
        if path:
            self.file_entry.delete(0, "end")
            self.file_entry.insert(0, path)

    def _on_backend_change(self, value: str):
        if value == "Qwen2.5-VL 7B (HF)":
            self.key_frame.pack_forget()
            self.strat_frame.pack(before=self.backend_menu.master, fill="x", padx=20, pady=(0, 10))
        else:
            self.key_frame.pack(after=self.backend_menu.master, fill="x", padx=20, pady=(0, 10))
            self.strat_frame.pack_forget()

    def _start_analysis(self):
        xml_path = self.file_entry.get().strip()
        if not xml_path or not Path(xml_path).exists():
            self._log_message("ERROR: Invalid XML file path")
            return

        backend = self.backend_var.get()
        backend_id = "gemini" if backend == "Gemini Flash 2.5" else "qwen"
        api_key = self.key_entry.get().strip() if backend_id == "gemini" else None

        if backend_id == "qwen":
            self.config.qwen_frame_strategy = self.strat_var.get()

        if backend_id == "gemini" and not api_key:
            self._log_message("ERROR: API key required for Gemini backend")
            return

        if backend_id == "qwen":
            try:
                import torch
                if not torch.cuda.is_available():
                    self._log_message("WARNING: No CUDA GPU detected. Qwen2.5-VL will be very slow on CPU.")
            except ImportError:
                self._log_message("ERROR: PyTorch not installed. Run: pip install torch transformers accelerate qwen-vl-utils")
                return

        self.start_btn.configure(state="disabled")
        self.save_btn.configure(state="disabled")
        self.progress_bar.set(0)
        self.progress_label.configure(text="Starting...")
        self._start_timer()
        self._log_message(f"Starting analysis: {xml_path} | backend={backend_id}")
        self._stop_event.clear()

        self._analysis_thread = threading.Thread(
            target=self._run_analysis,
            args=(xml_path, backend_id, api_key),
            daemon=True,
        )
        self._analysis_thread.start()

    def _run_analysis(self, xml_path: str, backend: str, api_key: str | None):
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(self._async_analysis(loop, xml_path, backend, api_key))
        except Exception as e:
            logger.exception("Analysis thread crashed: %s", e)
        finally:
            loop.close()

    async def _async_analysis(self, loop: asyncio.AbstractEventLoop, xml_path: str, backend: str, api_key: str | None):
        try:
            hw_encoder = await detect_hw_encoder()
            set_hw_encoder(hw_encoder)

            logger.info("Parsing XML...")
            meta, jobs = parse_xml(xml_path)
            logger.info("Found %d clips in sequence '%s'", len(jobs), meta.name)
            self._progress_total = len(jobs)
            self.after(0, lambda: self.progress_label.configure(text=f"0/{len(jobs)} clips"))

            analyzer = get_analyzer(backend, self.config, api_key)

            async def progress_callback(idx: int, total: int, status: str):
                self.after(0, lambda i=idx, t=total, s=status: self._update_progress(i, t, s))

            results = await process_all(jobs, analyzer, self.config, progress_callback)
            self._results = results

            doc = OutputDocument(sequence=meta, clips=results)
            default_output = self.config.output_dir / f"{meta.name}_analysis.json"
            default_output.parent.mkdir(parents=True, exist_ok=True)
            doc_dict = {
                "sequence": {
                    "fps": int(doc.sequence.timebase),
                },
                "clips": [
                    {
                        "clip_id": c.id,
                        "start": c.timeline_start_frame,
                        "end": c.timeline_end_frame,
                        "summary": c.analysis.summary if c.analysis else c.error or "error",
                        "shot": c.analysis.shot.value if c.analysis else "",
                        "movement": c.analysis.movement if c.analysis else "",
                        "mood": c.analysis.mood.value if c.analysis else "",
                    }
                    for c in results
                ],
            }
            default_output.write_text(json.dumps(doc_dict, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.info("Results saved to %s", default_output)

            self.after(0, self._analysis_done)
        except Exception as e:
            logger.exception("Analysis failed: %s", e)
            self.after(0, self._analysis_error, str(e))

    def _update_progress(self, idx: int, total: int, status: str):
        done_count = idx + 1 if status == "done" else idx
        ratio = done_count / max(total, 1)
        self.progress_bar.set(ratio)
        self.progress_label.configure(text=f"{done_count}/{total} clips")

    def _analysis_done(self):
        self._stop_timer()
        self.start_btn.configure(state="normal")
        self.save_btn.configure(state="normal")
        self.progress_bar.set(1.0)
        self._log_message("Analysis complete. Click 'Save Results' to export.")

    def _analysis_error(self, error_msg: str):
        self._stop_timer()
        self.start_btn.configure(state="normal")
        self.save_btn.configure(state="disabled")
        self._log_message(f"FATAL: {error_msg}")

    def _save_results(self):
        if self._results is None:
            return
        path = filedialog.asksaveasfilename(
            title="Save Analysis Results",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialdir=str(self.config.output_dir),
        )
        if not path:
            return
        doc = OutputDocument(
            sequence=parse_xml(self.file_entry.get())[0],
            clips=self._results,
        )
        data = {
            "sequence": {
                "fps": int(doc.sequence.timebase),
            },
            "clips": [
                {
                    "clip_id": c.id,
                    "start": c.timeline_start_frame,
                    "end": c.timeline_end_frame,
                    "summary": c.analysis.summary if c.analysis else c.error or "error",
                    "shot": c.analysis.shot.value if c.analysis else "",
                    "movement": c.analysis.movement if c.analysis else "",
                    "mood": c.analysis.mood.value if c.analysis else "",
                }
                for c in self._results
            ],
        }
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        self._log_message(f"Results saved to {path}")

    def _start_timer(self):
        import time
        self._start_time = time.monotonic()
        self._timer_running = True
        self._tick_timer()

    def _tick_timer(self):
        if not self._timer_running:
            return
        import time
        elapsed = time.monotonic() - self._start_time
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        self.timer_label.configure(text=f"Elapsed: {mins:02d}:{secs:02d}")
        self.after(1000, self._tick_timer)

    def _stop_timer(self):
        import time
        self._timer_running = False
        elapsed = time.monotonic() - self._start_time
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        self.timer_label.configure(text=f"Total: {mins:02d}:{secs:02d}")

    def _on_close(self):
        self._stop_event.set()
        self.destroy()
