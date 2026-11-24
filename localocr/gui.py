"""Tk desktop GUI. Long operations run outside Tk's event thread."""
from __future__ import annotations

from pathlib import Path
import queue
import shutil
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from .ollama import Cancelled, Client, DEFAULT_MODEL, gpu_inventory, install_linux, ollama_binary
from .pipeline import run
from .models import CATALOG, capacity_report


class App:
    def __init__(self, root):
        self.root = root
        root.title("Local Document OCR · Ollama")
        root.geometry("1050x1000")
        self.cards = []
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.busy = False
        self.path = tk.StringVar()
        self.output = tk.StringVar(value=str(Path.home() / "Documents" / "LocalOCR"))
        self.model = tk.StringVar(value=DEFAULT_MODEL)
        self.mode = tk.StringVar(value="3090")
        self.language = tk.StringVar(value="eng")
        self.limit = tk.StringVar(value="0")
        self.status = tk.StringVar(value="Choose a document. Start Ollama and set up the model before analyzing.")
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)
        ttk.Label(frame, text="Local Document OCR", font=("TkDefaultFont", 20, "bold")).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
        ttk.Label(frame, text="Documents stay on this machine. Downloads are needed only for software and models.").grid(row=1, column=0, columnspan=3, sticky="w")
        self.entry(frame, 2, "Document", self.path, lambda: self.pick_file())
        self.entry(frame, 3, "Output folder", self.output, lambda: self.pick_output())
        ttk.Label(frame, text="Vision model (or type local tag)").grid(row=4, column=0, sticky="w", pady=5)
        ttk.Combobox(frame, textvariable=self.model, values=list(CATALOG)).grid(row=4, column=1, sticky="ew")
        ttk.Label(frame, text="GPU selection").grid(row=5, column=0, sticky="w", pady=5)
        ttk.Combobox(frame, textvariable=self.mode, values=["3090", "m40", "both", "auto", "cpu"], state="readonly").grid(row=5, column=1, sticky="ew")
        ttk.Label(frame, text="Applies when starting a new server; an existing service retains its own settings.").grid(row=6, column=0, columnspan=3, sticky="w")
        self.entry(frame, 7, "OCR languages", self.language)
        self.entry(frame, 8, "Visual page limit (0 = all)", self.limit)
        self.hint = tk.StringVar()
        self.model.trace_add("write", self.update_hint)
        self.mode.trace_add("write", self.update_hint)
        ttk.Label(frame, textvariable=self.hint, wraplength=950).grid(row=9, column=0, columnspan=3, sticky="w", pady=5)
        self.update_hint()
        bar = ttk.Frame(frame)
        bar.grid(row=10, column=0, columnspan=3, sticky="w", pady=8)
        self.actions = []
        for text, callback in [("Diagnostics", self.diagnostics), ("Install Ollama (Linux)", self.install), ("Start / connect", self.start), ("Setup / load model", self.setup), ("Analyze document", self.analyze)]:
            button = ttk.Button(bar, text=text, command=callback)
            button.pack(side="left", padx=(0, 6))
            self.actions.append(button)
        ttk.Button(bar, text="Cancel", command=self.cancel.set).pack(side="left")
        self.progress = ttk.Progressbar(frame, mode="indeterminate")
        self.progress.grid(row=11, column=0, columnspan=3, sticky="ew")
        ttk.Label(frame, textvariable=self.status, wraplength=950).grid(row=12, column=0, columnspan=3, sticky="w", pady=8)
        tabs = ttk.Notebook(frame)
        tabs.grid(row=13, column=0, columnspan=3, sticky="nsew")
        frame.rowconfigure(13, weight=1)
        self.logs = self.tab(tabs, "Activity")
        self.citation = self.tab(tabs, "BibTeX")
        self.summary = self.tab(tabs, "Summary")
        root.after(100, self.poll)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def update_hint(self, *_):
        self.hint.set(capacity_report(self.model.get(), self.cards, self.mode.get())
                      + ("\nRun Diagnostics to refresh GPU availability and free memory." if not self.cards else ""))

    def entry(self, frame, row, label, variable, callback=None):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=5)
        ttk.Entry(frame, textvariable=variable).grid(row=row, column=1, sticky="ew")
        if callback:
            ttk.Button(frame, text="Browse…", command=callback).grid(row=row, column=2, padx=(6, 0))

    def tab(self, tabs, title):
        box = scrolledtext.ScrolledText(tabs, wrap="word", font=("TkFixedFont", 10), state="disabled")
        tabs.add(box, text=title)
        return box

    def pick_file(self):
        path = filedialog.askopenfilename(title="Choose document", filetypes=[("Documents and images", "*.pdf *.docx *.doc *.odt *.rtf *.txt *.md *.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp"), ("All files", "*")])
        if path:
            self.path.set(path)

    def pick_output(self):
        path = filedialog.askdirectory(title="Choose output folder")
        if path:
            self.output.set(path)

    def log(self, message):
        self.events.put(("log", message))

    def launch(self, task):
        if self.busy:
            return
        self.busy = True
        self.cancel.clear()
        for b in self.actions:
            b.configure(state="disabled")
        self.progress.start()
        def worker():
            try:
                task()
            except Cancelled:
                self.events.put(("log", "Cancelled. A model download may be resumed by Ollama. An in-flight request may take up to 180 seconds to stop."))
            except Exception as exc:
                self.events.put(("error", str(exc)))
            finally:
                self.events.put(("done", None))
        threading.Thread(target=worker, daemon=True).start()

    def diagnostics(self):
        def task():
            cards = gpu_inventory()
            self.events.put(("hardware", cards))
            self.log("NVIDIA GPUs: " + (str(cards) if cards else "not detected; check nvidia-smi and host drivers"))
            for tool in ("tesseract", "libreoffice"):
                self.log(f"{tool}: {shutil.which(tool) or 'not on PATH'}")
            self.log(f"ollama: {ollama_binary() or 'not installed'}")
            client = Client(self.cancel)
            self.log("Ollama loopback API: " + ("responding" if client.ready() else "not running"))
            if client.ready():
                self.log("Loaded models / aggregate VRAM bytes: " + str(client.running()))
            self.log("Use nvidia-smi during inference to confirm per-GPU utilization. Aggregate VRAM is not proof both cards are used.")
        self.launch(task)

    def install(self):
        if messagebox.askokcancel("Install local Ollama runtime", "Download the official Linux Ollama archive over HTTPS into your user data directory? This can use several GB. No system drivers will be changed."):
            self.launch(lambda: install_linux(self.log, self.cancel))

    def start(self):
        mode = self.mode.get()
        self.launch(lambda: Client(self.cancel).start(mode, self.log))

    def setup(self):
        model, mode = self.model.get().strip(), self.mode.get()
        def task():
            client = Client(self.cancel)
            client.start(mode, self.log)
            client.prepare(model, self.log, mode)
        self.launch(task)

    def analyze(self):
        path, output = self.path.get(), self.output.get()
        model, language = self.model.get().strip(), self.language.get().strip()
        try:
            limit = int(self.limit.get())
            if limit < 0 or not Path(path).is_file() or not output.strip() or not language:
                raise ValueError()
        except ValueError:
            messagebox.showerror("Check inputs", "Choose an existing document, an output folder, an OCR language, and a nonnegative visual page limit.")
            return
        def task():
            client = Client(self.cancel)
            if not client.ready():
                raise RuntimeError("Start Ollama and set up the model first.")
            result = run(path, output, model, language, limit, client, self.log)
            self.events.put(("result", result))
        self.launch(task)

    @staticmethod
    def set_text(widget, text, append=False):
        widget.configure(state="normal")
        if not append:
            widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.see("end")
        widget.configure(state="disabled")

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "hardware":
                    self.cards = value
                    self.update_hint()
                elif kind == "log":
                    self.set_text(self.logs, value + "\n", True)
                    self.status.set(value)
                elif kind == "error":
                    self.set_text(self.logs, "ERROR: " + value + "\n", True)
                    self.status.set("Failed — see Activity for details.")
                    messagebox.showerror("Operation failed", value)
                elif kind == "result":
                    target, citation, summary, warnings = value
                    self.set_text(self.citation, citation)
                    self.set_text(self.summary, summary)
                    self.log("Saved results: " + str(target))
                    for warning in warnings:
                        self.log("Review: " + warning)
                elif kind == "done":
                    self.busy = False
                    self.progress.stop()
                    for button in self.actions:
                        button.configure(state="normal")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def close(self):
        if self.busy and not messagebox.askyesno("Work in progress", "Close and cancel the current operation? Local Ollama will remain available."):
            return
        self.cancel.set()
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()
