"""Forge window: brief -> klein concepts -> pick one -> build paint -> review board -> put it on the car. No terminal."""
import json
import os
import queue
import random
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, filedialog, simpledialog, messagebox, ttk

from PIL import Image, ImageTk

import kit
from kit import cars, deploy, update
from kit.forge import pipeline, touchup, views

ROOT = kit.root()
NO_LOGOS = "No logos"
BG, PANEL, INK, DIM, ACCENT = "#14171c", "#1d2229", "#e8eaed", "#8b93a1", "#c9a646"     # copied from app.py
THUMB = 420          # the widest a concept is shown


def slug(text):
    return "forge-" + (re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40].strip("-") or "livery")


def forge_cars():
    return sorted(p.name for p in (ROOT / "cars").iterdir() if (p / "car.json").is_file() and views.order(p.name))


class Forge(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Livery Kit - Forge"); self.geometry("1280x860"); self.configure(bg=BG)
        st = ttk.Style(self); st.theme_use("clam")
        st.configure(".", background=BG, foreground=INK, fieldbackground=PANEL, font=("Segoe UI", 10))
        st.configure("TButton", background=PANEL, foreground=INK, padding=(10, 6), borderwidth=0)
        st.map("TButton", background=[("active", "#2a313b"), ("disabled", "#191c21")], foreground=[("disabled", "#5a616d")])
        st.configure("Go.TButton", background=ACCENT, foreground=BG, font=("Segoe UI Semibold", 10))
        st.map("Go.TButton", background=[("active", "#dcb955"), ("disabled", "#4a4230")])
        st.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", INK)], background=[("readonly", PANEL)]); st.configure("TCombobox", arrowcolor=INK)
        st.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=INK, rowheight=26, borderwidth=0); st.map("Treeview", background=[("selected", "#33405a")], foreground=[("selected", INK)])
        st.configure("Treeview.Heading", background=BG, foreground=DIM, borderwidth=0); st.map("Treeview.Heading", background=[("active", BG)])
        st.configure("TEntry", insertcolor=INK, bordercolor="#2a313b", lightcolor=PANEL, darkcolor=PANEL)
        for k, v in (("background", PANEL), ("foreground", INK), ("selectBackground", "#33405a"), ("selectForeground", INK)): self.option_add("*TCombobox*Listbox." + k, v)
        self.q = queue.Queue(); self.busy = False; self.grids = []; self.pick = None; self.livery_dir = None
        self.auto_name = ""; self.ref = None; self.photos = []; self.fitted = None

        side = tk.Frame(self, bg=BG); side.pack(side="left", fill="y", padx=12, pady=12)
        self.b_cars = ttk.Button(side, text="Cars...", command=lambda: Cars(self)); self.b_cars.pack(anchor="w", fill="x", pady=(0, 8))
        self.b_update = ttk.Button(side, style="Go.TButton")          # shown when GitHub has a newer version
        ttk.Label(side, text="Car").pack(anchor="w")
        self.cars = forge_cars()
        self.car = ttk.Combobox(side, values=self.cars, state="readonly", width=34)
        if self.cars: self.car.current(0)
        self.car.pack(anchor="w", pady=(0, 8)); self.car.bind("<<ComboboxSelected>>", lambda e: self.refresh_logos())
        lab = ttk.Label(side, text="Logos"); lab.pack(anchor="w")
        self.logos = ttk.Combobox(side, state="readonly", width=34); self.logos.pack(anchor="w", pady=(0, 8))
        self.refresh_logos()
        if len(self.logos["values"]) < 2: lab.pack_forget(); self.logos.pack_forget()          # no logo sets on this computer
        ttk.Label(side, text="Brief").pack(anchor="w")
        self.brief = tk.Text(side, width=36, height=7, wrap="word", bg=PANEL, fg=INK, insertbackground=INK, relief="flat")
        self.brief.pack(anchor="w", pady=(0, 8)); self.brief.bind("<KeyRelease>", self.brief_changed)
        ttk.Label(side, text="Livery name").pack(anchor="w")
        self.name = ttk.Entry(side, width=36); self.name.pack(anchor="w", pady=(0, 8))
        self.ref_btn = ttk.Button(side, text="Reference image (optional)...", command=self.pick_ref); self.ref_btn.pack(anchor="w", fill="x")
        self.ref_lbl = ttk.Label(side, text="none", foreground=DIM); self.ref_lbl.pack(anchor="w", pady=(0, 8))
        row = tk.Frame(side, bg=BG); row.pack(anchor="w", pady=(0, 12))
        ttk.Label(row, text="Concepts").pack(side="left")
        self.seeds = tk.Spinbox(row, from_=1, to=8, width=4, bg=PANEL, fg=INK, buttonbackground=PANEL, relief="flat")
        self.seeds.delete(0, "end"); self.seeds.insert(0, "4"); self.seeds.pack(side="left", padx=8)
        self.b_auto = ttk.Button(side, text="Design it for me", style="Go.TButton", command=self.auto); self.b_auto.pack(fill="x", pady=2)
        self.b_gen = ttk.Button(side, text="Generate concepts", command=self.generate); self.b_gen.pack(fill="x", pady=2)
        self.b_build = ttk.Button(side, text="Build paint", command=self.build, state="disabled"); self.b_build.pack(fill="x", pady=2)
        self.b_deploy = ttk.Button(side, text="Put it on my car", command=self.deploy, state="disabled"); self.b_deploy.pack(fill="x", pady=2)
        self.b_tp = ttk.Button(side, text="Trading Paints files", command=self.trading_paints, state="disabled"); self.b_tp.pack(fill="x", pady=2)
        self.status = ttk.Label(side, text="Type a brief, then Design it for me: Forge picks the layout, checks its own paint and revises it once if needed. Or Generate concepts and pick one yourself.",
                                foreground=DIM, wraplength=280, justify="left")
        self.status.pack(anchor="w", pady=12)

        main = tk.Frame(self, bg=BG); main.pack(side="left", fill="both", expand=True, padx=(0, 12), pady=12)
        self.thumbs = tk.Frame(main, bg=BG); self.thumbs.pack(fill="x"); main.bind("<Configure>", lambda e: self.fit(e.width))
        box = tk.Frame(main, bg=PANEL); box.pack(fill="both", expand=True, pady=(10, 0))
        self.board = tk.Canvas(box, bg=PANEL, highlightthickness=0)
        sb = ttk.Scrollbar(box, orient="vertical", command=self.board.yview); sb.pack(side="right", fill="y")
        self.board.configure(yscrollcommand=sb.set); self.board.pack(side="left", fill="both", expand=True)
        self.board.bind("<MouseWheel>", lambda e: self.board.yview_scroll(-e.delta // 120, "units"))
        self.board.bind("<Button-1>", self.touch)
        self.tick = self.after(100, self.pump)

    # --- plumbing: workers never touch Tk; they put messages on the queue and pump() runs them here
    def say(self, msg):
        self.q.put(("log", str(msg)))

    def pump(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log": self.status.configure(text=val.splitlines()[-1] if val else "")
                else: val()
        except queue.Empty:
            pass
        self.tick = self.after(100, self.pump)

    def destroy(self):
        self.after_cancel(self.tick); super().destroy()

    def look_for_update(self):
        """Asks GitHub in the background; no internet or no answer is no news."""
        def work():
            try: new = update.newer(ROOT)
            except Exception: return
            if new: self.q.put(("call", lambda: self.offer(new)))
        threading.Thread(target=work, daemon=True).start()

    def offer(self, new):
        self.b_update.configure(text=f"Update Forge to {new['version']}", command=lambda: self.update_now(new)); self.b_update.pack(anchor="w", fill="x", pady=(0, 8), before=self.b_cars)

    def update_now(self, new):
        if self.busy or not messagebox.askokcancel("Forge", f"Install version {new['version']} and restart Forge?\nYour liveries, settings, templates and own screenshots stay as they are. Changes you made to Forge's own program files are replaced."): return
        self.run_bg(lambda: update.install(ROOT, new, self.say), self.restart)

    def restart(self, mine):
        if mine: messagebox.showinfo("Forge", "Updated. These cars have your own screenshots or changes, so they were left as they are:\n" + ", ".join(mine))
        subprocess.Popen([sys.executable, "-m", "kit.forge.ui"], cwd=ROOT); self.destroy()

    def run_bg(self, fn, done):
        self.set_busy(True)
        def work():
            try:
                res = fn(); self.q.put(("call", lambda: (self.set_busy(False), done(res))))
            except BaseException as e:      # SystemExit carries deploy's "set your customer ID" message
                msg = str(e) if isinstance(e, (RuntimeError, SystemExit)) else f"{type(e).__name__}: {e}"
                self.q.put(("call", lambda: (self.set_busy(False), self.status.configure(text="Problem: " + msg),
                                             messagebox.showerror("Forge", msg))))
        threading.Thread(target=work, daemon=True).start()

    def set_busy(self, on):
        self.busy = on
        self.b_auto.configure(state="disabled" if on else "normal"); self.b_gen.configure(state="disabled" if on else "normal")
        self.b_update.configure(state="disabled" if on else "normal")
        self.b_build.configure(state="disabled" if on or self.pick is None else "normal")
        for b in (self.b_deploy, self.b_tp): b.configure(state="disabled" if on or not self.livery_dir else "normal")

    def ready(self, car):
        """Before minutes of drawing: what this car still lacks."""
        if cars.is_set_up(ROOT, car): return True
        messagebox.showinfo("Forge", f"{car} needs its iRacing template on this computer first.\nPress Cars..., pick it and choose Set up from template."); return False

    def refresh_cars(self):
        now = self.car.get(); self.cars = forge_cars(); self.car.configure(values=self.cars)
        if now not in self.cars: self.car.set(self.cars[0] if self.cars else "")

    # --- inputs
    def brief_changed(self, _e=None):
        if self.name.get() in ("", self.auto_name):
            self.auto_name = slug(self.brief.get("1.0", "end").strip())
            self.name.delete(0, "end"); self.name.insert(0, self.auto_name)

    def refresh_logos(self):
        """No logos by default; otherwise borrow the placements of one of this car's logo packs."""
        from . import logos
        vals = [NO_LOGOS] + (logos.packs(self.car.get()) if self.car.get() else [])
        self.logos.configure(values=vals); self.logos.current(0)

    def pick_ref(self):
        f = filedialog.askopenfilename(title="Reference image", filetypes=[("Images", "*.png *.jpg *.jpeg *.webp"), ("All files", "*.*")])
        self.ref = f or None
        self.ref_lbl.configure(text=Path(f).name if f else "none")

    # --- steps
    def auto(self):
        """Brief -> finished paint, no picking."""
        car, brief, livery = self.car.get(), self.brief.get("1.0", "end").strip(), self.name.get().strip()
        if self.busy: return
        if not car or not brief or not livery: return messagebox.showinfo("Forge", "Pick a car, type a brief and a livery name first.")
        if not self.ready(car): return
        self.livery = livery; self.pick = None; self.livery_dir = None; self.show_grids([]); self.board.delete("all"); self.say("Designing...")
        pack = self.logos.get(); pack = None if pack in ("", NO_LOGOS) else pack
        self.run_bg(lambda: pipeline.auto(car, livery, brief, log=self.say, logos=pack), self.show_board)

    def generate(self):
        car, brief, livery = self.car.get(), self.brief.get("1.0", "end").strip(), self.name.get().strip()
        if self.busy or not car or not brief or not livery:
            return messagebox.showinfo("Forge", "Pick a car, type a brief and a livery name first.") if not self.busy else None
        if not self.ready(car): return
        n = int(self.seeds.get() or 4); pack = self.logos.get(); pack = None if pack in ("", NO_LOGOS) else pack
        self.livery = livery; self.pick = None; self.livery_dir = None; self.show_grids([]); self.board.delete("all")
        self.say(f"Generating {n} concept(s) on the GPU...")
        self.run_bg(lambda: pipeline.concept(car, livery, brief, ref=self.ref, seeds=tuple(random.sample(range(1, 100000), n)), log=self.say, logos=pack),
                    self.show_grids)

    def show_grids(self, grids):
        for w in self.thumbs.winfo_children(): w.destroy()
        self.grids, self.photos = list(grids), []
        for i, f in enumerate(self.grids):
            self.photos.append(Image.open(f).convert("RGB"))
            b = tk.Label(self.thumbs, bg=BG, bd=0, highlightthickness=3, highlightbackground=BG, cursor="hand2")
            b.grid(row=i // 4, column=i % 4, padx=4, pady=2); b.bind("<Button-1>", lambda _e, i=i: self.select(i))
        self.fitted = None; self.fit(self.thumbs.master.winfo_width())
        if self.grids: self.status.configure(text="Click the best concept, then Build paint.")

    def fit(self, width):
        """All concepts in the room there is, four to a row: at a fixed 300 px the fourth hung out of the window, out of reach."""
        if not self.grids: return
        w = max(80, min(THUMB, width // min(len(self.grids), 4) - 14))          # 14: the frame round each and the gap between them
        if w == self.fitted: return
        self.fitted = w; self.shown = []
        for im, b in zip(self.photos, self.thumbs.winfo_children()):
            im = im.copy(); im.thumbnail((w, w)); self.shown.append(ImageTk.PhotoImage(im)); b.configure(image=self.shown[-1])

    def select(self, i):
        self.pick = i
        for j, w in enumerate(self.thumbs.winfo_children()):
            w.configure(highlightbackground=ACCENT if j == i else BG)
        self.set_busy(self.busy)

    def build(self):
        if self.busy or self.pick is None: return
        car, grid = self.car.get(), self.grids[self.pick]
        self.say(f"Building paint from {Path(grid).name}...")
        pack = self.logos.get(); pack = None if pack in ("", NO_LOGOS) else pack
        self.run_bg(lambda: pipeline.build(car, self.livery, grid, log=self.say, logos=pack), self.show_board)

    def show_board(self, L):
        self.livery_dir = Path(L); self.set_busy(False)
        im = Image.open(self.livery_dir / "forge/board.png")
        w = max(self.board.winfo_width(), 400); self.board_scale = im.width / w; im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
        self.board_photo = ImageTk.PhotoImage(im)
        self.board.delete("all"); self.board.create_image(0, 0, anchor="nw", image=self.board_photo)
        self.board.configure(scrollregion=(0, 0, im.width, im.height)); self.board.yview_moveto(0)
        self.status.configure(text="Concept left, paint on the car right. Click a patch on the right to recolour, fade or texture it. Happy? Put it on my car.")

    def touch(self, e):
        """Click on the painted car: menu of the livery's colours for that patch or its whole panel."""
        st = touchup.state(self.livery_dir) if self.livery_dir and not self.busy else None
        if not st: return
        x, y = int(self.board.canvasx(e.x) * self.board_scale), int(self.board.canvasy(e.y) * self.board_scale)
        car, L, menu = st["brief"].get("car") or self.car.get(), self.livery_dir, tk.Menu(self, tearoff=0)
        def go(fn): self.say("Touching up..."); self.run_bg(fn, self.reshow)
        for text, panel in (("Make this patch", False), ("Make this whole panel", True)):
            sub = tk.Menu(menu, tearoff=0)
            for k, c in enumerate(st["palette"]):
                h = "#%02x%02x%02x" % tuple(c)
                sub.add_command(label="        ", background=h, activebackground=h,
                                command=lambda k=k, panel=panel: go(lambda: touchup.recolour(car, L, x, y, k, panel, log=self.say)))
            menu.add_cascade(label=text, menu=sub)
        here = touchup.colour_at(car, L, x, y)
        if here is not None:
            fill = lambda kind, to=None: go(lambda: touchup.set_art(car, L, here, kind, to, log=self.say))
            sub = tk.Menu(menu, tearoff=0); fade = tk.Menu(sub, tearoff=0)
            for k, c in enumerate(st["palette"]):
                h = "#%02x%02x%02x" % tuple(c)
                if k != here: fade.add_command(label="        ", background=h, activebackground=h, command=lambda c=c: fill("fade", c))
            fade.add_command(label="Another colour...", command=lambda: (lambda c: c and fill("fade", c))(colorchooser.askcolor(parent=self)[0]))
            sub.add_cascade(label="Fade towards the rear into", menu=fade)
            for kind, name in (("shards", "Shards"), ("topo", "Contour lines"), ("streaks", "Speed streaks"), ("carbon", "Carbon weave")):
                sub.add_command(label=name, command=lambda kind=kind: fill(kind))
            sub.add_command(label="Plain", command=lambda: fill(None)); menu.add_cascade(label="Fill this colour, whole car", menu=sub)
            fin = tk.Menu(menu, tearoff=0)
            for name in ("gloss", "satin", "matte", "metallic", "chrome"): fin.add_command(label=name.capitalize(), command=lambda name=name: go(lambda: touchup.set_finish(car, L, here, name, log=self.say)))
            menu.add_cascade(label="Finish of this colour", menu=fin)
        worn = tk.Menu(menu, tearoff=0)
        for name, a in (("Fresh", 0), ("Slightly worn", .3), ("Worn", .6), ("Heavily worn", 1)): worn.add_command(label=name, command=lambda a=a: go(lambda: touchup.set_worn(car, L, a, log=self.say)))
        menu.add_cascade(label="Wear, whole car", menu=worn)
        fig = tk.Menu(menu, tearoff=0); now = (st.get("figures") or [{}])[0].get("subject")
        def ask():
            s = simpledialog.askstring("Side artwork", "What should be on both sides? For example: roaring tiger", parent=self)
            if s and s.strip(): go(lambda: touchup.set_figure(car, L, s.strip(), log=self.say))
        fig.add_command(label="New artwork...", command=ask)
        if now:
            fig.add_command(label=f"Draw the {now[:30]} again", command=lambda: go(lambda: touchup.set_figure(car, L, now, log=self.say)))
            fig.add_command(label="No artwork", command=lambda: go(lambda: touchup.set_figure(car, L, None, log=self.say)))
        menu.add_cascade(label="Side artwork", menu=fig)
        menu.add_separator()
        menu.add_command(label="Undo last touch-up", command=lambda: go(lambda: touchup.undo(car, L, log=self.say)))
        menu.tk_popup(e.x_root, e.y_root)

    def reshow(self, L):
        top = self.board.yview()[0]; self.show_board(L); self.board.yview_moveto(top)

    def deploy(self):
        if self.busy or not self.livery_dir: return
        car = self.car.get()
        folder = json.loads((ROOT / f"cars/{car}/car.json").read_text(encoding="utf-8"))["paint_folder"]
        paint, spec = self.livery_dir / "out/car.tga", self.livery_dir / "out/car_spec.tga"
        tp = deploy.trading_paints_running()
        if not messagebox.askyesno("Forge", f"Put {self.livery_dir.name} on your {car}?\nThe current paint is backed up first."
                                   + ("\n\nTrading Paints is open and can replace it; it will be closed." if tp else "")):
            return
        def work():
            if tp and not deploy.close_trading_paints():
                raise SystemExit("Trading Paints didn't close, so nothing was deployed. Quit it from the tray and try again.")
            return deploy.deploy_files(ROOT, folder, paint, spec if spec.is_file() else None, log=self.say)
        self.run_bg(work, lambda dest: self.status.configure(text=f"On the car: {dest}\nLoad or refresh the car in iRacing."))

    def trading_paints(self):
        """The two files Trading Paints takes; iRacing makes the second one when it loads the car."""
        if self.busy or not self.livery_dir: return
        folder = json.loads((ROOT / f"cars/{self.car.get()}/car.json").read_text(encoding="utf-8"))["paint_folder"]
        try: os.startfile(deploy.trading_paints_files(ROOT, folder, self.livery_dir))
        except deploy.NotReady as e: messagebox.showinfo("Forge", str(e))
        except OSError as e: messagebox.showerror("Forge", f"Couldn't copy the files: {e}")


class Cars(tk.Toplevel):
    """Everything a car needs once per computer: your customer ID, the car's template, its camera views."""
    def __init__(self, app):
        super().__init__(app, bg=BG); self.app = app; self.title("Forge - Cars"); self.geometry("760x520"); self.transient(app); cfg = deploy.load_config(ROOT)
        row = tk.Frame(self, bg=BG); row.pack(fill="x", padx=14, pady=(14, 8))
        ttk.Label(row, text="iRacing customer ID").pack(side="left")
        self.cid = ttk.Entry(row, width=12); self.cid.insert(0, str(cfg.get("customer_id", ""))); self.cid.pack(side="left", padx=8)
        self.cid.bind("<FocusOut>", lambda _e: self.save()); self.cid.bind("<Return>", lambda _e: self.save())
        ttk.Button(row, text="Paint folder...", command=self.folder).pack(side="right"); self.root_lbl = ttk.Label(row, text=cfg["paint_root"], foreground=DIM); self.root_lbl.pack(side="right", padx=8)
        self.list = ttk.Treeview(self, columns=("tpl", "cam"), height=10, selectmode="browse")
        for c, t, w in (("#0", "Car", 330), ("tpl", "Template", 150), ("cam", "Screenshots", 200)): self.list.heading(c, text=t, anchor="w"); self.list.column(c, width=w)
        self.list.pack(fill="both", expand=True, padx=14)
        row = tk.Frame(self, bg=BG); row.pack(fill="x", padx=14, pady=8)
        for t, f in (("Set up from template...", self.template), ("Take screenshots...", self.shoot), ("One angle...", self.one), ("Add a new car...", self.new)): ttk.Button(row, text=t, command=f).pack(side="left", padx=(0, 6))
        ttk.Label(self, wraplength=720, justify="left", foreground=DIM, text="A car needs both columns. Template: download it in iRacing's Paint Shop (Download Template), unzip it and pick the .psd. "
                  "Screenshots: open the car in the Paint Shop first. Forge shows five test paints and photographs each, from four angles; your own paint is put back afterwards.").pack(anchor="w", padx=14, pady=(0, 14))
        self.fill()

    def fill(self):
        at = self.list.selection(); self.list.delete(*self.list.get_children())
        for d in sorted((ROOT / "cars").iterdir()):
            if not (d / "car.json").is_file(): continue
            n = len(views.order(d.name)); name = json.loads((d / "car.json").read_text(encoding="utf-8"))["name"]
            self.list.insert("", "end", iid=d.name, text=name, values=("set up" if cars.is_set_up(ROOT, d.name) else "needed", f"{n} angles" if n else "needed"))
        if at and self.list.exists(at[0]): self.list.selection_set(at[0])
        self.app.refresh_cars()

    def save(self, **more):
        cfg = deploy.load_config(ROOT); cfg.update(customer_id=self.cid.get().strip(), **more); deploy.save_config(ROOT, cfg)

    def folder(self):
        d = filedialog.askdirectory(parent=self, title="Your iRacing paint folder (Documents\\iRacing\\paint)", initialdir=self.root_lbl["text"])
        if d: self.save(paint_root=d); self.root_lbl.configure(text=d)

    def picked(self):
        s = self.list.selection()
        if not s: messagebox.showinfo("Forge", "Click a car in the list first.", parent=self)
        return s[0] if s else None

    def done(self, _r=None):
        self.app.status.configure(text="Car set up.")
        if self.winfo_exists(): self.fill()
        else: self.app.refresh_cars()

    def template(self):
        car = self.picked()
        if not car or self.app.busy: return
        p = filedialog.askopenfilename(parent=self, title="This car's iRacing paint template", filetypes=[("Photoshop template", "*.psd")])
        if p: self.app.run_bg(lambda: cars.setup_car(ROOT, car, p, log=self.app.say), self.done)

    def new(self):
        if self.app.busy: return
        p = filedialog.askopenfilename(parent=self, title="The new car's iRacing paint template", filetypes=[("Photoshop template", "*.psd")])
        name = p and simpledialog.askstring("Forge", "Car name:", initialvalue=Path(p).stem, parent=self)
        folder = name and simpledialog.askstring("Forge", "The car's folder inside Documents\\iRacing\\paint, for example dallarap217:", parent=self)
        if not folder: return
        folder = folder.strip()
        if not re.fullmatch(r"[A-Za-z0-9_ -]+", folder): return messagebox.showinfo("Forge", "Type only the folder's name, for example dallarap217.", parent=self)
        if (ROOT / "cars" / folder / "car.json").is_file(): return messagebox.showinfo("Forge", f"{folder} is already in the list.", parent=self)
        self.app.run_bg(lambda: cars.new_car(ROOT, folder, name, folder, p, log=self.app.say), self.done)

    def one(self):
        """Redo a bad angle, or add the optional side view, without taking the other angles again."""
        if not self.picked() or self.app.busy: return
        m = tk.Menu(self, tearoff=0, bg=PANEL, fg=INK)
        for i, t in enumerate(("Overhead", "Front", "Front 3/4", "Rear 3/4", "Side (optional)"), 1): m.add_command(label=t, command=lambda i=i: self.shoot(i))
        m.tk_popup(*self.winfo_pointerxy())

    def shoot(self, view=0):
        """The capture runs in a window of its own: it shows its steps there and waits for F9."""
        car = self.picked()
        if not car or self.app.busy: return
        self.save()
        if not self.cid.get().strip().isdigit(): return messagebox.showinfo("Forge", "Type your iRacing customer ID at the top first.", parent=self)
        if not messagebox.askokcancel("Forge", f"In iRacing, open the Paint Shop on this car:\n{self.list.item(car)['text']}\nQuit Trading Paints. Then press OK.\n\n" + (f"Frame this angle: {('overhead', 'front', 'front 3/4', 'rear 3/4', 'straight side-on')[view - 1]}, whole car in the picture. Press F9 once." if view else
                "Press F9 at each of four angles: 1 overhead, 2 front, 3 front 3/4, 4 rear 3/4.") + "\nKeep still until the beep. Your paint is put back at the end.", parent=self): return
        exe = Path(sys.executable).with_name("python.exe")
        self.app.run_bg(lambda: subprocess.Popen([str(exe), str(ROOT / "tools/studio_capture.py"), car] + (["--view", str(view)] if view else []), cwd=ROOT, creationflags=subprocess.CREATE_NEW_CONSOLE).wait(), self.done)


if __name__ == "__main__":
    kit.tidy(ROOT)          # liveries from before version 1.2 go into their car's folder
    app = Forge(); app.look_for_update(); app.mainloop()
