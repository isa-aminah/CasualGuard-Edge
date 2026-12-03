from pathlib import Path
import csv
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageDraw, ImageTk

ROOT = Path.cwd()
BASE = ROOT / "training/two_class_v4_candidate"
SOURCE = ROOT / "training/combined_multiclass_v3/final_six_class"
CSV_PATH = BASE / "occupant_review.csv"

class OccupantReviewApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CAUSALGUARD-EDGE | V4 Annotation Review")
        self.root.geometry("1250x850")
        self.root.minsize(950, 650)

        self.rows = []
        self.index = 0
        self.split = "train"
        self.photo = None
        self.pending_decision = None

        self.load_data()
        self.build_ui()
        self.show_current()

    def load_data(self):
        with CSV_PATH.open("r", newline="", encoding="utf-8-sig") as f:
            self.rows = list(csv.DictReader(f))

        if len(self.rows) != 358:
            raise ValueError(f"Expected 358 records, found {len(self.rows)}")

    def save_data(self):
        fields = list(self.rows[0].keys())
        temp = CSV_PATH.with_suffix(".tmp")

        with temp.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)

        temp.replace(CSV_PATH)

    def build_ui(self):
        style = ttk.Style()
        style.configure("Title.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Decision.TButton", font=("Segoe UI", 11, "bold"), padding=10)

        container = ttk.Frame(self.root, padding=8)
        container.pack(fill="both", expand=True)

        container.columnconfigure(0, weight=1)
        container.rowconfigure(2, weight=1)

        header = ttk.Frame(container)
        header.grid(row=0, column=0, sticky="ew", pady=5)

        ttk.Label(header, text="CAUSALGUARD-EDGE | V4 REVIEW",
                  style="Title.TLabel").pack(side="left")

        ttk.Button(header, text="TRAINING",
                   command=lambda: self.change_split("train")).pack(side="right", padx=4)
        ttk.Button(header, text="VALIDATION",
                   command=lambda: self.change_split("val")).pack(side="right", padx=4)

        self.info = ttk.Label(container, padding=8)
        self.info.grid(row=1, column=0, sticky="ew")

        self.canvas = tk.Canvas(container, bg="#202735", highlightthickness=0)
        self.canvas.grid(row=2, column=0, sticky="nsew", pady=5)

        self.decision_label = ttk.Label(
            container, text="Select a decision for the highlighted person.",
            font=("Segoe UI", 10, "bold"), padding=6
        )
        self.decision_label.grid(row=3, column=0, sticky="ew")

        decisions = ttk.Frame(container)
        decisions.grid(row=4, column=0, sticky="ew", pady=5)

        for i in range(3):
            decisions.columnconfigure(i, weight=1)

        self.decision_buttons = {}
        options = [
            ("PEDESTRIAN", "PEDESTRIAN [P]"),
            ("OCCUPANT_RIDER", "OCCUPANT / RIDER [O]"),
            ("UNCERTAIN", "UNCERTAIN [U]")
        ]

        for i, (key, label) in enumerate(options):
            button = ttk.Button(
                decisions, text=label, style="Decision.TButton",
                command=lambda d=key: self.select_decision(d)
            )
            button.grid(row=0, column=i, sticky="ew", padx=5, ipady=5)
            self.decision_buttons[key] = button

        navigation = ttk.Frame(container)
        navigation.grid(row=5, column=0, sticky="ew", pady=6)

        ttk.Button(navigation, text="Previous Case",
                   command=self.previous).pack(side="left", padx=5)
        ttk.Button(navigation, text="SAVE DECISION",
                   command=self.save_decision).pack(side="left", padx=5)
        ttk.Button(navigation, text="Next Case",
                   command=self.next).pack(side="right", padx=5)

        self.status = ttk.Label(
            container,
            text="P = Pedestrian | O = Occupant/Rider | U = Uncertain",
            padding=5
        )
        self.status.grid(row=6, column=0, sticky="ew")

        self.root.bind("<p>", lambda e: self.select_decision("PEDESTRIAN"))
        self.root.bind("<o>", lambda e: self.select_decision("OCCUPANT_RIDER"))
        self.root.bind("<u>", lambda e: self.select_decision("UNCERTAIN"))
        self.root.bind("<Left>", lambda e: self.previous())
        self.root.bind("<Right>", lambda e: self.next())
        self.root.bind("<Control-s>", lambda e: self.save_decision())

        self.root.bind("<Configure>", lambda e: None)
        self.root.update_idletasks()

    def filtered_indices(self):
        return [
            i for i, row in enumerate(self.rows)
            if row["split"] == self.split
        ]

    def current_global_index(self):
        indices = self.filtered_indices()
        if not indices:
            return None
        self.index = max(0, min(self.index, len(indices) - 1))
        return indices[self.index]

    def change_split(self, split):
        self.split = split
        self.index = 0
        self.pending_decision = None
        self.show_current()

    def show_current(self):
        if not hasattr(self, "canvas"):
            return

        global_i = self.current_global_index()

        if global_i is None:
            self.canvas.delete("all")
            self.info.config(text=f"No cases found in {self.split}.")
            return

        row = self.rows[global_i]
        indices = self.filtered_indices()

        reviewed = sum(
            self.rows[i].get("review_status") == "REVIEWED"
            for i in indices
        )

        current_decision = row.get("review_decision", "UNREVIEWED")

        self.info.config(
            text=(
                f"{self.split.upper()} | Case {self.index + 1}/{len(indices)}"
                f" | Reviewed: {reviewed}/{len(indices)}"
                f" | Decision: {current_decision}"
                f" | Image: {row['image']}"
                f" | Label line: {row['original_label_line']}"
            )
        )

        image_path = SOURCE / "images" / self.split / row["image"]
        label_path = (
            SOURCE / "labels" / self.split /
            (Path(row["image"]).stem + ".txt")
        )

        if not image_path.exists() or not label_path.exists():
            self.canvas.delete("all")
            self.canvas.create_text(
                25, 25,
                anchor="nw",
                fill="white",
                text=f"Missing image or label:\n{image_path}\n{label_path}"
            )
            return

        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        image_w, image_h = image.size
        flagged_line = int(row["original_label_line"])

        for line_no, line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(), 1
        ):
            parts = line.split()

            if len(parts) < 5:
                continue

            cls = int(parts[0])
            x, y, bw, bh = map(float, parts[1:5])

            x1 = max(0, int((x - bw / 2) * image_w))
            y1 = max(0, int((y - bh / 2) * image_h))
            x2 = min(image_w, int((x + bw / 2) * image_w))
            y2 = min(image_h, int((y + bh / 2) * image_h))

            if cls == 0 and line_no == flagged_line:
                color, width = "#ff3030", 6
                draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
                draw.rectangle(
                    (x1, max(0, y1 - 23), x1 + 155, y1),
                    fill=color
                )
                draw.text(
                    (x1 + 4, max(0, y1 - 21)),
                    "FLAGGED PERSON",
                    fill="white"
                )

            elif cls == 0:
                draw.rectangle(
                    (x1, y1, x2, y2),
                    outline="#8cff65",
                    width=2
                )

            elif cls in (1, 2, 3, 4, 5):
                draw.rectangle(
                    (x1, y1, x2, y2),
                    outline="#00d9ff",
                    width=3
                )

        canvas_w = max(500, self.canvas.winfo_width())
        canvas_h = max(350, self.canvas.winfo_height())

        image.thumbnail((canvas_w - 25, canvas_h - 20))

        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(
            canvas_w // 2,
            canvas_h // 2,
            image=self.photo,
            anchor="center"
        )

        self.pending_decision = None
        self.decision_buttons_state(current_decision)

    def decision_buttons_state(self, decision):
        self.pending_decision = None

        for key, button in self.decision_buttons.items():
            marker = "  ✓ SELECTED" if key == decision else ""
            button.config(text={
                "PEDESTRIAN": "PEDESTRIAN [P]",
                "OCCUPANT_RIDER": "OCCUPANT / RIDER [O]",
                "UNCERTAIN": "UNCERTAIN [U]"
            }[key] + marker)

        self.decision_label.config(
            text=f"Saved decision: {decision}. Select another decision to change it."
        )

    def select_decision(self, decision):
        self.pending_decision = decision

        for key, button in self.decision_buttons.items():
            marker = "  ✓ SELECTED" if key == decision else ""
            button.config(text={
                "PEDESTRIAN": "PEDESTRIAN [P]",
                "OCCUPANT_RIDER": "OCCUPANT / RIDER [O]",
                "UNCERTAIN": "UNCERTAIN [U]"
            }[key] + marker)

        self.decision_label.config(
            text=f"Pending decision: {decision}. Click SAVE DECISION to confirm."
        )

    def save_decision(self):
        if self.pending_decision is None:
            messagebox.showwarning(
                "No decision selected",
                "Select Pedestrian, Occupant/Rider or Uncertain first."
            )
            return

        global_i = self.current_global_index()
        if global_i is None:
            return

        self.rows[global_i]["review_decision"] = self.pending_decision
        self.rows[global_i]["review_status"] = "REVIEWED"
        self.rows[global_i]["review_notes"] = "Visual review"

        self.save_data()
        decision = self.pending_decision
        self.pending_decision = None

        self.show_current()
        self.status.config(text=f"Saved successfully: {decision}")

    def next(self):
        indices = self.filtered_indices()

        if self.pending_decision is not None:
            if not messagebox.askyesno(
                "Unsaved decision",
                "Your selected decision has not been saved. Move to the next case?"
            ):
                return

        if self.index < len(indices) - 1:
            self.index += 1

        self.show_current()

    def previous(self):
        if self.pending_decision is not None:
            if not messagebox.askyesno(
                "Unsaved decision",
                "Your selected decision has not been saved. Move to the previous case?"
            ):
                return

        if self.index > 0:
            self.index -= 1

        self.show_current()


if __name__ == "__main__":
    root = tk.Tk()
    app = OccupantReviewApp(root)
    root.mainloop()
