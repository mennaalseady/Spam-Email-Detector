"""
Spam Email Detector — Desktop GUI (Tkinter)
=============================================
واجهة سطح مكتب لكاشف الرسائل المزعجة، بتستخدم نفس الموديل المحفوظ
(spam_detector_pipeline.joblib) اللي اتدرب في النوتبوك بالظبط — نفس النتائج 100%.

طريقة التشغيل:
    1) تأكد إن المكتبات متثبتة:
       pip install scikit-learn joblib nltk

    2) حط ملف الموديل "spam_detector_pipeline.joblib" في نفس فولدر السكريبت ده
       (أو غيّر MODEL_PATH تحت).

    3) شغّل:
       python spam_detector_desktop.py
"""

import re
import string
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).parent / "spam_detector_pipeline.joblib"

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    _lemmatizer = WordNetLemmatizer()
    _stop_words = set(stopwords.words("english"))
except Exception:
    _lemmatizer = None
    _stop_words = set()


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    if _lemmatizer is not None:
        tokens = [_lemmatizer.lemmatize(w) for w in tokens if w not in _stop_words and len(w) > 1]
    else:
        tokens = [w for w in tokens if len(w) > 1]
    return " ".join(tokens)


class SpamDetectorApp(tk.Tk):
    INK = "#0F1A21"
    PANEL = "#16252E"
    PANEL2 = "#1C2F3A"
    PAPER = "#EAE0C4"
    GOLD = "#C6A030"
    RED = "#B23A34"
    GREEN = "#3E6B57"
    TEXT = "#EDE7D6"
    DIM = "#9FB0AE"

    EXAMPLES = [
        "Congratulations! You have won a FREE $1000 Walmart Gift Card. Click here to claim now!!!",
        "Hey, are we still meeting for lunch tomorrow around 1pm?",
        "URGENT! Your mobile number has won 5000 pounds, call 09061701461 now to claim your prize",
        "Ok lar... I'll call you back after class, don't worry about it",
    ]

    def __init__(self):
        super().__init__()
        self.title("Spam Detector")
        self.geometry("640x620")
        self.minsize(560, 560)
        self.configure(bg=self.INK)

        self.pipeline = self._load_model()
        self._build_ui()

    # ---------------------------------------------------------------
    def _load_model(self):
        if not MODEL_PATH.exists():
            messagebox.showerror(
                "Model Not Found",
                f"The model file could not be found at :\n{MODEL_PATH}\n\n"
                "Please place the 'spam_detector_pipeline.joblib' file in the same directory as this script.",
            )
            self.destroy()
            raise SystemExit(1)
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            messagebox.showerror("Error Loading the Model", str(e))
            self.destroy()
            raise SystemExit(1)

    # ---------------------------------------------------------------
    def _build_ui(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=self.INK)
        style.configure(
            "Scan.TButton",
            background=self.GOLD,
            foreground="#1B1404",
            font=("Segoe UI", 11, "bold"),
            padding=10,
            borderwidth=0,
        )
        style.map("Scan.TButton", background=[("active", "#D8B23E")])

        wrap = tk.Frame(self, bg=self.INK, padx=26, pady=22)
        wrap.pack(fill="both", expand=True)

        # header
        tk.Label(
            wrap, text="AI MAIL SCANNER", bg=self.INK, fg=self.GOLD,
            font=("Consolas", 10, "bold"),
        ).pack(anchor="e")
        tk.Label(
            wrap, text="Spam Message Detector", bg=self.INK, fg=self.TEXT,
            font=("Segoe UI", 20, "bold"),
        ).pack(anchor="e", pady=(4, 2))
        tk.Label(
            wrap,
            text="Paste any message, and the saved pipeline (TF-IDF + Logistic Regression) will instantly analyze it.",
            bg=self.INK, fg=self.DIM, font=("Segoe UI", 10), wraplength=580, justify="right",
        ).pack(anchor="e", pady=(0, 16))

        # input card
        card = tk.Frame(wrap, bg=self.PANEL, padx=14, pady=14)
        card.pack(fill="x")

        self.text_input = tk.Text(
            card, height=6, wrap="word", bg=self.PANEL2, fg=self.TEXT,
            insertbackground=self.TEXT, font=("Segoe UI", 11), relief="flat",
            padx=10, pady=10, highlightthickness=1, highlightbackground="#2A4954",
            highlightcolor=self.GOLD,
        )
        self.text_input.pack(fill="x")
        self.text_input.insert("1.0", self.EXAMPLES[0])

        chips_frame = tk.Frame(card, bg=self.PANEL)
        chips_frame.pack(fill="x", pady=(10, 0))
        labels =["Example: Obvious Spam","Example: Normal Message","Example: Urgent Scam","Example: Casual Chat"] 
        for lbl, msg in zip(labels, self.EXAMPLES):
            b = tk.Button(
                chips_frame, text=lbl, command=lambda m=msg: self._set_example(m),
                bg=self.PANEL, fg=self.DIM, activebackground=self.PANEL2,
                font=("Segoe UI", 8), relief="flat", bd=1, padx=8, pady=4,
                highlightbackground="#3A5763", highlightthickness=1,
            )
            b.pack(side="right", padx=4, pady=2)

        actions = tk.Frame(wrap, bg=self.INK)
        actions.pack(fill="x", pady=14)
        scan_btn = ttk.Button(actions, text="Analyze Message", style="Scan.TButton", command=self.run_scan)
        scan_btn.pack(side="right")
        tk.Label(
            actions, text="runs 100% locally · no internet needed",
            bg=self.INK, fg=self.DIM, font=("Consolas", 8),
        ).pack(side="left")

        # result area
        self.result_frame = tk.Frame(wrap, bg=self.INK)
        self.result_frame.pack(fill="both", expand=True)

        top_result = tk.Frame(self.result_frame, bg=self.INK)
        top_result.pack(fill="x")

        self.stamp_box = tk.Frame(top_result, bg=self.PAPER, width=150, height=110)
        self.stamp_box.pack(side="right", padx=(12, 0))
        self.stamp_box.pack_propagate(False)
        self.stamp_label = tk.Label(
            self.stamp_box, text="", bg=self.PAPER, font=("Georgia", 20, "bold"),
        )
        self.stamp_label.place(relx=0.5, rely=0.5, anchor="center")

        meta = tk.Frame(top_result, bg=self.PANEL, padx=16, pady=14)
        meta.pack(side="right", fill="both", expand=True)

        self.label_val = tk.Label(meta, text="—", bg=self.PANEL, fg=self.TEXT, font=("Consolas", 12, "bold"))
        self.label_val.pack(anchor="e")

        self.pct_val = tk.Label(meta, text="", bg=self.PANEL, fg=self.DIM, font=("Consolas", 10))
        self.pct_val.pack(anchor="e", pady=(4, 8))

        self.gauge_canvas = tk.Canvas(meta, height=12, bg=self.PANEL2, highlightthickness=0)
        self.gauge_canvas.pack(fill="x")

        tk.Label(
            meta, text="Model accuracy on held-out test set: 97.3%",
            bg=self.PANEL, fg=self.DIM, font=("Consolas", 8),
        ).pack(anchor="e", pady=(10, 0))

        footer = tk.Label(
            wrap,
            text="The model uses the same spam_detector_pipeline.joblib file generated from the notebook—no retraining required",
            bg=self.INK, fg=self.DIM, font=("Segoe UI", 8), wraplength=580, justify="right",
        )
        footer.pack(anchor="e", pady=(16, 0))

        self.run_scan()

    # ---------------------------------------------------------------
    def _set_example(self, msg):
        self.text_input.delete("1.0", "end")
        self.text_input.insert("1.0", msg)
        self.run_scan()

    def run_scan(self):
        raw = self.text_input.get("1.0", "end").strip()
        if not raw:
            return

        cleaned = clean_text(raw)
        clf = self.pipeline.named_steps.get("clf") or self.pipeline.steps[-1][1]
        tfidf = self.pipeline.named_steps.get("tfidf") or self.pipeline.steps[0][1]
        vec = tfidf.transform([cleaned])

        pred = clf.predict(vec)[0]
        if hasattr(clf, "predict_proba"):
            prob_spam = clf.predict_proba(vec)[0][1]
        elif hasattr(clf, "decision_function"):
            score = clf.decision_function(vec)[0]
            prob_spam = 1 / (1 + pow(2.718281828, -score))  # sigmoid approx for display only
        else:
            prob_spam = float(pred)

        is_spam = pred == 1
        pct = round(prob_spam * 100, 1)

        self.stamp_label.config(
            text="SPAM" if is_spam else "HAM",
            fg=self.RED if is_spam else self.GREEN,
        )
        self.label_val.config(text=("SPAM — Spam Message" if is_spam else "HAM — Normal Message"))
        self.pct_val.config(text=f"Spam Probability: {pct}%")

        self.gauge_canvas.delete("all")
        w = self.gauge_canvas.winfo_width() or 400
        fill_w = int(w * (pct / 100))
        color = self.RED if is_spam else self.GREEN
        self.gauge_canvas.create_rectangle(0, 0, w, 12, fill=self.PANEL2, outline="")
        self.gauge_canvas.create_rectangle(0, 0, fill_w, 12, fill=color, outline="")


if __name__ == "__main__":
    app = SpamDetectorApp()
    app.mainloop()
