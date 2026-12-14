"""Tkinter interface. Run: python app.py"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import core

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Instagram Reach Analysis")
        self.geometry("1050x700")
        self.predictor = None
        self.login_screen()

    def report_callback_exception(self, kind, value, trace):
        messagebox.showerror("Error", str(value))

    def login_screen(self):
        box = ttk.Frame(self, padding=30)
        box.place(relx=.5, rely=.4, anchor="center")
        user, password = ttk.Entry(box), ttk.Entry(box, show="*")
        for label, widget in (("Username", user), ("Password", password)):
            ttk.Label(box, text=label).pack(anchor="w")
            widget.pack(pady=4)

        def submit(event=None):
            if core.login(user.get().strip(), password.get()):
                box.destroy()
                self.main_screen()
            else:
                messagebox.showerror("Login", "Wrong username or password.")

        ttk.Button(box, text="Login", command=submit).pack(pady=8)
        password.bind("<Return>", submit)

    def main_screen(self):
        bar = ttk.Frame(self, padding=6)
        bar.pack(fill="x")
        for text, action in (("Import CSV", self.import_csv), ("Load Sample", self.load_sample),
                             ("Export Report", self.export), ("Change Password", self.password)):
            ttk.Button(bar, text=text, command=action).pack(side="left", padx=2)
        self.kind = ttk.Combobox(bar, state="readonly", width=11)
        self.start, self.end = ttk.Entry(bar, width=11), ttk.Entry(bar, width=11)
        for label, widget in (("Type", self.kind), ("From", self.start), ("To", self.end)):
            ttk.Label(bar, text=label).pack(side="left", padx=(10, 2))
            widget.pack(side="left")
        ttk.Button(bar, text="Apply", command=self.refresh).pack(side="left", padx=4)

        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True)
        overview, data, charts, predict = (ttk.Frame(tabs, padding=8) for _ in range(4))
        for frame, title in ((overview, "Overview"), (data, "Data"), (charts, "Dashboard"), (predict, "Predict")):
            tabs.add(frame, text=title)

        self.summary = tk.Text(overview, font=("Courier", 12))
        self.summary.pack(fill="both", expand=True)

        columns = core.COLS + ["engagement_rate"]
        self.tree = ttk.Treeview(data, columns=columns, show="headings")
        for c in columns:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=85)
        self.tree.pack(fill="both", expand=True)

        self.choice = ttk.Combobox(charts, values=core.CHARTS, state="readonly", width=25)
        self.choice.current(0)
        self.choice.pack()
        self.choice.bind("<<ComboboxSelected>>", lambda e: self.draw())
        self.area = ttk.Frame(charts)
        self.area.pack(fill="both", expand=True)

        self.p_type = ttk.Combobox(predict, state="readonly")
        self.p_hour = ttk.Spinbox(predict, from_=0, to=23)
        self.p_tags = ttk.Spinbox(predict, from_=0, to=30)
        for label, widget in (("Post type", self.p_type), ("Hour (0-23)", self.p_hour),
                              ("Number of hashtags", self.p_tags)):
            ttk.Label(predict, text=label).pack(pady=(8, 2))
            widget.pack()
        self.p_hour.set(19)
        self.p_tags.set(10)
        ttk.Button(predict, text="Predict Reach", command=self.predict).pack(pady=12)
        self.result = ttk.Label(predict, font=("Arial", 14), justify="center")
        self.result.pack()
        self.reload()

    def reload(self):
        self.all = core.load()
        self.predictor = None
        self.result.config(text="")
        types = sorted(self.all.post_type.unique())
        self.kind.config(values=["All"] + types)
        self.kind.set("All")
        self.p_type.config(values=types)
        self.p_type.set(types[0] if types else "")
        self.start.delete(0, "end")
        self.end.delete(0, "end")
        self.refresh()

    def refresh(self):
        df = self.all
        if self.kind.get() != "All":
            df = df[df.post_type == self.kind.get()]
        if self.start.get().strip():
            df = df[df.date >= pd.to_datetime(self.start.get().strip())]
        if self.end.get().strip():
            df = df[df.date <= pd.to_datetime(self.end.get().strip())]
        self.df = df
        self.summary.delete("1.0", "end")
        self.summary.insert("end", core.insights(df))
        self.tree.delete(*self.tree.get_children())
        for row in df[core.COLS + ["engagement_rate"]].itertuples(index=False):
            self.tree.insert("", "end", values=(row[0].date(), *row[1:]))
        self.draw()

    def draw(self):
        for widget in self.area.winfo_children():
            widget.destroy()
        if self.df.empty:
            return
        canvas = FigureCanvasTkAgg(core.chart(self.df, self.choice.get()), self.area)
        NavigationToolbar2Tk(canvas, self.area)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

    def import_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if path and messagebox.askyesno("Import", "This replaces the current data. Continue?"):
            df, removed = core.clean(pd.read_csv(path))
            core.save(df)
            self.reload()
            messagebox.showinfo("Import", f"{len(df)} rows imported, {removed} removed during cleaning.")

    def load_sample(self):
        if messagebox.askyesno("Sample", "Replace the current data with synthetic sample data?"):
            core.save(core.sample())
            self.reload()

    def export(self):
        folder = filedialog.askdirectory()
        if folder:
            messagebox.showinfo("Report", "Saved: " + core.export_report(self.df, folder))

    def password(self):
        new = simpledialog.askstring("Password", "New password (min 6):", show="*")
        if new is not None:
            if len(new) < 6:
                raise ValueError("Password is too short.")
            core.set_password(new)

    def predict(self):
        self.predictor = self.predictor or core.Predictor(self.all)
        value = self.predictor.predict(int(self.p_hour.get()), int(self.p_tags.get()), self.p_type.get())
        self.result.config(text=f"Estimated reach: {value:,}\n{self.predictor.score}")

if __name__ == "__main__":
    core.init()
    App().mainloop()
