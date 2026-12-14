"""Database, cleaning, analysis, charts and prediction."""
import hashlib, os, sqlite3
from contextlib import closing
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "insta.db")
NUMERIC = ["hour", "hashtags", "reach", "impressions", "likes", "comments", "shares", "saves", "follows"]
COLS = ["date", "post_type"] + NUMERIC
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CHARTS = ["Reach trend", "Follower growth", "Post type performance", "Best time to post",
          "Correlation", "Hashtags vs reach"]

def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100_000)

def set_password(password):
    salt = os.urandom(16)
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute("INSERT OR REPLACE INTO users VALUES('admin',?,?)", (salt, _hash(password, salt)))

def init():
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute("CREATE TABLE IF NOT EXISTS users(name TEXT PRIMARY KEY, salt BLOB, hash BLOB)")
        con.execute("CREATE TABLE IF NOT EXISTS posts(date TEXT, post_type TEXT, "
                    + ", ".join(f"{c} INTEGER" for c in NUMERIC) + ")")
        exists = con.execute("SELECT 1 FROM users").fetchone()
    if not exists:
        set_password("admin123")

def login(name, password):
    with closing(sqlite3.connect(DB)) as con:
        row = con.execute("SELECT salt, hash FROM users WHERE name=?", (name,)).fetchone()
    return bool(row) and _hash(password, row[0]) == row[1]

def clean(df):
    """Returns (clean data, number of rows removed)."""
    df = df.rename(columns=lambda c: c.strip().lower().replace(" ", "_"))
    missing = {"date", "reach", "impressions", "likes", "comments"} - set(df.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    total = len(df)
    for c in NUMERIC:
        values = df[c] if c in df else pd.Series(0, index=df.index)
        df[c] = pd.to_numeric(values.astype(str).str.replace(",", ""), errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    df["post_type"] = df["post_type"].fillna("Unknown").astype(str).str.strip().str.title() \
        if "post_type" in df else "Unknown"
    df = df.dropna(subset=["date", "reach"])[COLS].drop_duplicates()
    df[NUMERIC] = df[NUMERIC].fillna(0).clip(lower=0).astype(int)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df, total - len(df)

def save(df):
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute("DELETE FROM posts")
        df.to_sql("posts", con, if_exists="append", index=False)

def load():
    with closing(sqlite3.connect(DB)) as con:
        df = pd.read_sql("SELECT * FROM posts ORDER BY date", con, parse_dates=["date"])
    df["engagement"] = df[["likes", "comments", "shares", "saves"]].sum(axis=1)
    df["engagement_rate"] = (df.engagement / df.reach.replace(0, np.nan) * 100).fillna(0).round(2)
    df["day"] = df.date.dt.day_name()
    return df

def sample(n=240):
    """Synthetic data for demonstration only."""
    rng = np.random.default_rng(42)
    kind = rng.choice(["Image", "Carousel", "Reel"], n)
    hour = rng.integers(7, 23, n)
    tags = rng.integers(0, 21, n)
    boost = np.select([kind == "Reel", kind == "Carousel"], [1.8, 1.3], 1.0)
    reach = (rng.normal(3000, 500, n) * boost * np.where(hour >= 18, 1.25, 1) + tags * 40).astype(int)
    part = lambda low, high: (reach * rng.uniform(low, high, n)).astype(int)
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=n).strftime("%Y-%m-%d"),
        "post_type": kind, "hour": hour, "hashtags": tags, "reach": reach,
        "impressions": (reach * rng.uniform(1.1, 1.6, n)).astype(int),
        "likes": part(.04, .1), "comments": part(.002, .01), "shares": part(.003, .02),
        "saves": part(.005, .03), "follows": part(.001, .008)})

def chart(df, name):
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    if name == "Reach trend":
        ax.plot(df.date, df.reach, label="Reach")
        ax.plot(df.date, df.impressions, label="Impressions")
        ax.legend()
        fig.autofmt_xdate()
    elif name == "Follower growth":
        ax.plot(df.date, df.follows.cumsum())
        ax.set_ylabel("Followers gained")
        fig.autofmt_xdate()
    elif name == "Post type performance":
        sns.barplot(data=df, x="post_type", y="reach", errorbar=None, ax=ax)
    elif name == "Best time to post":
        table = df.pivot_table(index="day", columns="hour", values="reach", aggfunc="mean")
        sns.heatmap(table.reindex(DAYS), cmap="viridis", ax=ax)
    elif name == "Correlation":
        sns.heatmap(df[NUMERIC + ["engagement"]].corr(), cmap="coolwarm", annot=True, fmt=".1f", ax=ax)
    else:
        sns.regplot(data=df, x="hashtags", y="reach", ax=ax)
    ax.set_title(name)
    return fig

def insights(df):
    if df.empty:
        return "No data. Import a CSV or load the sample data."
    best = lambda col: df.groupby(col).reach.mean().idxmax()
    return (f"Posts analysed      : {len(df)}\nTotal reach         : {df.reach.sum():,}\n"
            f"Total impressions   : {df.impressions.sum():,}\nTotal likes         : {df.likes.sum():,}\n"
            f"Total comments      : {df.comments.sum():,}\nFollowers gained    : {df.follows.sum():,}\n"
            f"Avg engagement rate : {df.engagement_rate.mean():.2f}%\n\n"
            f"Highest average reach\n  Post type : {best('post_type')}\n  Day       : {best('day')}\n"
            f"  Hour      : {best('hour')}:00\n\nThese are patterns in past data, not guaranteed causes.")

class Predictor:
    """Random forest using only what is known before posting."""
    def __init__(self, df):
        if len(df) < 30:
            raise ValueError("Need at least 30 posts to train.")
        x = pd.get_dummies(df[["hour", "hashtags", "post_type"]], columns=["post_type"])
        self.columns = x.columns
        a, b, c, d = train_test_split(x, df.reach, test_size=0.2, random_state=1)
        self.model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=1).fit(a, c)
        guess = self.model.predict(b)
        self.score = f"Test R2 = {r2_score(d, guess):.2f}, average error = {mean_absolute_error(d, guess):,.0f}"

    def predict(self, hour, hashtags, post_type):
        row = pd.DataFrame(0, index=[0], columns=self.columns)
        row["hour"], row["hashtags"], row[f"post_type_{post_type}"] = hour, hashtags, 1
        return int(self.model.predict(row[self.columns])[0])

def export_report(df, folder):
    if df.empty:
        raise ValueError("No data to report.")
    images = ""
    for i, name in enumerate(CHARTS):
        chart(df, name).savefig(os.path.join(folder, f"chart{i}.png"), dpi=110)
        images += f'<img src="chart{i}.png" style="max-width:100%">'
    path = os.path.join(folder, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"<meta charset='utf-8'><h1>Instagram Reach Report</h1><pre>{insights(df)}</pre>{images}")
    return path
