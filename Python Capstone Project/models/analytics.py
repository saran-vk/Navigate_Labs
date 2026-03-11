import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

matplotlib.use("Agg")  # non-interactive backend for Streamlit


class Analytics:
    """Produces charts analysing borrowing trends."""

    def __init__(self, books_df: pd.DataFrame, borrows_df: pd.DataFrame):
        self.books_df = books_df.copy()
        self.borrows_df = borrows_df.copy()

    def borrow_frequency_chart(self):
        """Bar chart — number of borrows per month."""
        fig, ax = plt.subplots(figsize=(8, 4))
        if self.borrows_df.empty:
            ax.text(0.5, 0.5, "No borrow data yet", ha="center", va="center",
                    fontsize=14, color="gray")
            ax.set_axis_off()
            return fig

        df = self.borrows_df.copy()
        df["issue_date"] = pd.to_datetime(df["issue_date"], errors="coerce")
        df["month"] = df["issue_date"].dt.to_period("M").astype(str)
        counts = df.groupby("month").size().reset_index(name="borrows")

        ax.bar(counts["month"], counts["borrows"], color="#4A90D9")
        ax.set_xlabel("Month")
        ax.set_ylabel("Total Borrows")
        ax.set_title("Borrow Frequency by Month")
        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()
        return fig

    def book_popularity_chart(self, top_n: int = 10):
        """Horizontal bar chart — most borrowed books."""
        fig, ax = plt.subplots(figsize=(8, 4))
        if self.borrows_df.empty:
            ax.text(0.5, 0.5, "No borrow data yet", ha="center", va="center",
                    fontsize=14, color="gray")
            ax.set_axis_off()
            return fig

        merged = self.borrows_df.merge(
            self.books_df[["book_id", "title"]], on="book_id", how="left"
        )
        counts = merged["title"].value_counts().head(top_n)

        ax.barh(counts.index[::-1], counts.values[::-1], color="#E8734A")
        ax.set_xlabel("Times Borrowed")
        ax.set_title(f"Top {top_n} Most Popular Books")
        fig.tight_layout()
        return fig

    def category_analysis_chart(self):
        """Seaborn bar plot — borrows grouped by book category."""
        fig, ax = plt.subplots(figsize=(8, 4))
        if self.borrows_df.empty:
            ax.text(0.5, 0.5, "No borrow data yet", ha="center", va="center",
                    fontsize=14, color="gray")
            ax.set_axis_off()
            return fig

        merged = self.borrows_df.merge(
            self.books_df[["book_id", "category"]], on="book_id", how="left"
        )
        counts = merged["category"].value_counts().reset_index()
        counts.columns = ["category", "borrows"]

        sns.barplot(data=counts, x="category", y="borrows", palette="viridis", ax=ax)
        ax.set_xlabel("Category")
        ax.set_ylabel("Total Borrows")
        ax.set_title("Borrows by Category")
        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()
        return fig
